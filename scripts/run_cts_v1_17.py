"""V1.17 two-hour fixed-association CTS using the V1.13 search configuration."""
import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import gzip
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import run_feeder_v1_12_cts as reference
from run_feeder_openloop_v1_5 import ROOT, Scene, K, exact_ngso, epfd_windows, db, finite_list
from build_combined_v1_16 import read_script
from qv_sim.feeder import feeder_rates

OUT=ROOT/'results/feeder_v1_17'
BASE=ROOT/'可视化页面'


def fast_tabu(initial,groups,group_index,neighbors,rng,iterations,samples,tabu_length):
    """Incremental neighbor conflict counts, preserving reference move order and RNG."""
    current=initial.copy()
    tabu=deque([current.tobytes()],maxlen=tabu_length)
    counts=np.array([np.count_nonzero(current[adj]==current[v]) for v,adj in enumerate(neighbors)])
    for iteration in range(iterations):
        conflicts=np.flatnonzero(counts)
        if not len(conflicts):return current,iteration,'zero_graph_conflicts'
        best=None;best_delta=np.inf;best_pair=None
        for _ in range(samples):
            x=int(rng.choice(conflicts))
            group=groups[group_index[x]]
            y=int(rng.choice(group[group!=x]))
            proposed=current.copy()
            proposed[x],proposed[y]=current[y],current[x]
            if proposed.tobytes() in tabu:continue
            delta=0
            for v in (x,y):
                adj=neighbors[v]
                delta+=np.count_nonzero(proposed[adj]==proposed[v])-counts[v]
            if delta<best_delta:best,best_delta,best_pair=proposed,delta,(x,y)
        if best is None:return current,iteration,'all_sampled_moves_tabu'
        x,y=best_pair
        for v in (x,y):
            adj=neighbors[v]
            counts[adj]+=(best[adj]==best[v]).astype(int)-(current[adj]==current[v]).astype(int)
        current=best
        for v in (x,y):counts[v]=np.count_nonzero(current[neighbors[v]]==current[v])
        tabu.append(current.tobytes())
    return current,iterations,'iteration_limit'


def initialize():
    global scene,combined,model,rate_model
    scene=Scene()
    combined=read_script(BASE/'v1_16/combined-data.js')
    model=json.loads((BASE/'v1_5/data/config.json').read_text())['model']
    rate_model=json.loads((ROOT/'experiments/feeder_v1_8/config.json').read_text())['rate_model']
    reference.tabu_search=fast_tabu


def run_frame(frame):
    target=OUT/f'frame_{frame:03d}.json'
    if target.exists():return frame,json.loads(target.read_text())['seconds']
    start=perf_counter()
    frozen=combined['frames'][frame]
    with gzip.open(BASE/f'v1_5/data/input_{frame:03d}.json.gz','rt',encoding='utf-8') as stream:slot=json.load(stream)
    keep=[i for i,l in enumerate(slot['links']) if l['constellation_id']=='starlink']
    links=[dict(slot['links'][i],channel=slot['channels'][i]) for i in keep]
    original=np.array([l['channel'] for l in links])
    positions={s:np.array(p) for s,p in slot['positions_ecef_m'].items()}
    noise=K*398*1e8;threshold=10**(-12.2/10)
    def evaluate(channels):
        ratio=np.zeros(len(links));capacities={}
        for c in range(8):
            ix=np.flatnonzero(channels==c)
            group=[links[i] for i in ix]
            power=exact_ngso(group,positions,scene.ground,scene.normal,channels[ix],model['tx_half_width_deg'],model['rx_diameter_m'])
            signal=np.diag(power).copy();np.fill_diagonal(power,0)
            interference=power.sum(axis=1);ratio[ix]=interference/noise
            rates,_,_=feeder_rates(signal/(noise+interference),1e8,rate_model)
            capacities.update({l['satellite_id']:float(r)/1e9 for l,r in zip(group,rates)})
        failed=int(np.count_nonzero(ratio>threshold))
        # CTS ranks candidates only by physically reevaluated failure count.
        metrics=dict(ngso={'all':{'failed_links':failed}},peak_hard_cap_ratio=None)
        return None,metrics,capacities
    baseline=evaluate(original)
    assert baseline[1]['ngso']['all']['failed_links']==frozen['failed']
    power=exact_ngso(links,positions,scene.ground,scene.normal,np.full(len(links),3.5),model['tx_half_width_deg'],model['rx_diameter_m'])
    channels,best,diagnostics=reference.cts(power,noise,-12.2,links,evaluate,seed=20261202+frame)
    # Keep the CTS winner as returned, including any frames that worsen.
    for gid in {l['gateway_id'] for l in links}:
        ix=[i for i,l in enumerate(links) if l['gateway_id']==gid]
        assert len(set(channels[ix]))==len(ix)<=8
    receiver=combined['receiver'];gid=receiver['id']
    protected=next(l for l in slot['protected_links'] if l['gateway_id']==gid)
    epfd=epfd_windows(sources=[positions[l['satellite_id']] for l in links],
        targets=[scene.ground[l['gateway_id']] for l in links],receivers=[scene.ground[gid]],
        boresights=[positions[protected['satellite_id']]],normals=[scene.normal[gid]],
        carrier_centers_hz=17.85e9+1e8*channels,carrier_bandwidths_hz=1e8,tx_powers_w=10**1.2,
        windows=model['windows'],diameters_m=model['diameters_m'],tx_half_width_deg=model['tx_half_width_deg'])['epfd_w_m2_by_source'].sum(axis=-1)[:,0,:]
    delivered=np.zeros(4)
    for sat in frozen['satellites']:
        served=min(sat['demand_gbps'],best[2].get(sat['id'],0))
        # Four widely separated areas have disjoint HEA satellites in this scenario.
        assert len(sat['areas'])==1
        delivered[sat['areas'][0]]+=served
    assert np.all(delivered<=np.array(frozen['offered'])+1e-9)
    result=dict(frame=frame,timestamp=frozen['timestamp'],active=frozen['active'],
                failed=best[1]['ngso']['all']['failed_links'],delivered=delivered.tolist(),
                epfd=finite_list(db(epfd)),channel_changes=int(np.count_nonzero(channels!=original)),
                channels=channels.tolist(),cts=diagnostics,seconds=perf_counter()-start)
    temporary=target.with_suffix('.tmp')
    temporary.write_text(json.dumps(result,separators=(',',':'),allow_nan=False),encoding='utf-8');temporary.replace(target)
    return frame,result['seconds']


def finish():
    combined=read_script(BASE/'v1_16/combined-data.js')
    rows=[json.loads((OUT/f'frame_{i:03d}.json').read_text()) for i in range(720)]
    for row,f in zip(rows,combined['frames']):
        assert row['timestamp']==f['timestamp'] and row['active']==f['active']
        f['cts_failed']=row['failed'];f['cts_delivered']=row['delivered'];f['cts_epfd']=row['epfd']
    total=sum(f['active'] for f in combined['frames'])
    before=sum(f['failed'] for f in combined['frames']);after=sum(r['failed'] for r in rows)
    summary=dict(frames=720,link_samples=total,baseline_failed=before,cts_failed=after,
                 baseline_failure_rate=before/total,cts_failure_rate=after/total,
                 relative_reduction=1-after/before,
                 improved_frames=sum(r['failed']<f['failed'] for r,f in zip(rows,combined['frames'])),
                 worsened_frames=sum(r['failed']>f['failed'] for r,f in zip(rows,combined['frames'])),
                 seed_rule='20261202 + absolute frame',source='V1.13 CTS, 64 initials/8 candidates/180 iterations/24 sampled moves/tabu12',
                 seconds_total=sum(r['seconds'] for r in rows))
    combined['version']='V1.17';combined['cts_summary']=summary
    page=BASE/'v1_17';page.mkdir(exist_ok=True)
    (page/'combined-data.js').write_text('globalThis.combinedReplay = '+json.dumps(combined,ensure_ascii=False,separators=(',',':'))+';',encoding='utf-8')
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    print(json.dumps(summary),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--frames',type=int,default=720);parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers,initializer=initialize) as pool:
        for count,(frame,seconds) in enumerate(pool.map(run_frame,range(args.frames)),1):
            if count%10==0 or count==1:print(f'{count}/{args.frames} frame={frame} seconds={seconds:.2f}',flush=True)
    if args.frames==720:finish()

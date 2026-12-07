"""Validate V1.17 CTS resources, reference equivalence and independent full budgets."""
import gzip
import hashlib
import json
from pathlib import Path
import sys
import numpy as np
from run_cts_v1_17 import ROOT,BASE,OUT,fast_tabu
import run_feeder_v1_12_cts as reference
from run_feeder_openloop_v1_5 import Scene,exact_ngso,K,epfd_windows,db,finite_list
from qv_sim.feeder import feeder_rates
from build_combined_v1_16 import read_script


def validate():
    original=read_script(BASE/'v1_16/combined-data.js')
    result=read_script(BASE/'v1_17/combined-data.js')
    assert len(result['frames'])==720
    records=[]
    for i,(before,after) in enumerate(zip(original['frames'],result['frames'])):
        row=json.loads((OUT/f'frame_{i:03d}.json').read_text())
        assert before['timestamp']==after['timestamp']==row['timestamp']
        assert before['active']==after['active']==row['active']
        assert before['offered']==after['offered'] and before['satellites']==after['satellites']
        assert before['failed']==after['failed'] and row['failed']==after['cts_failed']
        assert row['cts']['initial_count']==64 and row['cts']['candidate_count']==8
        assert row['cts']['iteration_limit']==180 and row['cts']['neighbors_per_iteration']==24
        assert row['failed']==min(candidate['failed_links'] for candidate in row['cts']['candidates'])
        assert all(0<=v<=d+1e-8 for v,d in zip(after['cts_delivered'],after['offered']))
        with gzip.open(BASE/f'v1_5/data/input_{i:03d}.json.gz','rt',encoding='utf-8') as stream:slot=json.load(stream)
        links=[l for l in slot['links'] if l['constellation_id']=='starlink']
        assert len(row['channels'])==len(links)
        groups={}
        for link,channel in zip(links,row['channels']):
            assert 0<=channel<8
            groups.setdefault(link['gateway_id'],[]).append(channel)
        assert all(len(g)==len(set(g))<=8 for g in groups.values())
        assert row['channel_changes']==sum(channel!=slot['channels'][j] for channel,j in zip(row['channels'],[j for j,l in enumerate(slot['links']) if l['constellation_id']=='starlink']))
        records.append(row)
    scene=Scene()
    model=json.loads((BASE/'v1_5/data/config.json').read_text())['model']
    rate_model=json.loads((ROOT/'experiments/feeder_v1_8/config.json').read_text())['rate_model']
    for i in [0,120,360,719]:
        row=records[i];frame=result['frames'][i]
        with gzip.open(BASE/f'v1_5/data/input_{i:03d}.json.gz','rt',encoding='utf-8') as stream:slot=json.load(stream)
        links=[l for l in slot['links'] if l['constellation_id']=='starlink']
        channels=np.array(row['channels']);positions={s:np.array(p) for s,p in slot['positions_ecef_m'].items()}
        power=exact_ngso(links,positions,scene.ground,scene.normal,channels,model['tx_half_width_deg'],model['rx_diameter_m'])
        same=channels[:,None]==channels[None,:];np.fill_diagonal(same,False)
        interference=(power*same).sum(axis=1);noise=K*398*1e8
        assert int(np.count_nonzero(interference/noise>10**(-12.2/10)))==row['failed']
        rates,_,_=feeder_rates(np.diag(power)/(noise+interference),1e8,rate_model)
        capacity={l['satellite_id']:r/1e9 for l,r in zip(links,rates)}
        delivered=np.zeros(4)
        for sat in frame['satellites']:delivered[sat['areas'][0]]+=min(sat['demand_gbps'],capacity.get(sat['id'],0))
        np.testing.assert_allclose(delivered,row['delivered'],rtol=1e-12,atol=1e-12)
        receiver=result['receiver'];gid=receiver['id'];protected=next(l for l in slot['protected_links'] if l['gateway_id']==gid)
        ep=epfd_windows(sources=[positions[l['satellite_id']] for l in links],targets=[scene.ground[l['gateway_id']] for l in links],
             receivers=[scene.ground[gid]],boresights=[positions[protected['satellite_id']]],normals=[scene.normal[gid]],
             carrier_centers_hz=17.85e9+1e8*channels,carrier_bandwidths_hz=1e8,tx_powers_w=10**1.2,
             windows=model['windows'],diameters_m=model['diameters_m'],tx_half_width_deg=model['tx_half_width_deg'])['epfd_w_m2_by_source'].sum(axis=-1)[:,0,:]
        expected=finite_list(db(ep))
        for a,b in zip(np.array(expected,dtype=object).flat,np.array(row['epfd'],dtype=object).flat):
            if a is None:assert b is None
            else:np.testing.assert_allclose(a,b,atol=1e-10)
    for seed in range(12):
        rng=np.random.default_rng(seed);n=48
        groups=[np.arange(i,i+8) for i in range(0,n,8)];gi=np.repeat(np.arange(6),8)
        graph=rng.random((n,n))<.12;graph|=graph.T
        for g in groups:graph[np.ix_(g,g)]=True
        np.fill_diagonal(graph,False);neighbors=[np.flatnonzero(row) for row in graph]
        initial=np.concatenate([rng.permutation(8) for _ in groups])
        a=reference.tabu_search(initial,groups,gi,neighbors,np.random.default_rng(seed),180,24,12)
        b=fast_tabu(initial,groups,gi,neighbors,np.random.default_rng(seed),180,24,12)
        assert np.array_equal(a[0],b[0]) and a[1:]==b[1:]
    paths=[ROOT/'scripts/run_cts_v1_17.py',ROOT/'scripts/run_feeder_v1_12_cts.py',BASE/'v1_16/combined-data.js',BASE/'v1_17/combined-data.js']
    report=dict(status='passed',frames=720,independent_full_matrix_frames=[0,120,360,719],reference_move_cases=12,
                hashes={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    (OUT/'validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    print(json.dumps(report),flush=True)


if __name__=='__main__':validate()

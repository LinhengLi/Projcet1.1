"""V1.12: V1.5 Starlink reference physics plus separate focus-demand modules."""
import csv,json,sys
from collections import defaultdict
from datetime import datetime,timedelta
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import run_feeder_openloop_v1_5 as v15
from run_feeder_v1_8 import read,dump,sha,conservative_epfd_limits
from run_feeder_v1_8_activity import make_batches
from qv_sim.snapshot_modules import ngso_interference,focus_capacity,serve_arrived_batches
ROOT=v15.ROOT


def main():
    cp=ROOT/'experiments/feeder_v1_12/config.json';c=read(cp);out=ROOT/'results/feeder_v1_12';out.mkdir(exist_ok=False)
    old=read(ROOT/'results/feeder_openloop_v1_5/config.json');model=old['model'];time=datetime.fromisoformat(c['snapshot_utc'])
    scene=v15.Scene();assert sha(scene.path)==old['scenario_sha256']
    scene.ng=[g for g in scene.ng if g['constellation_id']=='starlink']
    ecef,eligible,orbit_audit=scene.propagate(time);links,protected,candidate_counts=scene.associate(ecef,eligible)
    assert all(x['constellation_id']=='starlink' for x in links)
    origin=datetime.fromisoformat(old['start_utc']);channel_frame=int((time-origin).total_seconds()/old['step_seconds'])
    assert origin+timedelta(seconds=channel_frame*old['step_seconds'])==time
    channels=v15.assign(links,channel_frame,old['seed']);positions={str(s):p for s,p in zip(scene.ids,ecef)}
    for link,ch in zip(links,channels):link.update(channel=int(ch),tx_power_w=10**(model['tx_dbw']/10))
    # Physical reference set constructed before reading any focus traffic.
    power=v15.exact_ngso(links,positions,scene.ground,scene.normal,channels,model['tx_half_width_deg'],model['rx_diameter_m'])
    noise=v15.K*model['noise_k']*model['bandwidth_hz'];ngso=ngso_interference(power,channels,noise,model['threshold_db'])
    ep=v15.epfd_windows(sources=[positions[x['satellite_id']] for x in links],targets=[scene.ground[x['gateway_id']] for x in links],
        receivers=[scene.ground[x['gateway_id']] for x in protected],boresights=[positions[x['satellite_id']] for x in protected],
        normals=[scene.normal[x['gateway_id']] for x in protected],carrier_centers_hz=17.85e9+1e8*channels,
        carrier_bandwidths_hz=model['bandwidth_hz'],tx_powers_w=[x['tx_power_w'] for x in links],windows=model['windows'],
        diameters_m=model['diameters_m'],tx_half_width_deg=model['tx_half_width_deg'])['epfd_w_m2_by_source']
    prior=read(ROOT/'results/feeder_v1_8_options/metadata.json');paths={k:Path(v) for k,v in prior['input_paths'].items()}
    for key,path in paths.items():assert sha(path)==prior['input_sha256'][key],key
    id_by_norad={str(o.model.satnum):str(sid) for sid,op,o in zip(scene.ids,scene.ops,scene.objects) if op=='starlink'}
    norad_by_id={sid:n for n,sid in id_by_norad.items()}
    stamp=time.isoformat();association={};regional=[];base=defaultdict(float)
    with paths['association'].open(encoding='utf8') as f:
        for row in csv.DictReader(f):
            if row['timestamp_utc']==stamp:association[row['region_id']]=id_by_norad[row['satellite_id']]
    with paths['regional'].open(encoding='utf8') as f:
        for row in csv.DictReader(f):
            if row['timestamp_utc']==stamp:regional.append(row);base[association[row['region_id']]]+=float(row['base_bits'])
    assert len(association)==64 and len(regional)==64
    events=[]
    with paths['events'].open(encoding='utf8') as f:
        for row in csv.DictReader(f):
            start=datetime.fromisoformat(row['start_utc']);events.append({'start':start,'end':start+timedelta(seconds=float(row['duration_seconds'])),'region_id':row['region_id'],'amplitude_mbps':float(row['amplitude_mbps'])})
    focus_ids=sorted(set(association.values()));focus_set=set(focus_ids);ix=[i for i,l in enumerate(links) if l['satellite_id'] in focus_set]
    rate_model=read(paths['legacy_config'])['rate_model'];sinr,rates,modes=focus_capacity(power,ngso['interference_w'],noise,ix,model['bandwidth_hz'],rate_model)
    capacity={links[i]['satellite_id']:{'sinr_linear':float(s),'rate_bps':float(b),'mode':str(m)} for i,s,b,m in zip(ix,sinr,rates,modes)}
    batches=make_batches(time,c['duration_seconds'],1,focus_ids,base,events,association,c['main_scale'],c['burst_gain'])
    service=serve_arrived_batches(batches,[capacity.get(s,{}).get('rate_bps',0) for s in focus_ids],c['duration_seconds'])
    focus=[]
    for i,sid in enumerate(focus_ids):focus.append({'satellite_id':sid,'norad_id':norad_by_id[sid],'has_feeder':sid in capacity,
        'arrival_bits':float(service['arrival_bits'][i]),'delivered_bits':float(service['delivered_bits'][i]),'expired_bits':float(service['expired_bits'][i]),**capacity.get(sid,{'sinr_linear':None,'rate_bps':0,'mode':'no_feeder'})})
    records=[]
    for i,l in enumerate(links):records.append({**l,'norad_id':norad_by_id[l['satellite_id']],'is_focus':l['satellite_id'] in focus_set,'signal_w':float(power[i,i]),
        'interference_w':float(ngso['interference_w'][i]),'noise_w':noise,'in_linear':float(ngso['in_linear'][i]),'in_failed':bool(ngso['failed'][i])})
    metrics={}
    for group,mask in [('all',np.ones(len(links),bool)),('focus',np.array([x['is_focus'] for x in records])),('nonfocus',np.array([not x['is_focus'] for x in records]))]:
        n=int(mask.sum());failed=int(ngso['failed'][mask].sum());metrics[group]={'active_links':n,'failed_links':failed,'feeder_failure_rate':failed/n if n else None}
    protection=read(paths['gso_protection']);total_ep=ep.sum(axis=-1);limits=conservative_epfd_limits(protection,model['diameters_m'])
    hard=np.array([10**(protection['instantaneous_hard_caps_dbw_m2'][str(int(w['bandwidth_hz']))]/10) for w in model['windows']])
    arrival=float(service['arrival_bits'].sum());delivered=float(service['delivered_bits'].sum())
    summary={'version':'V1.12','snapshot_utc':stamp,'interval_seconds':c['duration_seconds'],'selection':'unchanged V1.5 Starlink rules, no focus priority or extra background cap',
        'channel_assignment_absolute_frame':channel_frame,'core_metrics':{'ngso_feeder_in':metrics,'focus_business_satisfaction':delivered/arrival,
        'epfd_gso':{'reference_receivers':len(protected),'frequency_windows':len(model['windows']),'diameters_m':model['diameters_m'],
        'peak_hard_cap_ratio':float((total_ep/hard[None,None,:]).max()),'hard_cap_conditions_exceeded':int((total_ep>hard[None,None,:]).sum()),
        'peak_conservative_envelope_ratio':float((total_ep/limits[:,None,:]).max())}},
        'focus_satellites':len(focus_ids),'focus_linked_satellites':len(ix),'focus_arrival_bits':arrival,'focus_delivered_bits':delivered,
        'focus_expired_bits':float(service['expired_bits'].sum()),'emission':c['emission'],'automatic_protection_repair':False,
        'limits':'one frozen geometry and10s traffic interval, not an online algorithm or time-statistical GSO compliance result'}
    dump(out/'summary.json',summary);dump(out/'links.json',records);dump(out/'focus_service.json',focus)
    dump(out/'traffic_input.json',{'association':association,'regional_rows':regional,'focus_ids':focus_ids,'batches':[[t,b.tolist()] for t,b in batches]})
    dump(out/'service_segments.json',service['segments'])
    dump(out/'scene.json',{'timestamp':stamp,'positions_m':{s:positions[s].tolist() for s in set(x['satellite_id'] for x in links)|focus_set if np.all(np.isfinite(positions[s]))},'gateways':scene.ng,'protected_links':protected,'gso_sites':scene.gs})
    np.savez_compressed(out/'physics.npz',received_power_w=power,epfd_by_source=ep,epfd_total=total_ep,noise_w=noise)
    inputs={**paths,'v15_config':ROOT/'results/feeder_openloop_v1_5/config.json','v15_runner':ROOT/'scripts/run_feeder_openloop_v1_5.py',
        'v15_scenario':scene.path,'config':cp,'runner':Path(__file__),'modules':ROOT/'src/qv_sim/snapshot_modules.py','rate_module':ROOT/'src/qv_sim/feeder.py'}
    for source in scene.sources:inputs['orbit_'+source['system']]=ROOT/source['path']
    dump(out/'metadata.json',{'status':'complete','config':c,'orbit_audit':orbit_audit,'input_paths':{k:str(v) for k,v in inputs.items()},'input_sha256':{k:sha(v) for k,v in inputs.items()}})
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__=='__main__':main()

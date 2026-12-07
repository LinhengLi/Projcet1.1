"""V1.8.3 traffic-to-emission platform, frozen resources and within-frame events."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import csv
from datetime import datetime,timedelta
from pathlib import Path
import platform
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_feeder_v1_8 import (ROOT,read,dump,sha,sites_geometry,conservative_epfd_limits,
                             Sgp4Constellation,teme_to_ecef,matrix,epfd_windows,K)
from run_feeder_v1_8_diagnostics import csv_rows
from qv_sim.platform_diagnostics import audited_protection
from qv_sim.traffic_activity import simulate_interval


def make_batches(time,step,batch_seconds,sids,base,events,association,scale,gain):
    """Discrete generator batches; exact integrated burst with explicit availability."""
    if not np.isfinite(batch_seconds) or batch_seconds<=0:raise ValueError('Positive batch spacing required')
    end=time+timedelta(seconds=step);edges={0.,float(step)}
    edges.update(float(x) for x in np.arange(0,step,batch_seconds))
    relevant=[e for e in events if e['start']<end and e['end']>time]
    for event in relevant:
        for edge in (event['start'],event['end']):
            x=(edge-time).total_seconds()
            if 0<x<step:edges.add(x)
    edges=sorted(edges);lookup={s:i for i,s in enumerate(sids)};result=[]
    for left,right in zip(edges,edges[1:]):
        bits=np.array([base[s]*scale*(right-left)/step for s in sids])
        a,b=time+timedelta(seconds=left),time+timedelta(seconds=right)
        for event in relevant:
            seconds=max(0.,(min(b,event['end'])-max(a,event['start'])).total_seconds())
            sid=association[event['region_id']]
            bits[lookup[sid]]+=scale*gain*event['amplitude_mbps']*1e6*seconds
        result.append((left,bits))
    return result


def run(config_path,output,frames=None):
    config_path=config_path.resolve();config=read(config_path)
    diagnostic_config=(config_path.parent/config['diagnostics_config']).resolve();diagnostic=read(diagnostic_config)
    diagnostic_root=(config_path.parent/config['diagnostics_results']).resolve()
    old=read(diagnostic_root/'summary.json');old_meta=read(diagnostic_root/'metadata.json')
    if old_meta['status']!='complete':raise ValueError('Complete V1.8.2 required')
    fixture_path=(diagnostic_config.parent/diagnostic['platform_config']).resolve();fixture=read(fixture_path)
    previous=(diagnostic_config.parent/diagnostic['platform_results']).resolve()
    prior=read(previous/'metadata.json')
    legacy_path=(fixture_path.parent/fixture['legacy_config']).resolve();legacy=read(legacy_path)
    scenario_path=(legacy_path.parent/legacy['scenario']).resolve();scenario=read(scenario_path)
    resources=scenario['resources'];step=scenario['step_seconds'];count=scenario['periods'] if frames is None else frames
    if not 1<=count<=scenario['periods']:raise ValueError('Invalid frame count')
    cap=config['channel_cap'];scale=old['main_scale']
    if cap!=4 or config['activity_models']!=['continuous','finish_stop']:raise ValueError('Declared four-channel comparison required')
    for source in scenario['input_sources'].values():
        if sha(ROOT/source['path'])!=source['sha256']:raise ValueError('Scenario input changed')
    for key,path in old_meta['input_paths'].items():
        if sha(Path(path))!=old_meta['input_sha256'][key]:raise ValueError(f'V1.8.2 source changed: {key}')
    paths={key:(scenario_path.parent/value).resolve() for key,value in scenario['generated_files'].items()}
    gateways=read(paths['gateways'])['gateway_sites'];receivers=read(paths['gso_receivers'])['gateway_sites']
    protection=read(paths['gso_protection']);diameters=sorted({c['diameter_m'] for c in protection['curves']})
    limits=conservative_epfd_limits(protection,diameters)
    hard=np.array([10**(protection['instantaneous_hard_caps_dbw_m2'][str(int(w['bandwidth_hz']))]/10) for w in protection['windows']])
    _,ground,normals=sites_geometry(gateways);_,rx_ground,rx_normals=sites_geometry(receivers)
    orbit=Sgp4Constellation.from_file(ROOT/scenario['input_sources']['starlink_orbits']['path'])
    geo=Sgp4Constellation.from_file(ROOT/scenario['input_sources']['gso_orbits']['path'])
    start=datetime.fromisoformat(scenario['start_utc']);times=[start+timedelta(seconds=k*step) for k in range(count)]
    time_index={t.isoformat():k for k,t in enumerate(times)}
    traffic=ROOT/'results/traffic_v1_6_grid';regional_path=traffic/'regional_demand.csv';association_path=traffic/'region_satellite_association.csv'
    associations=defaultdict(dict)
    for r in csv_rows(association_path):associations[r['timestamp_utc']][r['region_id']]=r['satellite_id']
    base=[defaultdict(float) for _ in times];burst=[defaultdict(float) for _ in times]
    for r in csv_rows(regional_path):
        if r['timestamp_utc'] not in time_index:continue
        k=time_index[r['timestamp_utc']];sid=associations[r['timestamp_utc']][r['region_id']]
        base[k][sid]+=float(r['base_bits']);burst[k][sid]+=float(r['burst_bits'])
    event_path=ROOT/'experiments/traffic_v1_6_grid/burst_events.csv'
    events=[]
    for r in csv_rows(event_path):
        t=datetime.fromisoformat(r['start_utc'])
        events.append({'region_id':r['region_id'],'start':t,'end':t+timedelta(seconds=float(r['duration_seconds'])),
                       'amplitude_mbps':float(r['amplitude_mbps'])})
    carriers_by_frame=defaultdict(list)
    for r in csv_rows(previous/'carrier_budget.csv'):
        if int(r['channel_cap'])==cap and r['policy']=='baseline' and int(r['period'])<count:
            carriers_by_frame[int(r['period'])].append({**r,'channel':int(r['channel']),'tx_power_w':float(r['tx_power_w'])})
    profiles=[]
    for dt in [config['batch_seconds'],*config['sensitivity_batch_seconds']]:
        gains=config['burst_gains'] if dt==config['batch_seconds'] else config['sensitivity_burst_gains']
        models=config['activity_models'] if dt==config['batch_seconds'] else ['finish_stop']
        for gain in gains:
            for model in models:
                for policy in ('baseline','protected'):
                    profiles.append({'id':f'dt{dt:g}:g{gain}:{model}:{policy}','batch_seconds':dt,'burst_gain':gain,'model':model,'policy':policy})
    files={'config':config_path,'diagnostic_config':diagnostic_config,'diagnostic_metadata':diagnostic_root/'metadata.json',
           'diagnostic_summary':diagnostic_root/'summary.json','fixture_config':fixture_path,'legacy_config':legacy_path,
           'scenario':scenario_path,'prior_metadata':previous/'metadata.json','prior_carriers':previous/'carrier_budget.csv',
           'prior_epfd':previous/'epfd_traces.npz','association':association_path,'regional':regional_path,'events':event_path,
           'runner':Path(__file__),'activity_module':ROOT/'src/qv_sim/traffic_activity.py',**paths,
           'feeder_module':ROOT/'src/qv_sim/feeder.py','audit_module':ROOT/'src/qv_sim/platform_diagnostics.py',
           'physics':ROOT/'em-situational-system-main/em-situational-system-main/backend/app/services/feeder_interference.py',
           'epfd':ROOT/'em-situational-system-main/em-situational-system-main/backend/app/services/feeder_gso_epfd.py'}
    output.mkdir(parents=True,exist_ok=False)
    metadata={'status':'running','version':'V1.8.3','stage':config['stage'],'online_scheduler_implemented':False,
              'config':config,'main_scale':scale,'periods':count,'python':platform.python_version(),'platform':platform.platform(),
              'input_paths':{k:str(p) for k,p in files.items()},'input_sha256':{k:sha(p) for k,p in files.items()}}
    dump(output/'metadata.json',metadata)
    # One condition per declared positive table node, retaining duplicate percentage rows.
    conditions=[]
    for di,d in enumerate(diameters):
        for ri,r in enumerate(receivers):
            for wi,w in enumerate(protection['windows']):
                curve=next(c for c in protection['curves'] if c['diameter_m']==d and c['reference_bandwidth_hz']==w['bandwidth_hz'])
                for node in curve['nodes']:
                    if node['not_exceeded_percent']>0:
                        conditions.append((di,ri,wi,node['not_exceeded_percent'],node['limit_dbw_m2']))
    ci=np.array([c[:3] for c in conditions],dtype=int).T
    thresholds=10**(np.array([c[4] for c in conditions])/10)
    allowed=1-np.array([c[3] for c in conditions])/100
    totals={p['id']:defaultdict(float) for p in profiles}
    exceed={p['id']:np.zeros(len(conditions)) for p in profiles}
    peaks={p['id']:np.zeros(len(conditions)) for p in profiles}
    mean_traces={p['id']:[] for p in profiles};peak_traces={p['id']:[] for p in profiles}
    replay=[];samples=[];physical_checks=0
    old_epfd=np.load(previous/'epfd_traces.npz')
    model=legacy['rate_model'];factor=1+model['rolloff']
    mode_threshold=10**((np.array([m['esno_db'] for m in model['modes']])+model['implementation_margin_db'])/10)/factor
    mode_rates=resources['subchannel_bandwidth_hz']/factor*np.array([m['bits_per_symbol'] for m in model['modes']])
    with ExitStack() as stack:
        def writer(name,header):
            f=stack.enter_context((output/name).open('w',encoding='utf-8',newline=''))
            w=csv.DictWriter(f,fieldnames=header);w.writeheader();return w
        seg_writer=writer('activity_segments.csv',['profile','period','segment','start_s','end_s','duration_s','active_mask','active_satellites','arrived_bits','queue_before_bits','delivered_bits','queue_after_bits','instant_hard_cap_ratio','instant_envelope_ratio','tx_power_w'])
        sat_writer=writer('satellite_delivery.csv',['profile','period','satellite_id','arrival_bits','delivered_bits','expired_bits','on_seconds','allocated_carriers','eligible'])
        for k,time in enumerate(times):
            carriers=carriers_by_frame[k];sids=sorted(base[k]);lookup={s:i for i,s in enumerate(sids)}
            carrier_sat=np.array([lookup[c['satellite_id']] for c in carriers]);n=len(sids)
            states={s.satellite_id:s for s in orbit.states_at(time)}
            satellites={sid:np.asarray(teme_to_ecef(states[sid]))*1000 for sid in sids}
            geo_states={s.satellite_id:s for s in geo.states_at(time)}
            boresights=[np.asarray(teme_to_ecef(geo_states[str(r['pointing_norad'])]))*1000 for r in receivers]
            frequency=np.array(resources['channel_centers_hz'])[[c['channel'] for c in carriers]]
            power=matrix(carriers,satellites,ground,normals,frequency,resources['tx_half_width_at_18p2ghz_deg'],resources['rx_diameter_m'],
                         tx_dbw=resources['tx_power_per_active_satellite_dbw'],tx_reference_frequency_hz=18.2e9)['received_power_w']
            power*=np.array([c['tx_power_w']/10**(resources['tx_power_per_active_satellite_dbw']/10) for c in carriers])[None,:]
            contributions=epfd_windows(sources=[satellites[c['satellite_id']] for c in carriers],targets=[ground[c['gateway_id']] for c in carriers],
                receivers=[rx_ground[r['id']] for r in receivers],boresights=boresights,normals=[rx_normals[r['id']] for r in receivers],
                carrier_centers_hz=frequency,carrier_bandwidths_hz=resources['subchannel_bandwidth_hz'],
                tx_powers_w=[c['tx_power_w'] for c in carriers],windows=protection['windows'],diameters_m=diameters,
                tx_half_width_deg=resources['tx_half_width_at_18p2ghz_deg'])['epfd_w_m2_by_source']
            protected_mask,_=audited_protection(contributions,limits,carriers)
            for policy,mask in [('baseline',np.ones(len(carriers),bool)),('protected',protected_mask)]:
                np.testing.assert_allclose(contributions[...,mask].sum(axis=-1),old_epfd[f'cap{cap}_{policy}'][k],rtol=1e-12,atol=0)
            physical_checks+=1
            eligible_base=np.bincount(carrier_sat,minlength=n)>0
            eligible_protected=np.bincount(carrier_sat[protected_mask],minlength=n)>0
            allocated=np.bincount(carrier_sat,minlength=n)
            sat_power=np.bincount(carrier_sat,weights=[c['tx_power_w'] for c in carriers],minlength=n)
            grouped=np.stack([contributions[...,carrier_sat==i].sum(axis=-1) for i in range(n)],axis=-1)
            ch=np.array([c['channel'] for c in carriers]);same=ch[:,None]==ch[None,:];np.fill_diagonal(same,False)
            cross=power*same;signal=np.diag(power);noise=K*resources['noise_temperature_k']*resources['subchannel_bandwidth_hz']
            cache={}
            def physical(active):
                key=sum(1<<int(i) for i in np.flatnonzero(active))
                if key not in cache:
                    carrier_active=active[carrier_sat]
                    sinr=signal/(noise+cross@carrier_active)
                    rates=np.max(np.where(sinr[:,None]>=mode_threshold[None,:],mode_rates[None,:],0),axis=1)*carrier_active
                    service=np.bincount(carrier_sat,weights=rates,minlength=n)
                    e=grouped[...,active].sum(axis=-1)
                    cache[key]={'rates':service,'epfd':e,'hard_ratio':float(np.max(e/hard[None,None,:])),
                                'envelope_ratio':float(np.max(e/limits[:,None,:])),
                                'power_w':float(sat_power[active].sum()),'carriers':int(allocated[active].sum())}
                return cache[key]
            for c in carriers:
                # Independent serialized per-carrier reference for the full-active fixture.
                j=carriers.index(c)
                initial_sinr=signal[j]/(noise+cross[j].sum())
                np.testing.assert_allclose(initial_sinr,10**(float(c['sinr_db'])/10),rtol=1e-10,atol=0)
            batch_cache={}
            for profile in profiles:
                pid=profile['id'];batch_key=(profile['batch_seconds'],profile['burst_gain'])
                if batch_key not in batch_cache:
                    batches=make_batches(time,step,profile['batch_seconds'],sids,base[k],events,associations[time.isoformat()],scale,profile['burst_gain'])
                    expected=np.array([scale*(base[k][s]+profile['burst_gain']*burst[k][s]) for s in sids])
                    np.testing.assert_allclose(sum((v for t,v in batches),np.zeros(n)),expected,rtol=1e-10,atol=.01)
                    batch_cache[batch_key]=batches
                eligible=eligible_base if profile['policy']=='baseline' else eligible_protected
                result=simulate_interval(batch_cache[batch_key],step,eligible,lambda active:physical(active)['rates'],continuous=profile['model']=='continuous')
                occupancy=defaultdict(float);on=np.zeros(n);frame_hard=frame_envelope=0.;energy=0.
                for i,segment in enumerate(result['segments']):
                    active=segment['active'];state=physical(active);dt=segment['duration_s'];mask=sum(1<<int(j) for j in np.flatnonzero(active))
                    occupancy[mask]+=dt;on+=active*dt;energy+=state['power_w']*dt
                    if state['hard_ratio']>1:frame_hard+=dt
                    if state['envelope_ratio']>1:frame_envelope+=dt
                    record={'profile':pid,'period':k,'segment':i,'start_s':segment['start_s'],'end_s':segment['end_s'],'duration_s':dt,
                            'active_mask':mask,'active_satellites':';'.join(s for s,a in zip(sids,active) if a),
                            **{key:segment[key] for key in ('arrived_bits','queue_before_bits','delivered_bits','queue_after_bits')},
                            'instant_hard_cap_ratio':state['hard_ratio'],'instant_envelope_ratio':state['envelope_ratio'],'tx_power_w':state['power_w']}
                    seg_writer.writerow(record)
                    if profile['batch_seconds']==config['batch_seconds'] and k in config['sample_periods']:samples.append(record)
                mean=np.zeros_like(grouped[...,0]);peak=np.zeros_like(mean)
                for mask,dt in occupancy.items():
                    state=cache[mask];e=state['epfd'];mean+=e*dt/step;peak=np.maximum(peak,e)
                    values=e[tuple(ci)];exceed[pid]+=(values>thresholds)*dt;peaks[pid]=np.maximum(peaks[pid],values)
                if profile['policy']=='protected' and np.any(peak>limits[:,None,:]):raise RuntimeError('Instant protected envelope failed')
                total=totals[pid];arrival=float(result['arrival_bits'].sum());delivered=float(result['delivered_bits'].sum());expired=float(result['unmet_bits'].sum())
                total['arrival_bits']+=arrival;total['delivered_bits']+=delivered;total['expired_bits']+=expired
                total['active_satellite_seconds']+=float(on.sum());total['available_satellite_seconds']+=float(eligible.sum()*step)
                total['allocated_satellite_seconds']+=float(eligible_base.sum()*step);total['energy_j']+=energy
                total['hard_cap_exceed_seconds']+=frame_hard;total['envelope_exceed_seconds']+=frame_envelope
                total['hard_cap_exceeded_periods']+=int(frame_hard>0)
                mean_traces[pid].append(mean);peak_traces[pid].append(peak)
                for i,sid in enumerate(sids):sat_writer.writerow({'profile':pid,'period':k,'satellite_id':sid,'arrival_bits':result['arrival_bits'][i],
                    'delivered_bits':result['delivered_bits'][i],'expired_bits':result['unmet_bits'][i],'on_seconds':on[i],
                    'allocated_carriers':int(allocated[i]),'eligible':bool(eligible[i])})
                replay.append({'profile':pid,'period':k,'time':time.isoformat(),'arrival_bits':arrival,'delivered_bits':delivered,'expired_bits':expired,
                               'active_satellite_seconds':float(on.sum()),'energy_j':energy,'hard_cap_exceed_seconds':frame_hard,
                               'peak_hard_cap_ratio':float(np.max(peak/hard[None,None,:])),
                               'mean_hard_cap_ratio':float(np.max(mean/hard[None,None,:]))})
            if k%60==0:print(f'activity frame {k+1}/{count}',flush=True)
        stats_writer=writer('epfd_statistics.csv',['profile','receiver_id','diameter_m','window_id','not_exceeded_percent','limit_dbw_m2','exceed_seconds','observed_exceedance_fraction','allowed_exceedance_fraction','node_violation','peak_w_m2','observation_seconds'])
        summaries=[]
        for p in profiles:
            pid=p['id'];total=dict(totals[pid]);total['satisfaction']=total['delivered_bits']/total['arrival_bits']
            total['duty_fraction']=total['active_satellite_seconds']/total['available_satellite_seconds'] if total['available_satellite_seconds'] else None
            violation=exceed[pid]/(count*step)>allowed+1e-12
            total['violated_node_conditions']=int(violation.sum())
            total['max_peak_hard_cap_ratio']=max(f['peak_hard_cap_ratio'] for f in replay if f['profile']==pid)
            for j,(di,ri,wi,percent,limit_db) in enumerate(conditions):
                stats_writer.writerow({'profile':pid,'receiver_id':receivers[ri]['id'],'diameter_m':diameters[di],
                    'window_id':protection['windows'][wi]['id'],'not_exceeded_percent':percent,'limit_dbw_m2':limit_db,
                    'exceed_seconds':exceed[pid][j],'observed_exceedance_fraction':exceed[pid][j]/(count*step),
                    'allowed_exceedance_fraction':allowed[j],'node_violation':bool(violation[j]),'peak_w_m2':peaks[pid][j],'observation_seconds':count*step})
            summaries.append({**p,**total})
    paired=[]
    for p in summaries:
        if p['batch_seconds']!=config['batch_seconds'] or p['burst_gain']==0:continue
        control=next(c for c in summaries if c['batch_seconds']==p['batch_seconds'] and c['burst_gain']==0 and c['model']==p['model'] and c['policy']==p['policy'])
        a=p['arrival_bits']-control['arrival_bits'];x=p['delivered_bits']-control['delivered_bits']
        paired.append({'profile':p['id'],'incremental_arrival_bits':a,'incremental_delivery_bits':x,
                       'incremental_unmet_bits':a-x,'incremental_active_satellite_seconds':p['active_satellite_seconds']-control['active_satellite_seconds'],
                       'incremental_energy_j':p['energy_j']-control['energy_j'],
                       'incremental_hard_cap_exceed_seconds':p['hard_cap_exceed_seconds']-control['hard_cap_exceed_seconds']})
    summary={'version':'V1.8.3','stage':config['stage'],'online_scheduler_implemented':False,'periods':count,'step_seconds':step,
             'main_scale':scale,'channel_cap':cap,'primary_batch_seconds':config['batch_seconds'],'profiles':summaries,'paired_bursts':paired,
             'physical_reference_frames_checked':physical_checks,'arrival_scope':config['arrival_rule'],'protected_mask_fixed_within_period':True}
    dump(output/'summary.json',summary);dump(output/'replay.json',{'summary':summary,'frames':replay,'sample_segments':samples})
    np.savez_compressed(output/'epfd_time_traces.npz',**{f'{pid}_{kind}':np.asarray(values) for kind,table in [('mean',mean_traces),('peak',peak_traces)] for pid,values in table.items()})
    metadata['status']='complete';dump(output/'metadata.json',metadata)
    print({'profiles':len(summaries),'periods':count,'primary_batch_seconds':config['batch_seconds']},flush=True)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'experiments/feeder_v1_8_activity/config.json')
    parser.add_argument('--out',type=Path,default=ROOT/'results/feeder_v1_8_activity')
    parser.add_argument('--frames',type=int)
    args=parser.parse_args();run(args.config,args.out,args.frames)

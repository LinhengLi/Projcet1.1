"""V1.8.2 offline feasibility scans, paired bursts and protection audit."""
import argparse
from collections import defaultdict
import csv
from datetime import datetime, timedelta
from pathlib import Path
import platform
import sys

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_feeder_v1_8_platform import aggregate_carriers
from run_feeder_v1_8 import (ROOT,read,dump,sha,sites_geometry,evaluate,conservative_epfd_limits,
                             Sgp4Constellation,teme_to_ecef,matrix,epfd_windows)
from qv_sim.platform_diagnostics import service_accounting,audited_protection


def csv_rows(path):
    with path.open(encoding='utf-8',newline='') as handle:return list(csv.DictReader(handle))


def write_rows(path,rows):
    if not rows:raise ValueError(f'No rows for {path}')
    with path.open('w',encoding='utf-8',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def run(config_path,output,audit=True):
    config_path=config_path.resolve();config=read(config_path)
    fixture_path=(config_path.parent/config['platform_config']).resolve()
    fixture=read(fixture_path)
    previous=(config_path.parent/config['platform_results']).resolve()
    prior=read(previous/'metadata.json');prior_summary=read(previous/'summary.json')
    if prior['status']!='complete' or prior['periods']!=720:
        raise ValueError('Complete two-hour platform input required')
    if sha(fixture_path)!=prior['input_sha256']['config']:
        raise ValueError('Platform config differs from cached physics')
    legacy_path=(fixture_path.parent/fixture['legacy_config']).resolve();legacy=read(legacy_path)
    scenario_path=(legacy_path.parent/legacy['scenario']).resolve();scenario=read(scenario_path)
    resources=scenario['resources'];step=scenario['step_seconds'];count=scenario['periods']
    if not config['load_scales'] or any(not np.isfinite(x) or x<=0 for x in config['load_scales']):
        raise ValueError('Finite positive scan scales required')
    if config['burst_gains'][0]!=0 or any(not np.isfinite(x) or x<0 for x in config['burst_gains']):
        raise ValueError('Burst gain zero control required')
    for source in scenario['input_sources'].values():
        if sha(ROOT/source['path'])!=source['sha256']:raise ValueError('Scenario source changed')
    checks={'resource_module':ROOT/'src/qv_sim/feeder.py','physics':ROOT/'em-situational-system-main/em-situational-system-main/backend/app/services/feeder_interference.py',
            'epfd':ROOT/'em-situational-system-main/em-situational-system-main/backend/app/services/feeder_gso_epfd.py'}
    for key,path in checks.items():
        if sha(path)!=prior['input_sha256'][key]:raise ValueError(f'Cached physics changed: {key}')
    caps=fixture['per_satellite_channel_caps'];policies=('baseline','protected')
    rates={(cap,p):[{} for _ in range(count)] for cap in caps for p in policies}
    for r in csv_rows(previous/'satellite_delivery.csv'):
        if r['load']=='original':
            rates[(int(r['channel_cap']),r['policy'])][int(r['period'])][r['satellite_id']]=float(r['service_rate_bps'])
    ceilings={cap:[{} for _ in range(count)] for cap in caps}
    for r in csv_rows(previous/'satellite_diagnostics.csv'):
        ceilings[int(r['channel_cap'])][int(r['period'])][r['satellite_id']]=float(r['optimistic_modcod_ceiling_bps'])
    start=datetime.fromisoformat(scenario['start_utc'])
    times=[(start+timedelta(seconds=i*step)).isoformat() for i in range(count)]
    time_index={t:i for i,t in enumerate(times)}
    traffic=ROOT/'results/traffic_v1_6_grid'
    association_path=traffic/'region_satellite_association.csv'
    regional_path=traffic/'regional_demand.csv'
    regions_path=ROOT/'experiments/traffic_v1_6_grid/regions.csv'
    assoc={(r['timestamp_utc'],r['region_id']):r['satellite_id'] for r in csv_rows(association_path)}
    areas={r['region_id']:r['study_area_id'] for r in csv_rows(regions_path)}
    cells=[[] for _ in range(count)]
    base=[defaultdict(float) for _ in range(count)]
    burst=[defaultdict(float) for _ in range(count)]
    for r in csv_rows(regional_path):
        k=time_index[r['timestamp_utc']];sid=assoc[(r['timestamp_utc'],r['region_id'])]
        b,e=float(r['base_bits']),float(r['burst_bits'])
        if not np.isclose(b+e,float(r['demand_bits']),rtol=1e-12,atol=.001):raise RuntimeError('Base and burst do not sum')
        base[k][sid]+=b;burst[k][sid]+=e
        cells[k].append({'cell':r['region_id'],'area':areas[r['region_id']],'sid':sid,'base':b,'burst':e})
    # Reusing fixed physical states requires an identical positive-demand satellite set.
    for k in range(count):
        if any(v<=0 for v in base[k].values()) or set(base[k])!=set(rates[(caps[0],'baseline')][k]):
            raise RuntimeError('Burst changes active satellite set; must recompute physical fixture')
    originals={cap:next(c for c in prior_summary['cases'] if c['channel_cap']==cap and c['load']=='original') for cap in caps}
    files={'config':config_path,'fixture_config':fixture_path,'legacy_config':legacy_path,'scenario':scenario_path,
           'prior_metadata':previous/'metadata.json','prior_summary':previous/'summary.json',
           'prior_delivery':previous/'satellite_delivery.csv','prior_diagnostics':previous/'satellite_diagnostics.csv',
           'prior_carriers':previous/'carrier_budget.csv','prior_epfd':previous/'epfd_traces.npz',
           'association':association_path,'regional_demand':regional_path,'regions':regions_path,
           'runner':Path(__file__),'diagnostic_module':ROOT/'src/qv_sim/platform_diagnostics.py',**checks}
    metadata={'status':'running','version':'V1.8.2','stage':config['stage'],'online_scheduler_implemented':False,
              'config':config,'input_sha256':{key:sha(path) for key,path in files.items()},
              'input_paths':{key:str(path) for key,path in files.items()},'platform':platform.platform(),
              'python':platform.python_version(),'audit_executed':audit}
    output.mkdir(parents=True,exist_ok=False);dump(output/'metadata.json',metadata)

    def summarize_case(cap,scale,gain,details=False):
        totals={p:defaultdict(float) for p in policies};regional={p:defaultdict(lambda:[0.,0.]) for p in policies}
        frames=[];satellite_rows=[]
        for k in range(count):
            demand={sid:scale*(b+gain*burst[k][sid]) for sid,b in base[k].items()}
            frame={'period':k,'time':times[k],'demand_bits':sum(demand.values()),
                   'burst_bits':scale*gain*sum(burst[k].values())}
            upper=None
            for p in policies:
                a=service_accounting(demand,rates[(cap,p)][k],ceilings[cap][k],step)
                total=totals[p]
                for key,value in a.items():total[key]+=value
                total['fixed_service_capacity_bits']+=sum(rates[(cap,p)][k].values())*step
                for c in cells[k]:
                    d=scale*(c['base']+gain*c['burst']);sid=c['sid']
                    delivered=min(demand[sid],rates[(cap,p)][k].get(sid,0)*step)
                    regional[p][c['area']][0]+=d
                    regional[p][c['area']][1]+=delivered*d/demand[sid] if demand[sid] else 0
                frame[p]={'delivered_bits':a['delivered_bits'],'ceiling_delivered_bits':a['ceiling_delivered_bits'],
                          'satisfaction':a['delivered_bits']/a['demand_bits'] if a['demand_bits'] else None,
                          'overloaded_demand_share':a['overloaded_satellites_demand_bits']/a['demand_bits'] if a['demand_bits'] else None}
                if details:
                    for sid,d in demand.items():
                        capacity=rates[(cap,p)][k].get(sid,0)*step
                        satellite_rows.append({'channel_cap':cap,'burst_gain':gain,'period':k,'policy':p,'satellite_id':sid,
                                               'demand_bits':d,'base_bits':base[k][sid]*scale,'burst_bits':burst[k][sid]*scale*gain,
                                               'service_bits':capacity,'delivered_bits':min(d,capacity),'unmet_bits':d-min(d,capacity),
                                               'optimistic_ceiling_bits':ceilings[cap][k].get(sid,0)*step})
            if details:frames.append(frame)
        for p,total in totals.items():
            total['satisfaction']=total['delivered_bits']/total['demand_bits'] if total['demand_bits'] else None
            total['ceiling_satisfaction']=total['ceiling_delivered_bits']/total['demand_bits'] if total['demand_bits'] else None
            total['overloaded_demand_share']=total['overloaded_satellites_demand_bits']/total['demand_bits'] if total['demand_bits'] else None
            total['unused_capacity_bits']=total['fixed_service_capacity_bits']-total['delivered_bits']
            total['minimum_regional_satisfaction']=min(x/d for d,x in regional[p].values() if d)
        result={'channel_cap':cap,'scale':scale,'burst_gain':gain,'policies':{p:dict(v) for p,v in totals.items()},
                'regions':{p:{area:{'demand_bits':d,'delivered_bits':x,'satisfaction':x/d if d else None} for area,(d,x) in regional[p].items()} for p in policies}}
        return result,frames,satellite_rows

    scan=[]
    for cap in caps:
        for scale in config['load_scales']:
            for gain in (0,1):scan.append(summarize_case(cap,scale,gain)[0])
        print(f'load scan cap {cap} complete',flush=True)
    criteria=config['main_scene_selection']
    eligible=[c for c in scan if c['channel_cap']==criteria['channel_cap'] and c['burst_gain']==0
              and c['policies']['baseline']['satisfaction']>=criteria['minimum_unprotected_base_satisfaction']
              and c['policies']['baseline']['minimum_regional_satisfaction']>=criteria['minimum_unprotected_base_regional_satisfaction']]
    if not eligible:raise RuntimeError('No scanned base load meets declared criteria; do not invent a main scene')
    main_scale=max(c['scale'] for c in eligible)
    scan_rows=[]
    for c in scan:
        for p,t in c['policies'].items():scan_rows.append({'channel_cap':c['channel_cap'],'scale':c['scale'],'burst_gain':c['burst_gain'],'policy':p,**t})
    write_rows(output/'load_scan.csv',scan_rows)
    main=[];replay=[];satellite_rows=[];region_rows=[];paired=[];event_rows=[]
    for cap in caps:
        control=None;control_frames=None
        for gain in config['burst_gains']:
            case,frames,rows=summarize_case(cap,main_scale,gain,details=True)
            for f in frames:f.update({'channel_cap':cap,'burst_gain':gain})
            replay+=frames;satellite_rows+=rows;main.append(case)
            for p,regions in case['regions'].items():
                for area,t in regions.items():region_rows.append({'channel_cap':cap,'burst_gain':gain,'policy':p,'area_id':area,**t})
            if gain==0:control=case;control_frames=frames;continue
            for p in policies:
                d=case['policies'][p]['demand_bits']-control['policies'][p]['demand_bits']
                x=case['policies'][p]['delivered_bits']-control['policies'][p]['delivered_bits']
                paired.append({'channel_cap':cap,'burst_gain':gain,'policy':p,'incremental_arrival_bits':d,
                               'incremental_delivery_bits':x,'incremental_unmet_bits':d-x,
                               'incremental_satisfaction':x/d if d else None})
                for area in sorted(set(areas.values())):
                    if area not in ('CA_example','TX_example'):continue
                    # Limit this difference to event-active periods and affected satellites.
                    # It measures marginal feeder service, not per-user packet attribution.
                    indices=[k for k in range(count) if any(c['area']==area and c['burst']>0 for c in cells[k])]
                    if not indices:continue
                    new=extra=0.;satellites=set()
                    for k in indices:
                        affected={c['sid'] for c in cells[k] if c['area']==area and c['burst']>0};satellites|=affected
                        for sid in affected:
                            b=base[k][sid]*main_scale;e=burst[k][sid]*main_scale*gain;capacity=rates[(cap,p)][k].get(sid,0)*step
                            new+=e;extra+=min(b+e,capacity)-min(b,capacity)
                    event_rows.append({'channel_cap':cap,'burst_gain':gain,'policy':p,'area_id':area,
                                       'first_period':min(indices),'last_period':max(indices),'sampled_periods':len(indices),
                                       'affected_satellites':len(satellites),'incremental_arrival_bits':new,
                                       'incremental_delivery_bits':extra,'incremental_unmet_bits':new-extra})
    write_rows(output/'satellite_delivery.csv',satellite_rows)
    write_rows(output/'regional_delivery.csv',region_rows)
    write_rows(output/'paired_bursts.csv',paired)
    write_rows(output/'event_effects.csv',event_rows)
    # Decompose unmet demand without confusing removed demand with marginal GSO loss.
    decomposition=[]
    for c in main:
        a,b=c['policies']['baseline'],c['policies']['protected']
        decomposition.append({'channel_cap':c['channel_cap'],'burst_gain':c['burst_gain'],'demand_bits':a['demand_bits'],
                              'local_ceiling_deficit_bits':a['local_ceiling_deficit_bits'],
                              'fixed_fixture_gap_bits':a['fixture_to_ceiling_gap_bits'],
                              'net_protection_loss_bits':a['delivered_bits']-b['delivered_bits'],
                              'protected_unmet_bits':b['demand_bits']-b['delivered_bits']})
    write_rows(output/'deficit_decomposition.csv',decomposition)

    audit_frames=[];audit_steps=[]
    if audit:
        cap=config['audit_channel_cap']
        paths={key:(scenario_path.parent/value).resolve() for key,value in scenario['generated_files'].items()}
        gateways=read(paths['gateways'])['gateway_sites'];receivers=read(paths['gso_receivers'])['gateway_sites']
        protection=read(paths['gso_protection']);diameters=sorted({c['diameter_m'] for c in protection['curves']})
        limits=conservative_epfd_limits(protection,diameters)
        _,ground,normals=sites_geometry(gateways);_,rx_ground,rx_normals=sites_geometry(receivers)
        orbit=Sgp4Constellation.from_file(ROOT/scenario['input_sources']['starlink_orbits']['path'])
        geo=Sgp4Constellation.from_file(ROOT/scenario['input_sources']['gso_orbits']['path'])
        carriers_by_frame=defaultdict(list)
        for r in csv_rows(previous/'carrier_budget.csv'):
            if int(r['channel_cap'])==cap and r['policy']=='baseline':
                carriers_by_frame[int(r['period'])].append({**r,'channel':int(r['channel']),'tx_power_w':float(r['tx_power_w'])})
        old_epfd=np.load(previous/'epfd_traces.npz')
        for k,time in enumerate(times):
            carriers=carriers_by_frame[k]
            states={s.satellite_id:s for s in orbit.states_at(datetime.fromisoformat(time))}
            satellites={sid:np.asarray(teme_to_ecef(states[sid]))*1000 for sid in base[k]}
            geo_states={s.satellite_id:s for s in geo.states_at(datetime.fromisoformat(time))}
            boresights=[np.asarray(teme_to_ecef(geo_states[str(r['pointing_norad'])]))*1000 for r in receivers]
            frequencies=np.array(resources['channel_centers_hz'])[[c['channel'] for c in carriers]]
            contributions=epfd_windows(sources=[satellites[c['satellite_id']] for c in carriers],
                targets=[ground[c['gateway_id']] for c in carriers],receivers=[rx_ground[r['id']] for r in receivers],
                boresights=boresights,normals=[rx_normals[r['id']] for r in receivers],carrier_centers_hz=frequencies,
                carrier_bandwidths_hz=resources['subchannel_bandwidth_hz'],tx_powers_w=[c['tx_power_w'] for c in carriers],
                windows=protection['windows'],diameters_m=diameters,tx_half_width_deg=resources['tx_half_width_at_18p2ghz_deg'])['epfd_w_m2_by_source']
            active,steps=audited_protection(contributions,limits,carriers)
            before=contributions.sum(axis=-1);after=contributions[...,active].sum(axis=-1)
            np.testing.assert_allclose(before,old_epfd[f'cap{cap}_baseline'][k],rtol=1e-12,atol=0)
            np.testing.assert_allclose(after,old_epfd[f'cap{cap}_protected'][k],rtol=1e-12,atol=0)
            if np.any(after>limits[:,None,:]):raise RuntimeError('Audit protection failed')
            # Recompute interference after each drop; service loss is a net difference.
            power=matrix(carriers,satellites,ground,normals,frequencies,resources['tx_half_width_at_18p2ghz_deg'],
                         resources['rx_diameter_m'],tx_dbw=resources['tx_power_per_active_satellite_dbw'],tx_reference_frequency_hz=18.2e9)['received_power_w']
            power*=np.array([c['tx_power_w']/10**(resources['tx_power_per_active_satellite_dbw']/10) for c in carriers])[None,:]
            mask=np.ones(len(carriers),bool)
            def service(mask,demand):
                summed=aggregate_carriers(evaluate(power,carriers,mask,resources,legacy['rate_model']))
                return sum(min(demand.get(r['satellite_id'],0),r['rate_bps']*step) for r in summed)
            raw={sid:b+burst[k][sid] for sid,b in base[k].items()}
            main_base={sid:b*main_scale for sid,b in base[k].items()}
            prev_raw=service(mask,raw);prev_base=service(mask,main_base)
            for i,s in enumerate(steps):
                mask&=np.array([c['satellite_id']!=s['satellite_id'] for c in carriers])
                next_raw=service(mask,raw);next_base=service(mask,main_base)
                di,ri,wi=s['diameter_index'],s['receiver_index'],s['window_index']
                window=protection['windows'][wi]
                curve=next(c for c in protection['curves'] if c['diameter_m']==diameters[di] and c['reference_bandwidth_hz']==window['bandwidth_hz'])
                min_db=min(n['limit_dbw_m2'] for n in curve['nodes'] if n['not_exceeded_percent']>0)
                ps=sorted({n['not_exceeded_percent'] for n in curve['nodes'] if n['not_exceeded_percent']>0 and n['limit_dbw_m2']==min_db})
                audit_steps.append({'period':k,'time':time,'step':i+1,**s,'diameter_m':diameters[di],
                                    'receiver_id':receivers[ri]['id'],'window_id':window['id'],
                                    'center_hz':window['center_hz'],'bandwidth_hz':window['bandwidth_hz'],
                                    'envelope_limit_dbw_m2':min_db,'limiting_percent_nodes':';'.join(map(str,ps)),
                                    'raw_delivery_before_bits':prev_raw,'raw_delivery_after_bits':next_raw,'raw_net_loss_bits':prev_raw-next_raw,
                                    'main_base_delivery_before_bits':prev_base,'main_base_delivery_after_bits':next_base,'main_base_net_loss_bits':prev_base-next_base})
                prev_raw,prev_base=next_raw,next_base
            expected_raw=sum(min(raw[sid],r*step) for sid,r in rates[(cap,'protected')][k].items())
            if not np.isclose(prev_raw,expected_raw,rtol=1e-10,atol=.001):raise RuntimeError('Recomputed service differs from cached fixture')
            audit_frames.append({'period':k,'time':time,'removals':len(steps),'worst_ratio_before':float(np.max(before/limits[:,None,:])),
                                 'worst_ratio_after':float(np.max(after/limits[:,None,:]))})
            if k%120==0:print(f'protection audit {k+1}/{count}',flush=True)
        write_rows(output/'protection_steps.csv',audit_steps);write_rows(output/'protection_frames.csv',audit_frames)
        expected_loss=originals[cap]['policies']['baseline']['delivered_bits']-originals[cap]['policies']['protected']['delivered_bits']
        if not np.isclose(sum(s['raw_net_loss_bits'] for s in audit_steps),expected_loss,rtol=1e-10,atol=.01):
            raise RuntimeError('Step losses do not telescope to total protection loss')
    summary={'version':'V1.8.2','stage':config['stage'],'online_scheduler_implemented':False,'periods':count,'step_seconds':step,
             'main_scale':main_scale,'selection_criteria':criteria,'selection_scope':'offline candidate scene, not operational demand calibration',
             'main_cases':main,'load_scan':scan,'paired_bursts':paired,'deficit_decomposition':decomposition,
             'protection_audit':{'executed':audit,'channel_cap':config['audit_channel_cap'],'frames':len(audit_frames),
                                 'removals':len(audit_steps),'all_final_envelopes_pass':all(f['worst_ratio_after']<=1 for f in audit_frames) if audit else None,
                                 'raw_net_service_loss_bits':sum(s['raw_net_loss_bits'] for s in audit_steps)},
             'boundaries':['fixed HEA','unconstrained user uplink','no backlog or ISL','no demand-aware scheduling',
                           'fixed active-source set across paired cases','sampled GSO references only']}
    dump(output/'summary.json',summary);dump(output/'replay.json',{'summary':summary,'frames':replay,'audit_frames':audit_frames,'audit_steps':audit_steps})
    metadata['status']='complete';metadata['main_scale']=main_scale;dump(output/'metadata.json',metadata)
    print({'main_scale':main_scale,'cases':len(main),'audit_removals':len(audit_steps)},flush=True)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'experiments/feeder_v1_8_diagnostics/config.json')
    parser.add_argument('--out',type=Path,default=ROOT/'results/feeder_v1_8_diagnostics')
    args=parser.parse_args();run(args.config,args.out)

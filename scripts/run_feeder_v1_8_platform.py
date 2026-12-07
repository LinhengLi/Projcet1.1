"""V1.8.1 offline platform calibration; fixed fixtures, no online scheduler."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import csv
from datetime import datetime, timedelta
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np

from qv_sim.feeder import allocate_static_carriers, protect_link_groups
sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_feeder_v1_8 import (ROOT, read, dump, sha, sites_geometry, candidates_at,
                             evaluate, deliveries, summarize_protection,
                             conservative_epfd_limits, select_feeders,
                             Sgp4Constellation, teme_to_ecef, matrix, epfd_windows)


def aggregate_carriers(records):
    """Sum disjoint-band rates before applying a satellite's demand cap."""
    grouped = {}
    for record in records:
        sid = record['satellite_id']
        if sid not in grouped:
            grouped[sid] = {'satellite_id':sid, 'rate_bps':0., 'shannon_bps':0., 'failed':True}
        target = grouped[sid]
        target['rate_bps'] += record['rate_bps']
        target['shannon_bps'] += record['shannon_bps']
        target['failed'] = target['failed'] and record['failed']
    return list(grouped.values())


def load_scales(raw_bits, reference_service_bits, targets):
    if raw_bits <= 0 or reference_service_bits <= 0:
        raise ValueError('Positive raw demand and fixed-fixture capacity required')
    return {'original':1., **{name:rho*reference_service_bits/raw_bits for name,rho in targets.items()}}


def run(config_path, output, frames=None):
    config_path = config_path.resolve()
    config = read(config_path)
    legacy_path = (config_path.parent/config['legacy_config']).resolve()
    legacy = read(legacy_path)
    scenario_path = (legacy_path.parent/legacy['scenario']).resolve()
    scenario = read(scenario_path)
    resources = scenario['resources']
    caps = config['per_satellite_channel_caps']
    if (len(set(caps)) != len(caps) or any(not isinstance(c,int) or not 1<=c<=resources['subchannels'] for c in caps)
            or config['calibration_channel_cap'] not in caps or config['power_rule']!='fixed_satellite_total_equal_split'):
        raise ValueError('Invalid resource experiment')
    if any(not np.isfinite(rho) or rho<=0 for rho in config['load_targets'].values()):
        raise ValueError('Positive finite load targets required')
    for source in scenario['input_sources'].values():
        if sha(ROOT/source['path']) != source['sha256']:
            raise ValueError(f"Changed scenario input {source['path']}")
    count = scenario['periods'] if frames is None else frames
    if not 1<=count<=scenario['periods']:
        raise ValueError('frames outside scenario')
    step = scenario['step_seconds']
    start = datetime.fromisoformat(scenario['start_utc'])
    paths = {key:(scenario_path.parent/value).resolve() for key,value in scenario['generated_files'].items()}
    gateways = read(paths['gateways'])['gateway_sites']
    receivers = read(paths['gso_receivers'])['gateway_sites']
    protection = read(paths['gso_protection'])
    diameters = sorted({c['diameter_m'] for c in protection['curves']})
    limits = conservative_epfd_limits(protection,diameters)
    hard_caps = np.array([10**(protection['instantaneous_hard_caps_dbw_m2'][str(int(w['bandwidth_hz']))]/10)
                          for w in protection['windows']])
    _, ground, normals = sites_geometry(gateways)
    _, rx_ground, rx_normals = sites_geometry(receivers)
    orbit = Sgp4Constellation.from_file(ROOT/scenario['input_sources']['starlink_orbits']['path'])
    geo = Sgp4Constellation.from_file(ROOT/scenario['input_sources']['gso_orbits']['path'])
    demands = defaultdict(dict)
    with (ROOT/scenario['input_sources']['traffic_demand']['path']).open(encoding='utf-8',newline='') as f:
        for row in csv.DictReader(f):
            if float(row['demand_bits'])>0:
                demands[datetime.fromisoformat(row['timestamp_utc'])][row['satellite_id']]=float(row['demand_bits'])
    # Fixed geography and HEA are diagnostics, not resource decision variables.
    traffic_root = ROOT/'results/traffic_v1_6_grid'
    associated = defaultdict(dict)
    association_path = traffic_root/'region_satellite_association.csv'
    regional_path = traffic_root/'regional_demand.csv'
    regions_path = ROOT/'experiments/traffic_v1_6_grid/regions.csv'
    with association_path.open(encoding='utf-8',newline='') as f:
        for row in csv.DictReader(f):
            associated[row['timestamp_utc']][row['region_id']]=row['satellite_id']
    with regions_path.open(encoding='utf-8',newline='') as f:
        areas = {r['region_id']:r['study_area_id'] for r in csv.DictReader(f)}
    regional = defaultdict(list)
    with regional_path.open(encoding='utf-8',newline='') as f:
        for row in csv.DictReader(f):
            regional[row['timestamp_utc']].append((row['region_id'],float(row['demand_bits'])))
    files = {'config':config_path,'legacy_config':legacy_path,'scenario':scenario_path,**paths,
             'runner':Path(__file__),'legacy_runner':ROOT/'scripts/run_feeder_v1_8.py',
             'resource_module':ROOT/'src/qv_sim/feeder.py','association':association_path,
             'regional_demand':regional_path,'regions':regions_path,
             'physics':ROOT/'em-situational-system-main/em-situational-system-main/backend/app/services/feeder_interference.py',
             'epfd':ROOT/'em-situational-system-main/em-situational-system-main/backend/app/services/feeder_gso_epfd.py'}
    output.mkdir(parents=True,exist_ok=False)
    metadata = {'status':'running','version':'V1.8.1','stage':'experimental_platform_calibration',
                'online_scheduler_implemented':False,'config':config,'scenario':scenario,
                'input_sha256':{k:sha(v) for k,v in files.items()},'python':platform.python_version(),
                'platform':platform.platform(),'periods':count,
                'timing_scope':'offline resource-fixture evaluation, excludes propagation and I/O; no onboard decision claim'}
    dump(output/'metadata.json',metadata)
    cache = {str(cap):[] for cap in caps}
    epfd_data = {str(cap):{p:[] for p in ('baseline','protected')} for cap in caps}
    geometry = []
    total_power = 10**(resources['tx_power_per_active_satellite_dbw']/10)
    # The reference MODCOD ceiling ignores geometry, interference, gateway sharing and GSO.
    ceiling_per_channel = resources['subchannel_bandwidth_hz']/(1+legacy['rate_model']['rolloff'])*max(m['bits_per_symbol'] for m in legacy['rate_model']['modes'])
    with ExitStack() as stack:
        def writer(name,header):
            f=stack.enter_context((output/name).open('w',encoding='utf-8',newline=''))
            w=csv.writer(f);w.writerow(header);return w
        carrier_writer=writer('carrier_budget.csv',['channel_cap','period','policy','satellite_id','gateway_id','channel','carrier_count','tx_power_w','signal_w','interference_w','noise_w','sinr_db','rate_bps','shannon_bps','mode','failed'])
        diag_writer=writer('satellite_diagnostics.csv',['channel_cap','period','timestamp_utc','satellite_id','grid_count','raw_demand_bits','candidate_gateways','selected_gateway','allocated_channels','baseline_capacity_bps','protected_capacity_bps','raw_to_baseline_capacity_ratio','optimistic_modcod_ceiling_bps'])
        for k in range(count):
            time=start+timedelta(seconds=k*step)
            demand=demands.get(time,{})
            states={s.satellite_id:s for s in orbit.states_at(time)}
            satellites={sid:np.asarray(teme_to_ecef(states[sid]))*1000 for sid in demand}
            geo_states={s.satellite_id:s for s in geo.states_at(time)}
            boresights=[np.asarray(teme_to_ecef(geo_states[str(r['pointing_norad'])]))*1000 for r in receivers]
            candidates=candidates_at(satellites,ground,normals,resources['gateway_min_elevation_deg'])
            links=select_feeders(candidates,resources['max_active_links_per_gateway'],resources['subchannels'])
            available={c['satellite_id'] for c in candidates}
            selected={c['satellite_id']:c['gateway_id'] for c in links}
            cells=defaultdict(int)
            for sid in associated[time.isoformat()].values():
                if sid in demand: cells[sid]+=1
            area_by_sat=defaultdict(lambda:defaultdict(float))
            for rid,bits in regional[time.isoformat()]:
                sid=associated[time.isoformat()].get(rid)
                if bits and sid not in demand:
                    raise RuntimeError('Positive grid demand missing from satellite input')
                area_by_sat[sid][areas[rid]]+=bits
            for sid,bits in demand.items():
                if not np.isclose(sum(area_by_sat[sid].values()),bits,rtol=1e-10,atol=.01):
                    raise RuntimeError('Grid-to-satellite demand mismatch')
            geometry.append({'time':time.isoformat(),'demand':demand,'candidates':candidates,'links':links,
                             'cells':dict(cells),'areas':{s:dict(v) for s,v in area_by_sat.items()},
                             'top_satellite_share':max(demand.values(),default=0)/sum(demand.values()) if demand else 0})
            for cap in caps:
                begin=perf_counter()
                carriers=allocate_static_carriers(links,resources['subchannels'],cap,total_power)
                frequencies=np.array(resources['channel_centers_hz'])[[c['channel'] for c in carriers]]
                if carriers:
                    raw=matrix(carriers,satellites,ground,normals,frequencies,
                               resources['tx_half_width_at_18p2ghz_deg'],resources['rx_diameter_m'],
                               tx_dbw=resources['tx_power_per_active_satellite_dbw'],tx_reference_frequency_hz=18.2e9)['received_power_w']
                    # Columns are transmitters; scale each carrier's entire cross-power column.
                    power=raw*np.array([c['tx_power_w']/total_power for c in carriers])[None,:]
                    contributions=epfd_windows(
                        sources=[satellites[c['satellite_id']] for c in carriers],targets=[ground[c['gateway_id']] for c in carriers],
                        receivers=[rx_ground[r['id']] for r in receivers],boresights=boresights,
                        normals=[rx_normals[r['id']] for r in receivers],carrier_centers_hz=frequencies,
                        carrier_bandwidths_hz=resources['subchannel_bandwidth_hz'],tx_powers_w=[c['tx_power_w'] for c in carriers],
                        windows=protection['windows'],diameters_m=diameters,
                        tx_half_width_deg=resources['tx_half_width_at_18p2ghz_deg'])['epfd_w_m2_by_source']
                else:
                    power=np.empty((0,0));contributions=np.zeros((len(diameters),len(receivers),len(protection['windows']),0))
                active,removed=protect_link_groups(contributions,limits,carriers)
                item={'removed_satellites':removed,'allocated_carriers':len(carriers),'selected_links':len(links)}
                carrier_records={}
                for policy,mask in [('baseline',np.ones(len(carriers),bool)),('protected',active)]:
                    records=evaluate(power,carriers,mask,resources,legacy['rate_model'])
                    summed=aggregate_carriers(records)
                    epfd=contributions[...,mask].sum(axis=-1)
                    if policy=='protected' and np.any(epfd>limits[:,None,:]):
                        raise RuntimeError('GSO envelope validation failed')
                    epfd_data[str(cap)][policy].append(epfd)
                    item[policy]={'satellites':summed,'carrier_count':len(records),
                                  'carrier_outages':sum(c['failed'] for c in records),
                                  'capacity_bps':sum(r['rate_bps'] for r in summed),
                                  'hard_cap_exceeded':bool(np.any(epfd>hard_caps[None,None,:])),
                                  'hard_cap_excess_db':float(10*np.log10(np.max(epfd/hard_caps[None,None,:]))) if epfd.any() else None}
                    carrier_records[policy]=records
                item['fixture_evaluation_s']=perf_counter()-begin
                for policy,records in carrier_records.items():
                    for record in records:
                        carrier_writer.writerow([cap,k,policy,*[record[key] for key in ('satellite_id','gateway_id','channel','carrier_count','tx_power_w','signal_w','interference_w','noise_w','sinr_db','rate_bps','shannon_bps','mode','failed')]])
                cache[str(cap)].append(item)
                base={r['satellite_id']:r['rate_bps'] for r in item['baseline']['satellites']}
                protected={r['satellite_id']:r['rate_bps'] for r in item['protected']['satellites']}
                for sid,bits in sorted(demand.items()):
                    rate=base.get(sid,0)
                    diag_writer.writerow([cap,k,time.isoformat(),sid,cells[sid],bits,
                                          sum(c['satellite_id']==sid for c in candidates),selected.get(sid,''),
                                          sum(c['satellite_id']==sid for c in carriers),rate,protected.get(sid,0),
                                          bits/(rate*step) if rate else '',cap*ceiling_per_channel if sid in available else 0])
            if k%60==0:print(f'platform geometry {k+1}/{count}',flush=True)
        raw_bits=sum(sum(g['demand'].values()) for g in geometry)
        reference=sum(x['baseline']['capacity_bps']*step for x in cache[str(config['calibration_channel_cap'])])
        scales=load_scales(raw_bits,reference,config['load_targets'])
        totals={}; frames_out=[]
        delivery_writer=writer('satellite_delivery.csv',['channel_cap','load','scale','period','policy','satellite_id','demand_bits','delivered_bits','unmet_bits','reason','service_rate_bps'])
        region_writer=writer('regional_delivery.csv',['channel_cap','load','policy','area_id','demand_bits','delivered_bits','satisfaction'])
        for cap in caps:
            for load,scale in scales.items():
                policies={p:defaultdict(float) for p in ('baseline','protected')}
                area_totals={p:defaultdict(lambda:[0.,0.]) for p in policies}
                for k,(g,item) in enumerate(zip(geometry,cache[str(cap)])):
                    demand={sid:bits*scale for sid,bits in g['demand'].items()}
                    frame={'channel_cap':cap,'load':load,'period':k,'time':g['time'],'demand_bits':sum(demand.values()),
                           'top_satellite_share':g['top_satellite_share'],'selected_links':item['selected_links'],
                           'allocated_carriers':item['allocated_carriers'],'removed_satellites':item['removed_satellites']}
                    for policy in policies:
                        physics=item[policy]
                        rows,causes=deliveries(demand,g['candidates'],g['links'],physics['satellites'],
                                              set(item['removed_satellites']) if policy=='protected' else set(),step)
                        delivered=sum(r['delivered_bits'] for r in rows)
                        total=policies[policy]
                        total['demand_bits']+=frame['demand_bits'];total['delivered_bits']+=delivered
                        total['service_capacity_bits']+=physics['capacity_bps']*step
                        total['active_link_periods']+=len(physics['satellites'])
                        total['failed_link_periods']+=sum(r['failed'] for r in physics['satellites'])
                        total['active_carrier_periods']+=physics['carrier_count']
                        total['failed_carrier_periods']+=physics['carrier_outages']
                        for cause,bits in causes.items():total[cause+'_bits']+=bits
                        optimistic=sum(min(bits,cap*ceiling_per_channel*step) for sid,bits in demand.items()
                                       if any(c['satellite_id']==sid for c in g['candidates']))
                        total['optimistic_modcod_ceiling_delivered_bits']+=optimistic
                        for row in rows:
                            if not np.isclose(row['demand_bits'],row['delivered_bits']+row['unmet_bits'],rtol=1e-12,atol=.001):
                                raise RuntimeError('Demand conservation failed')
                            delivery_writer.writerow([cap,load,scale,k,policy,*[row[key] for key in ('satellite_id','demand_bits','delivered_bits','unmet_bits','reason','service_rate_bps')]])
                            sid=row['satellite_id']
                            for area,bits in g['areas'][sid].items():
                                # Accounting assumption only: proportional within each satellite's demand.
                                area_totals[policy][area][0]+=bits*scale
                                area_totals[policy][area][1]+=row['delivered_bits']*bits/g['demand'][sid]
                        frame[policy]={'delivered_bits':delivered,'satisfaction':delivered/frame['demand_bits'] if frame['demand_bits'] else None,
                                       'capacity_bps':physics['capacity_bps'],'active_links':len(physics['satellites']),
                                       'active_carriers':physics['carrier_count'],'unmet_by_cause':causes,
                                       'hard_cap_excess_db':physics['hard_cap_excess_db']}
                    frames_out.append(frame)
                for policy,total in policies.items():
                    total['satisfaction']=total['delivered_bits']/total['demand_bits'] if total['demand_bits'] else None
                    total['aggregate_offered_to_capacity_ratio']=total['demand_bits']/total['service_capacity_bits'] if total['service_capacity_bits'] else None
                    total['link_failure_rate']=total['failed_link_periods']/total['active_link_periods'] if total['active_link_periods'] else None
                    total['unused_capacity_bits']=total['service_capacity_bits']-total['delivered_bits']
                    for area,(d,x) in area_totals[policy].items():
                        region_writer.writerow([cap,load,policy,area,d,x,x/d if d else ''])
                totals[f'{cap}:{load}']={'channel_cap':cap,'load':load,'scale':scale,'policies':{p:dict(v) for p,v in policies.items()}}
        epfd_writer=writer('epfd_statistics.csv',['policy','receiver_id','diameter_m','window_id','not_exceeded_percent','limit_dbw_m2','observed_exceedance_fraction','allowed_exceedance_fraction','node_violation','max_excess_db','observation_seconds'])
        resource_stats={}
        for cap in caps:
            info={}
            for policy in ('baseline','protected'):
                series=np.asarray(epfd_data[str(cap)][policy])
                info[policy]=summarize_protection(series,protection,diameters,[r['id'] for r in receivers],step,epfd_writer,f'cap{cap}:{policy}')
                info[policy]['hard_cap_exceeded_periods']=sum(x[policy]['hard_cap_exceeded'] for x in cache[str(cap)])
            timing=[x['fixture_evaluation_s'] for x in cache[str(cap)]]
            info['fixture_mean_s']=float(np.mean(timing));info['fixture_p95_s']=float(np.percentile(timing,95))
            info['removed_link_periods']=sum(len(x['removed_satellites']) for x in cache[str(cap)])
            resource_stats[str(cap)]=info
    summary={'version':'V1.8.1','stage':'experimental_platform_calibration','online_scheduler_implemented':False,
             'periods':count,'step_seconds':step,'raw_demand_bits':raw_bits,'load_scales':scales,
             'calibration':{'channel_cap':config['calibration_channel_cap'],'unprotected_fixed_fixture_capacity_bits':reference,
                            'method':'full-window retrospective normalization; same scales for all channel caps; not measured demand or optimal capacity'},
             'mean_top_satellite_demand_share':float(np.mean([g['top_satellite_share'] for g in geometry])),
             'resource_profiles':resource_stats,'cases':list(totals.values())}
    dump(output/'summary.json',summary)
    dump(output/'replay.json',{'summary':summary,'frames':frames_out})
    np.savez_compressed(output/'epfd_traces.npz',**{f'cap{cap}_{p}':np.asarray(epfd_data[str(cap)][p]) for cap in caps for p in ('baseline','protected')})
    metadata['status']='complete';metadata['load_scales']=scales
    dump(output/'metadata.json',metadata)
    print(json.dumps({'periods':count,'load_scales':scales,'raw_demand_tbit':raw_bits/1e12,'cases':len(totals)},indent=2),flush=True)
    return summary


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'experiments/feeder_v1_8_platform/config.json')
    parser.add_argument('--out',type=Path,default=ROOT/'results/feeder_v1_8_platform')
    parser.add_argument('--frames',type=int)
    args=parser.parse_args()
    run(args.config,args.out,args.frames)

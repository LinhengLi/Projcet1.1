"""Single-operator feeder candidates, capacity, EPFD repair and delivery baseline."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
import csv
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import platform
import sys
from time import perf_counter

import numpy as np

from qv_sim.feeder import conservative_epfd_limits, feeder_rates, protect_epfd, select_feeders
from qv_sim.orbit import Sgp4Constellation
from qv_sim.visibility import GroundSite, observe, teme_to_ecef

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'em-situational-system-main/em-situational-system-main/backend'))
from app.services.feeder_interference import K, matrix
from app.services.feeder_gso_epfd import epfd_windows


def read(path):
    return json.loads(path.read_text(encoding='utf-8-sig'))


def dump(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sites_geometry(records):
    sites, grounds, normals = [], {}, {}
    for record in records:
        site = GroundSite(record['id'], record['latitude_deg'], record['longitude_deg'],
                          record.get('altitude_m_assumed', 0)/1000)
        sites.append(site)
        grounds[site.site_id] = np.asarray(site.position_ecef_km()) * 1000
        lat, lon = np.radians([site.latitude_deg, site.longitude_deg])
        normals[site.site_id] = np.array([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)])
    return sites, grounds, normals


def candidates_at(satellites, grounds, normals, mask):
    result = []
    gids, sids = sorted(grounds), sorted(satellites)
    if not sids:
        return result
    source = np.array([satellites[sid] for sid in sids])
    ground = np.array([grounds[gid] for gid in gids])
    normal = np.array([normals[gid] for gid in gids])
    delta = source[:, None, :] - ground[None, :, :]
    distances = np.linalg.norm(delta, axis=-1)
    elevation = np.degrees(np.arcsin(np.clip(np.einsum('sgk,gk->sg', delta, normal)/distances, -1, 1)))
    for si, gi in zip(*np.where(elevation >= mask)):
        result.append({'satellite_id':sids[si], 'gateway_id':gids[gi],
                       'elevation_deg':float(elevation[si,gi]), 'range_m':float(distances[si,gi])})
    return result


def evaluate(power, links, active, resources, rate_model):
    indices = np.flatnonzero(active)
    selected = [links[i] for i in indices]
    submatrix = power[np.ix_(indices, indices)]
    channels = np.array([link['channel'] for link in selected])
    same = channels[:, None] == channels[None, :]
    np.fill_diagonal(same, False)
    signal = np.diag(submatrix)
    interference = (submatrix * same).sum(axis=1)
    noise = K * resources['noise_temperature_k'] * resources['subchannel_bandwidth_hz']
    sinr = signal / (noise + interference)
    rates, modes, shannon = feeder_rates(sinr, resources['subchannel_bandwidth_hz'], rate_model)
    records = []
    for j, link in enumerate(selected):
        records.append({**link, 'signal_w':float(signal[j]), 'interference_w':float(interference[j]),
                        'noise_w':noise, 'sinr_linear':float(sinr[j]),
                        'sinr_db':float(10*np.log10(max(sinr[j], np.finfo(float).tiny))),
                        'rate_bps':float(rates[j]), 'shannon_bps':float(shannon[j]),
                        'mode':str(modes[j]), 'failed':bool(modes[j]=='outage')})
    return records


def deliveries(demand, candidates, baseline, records, removed_ids, duration, timeout=False):
    available = {c['satellite_id'] for c in candidates}
    scheduled = {c['satellite_id'] for c in baseline}
    by_satellite = {link['satellite_id']:link for link in records}
    values, causes = [], defaultdict(float)
    for sid, bits in sorted(demand.items()):
        record = by_satellite.get(sid)
        service = record['rate_bps'] * duration if record else 0
        delivered = min(bits, service)
        if sid not in available:
            cause = 'no_gateway'
        elif sid not in scheduled:
            cause = 'resource_contention'
        elif timeout:
            cause = 'decision_timeout'
        elif sid in removed_ids:
            cause = 'gso_deactivation'
        elif record and record['failed']:
            cause = 'sinr_outage'
        else:
            cause = 'capacity_deficit'
        missing = bits-delivered
        causes[cause] += missing
        values.append({'satellite_id':sid, 'demand_bits':bits, 'delivered_bits':delivered,
                       'unmet_bits':missing, 'reason':cause if missing else 'satisfied',
                       'service_rate_bps':record['rate_bps'] if record else 0})
    return values, dict(causes)


def summarize_protection(series, protection, diameters, receiver_ids, duration, writer, policy):
    peak_excess = -float('inf')
    violated = 0
    for di, diameter in enumerate(diameters):
        for ri, receiver in enumerate(receiver_ids):
            for wi, window in enumerate(protection['windows']):
                curve = next(c for c in protection['curves'] if c['diameter_m']==diameter
                             and c['reference_bandwidth_hz']==window['bandwidth_hz'])
                values = series[:,di,ri,wi]
                maximum = float(values.max())
                for node in curve['nodes']:
                    p = node['not_exceeded_percent']
                    if p == 0:
                        continue
                    limit = 10**(node['limit_dbw_m2']/10)
                    observed = float(np.mean(values > limit))
                    allowed = 1-p/100
                    failed = observed > allowed+1e-12
                    violated += int(failed)
                    excess = 10*np.log10(maximum/limit) if maximum else None
                    if excess is not None:
                        peak_excess = max(peak_excess, excess)
                    writer.writerow([policy, receiver, diameter, window['id'], p, node['limit_dbw_m2'],
                                     observed, allowed, failed, excess, len(values)*duration])
    return {'violated_node_conditions':violated,
            'max_excess_over_any_positive_p_node_db':peak_excess if np.isfinite(peak_excess) else None}


def run(config_path, output, frames=None):
    config_path = config_path.resolve()
    config = read(config_path)
    scenario_path = (config_path.parent / config['scenario']).resolve()
    scenario = read(scenario_path)
    resources = scenario['resources']
    if (resources['max_active_links_per_satellite'] != 1 or resources['max_channels_per_active_link'] != 1
            or resources['tx_peak_gain_at_18p2ghz_dbi'] != 35 or resources['additional_loss_db'] != 0):
        raise ValueError('V1.8 requires the declared one-link/one-channel, 35dBi, free-space scenario')
    for source in scenario['input_sources'].values():
        if sha(ROOT/source['path']) != source['sha256']:
            raise ValueError(f"Scenario source changed: {source['path']}")
    paths = {name:(scenario_path.parent/path).resolve() for name,path in scenario['generated_files'].items()}
    gateways = read(paths['gateways'])['gateway_sites']
    receivers = read(paths['gso_receivers'])['gateway_sites']
    protection = read(paths['gso_protection'])
    diameters = sorted({c['diameter_m'] for c in protection['curves']})
    limits = conservative_epfd_limits(protection, diameters)
    orbit = Sgp4Constellation.from_file(ROOT/scenario['input_sources']['starlink_orbits']['path'])
    geo = Sgp4Constellation.from_file(ROOT/scenario['input_sources']['gso_orbits']['path'])
    gateway_sites, ground, normals = sites_geometry(gateways)
    receiver_sites, rx_ground, rx_normals = sites_geometry(receivers)
    demands = defaultdict(dict)
    demand_path = ROOT/scenario['input_sources']['traffic_demand']['path']
    with demand_path.open(encoding='utf-8', newline='') as handle:
        for row in csv.DictReader(handle):
            key = datetime.fromisoformat(row['timestamp_utc'])
            bits = float(row['demand_bits'])
            if bits > 0:
                demands[key][row['satellite_id']] = bits
    start = datetime.fromisoformat(scenario['start_utc'])
    count = scenario['periods'] if frames is None else frames
    if not 1 <= count <= scenario['periods']:
        raise ValueError('frames outside scenario')
    step = scenario['step_seconds']
    expected = {start+timedelta(seconds=i*step) for i in range(scenario['periods'])}
    if not set(demands) <= expected:
        raise ValueError('Demand timestamps outside scenario')
    if config['decision_deadline_seconds'] <= 0:
        raise ValueError('Positive decision deadline required')
    output.mkdir(parents=True, exist_ok=False)
    inputs = {**paths, 'config':config_path, 'scenario':scenario_path,
              'implementation':Path(__file__), 'baseline_module':ROOT/'src/qv_sim/feeder.py',
              'physics_module':ROOT/'em-situational-system-main/em-situational-system-main/backend/app/services/feeder_interference.py',
              'epfd_module':ROOT/'em-situational-system-main/em-situational-system-main/backend/app/services/feeder_gso_epfd.py'}
    metadata = {'status':'running', 'version':'V1.8', 'config':config, 'scenario':scenario,
                'input_sha256':{name:sha(path) for name,path in inputs.items()},
                'python':platform.python_version(), 'platform':platform.platform(),
                'actual_periods':count, 'claims':'reference MODCOD service under declared geometry, noise and spectrum assumptions; sampled GSO table-node screening'}
    dump(output/'metadata.json', metadata)
    trace, epfd_traces = [], {'baseline':[], 'protected':[]}
    totals = {policy:defaultdict(float) for policy in ('baseline','protected')}
    reference_check = {}
    with ExitStack() as stack:
        def writer(name, header):
            handle=stack.enter_context((output/name).open('w',encoding='utf-8',newline=''))
            result=csv.writer(handle); result.writerow(header); return result
        candidate_writer=writer('candidates.csv',['period','timestamp_utc','satellite_id','gateway_id','elevation_deg','range_m'])
        delivery_writer=writer('satellite_delivery.csv',['period','timestamp_utc','policy','satellite_id','demand_bits','delivered_bits','unmet_bits','reason','service_rate_bps'])
        link_writer=writer('link_budget.csv',['period','timestamp_utc','policy','satellite_id','gateway_id','channel','signal_w','interference_w','noise_w','sinr_db','mode','rate_bps','shannon_bps','failed'])
        for k in range(count):
            time=start+timedelta(seconds=k*step)
            demand=demands.get(time,{})
            propagation_start=perf_counter()
            states={s.satellite_id:s for s in orbit.states_at(time)}
            satellite={sid:np.asarray(teme_to_ecef(states[sid]))*1000 for sid in demand}
            geo_states={s.satellite_id:s for s in geo.states_at(time)}
            boresights=[np.asarray(teme_to_ecef(geo_states[str(r['pointing_norad'])]))*1000 for r in receivers]
            propagation_seconds=perf_counter()-propagation_start
            online_start=perf_counter()
            stage_start=perf_counter()
            candidates=candidates_at(satellite,ground,normals,resources['gateway_min_elevation_deg'])
            candidate_seconds=perf_counter()-stage_start
            stage_start=perf_counter()
            links=select_feeders(candidates,resources['max_active_links_per_gateway'],resources['subchannels'])
            selection_seconds=perf_counter()-stage_start
            channels=np.array([link['channel'] for link in links],dtype=int)
            frequencies=np.array(resources['channel_centers_hz'])[channels]
            stage_start=perf_counter()
            if links:
                physics=matrix(links,satellite,ground,normals,frequencies,resources['tx_half_width_at_18p2ghz_deg'],
                               resources['rx_diameter_m'],tx_dbw=resources['tx_power_per_active_satellite_dbw'],
                               tx_reference_frequency_hz=18.2e9)
                power=physics['received_power_w']
            else:
                power=np.empty((0,0))
            base_records=evaluate(power,links,np.ones(len(links),bool),resources,config['rate_model'])
            ngso_seconds=perf_counter()-stage_start
            stage_start=perf_counter()
            if links:
                contributions=epfd_windows(
                    sources=[satellite[link['satellite_id']] for link in links],
                    targets=[ground[link['gateway_id']] for link in links],
                    receivers=[rx_ground[r['id']] for r in receivers],boresights=boresights,
                    normals=[rx_normals[r['id']] for r in receivers],carrier_centers_hz=frequencies,
                    carrier_bandwidths_hz=resources['subchannel_bandwidth_hz'],
                    tx_powers_w=10**(resources['tx_power_per_active_satellite_dbw']/10),
                    windows=protection['windows'],diameters_m=diameters,
                    tx_half_width_deg=resources['tx_half_width_at_18p2ghz_deg'])['epfd_w_m2_by_source']
            else:
                contributions=np.zeros((len(diameters),len(receivers),len(protection['windows']),0))
            epfd_seconds=perf_counter()-stage_start
            stage_start=perf_counter()
            active, removed=protect_epfd(contributions,limits)
            final_records=evaluate(power,links,active,resources,config['rate_model'])
            final_epfd=contributions[...,active].sum(axis=-1)
            if np.any(final_epfd > limits[:,None,:]):
                raise RuntimeError('Protection repair failed final envelope check')
            repair_seconds=perf_counter()-stage_start
            online_seconds=perf_counter()-online_start
            timed_out=online_seconds > config['decision_deadline_seconds']
            before_timeout_count=len(final_records)
            if timed_out:
                final_records=[]; final_epfd=np.zeros_like(final_epfd)
            # Offline verification has its own timing boundary and is excluded from decisions.
            if k == 0 and candidates:
                c=candidates[0]; site=next(s for s in gateway_sites if s.site_id==c['gateway_id'])
                scalar=observe(GroundSite(site.site_id,site.latitude_deg,site.longitude_deg,site.altitude_km,
                                         resources['gateway_min_elevation_deg']),states[c['satellite_id']])
                np.testing.assert_allclose([c['elevation_deg'],c['range_m']], [scalar.elevation_deg,scalar.slant_range_km*1000],rtol=1e-10)
                if links:
                    first=links[0]; distance=np.linalg.norm(satellite[first['satellite_id']]-ground[first['gateway_id']])
                    from app.services.feeder_interference import C,s1428,tx_pattern_at_frequency
                    gain=tx_pattern_at_frequency(0,float(frequencies[0]),18.2e9,35,resources['tx_half_width_at_18p2ghz_deg'])+s1428(0,resources['rx_diameter_m']*frequencies[0]/C)
                    reference=10**((resources['tx_power_per_active_satellite_dbw']+gain)/10)*(C/frequencies[0]/(4*np.pi*distance))**2
                    np.testing.assert_allclose(power[0,0],reference,rtol=1e-10)
                    reference_check={'satellite_id':first['satellite_id'],'gateway_id':first['gateway_id'],
                                     'range_m':float(distance),'desired_power_w':float(power[0,0]),
                                     'independent_scalar_power_w':float(reference), 'geometry_match':True}
            for c in candidates:
                candidate_writer.writerow([k,time.isoformat(),c['satellite_id'],c['gateway_id'],c['elevation_deg'],c['range_m']])
            base_epfd=contributions.sum(axis=-1)
            frame={'period':k,'time':time.isoformat(),'demand_bits':sum(demand.values()),
                   'candidate_pairs':len(candidates),'demand_satellites':len(demand),
                   'removed_satellites':[links[i]['satellite_id'] for i in removed],
                   'before_timeout_protected_links':before_timeout_count,'timed_out':timed_out,
                   'timing':{'propagation_s':propagation_seconds,'candidate_s':candidate_seconds,
                             'selection_s':selection_seconds,'ngso_s':ngso_seconds,'epfd_s':epfd_seconds,
                             'repair_s':repair_seconds,'online_s':online_seconds}}
            for policy,records,epfd in [('baseline',base_records,base_epfd),('protected',final_records,final_epfd)]:
                values,causes=deliveries(demand,candidates,links,records,
                                         {links[i]['satellite_id'] for i in removed} if policy=='protected' else set(),step,
                                         timeout=timed_out and policy=='protected')
                delivered=sum(v['delivered_bits'] for v in values)
                if not np.isclose(sum(v['unmet_bits'] for v in values)+delivered,frame['demand_bits'],rtol=1e-12,atol=.001):
                    raise RuntimeError('Delivery conservation failed')
                envelope_ratio=float(np.max(epfd/limits[:,None,:]))
                caps=np.array([10**(protection['instantaneous_hard_caps_dbw_m2'][str(int(w['bandwidth_hz']))]/10) for w in protection['windows']])
                hard_ratio=float(np.max(epfd/caps[None,None,:]))
                result={'active_links':len(records),'failed_links':sum(r['failed'] for r in records),
                        'delivered_bits':delivered,'satisfaction':delivered/frame['demand_bits'] if frame['demand_bits'] else None,
                        'unmet_by_cause':causes,'envelope_excess_db':float(10*np.log10(envelope_ratio)) if envelope_ratio else None,
                        'hard_cap_excess_db':float(10*np.log10(hard_ratio)) if hard_ratio else None,
                        'hard_cap_exceeded':hard_ratio>1,'envelope_exceeded':envelope_ratio>1}
                frame[policy]=result
                totals[policy]['demand_bits']+=frame['demand_bits'];totals[policy]['delivered_bits']+=delivered
                totals[policy]['active_link_periods']+=len(records)
                totals[policy]['failed_link_periods']+=result['failed_links']
                for cause,bits in causes.items(): totals[policy][cause+'_bits']+=bits
                for v in values:
                    delivery_writer.writerow([k,time.isoformat(),policy,*[v[key] for key in ('satellite_id','demand_bits','delivered_bits','unmet_bits','reason','service_rate_bps')]])
                for r in records:
                    link_writer.writerow([k,time.isoformat(),policy,*[r[key] for key in ('satellite_id','gateway_id','channel','signal_w','interference_w','noise_w','sinr_db','mode','rate_bps','shannon_bps','failed')]])
                epfd_traces[policy].append(epfd)
            trace.append(frame)
            if k%60==0: print(f'period {k+1}/{count}',flush=True)
        protection_writer=writer('epfd_statistics.csv',['policy','receiver_id','diameter_m','window_id','not_exceeded_percent','limit_dbw_m2','observed_exceedance_fraction','allowed_exceedance_fraction','node_violation','max_excess_db','observation_seconds'])
        for policy in totals:
            series=np.asarray(epfd_traces[policy])
            totals[policy].update(summarize_protection(series,protection,diameters,[r['id'] for r in receivers],step,protection_writer,policy))
            total=totals[policy]
            total['satisfaction']=total['delivered_bits']/total['demand_bits'] if total['demand_bits'] else None
            total['link_failure_rate']=total['failed_link_periods']/total['active_link_periods'] if total['active_link_periods'] else None
            total['hard_cap_exceeded_periods']=sum(f[policy]['hard_cap_exceeded'] for f in trace)
    online=np.array([f['timing']['online_s'] for f in trace])
    summary={'periods':count,'policies':{key:dict(value) for key,value in totals.items()},
             'timing':{'online_mean_s':float(online.mean()),'online_p95_s':float(np.percentile(online,95)),
                       'online_max_s':float(online.max()),'timeout_periods':sum(f['timed_out'] for f in trace)},
             'protection_deactivated_link_periods':sum(len(f['removed_satellites']) for f in trace),
             'reference_check':reference_check}
    dump(output/'summary.json',summary)
    dump(output/'replay.json',{'summary':summary,'frames':trace,'config':config})
    np.savez_compressed(output/'epfd_traces.npz',baseline=np.asarray(epfd_traces['baseline']),protected=np.asarray(epfd_traces['protected']))
    metadata['status']='complete';metadata['summary']=summary
    dump(output/'metadata.json',metadata)
    print(json.dumps(summary,ensure_ascii=False,indent=2))
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'experiments/feeder_v1_8/config.json')
    parser.add_argument('--out',type=Path,default=ROOT/'results/feeder_v1_8')
    parser.add_argument('--frames',type=int)
    args=parser.parse_args()
    run(args.config,args.out,args.frames)


if __name__=='__main__':main()

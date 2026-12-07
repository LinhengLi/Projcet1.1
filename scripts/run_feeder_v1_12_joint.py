"""Joint gateway/channel optimization using the frozen V1.12 snapshot."""
import argparse
import csv
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import coo_matrix, csr_matrix, hstack, vstack

from run_feeder_v1_12 import (
    ROOT, conservative_epfd_limits, dump, focus_capacity, make_batches,
    ngso_interference, read, serve_arrived_batches, sha, v15,
)

FROZEN = ROOT / 'results/feeder_v1_12'


def candidates(scene, positions, satellite_ids):
    links = []
    index = []
    slot = []
    sources = np.array([positions[s] for s in satellite_ids])
    for g, gateway in enumerate(scene.ng):
        gid = gateway['id']
        delta = sources - scene.ground[gid]
        distance = np.linalg.norm(delta, axis=1)
        elevation = np.degrees(np.arcsin(np.clip((delta @ scene.normal[gid]) / distance, -1, 1)))
        for s in np.flatnonzero(elevation >= 40):
            for channel in range(8):
                links.append(dict(satellite_id=satellite_ids[s], gateway_id=gid,
                                  channel=channel, elevation_deg=float(elevation[s]),
                                  range_km=float(distance[s] / 1000)))
                index.append(s)
                slot.append(8 * g + channel)
    return links, np.array(index), np.array(slot)


def solve(epfd, satellite, slot, seconds):
    n = len(slot)
    cols = np.arange(n)
    count = int(satellite.max()) + 1
    occupancy = coo_matrix(
        (np.ones(2*n), (np.r_[satellite, count+slot], np.tile(cols, 2))),
        shape=(count+int(slot.max())+1, n+1),
    ).tocsr()
    protection = hstack((csr_matrix(epfd), csr_matrix(-np.ones((len(epfd), 1)))))
    matrix = vstack((occupancy, protection), format='csc')
    lower = np.r_[np.ones(count), np.full(matrix.shape[0]-count, -np.inf)]
    upper = np.r_[np.ones(occupancy.shape[0]), np.zeros(len(epfd))]
    return milp(np.r_[np.zeros(n), 1], integrality=np.r_[np.ones(n), 0],
                bounds=Bounds(0, np.r_[np.ones(n), np.inf]),
                constraints=LinearConstraint(matrix, lower, upper),
                options={'time_limit': seconds, 'mip_rel_gap': 1e-6})


def regional_input(traffic, config, path):
    grids = list(traffic['association'])
    base = {row['region_id']: float(row['base_bits']) for row in traffic['regional_rows']}
    with path.open(encoding='utf8') as stream:
        events = []
        for row in csv.DictReader(stream):
            start = datetime.fromisoformat(row['start_utc'])
            events.append(dict(start=start, end=start+timedelta(seconds=float(row['duration_seconds'])),
                               region_id=row['region_id'], amplitude_mbps=float(row['amplitude_mbps'])))
    raw = make_batches(datetime.fromisoformat(config['snapshot_utc']), config['duration_seconds'],
                       1, grids, base, events, {g: g for g in grids}, config['main_scale'],
                       config['burst_gain'])
    regions = sorted({g.rsplit('_R', 1)[0] for g in grids})
    grid_region = np.array([regions.index(g.rsplit('_R', 1)[0]) for g in grids])
    grid_sat = np.array([traffic['focus_ids'].index(traffic['association'][g]) for g in grids])
    batches = np.zeros((len(raw), len(traffic['focus_ids']), len(regions)))
    for k, ((time, bits), (frozen_time, frozen_bits)) in enumerate(zip(raw, traffic['batches'], strict=True)):
        if time != frozen_time:
            raise ValueError('Frozen batch time mismatch')
        np.add.at(batches[k], (grid_sat, grid_region), bits)
        np.testing.assert_allclose(batches[k].sum(axis=1), frozen_bits, rtol=1e-12, atol=.01)
    return regions, batches


def regional_service(regions, inputs, times, rates, duration, expected):
    # A per-satellite FIFO with proportional credit within simultaneous arrivals.
    queue = inputs.copy()
    delivered = np.zeros_like(queue[0])
    for k, dt in enumerate(np.diff(np.r_[times, duration])):
        budget = rates * dt
        for pending in queue[:k+1]:
            total = pending.sum(axis=1)
            served = np.minimum(budget, total)
            fraction = np.divide(served, total, out=np.zeros_like(total), where=total > 0)
            allocation = pending * fraction[:, None]
            pending -= allocation
            delivered += allocation
            budget -= served
    np.testing.assert_allclose(delivered.sum(axis=1), expected, rtol=1e-12, atol=.01)
    return {
        region: dict(arrival_bits=float(a), delivered_bits=float(min(a, d)), satisfaction=float(min(a, d)/a))
        for region, a, d in zip(regions, inputs.sum(axis=(0, 1)), delivered.sum(axis=0))
    }


def run(out, seconds, trials, fixed_channel_search=None):
    manifest = ROOT / 'experiments/feeder_v1_12/freeze_manifest.json'
    for entry in read(manifest)['files']:
        if sha(ROOT / entry['path']) != entry['sha256']:
            raise ValueError(f"Frozen file changed: {entry['path']}")
    config = read(ROOT / 'experiments/feeder_v1_12/config.json')
    paths = {k: Path(v) for k, v in read(FROZEN / 'metadata.json')['input_paths'].items()}
    protection = read(paths['gso_protection'])
    rate_model = read(paths['legacy_config'])['rate_model']
    model = read(paths['v15_config'])['model']
    baseline = read(FROZEN / 'links.json')
    traffic = read(FROZEN / 'traffic_input.json')
    regions, regional_batches = regional_input(traffic, config, paths['events'])
    batches = [(t, np.array(b)) for t, b in traffic['batches']]
    duration = config['duration_seconds']
    focus = traffic['focus_ids']
    ids = [x['satellite_id'] for x in baseline]
    focus_indices = [i for i, s in enumerate(ids) if s in focus]
    rate_indices = [focus.index(ids[i]) for i in focus_indices]
    mask = np.isin(ids, focus)
    geometry = read(FROZEN / 'scene.json')
    positions = {s: np.array(p) for s, p in geometry['positions_m'].items()}
    scene = v15.Scene()
    scene.ng = geometry['gateways']
    gateway_index = {g['id']: i for i, g in enumerate(scene.ng)}
    if fixed_channel_search is None:
        links, satellite, slot = candidates(scene, positions, ids)
    else:
        fields = ('satellite_id', 'gateway_id', 'constellation_id', 'elevation_deg',
                  'range_km', 'norad_id', 'link_id', 'antenna_index', 'tx_power_w')
        links = [dict({key: link[key] for key in fields}, channel=c)
                 for link in baseline for c in range(8)]
        satellite = np.repeat(np.arange(len(ids)), 8)
        slot = np.array([8*gateway_index[x['gateway_id']]+x['channel'] for x in links])
    channels = np.array([x['channel'] for x in links])
    gateway = [x['gateway_id'] for x in links]
    protected = geometry['protected_links']
    ecef, eligible, _ = scene.propagate(datetime.fromisoformat(config['snapshot_utc']))
    for link in protected:
        sid = link['satellite_id']
        index = scene.index[sid]
        if not eligible[index]:
            raise ValueError(f'Invalid frozen GSO pointing satellite: {sid}')
        positions[sid] = ecef[index]
    ep = v15.epfd_windows(
        sources=[positions[x['satellite_id']] for x in links],
        targets=[scene.ground[g] for g in gateway],
        receivers=[scene.ground[x['gateway_id']] for x in protected],
        boresights=[positions[x['satellite_id']] for x in protected],
        normals=[scene.normal[x['gateway_id']] for x in protected],
        carrier_centers_hz=17.85e9+1e8*channels,
        carrier_bandwidths_hz=model['bandwidth_hz'],
        tx_powers_w=10**(model['tx_dbw']/10), windows=model['windows'],
        diameters_m=model['diameters_m'],
        tx_half_width_deg=model['tx_half_width_deg'],
    )['epfd_w_m2_by_source']
    hard = np.array([10**(protection['instantaneous_hard_caps_dbw_m2'][str(int(w['bandwidth_hz']))]/10)
                     for w in model['windows']])
    normalized = (ep / hard[None, None, :, None]).reshape(-1, len(links))
    conservative = conservative_epfd_limits(protection, model['diameters_m'])
    noise = v15.K * model['noise_k'] * model['bandwidth_hz']
    lookup = {(int(s), int(p)): i for i, (s, p) in enumerate(zip(satellite, slot))}
    by_sat = [np.flatnonzero(satellite == s) for s in range(len(ids))]
    reference = np.array([lookup[i, 8*gateway_index[x['gateway_id']]+x['channel']]
                          for i, x in enumerate(baseline)])

    def evaluate(selected):
        if not np.array_equal(satellite[selected], np.arange(len(ids))) or len(set(slot[selected])) != len(ids):
            raise ValueError('Invalid assignment')
        chosen = [links[i] for i in selected]
        power = v15.exact_ngso(chosen, positions, scene.ground, scene.normal, channels[selected],
                              model['tx_half_width_deg'], model['rx_diameter_m'])
        ngso = ngso_interference(power, channels[selected], noise, model['threshold_db'])
        sinr, rate, modes = focus_capacity(power, ngso['interference_w'], noise, focus_indices,
                                          model['bandwidth_hz'], rate_model)
        rates = np.zeros(len(focus))
        rates[rate_indices] = rate
        service = serve_arrived_batches(batches, rates, duration)
        regional = regional_service(regions, regional_batches, [t for t, _ in batches],
                                    rates, duration, service['delivered_bits'])
        ratio = normalized[:, selected].sum(axis=1)
        ngso_groups = {}
        for label, group in [('all', np.ones(len(ids), dtype=bool)), ('focus', mask), ('nonfocus', ~mask)]:
            n, f = int(group.sum()), int(ngso['failed'][group].sum())
            ngso_groups[label] = dict(active_links=n, failed_links=f, failure_rate=f/n if n else None)
        delivered = float(service['delivered_bits'].sum())
        arrived = float(service['arrival_bits'].sum())
        peak = float(ratio.max())
        score = (max(1., peak), ngso_groups['all']['failed_links'],
                 -min(x['satisfaction'] for x in regional.values()), -delivered)
        focus_service = {
            s: dict(arrival_bits=float(service['arrival_bits'][i]),
                    delivered_bits=float(service['delivered_bits'][i]), rate_bps=float(rates[i]))
            for i, s in enumerate(focus)
        }
        for i, value, mode in zip(rate_indices, sinr, modes):
            focus_service[focus[i]].update(sinr_linear=float(value), mode=str(mode))
        metrics = dict(ngso=ngso_groups, regions=regional, arrival_bits=arrived,
                       delivered_bits=delivered, satisfaction=delivered/arrived,
                       peak_hard_cap_ratio=peak, exceeded_conditions=int((ratio > 1).sum()),
                       peak_conservative_ratio=float((ep[..., selected].sum(axis=-1) /
                                                       conservative[:, None, :]).max()))
        return score, metrics, ngso, focus_service

    initial = evaluate(reference)
    frozen = read(FROZEN / 'summary.json')['core_metrics']
    for group, metrics in initial[1]['ngso'].items():
        assert metrics['failed_links'] == frozen['ngso_feeder_in'][group]['failed_links']
    np.testing.assert_allclose(initial[1]['satisfaction'], frozen['focus_business_satisfaction'], rtol=1e-12)
    np.testing.assert_allclose(initial[1]['peak_hard_cap_ratio'],
                               frozen['epfd_gso']['peak_hard_cap_ratio'], rtol=1e-12)
    if fixed_channel_search is not None:
        graph_power = v15.exact_ngso(
            baseline, positions, scene.ground, scene.normal,
            np.full(len(ids), 3.5), model['tx_half_width_deg'], model['rx_diameter_m'],
        )
        colors, best, diagnostics = fixed_channel_search(
            graph_power, noise, model['threshold_db'], baseline,
            lambda colors: evaluate(8*np.arange(len(ids))+colors),
        )
        selected = 8*np.arange(len(ids))+colors
        summary = dict(
            algorithm='Liu et al. single-snapshot CTS', baseline=initial[1],
            selected=best[1], gateway_changes=0,
            channel_changes=int((channels[reference] != channels[selected]).sum()),
            nonfocus_baseline_satellites_retained=int((~mask).sum()),
            freeze_manifest_sha256=sha(manifest), cts=diagnostics,
        )
        save_assignment(out, summary, links, selected, mask, best)
        return

    # Every assignment must incur at least this maximum per-row sum of per-satellite minima.
    row_lower_bound = np.zeros(len(normalized))
    for options in by_sat:
        row_lower_bound += normalized[:, options].min(axis=1)
    analytic_bound = float(row_lower_bound.max())
    print(f'{len(links)} options; elementary EPFD lower bound {analytic_bound:.6f}', flush=True)
    result = solve(normalized, satellite, slot, seconds)
    print(result.message, flush=True)
    selected, best = reference.copy(), initial
    if result.x is not None:
        proposed = np.flatnonzero(result.x[:-1] > .5)
        proposed = proposed[np.argsort(satellite[proposed])]
        evaluation = evaluate(proposed)
        if evaluation[0] < best[0]:
            selected, best = proposed, evaluation

    rng = np.random.default_rng(20261202)
    evaluated = accepted = 0
    for _ in range(trials):
        s = int(rng.integers(len(ids)))
        option = int(rng.choice(by_sat[s]))
        if option == selected[s]:
            continue
        proposed = selected.copy()
        occupants = np.flatnonzero(slot[selected] == slot[option])
        if len(occupants):
            other = int(occupants[0])
            replacement = lookup.get((other, int(slot[selected[s]])))
            if replacement is None:
                continue
            proposed[other] = replacement
        proposed[s] = option
        peak = float(normalized[:, proposed].sum(axis=1).max())
        if max(1., peak) > best[0][0]:
            continue
        evaluation = evaluate(proposed)
        evaluated += 1
        if evaluation[0] < best[0]:
            selected, best = proposed, evaluation
            accepted += 1

    solver_bound = getattr(result, 'mip_dual_bound', None)
    if solver_bound is not None and not np.isfinite(solver_bound):
        solver_bound = None
    bound = max(analytic_bound, solver_bound or 0)
    status = ('feasible' if best[1]['peak_hard_cap_ratio'] <= 1 else
              'infeasible_for_fixed_satellites' if bound > 1 + 1e-6 else 'undetermined')
    summary = dict(status=status, baseline=initial[1], selected=best[1],
                   gateway_changes=sum(gateway[a] != gateway[b] for a, b in zip(reference, selected)),
                   channel_changes=int((channels[reference] != channels[selected]).sum()),
                   nonfocus_baseline_satellites_retained=int((~mask).sum()),
                   solver=dict(status=int(result.status), message=result.message,
                               seconds_limit=seconds, candidate_options=len(links),
                               analytic_lower_bound=analytic_bound, mip_lower_bound=solver_bound,
                               incumbent=getattr(result, 'fun', None), lower_bound=bound),
                   local_search=dict(seed=20261202, proposals=trials, full_evaluations=evaluated,
                                     accepted=accepted),
                   freeze_manifest_sha256=sha(manifest))
    save_assignment(out, summary, links, selected, mask, best)
    print(status, best[1], flush=True)


def save_assignment(out, summary, links, selected, mask, best):
    out.mkdir(parents=True, exist_ok=False)
    dump(out / 'summary.json', summary)
    dump(out / 'focus_service.json', best[3])
    dump(out / 'links.json', [dict(links[a], is_focus=bool(mask[i]),
                                 in_linear=float(best[2]['in_linear'][i]),
                                 in_failed=bool(best[2]['failed'][i])) for i, a in enumerate(selected)])


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--seconds', type=float, default=45)
    parser.add_argument('--trials', type=int, default=100)
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output directory already exists')
    if args.seconds <= 0 or args.trials < 0:
        parser.error('Expected positive solve time and nonnegative trial count')
    run(args.output, args.seconds, args.trials)

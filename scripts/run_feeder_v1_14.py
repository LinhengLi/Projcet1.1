"""Build the V1.14 single-operator feeder replay from frozen V1.5 slots."""
import argparse
import gzip
import json
from collections import defaultdict

import numpy as np
from run_feeder_openloop_v1_5 import ROOT, K, db, finite_list, exact_ngso, epfd_windows, wgs84

ARCHIVE = ROOT / '可视化页面/v1_5/data'
OUTPUT = ROOT / '可视化页面/v1_14/feeder-data.js'
DEFAULT_RECEIVER = 'GSO-REF-SL-FCC-003'


def station_geometry(stations):
    ground, normals = {}, {}
    for station in stations:
        key = station['id']
        latitude, longitude = station['latitude'], station['longitude']
        ground[key] = wgs84.latlon(latitude, longitude, elevation_m=station['altitude_m']).itrs_xyz.m
        lat, lon = np.radians([latitude, longitude])
        normals[key] = np.array([np.cos(lat)*np.cos(lon), np.cos(lat)*np.sin(lon), np.sin(lat)])
    return ground, normals


def interference(links, positions, ground, normals, channels, model):
    # Off-channel entries contribute zero in V1.5. Evaluate every cochannel pair.
    ratio = np.zeros(len(links))
    noise = K * model['noise_k'] * model['bandwidth_hz']
    for channel in range(8):
        members = np.flatnonzero(channels == channel)
        if not members.size:
            continue
        power = exact_ngso([links[i] for i in members], positions, ground, normals,
                           channels[members], model['tx_half_width_deg'], model['rx_diameter_m'])
        np.fill_diagonal(power, 0)
        ratio[members] = power.sum(axis=1) / noise
    return ratio


def build(frame_count, receiver_id):
    config = json.loads((ARCHIVE/'config.json').read_text(encoding='utf-8'))
    stations = json.loads((ARCHIVE/'stations.json').read_text(encoding='utf-8'))
    gateways = [station for station in stations if station['constellation_id'] == 'starlink']
    receiver = next(station for station in stations if station['id'] == receiver_id and station['constellation_id'] == 'gso')
    ground, normals = station_geometry([*gateways, receiver])
    model = config['model']
    cutoff = 10**(model['threshold_db']/10)
    frames = []
    for frame in range(frame_count):
        with gzip.open(ARCHIVE/f'input_{frame:03d}.json.gz', 'rt', encoding='utf-8') as stream:
            slot = json.load(stream)
        # V1.5 only associates same-operator candidates, so OneWeb cannot affect Starlink selection.
        keep = [i for i, link in enumerate(slot['links']) if link['constellation_id'] == 'starlink']
        links = [slot['links'][i] for i in keep]
        channels = np.asarray(slot['channels'], dtype=int)[keep]
        protected = next(link for link in slot['protected_links'] if link['gateway_id'] == receiver_id)
        positions = {key: np.asarray(value) for key, value in slot['positions_ecef_m'].items()}
        groups = defaultdict(list)
        for index, link in enumerate(links):
            groups[link['gateway_id']].append(index)
        assert frame == slot['frame'] and protected['geometry_visible']
        assert all(link['elevation_deg'] >= 40 for link in links)
        assert len({link['satellite_id'] for link in links}) == len(links)

        baseline = interference(links, positions, ground, normals, channels, model)

        def metrics(assignment, ratio):
            assert all(len(set(assignment[indices])) == len(indices) <= 8 for indices in groups.values())
            result = epfd_windows(
                sources=[positions[link['satellite_id']] for link in links],
                targets=[ground[link['gateway_id']] for link in links],
                receivers=[ground[receiver_id]], boresights=[positions[protected['satellite_id']]],
                normals=[normals[receiver_id]], carrier_centers_hz=17.85e9 + 1e8*assignment,
                carrier_bandwidths_hz=model['bandwidth_hz'], tx_powers_w=10**(model['tx_dbw']/10),
                windows=model['windows'], diameters_m=model['diameters_m'],
                tx_half_width_deg=model['tx_half_width_deg'])
            epfd = result['epfd_w_m2_by_source'].sum(axis=-1)[:, 0, :]
            assert np.isfinite(epfd).all() and np.isfinite(ratio).all()
            failed = ratio > cutoff
            return dict(failed=int(failed.sum()), peak_in_db=finite_list(db(ratio.max())),
                        channels=np.bincount(assignment, minlength=8).tolist(),
                        failed_by_channel=np.bincount(assignment[failed], minlength=8).tolist(),
                        epfd=finite_list(db(epfd)))

        original = metrics(channels, baseline)
        frames.append(dict(timestamp=slot['timestamp'], active=len(links), gateways=len(groups),
                           baseline=original))
        if frame % 60 == 0 or frame == frame_count - 1:
            print(f'{frame+1}/{frame_count}', flush=True)

    return dict(step_seconds=config['step_seconds'], gateway_count=len(gateways),
                satellite_count=next(source['records'] for source in config['sources'] if source['system']=='starlink'),
                receiver=receiver, model=model, frames=frames)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--receiver', default=DEFAULT_RECEIVER)
    parser.add_argument('--frames', type=int, choices=range(1, 721), default=720, metavar='1–720')
    parser.add_argument('--out', type=type(OUTPUT), default=OUTPUT)
    args = parser.parse_args()
    data = build(args.frames, args.receiver)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.out.with_suffix('.tmp')
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(',', ':'))
    if args.out.suffix == '.js':
        payload = 'globalThis.feederReplay = ' + payload + ';\n'
    temporary.write_text(payload, encoding='utf-8')
    temporary.replace(args.out)

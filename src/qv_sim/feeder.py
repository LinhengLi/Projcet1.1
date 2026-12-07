"""Deterministic feeder baseline, rate mapping and linear EPFD repair."""
import numpy as np


def select_feeders(candidates, gateway_limit, channel_count):
    """Descending elevation edge greedy, with stable gateway/satellite ties."""
    if gateway_limit <= 0 or channel_count < gateway_limit:
        raise ValueError("Positive gateway limit no larger than channel count required")
    selected, satellites, counts = [], set(), {}
    for candidate in sorted(candidates, key=lambda c: (-c['elevation_deg'], c['gateway_id'], c['satellite_id'])):
        sid, gid = candidate['satellite_id'], candidate['gateway_id']
        count = counts.get(gid, 0)
        if sid in satellites or count >= gateway_limit:
            continue
        selected.append({**candidate, 'channel': count, 'constellation_id': 'starlink'})
        satellites.add(sid)
        counts[gid] = count + 1
    return selected


def feeder_rates(sinr, bandwidth_hz, model):
    """Map occupied-band SINR to a declared subset of AWGN MODCOD thresholds."""
    sinr = np.asarray(sinr, dtype=float)
    if np.any(~np.isfinite(sinr)) or np.any(sinr < 0) or bandwidth_hz <= 0:
        raise ValueError("Finite nonnegative SINR and positive bandwidth required")
    factor = 1 + model['rolloff']
    if factor < 1 or model['implementation_margin_db'] < 0:
        raise ValueError("Invalid rolloff or implementation margin")
    rates = np.zeros(sinr.shape)
    modes = np.full(sinr.shape, 'outage', dtype=object)
    # Es/(N0+I0) = SINR * B/Rs, using interference as additive white noise.
    esno_db = 10 * np.log10(np.maximum(sinr * factor, np.finfo(float).tiny))
    for mode in model['modes']:
        supported = esno_db >= mode['esno_db'] + model['implementation_margin_db']
        rate = bandwidth_hz / factor * mode['bits_per_symbol']
        better = supported & (rate > rates)
        rates[better] = rate
        modes[better] = mode['name']
    shannon = bandwidth_hz * np.log2(1 + sinr)
    return rates, modes, shannon


def conservative_epfd_limits(protection, diameters):
    """Pointwise minimum of every positive-p table node; stronger than CDF limits."""
    windows = protection['windows']
    limits = np.empty((len(diameters), len(windows)))
    for i, diameter in enumerate(diameters):
        for j, window in enumerate(windows):
            curve = next(c for c in protection['curves'] if c['diameter_m'] == diameter
                         and c['reference_bandwidth_hz'] == window['bandwidth_hz'])
            limit_db = min(n['limit_dbw_m2'] for n in curve['nodes'] if n['not_exceeded_percent'] > 0)
            limits[i, j] = 10 ** (limit_db / 10)
    return limits


def protect_epfd(contributions, limits):
    """Drop largest contributor at worst normalized condition, retaining order.

    contributions has axes [diameter, receiver, window, active transmitter].
    This baseline does not reassociate or retune channels during repair.
    """
    contributions = np.asarray(contributions, dtype=float)
    if contributions.ndim != 4 or np.any(~np.isfinite(contributions)) or np.any(contributions < 0):
        raise ValueError("Finite nonnegative four-dimensional EPFD contributions required")
    if limits.shape != (contributions.shape[0], contributions.shape[2]) or np.any(limits <= 0):
        raise ValueError("Invalid EPFD limits")
    active = np.ones(contributions.shape[-1], dtype=bool)
    removed = []
    scaled = contributions / limits[:, None, :, None]
    while np.any(active):
        totals = scaled[..., active].sum(axis=-1)
        worst = np.unravel_index(np.argmax(totals), totals.shape)
        if totals[worst] <= 1:
            break
        candidates = np.where(active, scaled[worst], -1)
        drop = int(np.argmax(candidates))
        active[drop] = False
        removed.append(drop)
    return active, removed


def allocate_static_carriers(links, channel_count, per_link_limit, total_power_w):
    """Equal round-robin bandwidth fixture; no demand or interference optimization.

    One gateway antenna tracks one link. Each gateway owns channel_count distinct
    channels. Satellite total power is shared across its assigned carriers and
    stays frozen during protection (unused power is not redistributed).
    """
    if (not isinstance(channel_count, int) or not isinstance(per_link_limit, int)
            or not 1 <= per_link_limit <= channel_count or not np.isfinite(total_power_w)
            or total_power_w <= 0):
        raise ValueError('Invalid carrier resources')
    if len({link['satellite_id'] for link in links}) != len(links):
        raise ValueError('One gateway link per satellite required')
    groups = {}
    for link in links:
        groups.setdefault(link['gateway_id'], []).append(link)
    carriers = []
    for gid in sorted(groups):
        members = groups[gid]
        if len(members) > channel_count:
            raise ValueError('Not enough gateway channels for first carrier')
        assignments = [[] for _ in members]
        channel = 0
        for _ in range(per_link_limit):
            for assigned in assignments:
                if channel < channel_count:
                    assigned.append(channel)
                    channel += 1
        for link, assigned in zip(members, assignments):
            for ch in assigned:
                carriers.append({**link, 'channel':ch, 'carrier_count':len(assigned),
                                 'tx_power_w':total_power_w/len(assigned)})
    return carriers


def protect_link_groups(contributions, limits, carriers):
    """Same conservative removal fixture, dropping a whole satellite gateway link.

    Aggregate all of a satellite's carriers before ranking contributions. Fixed
    carrier powers are retained after removal, avoiding hidden power increases.
    """
    ids = list(dict.fromkeys(c['satellite_id'] for c in carriers))
    groups = np.stack([contributions[..., [c['satellite_id']==sid for c in carriers]].sum(axis=-1)
                       for sid in ids], axis=-1) if ids else contributions
    active, removed = protect_epfd(groups, limits)
    kept = {sid for sid, flag in zip(ids, active) if flag}
    return np.array([c['satellite_id'] in kept for c in carriers], dtype=bool), [ids[i] for i in removed]

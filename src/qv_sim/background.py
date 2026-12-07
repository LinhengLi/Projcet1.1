"""Deterministic single-carrier background fixture and residual-resource baselines."""
from collections import defaultdict


def background_plan(candidates,excluded,per_gateway,power_w):
    by=defaultdict(list)
    for c in candidates:
        if c['satellite_id'] not in excluded:by[c['gateway_id']].append(c)
    for gid in by:by[gid].sort(key=lambda c:(-c['elevation_deg'],c['satellite_id']))
    selected=[];used=set()
    for channel in range(per_gateway):
        for gid in sorted(by):
            choice=next((c for c in by[gid] if c['satellite_id'] not in used),None)
            if choice:
                used.add(choice['satellite_id']);selected.append({'satellite_id':choice['satellite_id'],'gateway_id':gid,'channel':channel,'tx_power_w':power_w})
    return selected


def focus_plan(obs,policy,resources,background,cap=4):
    queues=dict(obs.arrived_queue_bits);previous={s:g for s,g,ch,p in obs.own_previous_plan}
    edges=[c for c in obs.candidates if queues.get(c[0],0)>0]
    if policy=='demand_greedy':edges.sort(key=lambda c:(-queues[c[0]],-c[2],c[1],c[0]))
    elif policy in ('sticky','elevation'):edges.sort(key=lambda c:(policy=='sticky' and previous.get(c[0])!=c[1],-c[2],c[1],c[0]))
    else:raise ValueError('Unknown baseline')
    busy={(c['gateway_id'],c['channel']) for c in background};counts=defaultdict(int)
    for c in background:counts[c['gateway_id']]+=1
    selected=[];used={c['satellite_id'] for c in background}
    for sid,gid,el,distance in edges:
        free=[ch for ch in range(resources['subchannels']) if (gid,ch) not in busy]
        if sid in used or not free or counts[gid]>=resources['max_active_links_per_gateway']:continue
        selected.append((sid,gid));used.add(sid);counts[gid]+=1
        # Demand greedy fills immediately; other methods reserve one then round-robin.
        channels=free[:cap] if policy=='demand_greedy' else free[:1]
        for ch in channels:busy.add((gid,ch))
        selected[-1]=(sid,gid,channels)
    if policy!='demand_greedy':
        for _ in range(1,cap):
            for sid,gid,channels in selected:
                free=[ch for ch in range(resources['subchannels']) if (gid,ch) not in busy]
                if free:channels.append(free[0]);busy.add((gid,free[0]))
    power=10**(resources['tx_power_per_active_satellite_dbw']/10)
    return [{'satellite_id':sid,'gateway_id':gid,'channel':ch,'tx_power_w':power/len(channels)} for sid,gid,channels in selected for ch in channels]


def exact_rectangular_matrix(links,satellites,grounds,normals,frequency_hz,tx_half_width_deg,rx_diameter_m,**kwargs):
    """Existing exact rectangular kernel, zero off-channel entries unused by SINR.

    No screening/omission. All horizon-visible cochannel sources included.
    Fixed12dBW reference columns are scaled by FramePhysics to actual powers.
    """
    from app.services.feeder_fast_interference import compute
    assert kwargs.get('tx_dbw',12)==12 and kwargs.get('tx_reference_frequency_hz',18.2e9)==18.2e9
    ch=[c['channel'] for c in links]
    result=compute([satellites[c['satellite_id']] for c in links],[grounds[c['gateway_id']] for c in links],
                   [grounds[c['gateway_id']] for c in links],[satellites[c['satellite_id']] for c in links],
                   [normals[c['gateway_id']] for c in links],frequency_hz,ch,ch,[rx_diameter_m]*len(links),tx_half_width_deg,omission_budget_w=0)
    return {'received_power_w':result['power_w']}

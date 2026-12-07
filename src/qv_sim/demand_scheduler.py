"""Arrived-demand baseline; no future arrivals or candidate search."""
from qv_sim.execution import propose_reference


def demand_greedy(obs, resources, cap):
    """Largest arrived queue first, highest available elevation, fill up to cap."""
    queues=dict(obs.arrived_queue_bits)
    edges={sid:[] for sid,q in queues.items() if q>1e-7}
    for sid,gid,el,distance in obs.candidates:
        if sid in edges:edges[sid].append((gid,el))
    used={};links={};plan=[]
    power=10**(resources['tx_power_per_active_satellite_dbw']/10)
    for sid in sorted(edges,key=lambda s:(-queues[s],s)):
        for gid,el in sorted(edges[sid],key=lambda e:(-e[1],e[0])):
            free=[c for c in range(resources['subchannels']) if (gid,c) not in used]
            if not free or links.get(gid,0)>=resources['max_active_links_per_gateway']:continue
            channels=free[:cap];links[gid]=links.get(gid,0)+1
            for ch in channels:
                used[(gid,ch)]=sid
                plan.append({'satellite_id':sid,'gateway_id':gid,'channel':ch,'tx_power_w':power/len(channels)})
            break
    return plan



def propose_baseline(obs,policy,resources,cap):
    if policy in ('elevation','sticky'):
        return propose_reference(obs,policy,resources,cap)
    if policy=='demand_greedy':
        return demand_greedy(obs,resources,cap)
    raise ValueError('Unknown baseline')

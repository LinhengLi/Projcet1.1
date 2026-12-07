"""Offline feasibility and protection observability, not an online scheduler."""
import numpy as np


def service_accounting(demand, capacity, optimistic_capacity, duration):
    """Separate local ceiling loss from unused opportunities in a fixed fixture."""
    if duration <= 0:
        raise ValueError('Positive duration required')
    delivered = upper = total = overloaded = 0.
    for sid, bits in demand.items():
        rate, ceiling = capacity.get(sid,0.), optimistic_capacity.get(sid,0.)
        if not all(np.isfinite(x) and x>=0 for x in (bits,rate,ceiling)) or rate>ceiling+1e-6:
            raise ValueError('Invalid demand, capacity or ceiling')
        total += bits
        delivered += min(bits,rate*duration)
        upper += min(bits,ceiling*duration)
        if bits>rate*duration:overloaded+=bits
    return {'demand_bits':total,'delivered_bits':delivered,'ceiling_delivered_bits':upper,
            'local_ceiling_deficit_bits':total-upper,'fixture_to_ceiling_gap_bits':upper-delivered,
            'overloaded_satellites_demand_bits':overloaded}


def audited_protection(contributions, limits, carriers):
    """Trace the existing whole-link conservative repair without changing it."""
    values=np.asarray(contributions,dtype=float)
    if values.ndim!=4 or values.shape[-1]!=len(carriers) or np.any(~np.isfinite(values)) or np.any(values<0):
        raise ValueError('Invalid contributions')
    if limits.shape!=(values.shape[0],values.shape[2]) or np.any(~np.isfinite(limits)) or np.any(limits<=0):
        raise ValueError('Invalid envelope')
    ids=list(dict.fromkeys(c['satellite_id'] for c in carriers))
    grouped=np.stack([values[..., [c['satellite_id']==sid for c in carriers]].sum(axis=-1) for sid in ids],axis=-1) if ids else values
    active=np.ones(len(ids),bool)
    steps=[]
    while active.any():
        before=grouped[...,active].sum(axis=-1)
        ratios=before/limits[:,None,:]
        worst=np.unravel_index(np.argmax(ratios),ratios.shape)
        if ratios[worst]<=1:break
        drop=int(np.argmax(np.where(active,grouped[worst],-1)))
        active[drop]=False
        after=grouped[...,active].sum(axis=-1)
        steps.append({'satellite_id':ids[drop],'diameter_index':int(worst[0]),'receiver_index':int(worst[1]),
                      'window_index':int(worst[2]),'limit_w_m2':float(limits[worst[0],worst[2]]),
                      'trigger_before_w_m2':float(before[worst]),'dropped_contribution_w_m2':float(grouped[worst][drop]),
                      'trigger_after_w_m2':float(after[worst]),'worst_ratio_before':float(ratios[worst]),
                      'worst_ratio_after':float(np.max(after/limits[:,None,:]))})
    kept={sid for sid,flag in zip(ids,active) if flag}
    return np.array([c['satellite_id'] in kept for c in carriers],bool),steps

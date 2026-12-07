"""Causal observation and action lifecycle fixtures for an online experiment harness."""
from collections import deque
from dataclasses import dataclass
import math

import numpy as np


@dataclass(frozen=True)
class Observation:
    time_s: float
    arrived_queue_bits: tuple
    candidates: tuple
    own_previous_plan: tuple
    telemetry_time_s: float
    telemetry_active_satellites: tuple
    telemetry_allocations: tuple
    knowledge_model: str = 'centralized simulation broker; no onboard communication protocol'


class TelemetryHistory:
    def __init__(self):self.events=deque()

    def record(self,time_s,active_satellites,allocations):
        if self.events and time_s<self.events[-1][0]-1e-10:raise ValueError('History must be chronological')
        self.events.append((float(time_s),tuple(active_satellites),tuple(tuple(c) for c in allocations)))
        while len(self.events)>1 and self.events[1][0]<time_s-30:self.events.popleft()

    def observe(self,now_s,delay_s):
        if delay_s<0:raise ValueError('Negative telemetry delay')
        eligible=[e for e in self.events if e[0]<=now_s-delay_s+1e-10]
        if eligible:return eligible[-1]
        if now_s==0:return (0.,(),())
        return (-1e30,(),())


def plan_signature(plan):
    result={}
    for c in plan:
        result.setdefault(c['satellite_id'],[]).append((c['gateway_id'],int(c['channel']),float(c['tx_power_w'])))
    return {sid:tuple(sorted(items)) for sid,items in result.items()}


def propose_reference(observation,policy,resources,channel_cap):
    """Pure reference rules see only the supplied arrived-state observation."""
    from qv_sim.feeder import allocate_static_carriers
    if policy not in ('elevation','sticky'):raise ValueError('Unknown reference policy')
    loaded={sid for sid,bits in observation.arrived_queue_bits if bits>1e-7}
    previous={sid:gid for sid,gid,ch,p in observation.own_previous_plan}
    candidates=[dict(zip(('satellite_id','gateway_id','elevation_deg','range_m'),c)) for c in observation.candidates if c[0] in loaded]
    candidates.sort(key=lambda c:((policy=='sticky' and previous.get(c['satellite_id'])!=c['gateway_id']),
                                 -c['elevation_deg'],c['gateway_id'],c['satellite_id']))
    selected=[];satellites=set();counts={}
    for c in candidates:
        sid,gid=c['satellite_id'],c['gateway_id']
        if sid in satellites or counts.get(gid,0)>=resources['max_active_links_per_gateway']:continue
        selected.append(c);satellites.add(sid);counts[gid]=counts.get(gid,0)+1
    return allocate_static_carriers(selected,resources['subchannels'],channel_cap,10**(resources['tx_power_per_active_satellite_dbw']/10))


def execute_frame(arrivals,duration,n,old_plan,new_plan,release_s,switch_s,physical,sids):
    """Execute one accepted/fallback action, preserving old until release.

    Queue exists only within the inherited frame. physical(plan,active_sid_set)
    returns rates in the given sids order plus metrics and a state key.
    """
    if not 0<=release_s<=duration or switch_s<0:raise ValueError('Invalid actuation times')
    old=plan_signature(old_plan);new=plan_signature(new_plan)
    changed={sid for sid in set(old)|set(new) if old.get(sid)!=new.get(sid)}
    ready=release_s+switch_s
    edges={0.,float(duration),float(release_s)}
    if ready<duration:edges.add(float(ready))
    batches={}
    for t,bits in arrivals:
        bits=np.asarray(bits,float)
        if not 0<=t<duration or bits.shape!=(n,) or np.any(bits<0) or np.any(~np.isfinite(bits)) or t in batches:raise ValueError('Invalid arrivals')
        batches[float(t)]=bits;edges.add(float(t))
    edges=sorted(edges);queue=np.zeros(n);total=np.zeros(n);delivered=np.zeros(n);segments=[]
    on=np.zeros(n);transition=np.zeros(n);t=0.;next_batch=0.;index={s:i for i,s in enumerate(sids)}
    while t<duration-1e-12:
        if t in batches:
            batch=batches.pop(t);queue+=batch;total+=batch;next_batch=float(batch.sum())
        # Snap to declared edges to keep exact batch availability after completion events.
        future=[e for e in edges if e>t+1e-12];end=future[0] if future else duration
        if t<release_s-1e-12:plan=old_plan;phase='old'
        elif t<ready-1e-12:
            plan=[c for c in new_plan if c['satellite_id'] not in changed];phase='switch'
        else:plan=new_plan;phase='new'
        active={sid for sid,q in zip(sids,queue) if q>1e-7}
        state=physical(plan,active);rates=np.asarray(state['rates'],float)
        if rates.shape!=(n,) or np.any(~np.isfinite(rates)) or np.any(rates<0):raise ValueError('Invalid service rates')
        if any(rates[i]>0 and sids[i] not in active for i in range(n)):raise RuntimeError('Service without arrived data')
        work=(queue>1e-7)&(rates>0);dt=end-t
        if work.any():dt=min(dt,float(np.min(queue[work]/rates[work])))
        if dt<=0:raise RuntimeError('No execution progress')
        before=float(queue.sum());served=np.minimum(queue,rates*dt);queue=np.maximum(queue-served,0);delivered+=served
        for sid in state['active_satellites']:on[index[sid]]+=dt
        if phase=='switch':
            for sid in changed:
                if sid in index and sid in new:transition[index[sid]]+=dt
        segments.append({'start_s':t,'end_s':t+dt,'duration_s':dt,'phase':phase,'arrived_bits':next_batch,
                         'queue_before_bits':before,'delivered_bits':float(served.sum()),'queue_after_bits':float(queue.sum()),'physical':state})
        next_batch=0.;t+=dt
        for e in edges:
            if abs(t-e)<=1e-12:t=e;break
    if batches:raise RuntimeError('Unprocessed batches')
    np.testing.assert_allclose(total,delivered+queue,rtol=1e-12,atol=.01)
    return {'arrival_bits':total,'delivered_bits':delivered,'expired_bits':queue,'on_seconds':on,
            'switch_seconds':transition,'segments':segments,'changed_satellites':sorted(changed),'committed_plan':new_plan}

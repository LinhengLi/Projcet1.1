"""Causal batch-arrival, finish-and-stop activity fixture; no resource optimizer."""
import numpy as np


def simulate_interval(arrivals, duration, eligible, rate_for_active, continuous=False):
    """Drain queues between known arrival events; return every constant-state segment.

    Arrival tuples contain (time_offset_s, bit_vector). Only the current batch is
    injected. Rates may change after a satellite finishes. No cross-period queue,
    carrier reassignment, power redistribution or protected-link readmission.
    """
    eligible=np.asarray(eligible,dtype=bool)
    n=len(eligible)
    if not np.isfinite(duration) or duration<=0:raise ValueError('Invalid interval')
    events=[];previous=-1.
    for time,bits in arrivals:
        bits=np.asarray(bits,float)
        if (not np.isfinite(time) or not 0<=time<duration or time<=previous
                or bits.shape!=(n,) or np.any(~np.isfinite(bits)) or np.any(bits<0)):
            raise ValueError('Invalid arrival events')
        events.append((float(time),bits));previous=time
    queue=np.zeros(n);delivered=np.zeros(n);total=np.zeros(n);segments=[]
    t=0.;event_index=0;pending_batch=0.
    # Absolute tolerances only handle floating point residue, not queue admission.
    while t<duration-1e-12:
        if event_index<len(events) and abs(events[event_index][0]-t)<=1e-12:
            batch=events[event_index][1];queue+=batch;total+=batch
            pending_batch+=float(batch.sum());event_index+=1
        end=events[event_index][0] if event_index<len(events) else duration
        active=eligible.copy() if continuous else eligible&(queue>1e-7)
        rates=np.asarray(rate_for_active(active),float)
        if rates.shape!=(n,) or np.any(~np.isfinite(rates)) or np.any(rates<0) or np.any(rates[~active]!=0):
            raise ValueError('Invalid physical service rates')
        work=(queue>1e-7)&(rates>0)
        dt=end-t
        if not continuous and work.any():dt=min(dt,float(np.min(queue[work]/rates[work])))
        if dt<=0:raise RuntimeError('Activity event made no progress')
        before=float(queue.sum());served=np.minimum(queue,rates*dt)
        queue=np.maximum(queue-served,0);delivered+=served
        segments.append({'start_s':float(t),'end_s':float(t+dt),'duration_s':float(dt),
                         'active':active.copy(),'arrived_bits':pending_batch,'queue_before_bits':before,
                         'delivered_bits':float(served.sum()),'queue_after_bits':float(queue.sum())})
        pending_batch=0.;t+=dt
    if event_index!=len(events):raise RuntimeError('Unprocessed arrivals')
    np.testing.assert_allclose(total,delivered+queue,rtol=1e-12,atol=.001)
    return {'arrival_bits':total,'delivered_bits':delivered,'unmet_bits':queue,'segments':segments}

"""Modular static-reference snapshot: interference, focus-only capacity and service."""
import numpy as np
from qv_sim.feeder import feeder_rates


def ngso_interference(power_w,channels,noise_w,threshold_db=-12.2):
    p=np.asarray(power_w,float);ch=np.asarray(channels,int)
    if p.shape!=(len(ch),len(ch)) or noise_w<=0 or np.any(~np.isfinite(p)) or np.any(p<0):raise ValueError('Invalid received powers')
    cochannel=ch[:,None]==ch[None,:];np.fill_diagonal(cochannel,False)
    interference=(p*cochannel).sum(axis=1);ratio=interference/noise_w
    return {'interference_w':interference,'in_linear':ratio,'failed':ratio>10**(threshold_db/10)}


def focus_capacity(power_w,interference_w,noise_w,focus_indices,bandwidth_hz,rate_model):
    """No capacity mapping performed for any non-focus receiver."""
    ix=np.asarray(focus_indices,int)
    sinr=np.diag(power_w)[ix]/(np.asarray(interference_w)[ix]+noise_w)
    rates,modes,_=feeder_rates(sinr,bandwidth_hz,rate_model)
    return sinr,rates,modes


def serve_arrived_batches(batches,rates_bps,duration):
    """Frozen reference-set interference; no capacity can serve before batch arrival."""
    rates=np.asarray(rates_bps,float);queue=np.zeros(len(rates));arrived=queue.copy();delivered=queue.copy();segments=[]
    if duration<=0 or np.any(rates<0):raise ValueError('Invalid service parameters')
    previous=-1
    for i,(t,bits) in enumerate(batches):
        if not previous<t<duration or t<0:raise ValueError('Nonchronological batches')
        bits=np.asarray(bits,float)
        if bits.shape!=rates.shape or np.any(bits<0):raise ValueError('Invalid batch')
        previous=t;queue+=bits;arrived+=bits;end=batches[i+1][0] if i+1<len(batches) else duration
        x=np.minimum(queue,rates*(end-t));queue-=x;delivered+=x
        segments.append({'start_s':t,'end_s':end,'arrival_bits':float(bits.sum()),'delivered_bits':float(x.sum()),'queue_after_bits':float(queue.sum())})
    np.testing.assert_allclose(arrived,delivered+queue,rtol=1e-12,atol=.01)
    return {'arrival_bits':arrived,'delivered_bits':delivered,'expired_bits':queue,'segments':segments}

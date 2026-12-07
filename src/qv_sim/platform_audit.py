"""Reference-scenario audit diagnostics, not a resource decision policy."""
import numpy as np


def receiver_loss_rates(signal,interference,noise,loss_db,bandwidth,model):
    """Common gateway receive attenuation; never a transmitter-power change."""
    from qv_sim.feeder import feeder_rates
    signal,interference,noise=np.broadcast_arrays(np.asarray(signal,float),np.asarray(interference,float),np.asarray(noise,float))
    if (not np.isfinite(loss_db) or loss_db<0 or np.any(~np.isfinite(signal)) or np.any(signal<=0)
            or np.any(~np.isfinite(interference)) or np.any(interference<0) or np.any(~np.isfinite(noise)) or np.any(noise<=0)):
        raise ValueError('Invalid received powers or diagnostic loss')
    factor=10**(-loss_db/10)
    sinr=factor*signal/(noise+factor*interference)
    return sinr,feeder_rates(sinr,bandwidth,model)


def target_mode_receive_loss_headroom(signal,interference,noise,threshold):
    """Extra common receive attenuation to the target SINR boundary, in dB.

    Already below target -> zero. Returned headroom is a model diagnostic, not
    a measured fade margin or an allowance to retune the main scene.
    """
    signal,interference,noise=np.broadcast_arrays(np.asarray(signal,float),np.asarray(interference,float),np.asarray(noise,float))
    if (not np.isfinite(threshold) or threshold<=0 or np.any(signal<=0) or np.any(interference<0)
            or np.any(noise<=0) or not all(np.isfinite(x).all() for x in (signal,interference,noise))):
        raise ValueError('Invalid headroom inputs')
    denominator=signal-threshold*interference
    supported=signal/(noise+interference)>=threshold
    attenuation=np.divide(threshold*noise,denominator,out=np.ones_like(signal),where=denominator>0)
    return np.where(supported,-10*np.log10(np.minimum(1.,np.maximum(attenuation,np.finfo(float).tiny))),0.)

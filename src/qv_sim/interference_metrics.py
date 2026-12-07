"""NGSO cochannel interference-management metric; separate from SINR outage."""
import numpy as np


def feeder_in_metrics(cross_power_w,active,noise_w,background,threshold_db=-12.2):
    cross=np.asarray(cross_power_w,float);active=np.asarray(active,bool);bg=np.asarray(background,bool)
    if cross.shape!=(len(active),len(active)) or bg.shape!=active.shape or noise_w<=0:raise ValueError('Invalid I/N metric inputs')
    if np.any(cross<0) or np.any(~np.isfinite(cross)) or np.any(np.diag(cross)!=0):raise ValueError('Cross power must exclude desired diagonal')
    ratio=(cross@active)/noise_w
    failed=active&(ratio>10**(threshold_db/10))
    result={}
    for name,mask in [('all',active),('background',active&bg),('focus',active&~bg)]:
        count=int(mask.sum());fail=int((failed&mask).sum())
        peak=float(ratio[mask].max()) if count else None
        result[name]={'active_carriers':count,'failed_carriers':fail,'failure_rate':fail/count if count else None,
                      'peak_in_linear':peak,'peak_in_db':10*float(np.log10(peak)) if peak and peak>0 else None}
    return result

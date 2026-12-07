"""Calibrate fixed regional demand multipliers using frozen HEA geometry."""
import json
from collections import defaultdict
from dataclasses import replace
from datetime import datetime,timedelta
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from run_feeder_openloop_v1_5 import Scene,ROOT,wgs84
from run_traffic_v1_6 import load_inputs
from qv_sim.traffic import demand_bits

config,_,cells,profiles,events=load_inputs(ROOT/'experiments/traffic_v1_6_grid/config.json')
scene=Scene()
offset=scene.epoch-datetime.fromisoformat(config['start_utc'].replace('Z','+00:00'))
events=[replace(e,start=e.start+offset) for e in events]
areas=sorted({c.study_area_id for c in cells})
ground=np.array([wgs84.latlon(c.latitude_deg,c.longitude_deg).itrs_xyz.m for c in cells])
normal=ground/np.linalg.norm(ground,axis=1)[:,None]
rows=[]
for frame in range(720):
 when=scene.epoch+timedelta(seconds=frame*10)
 ecef,eligible,_=scene.propagate(when)
 js=np.flatnonzero(eligible&(scene.ops=='starlink'))
 delta=ecef[js][None,:,:]-ground[:,None,:]
 elevation=np.einsum('csk,ck->cs',delta,normal)/np.linalg.norm(delta,axis=2)
 choices=np.argmax(elevation,axis=1)
 aggregate=defaultdict(lambda:[0.,0.])
 for ci,c in enumerate(cells):
  if elevation[ci,choices[ci]]<np.sin(np.radians(25)):continue
  base,burst=demand_bits(c,profiles[c.profile_id],events,when,when+timedelta(seconds=10))
  value=aggregate[(c.study_area_id,str(scene.ids[js[choices[ci]]]))]
  value[0]+=base/1e10;value[1]+=burst/1e10
 rows.append([dict(area=a,sid=s,base=v[0],burst=v[1]) for (a,s),v in aggregate.items()])
 if frame%120==0:print(frame,flush=True)
parameters={}
for area in areas:
 quiet=[max(r['base'] for r in row if r['area']==area) for row in rows if not any(r['burst']>0 and r['area']==area for r in row)]
 scale=.65/float(np.median(quiet))
 eventsamples=[r for row in rows for r in row if r['area']==area and r['burst']>0]
 if eventsamples:
  # Choose one fixed regional burst multiplier by the median peak during its event.
  def typical(gain):
   peaks=[max(r['base']*scale+r['burst']*gain for r in row if r['area']==area) for row in rows if any(r['area']==area and r['burst']>0 for r in row)]
   return float(np.median(peaks))
  target=1.5 if area=='CA_example' else 1.75
  lo,hi=0.,1000.
  for _ in range(50):
   mid=(lo+hi)/2
   if typical(mid)<target:lo=mid
   else:hi=mid
  gain=(lo+hi)/2
 else:gain=1.
 parameters[area]=dict(base_multiplier=scale,burst_multiplier=gain)
print(json.dumps(parameters))
out=ROOT/'experiments/traffic_v1_15'
out.mkdir(exist_ok=True)
(out/'demand_parameters.json').write_text(json.dumps(dict(target_normal_dominant_gbps=.65,target_burst_dominant_gbps={'CA_example':1.5,'TX_example':1.75},
 definition='Each region dominant HEA satellite per slot; median of non-event/event slots. Fixed regional generation multipliers, no per-satellite shaping.',
 regions=parameters),indent=2),encoding='utf-8')
(ROOT/'results/traffic_v1_15_calibration.json').write_text(json.dumps(rows,separators=(',',':')),encoding='utf-8')

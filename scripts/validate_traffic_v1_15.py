"""Validate generated traffic caps, conservation and observed load distributions."""
import json
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
data=json.loads((ROOT/'可视化页面/v1_15/traffic-data.js').read_text(encoding='utf-8').split(' = ',1)[1].rstrip(';'))
assert 'demand_parameters' in data,'Rebuild calibrated demand first'
frames=data['frames']
assert len(frames)==720 and data['satellite_uplink_cap_gbps']==5
report={'regions':{},'frames':len(frames)}
for index,region in enumerate(data['regions']):
 quiet=[];dominant=[];burst=[]
 for frame in frames:
  values=[s['demand_gbps'] for s in frame['satellites'] if index in s['areas']]
  if region['id'] in frame['burst_areas']:burst.append(max(values))
  else:quiet.extend(values);dominant.append(max(values))
 report['regions'][region['id']]=dict(
  normal_all_active_median_gbps=float(np.median(quiet)),
  normal_dominant_p10_p50_p90_gbps=np.percentile(dominant,[10,50,90]).tolist(),
  burst_dominant_p10_p50_p90_max_gbps=np.percentile(burst,[10,50,90,100]).tolist() if burst else None)
 assert .3<=np.median(quiet)<=1.
assert len(data['cells'])==64
for frame in frames:
 assert len(frame['cell_demand_mbps'])==64 and len(frame['cell_burst_mbps'])==64
 for i,region in enumerate(data['regions']):
  indices=[j for j,c in enumerate(data['cells']) if c['area']==region['id']]
  assert len(indices)==16
  assert abs(sum(frame['cell_demand_mbps'][j] for j in indices)/1000-frame['offered'][i])<1e-9
 assert all(0<=b<=d+1e-9 for b,d in zip(frame['cell_burst_mbps'],frame['cell_demand_mbps']))
 offered=np.array(frame['offered']);admitted=np.array(frame['admitted']);delivered=np.array(frame['delivered'])
 assert np.all(delivered<=admitted+1e-8) and np.all(admitted<=offered+1e-8)
 assert abs(admitted.sum()-sum(s['demand_gbps'] for s in frame['satellites']))<1e-7
 assert abs(delivered.sum()-sum(s['delivered_gbps'] for s in frame['satellites']))<1e-7
 assert all(0<s['demand_gbps']<=5+1e-9 and s['delivered_gbps']<=s['capacity_gbps']+1e-9 for s in frame['satellites'])
report['weighted_satisfaction']=sum(sum(f['delivered']) for f in frames)/sum(sum(f['offered']) for f in frames)
report['mean_offered_gbps']=float(np.mean([sum(f['offered']) for f in frames]))
report['mean_delivered_gbps']=float(np.mean([sum(f['delivered']) for f in frames]))
report['maximum_satellite_load_gbps']=max(s['demand_gbps'] for f in frames for s in f['satellites'])
report['status']='passed'
(ROOT/'experiments/traffic_v1_15/load_validation.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
print(json.dumps(report,indent=2))

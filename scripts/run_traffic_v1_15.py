"""Independent V1.15 four-area traffic model over V1.14 reference geometry."""
import csv
import gzip
import json
import sys
from collections import defaultdict
from dataclasses import replace
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from run_feeder_openloop_v1_5 import Scene, ROOT, exact_ngso, K, wgs84
from run_traffic_v1_6 import load_inputs
from qv_sim.traffic import demand_bits
from qv_sim.feeder import feeder_rates

OUT=ROOT/'可视化页面/v1_15'
ARCHIVE=ROOT/'可视化页面/v1_5/data'


def cell_rates(cells, profiles, events, when, parameters):
    generated=[demand_bits(c,profiles[c.profile_id],events,when,when+timedelta(seconds=10)) for c in cells]
    base=np.array([values[0]*parameters['regions'][c.study_area_id]['base_multiplier']/10 for c,values in zip(cells,generated)])
    burst=np.array([values[1]*parameters['regions'][c.study_area_id]['burst_multiplier']/10 for c,values in zip(cells,generated)])
    return base,burst


def cell_metadata(cells):
    return [dict(id=c.region_id,area=c.study_area_id,west=c.west_deg,east=c.east_deg,
                 south=c.south_deg,north=c.north_deg,population=c.population) for c in cells]


def build():
    OUT.mkdir(exist_ok=True)
    config,paths,cells,profiles,events=load_inputs(ROOT/'experiments/traffic_v1_6_grid/config.json')
    demand_parameters=json.loads((ROOT/'experiments/traffic_v1_15/demand_parameters.json').read_text(encoding='utf-8'))
    physics=json.loads((ARCHIVE/'config.json').read_text(encoding='utf-8'))['model']
    rates=json.loads((ROOT/'experiments/feeder_v1_8/config.json').read_text(encoding='utf-8'))['rate_model']
    scene=Scene()
    original_start=datetime.fromisoformat(config['start_utc'].replace('Z','+00:00'))
    offset=scene.epoch-original_start
    events=[replace(event,start=event.start+offset) for event in events]
    areas=sorted(set(cell.study_area_id for cell in cells))
    names={'CA_example':'加利福尼亚','TX_example':'得克萨斯','FR_example':'法国','JP_example':'日本'}
    regions=[]
    for area in areas:
        members=[cell for cell in cells if cell.study_area_id==area]
        regions.append(dict(id=area,name=names.get(area,area),lat=float(np.mean([c.latitude_deg for c in members])),lon=float(np.mean([c.longitude_deg for c in members])),
                            west=min(c.west_deg for c in members),east=max(c.east_deg for c in members),south=min(c.south_deg for c in members),north=max(c.north_deg for c in members)))
    cell_area=np.array([areas.index(c.study_area_id) for c in cells])
    ground=np.array([wgs84.latlon(c.latitude_deg,c.longitude_deg).itrs_xyz.m for c in cells])
    normal=ground/np.linalg.norm(ground,axis=1)[:,None]
    frames=[]
    for frame in range(720):
        when=scene.epoch+timedelta(seconds=10*frame)
        ecef,eligible,_=scene.propagate(when)
        candidates=np.flatnonzero(eligible & (scene.ops=='starlink'))
        delta=ecef[candidates][None,:,:]-ground[:,None,:]
        elevation=np.degrees(np.arcsin(np.clip(np.einsum('csk,ck->cs',delta,normal)/np.linalg.norm(delta,axis=2),-1,1)))
        base,burst=cell_rates(cells,profiles,events,when,demand_parameters)
        demand=base+burst
        burst_areas=[area for area in areas if any(value>0 and c.study_area_id==area for c,value in zip(cells,burst))]
        allocations=defaultdict(lambda:np.zeros(4))
        cell_admitted=np.zeros(len(cells))
        for ci in range(len(cells)):
            remaining=demand[ci]
            # Fixed cell order gives deterministic sharing of a saturated satellite.
            for candidate in np.argsort(-elevation[ci],kind='stable'):
                if elevation[ci,candidate]<25 or remaining<=.001:
                    break
                sid=str(scene.ids[candidates[candidate]])
                free=max(0,5e9-allocations[sid].sum())
                take=min(remaining,free)
                if take>0:
                    allocations[sid][cell_area[ci]]+=take
                    cell_admitted[ci]+=take
                    remaining-=take
        with gzip.open(ARCHIVE/f'input_{frame:03d}.json.gz','rt',encoding='utf-8') as stream:
            slot=json.load(stream)
        keep=[i for i,l in enumerate(slot['links']) if l['constellation_id']=='starlink']
        links=[slot['links'][i] for i in keep]
        channels=np.asarray(slot['channels'])[keep]
        positions={sid:np.asarray(p) for sid,p in slot['positions_ecef_m'].items()}
        capacities={}
        noise=K*398*1e8
        for channel in range(8):
            ix=np.flatnonzero(channels==channel)
            group=[links[i] for i in ix]
            power=exact_ngso(group,positions,scene.ground,scene.normal,channels[ix],physics['tx_half_width_deg'],physics['rx_diameter_m'])
            signal=np.diag(power).copy()
            np.fill_diagonal(power,0)
            sinr=signal/(noise+power.sum(axis=1))
            values,_,_=feeder_rates(sinr,1e8,rates)
            capacities.update({l['satellite_id']:float(value) for l,value in zip(group,values)})
        offered=np.bincount(cell_area,weights=demand,minlength=4)
        admitted=np.zeros(4);delivered=np.zeros(4);capacity=np.zeros(4);satellites=[]
        for sid,traffic in allocations.items():
            total=float(traffic.sum())
            if not total:continue
            cap=capacities.get(sid,0)
            served=min(total,cap)
            admitted+=traffic
            delivered+=traffic*served/total
            capacity+=traffic*cap/total
            satellites.append(dict(id=sid,position=(ecef[scene.index[sid]]/6378137).round(6).tolist(),
                                   demand_gbps=total/1e9,capacity_gbps=cap/1e9,delivered_gbps=served/1e9,areas=np.flatnonzero(traffic).tolist()))
            assert total<=5e9+.001
        assert np.all(delivered<=admitted+.01) and np.all(admitted<=offered+.01)
        frames.append(dict(timestamp=slot['timestamp'],offered=(offered/1e9).tolist(),admitted=(admitted/1e9).tolist(),
                           delivered=(delivered/1e9).tolist(),capacity=(capacity/1e9).tolist(),satellites=satellites,
                           cell_demand_mbps=(demand/1e6).tolist(),cell_burst_mbps=(burst/1e6).tolist(),
                           burst_areas=burst_areas,active_links=len(links),access_unserved_gbps=float((offered-admitted).sum()/1e9),
                           feeder_unserved_gbps=float((admitted-delivered).sum()/1e9)))
        if frame%60==0:print(frame,flush=True)
    output=dict(cells=cell_metadata(cells),demand_parameters=demand_parameters,regions=regions,frames=frames,step_seconds=10,cell_count=len(cells),satellite_uplink_cap_gbps=5,
                assumptions=['区域正常业务与突发幅度分别采用固定生成倍率，正常典型负载约0.3–1.0Gbps，突发约1.5–2.0Gbps，保留轻载与自然波动。',
                             '小区固定编号顺序分配，按仰角递减填充可见卫星，单星总接入上限5Gbps。',
                             '用户最低仰角25°，网关最低仰角40°。使用V1.14相同时刻、关联与随机子信道。',
                             'V1.8人口与日变化模型按仿真UTC计算，突发事件按相对起点平移至本次两小时窗口。',
                             '全网已选馈电持续发射，容量沿用V1.8 DVB-S2映射，滚降0.2、实现裕量1dB。',
                             '同星多个小区按需求比例分享馈电容量。时隙内均匀流量，无跨时隙积压。'])
    (OUT/'traffic-data.js').write_text('globalThis.trafficReplay = '+json.dumps(output,ensure_ascii=False,separators=(',',':'))+';',encoding='utf-8')
    print('complete',sum(sum(f['delivered']) for f in frames)/sum(sum(f['offered']) for f in frames),flush=True)


if __name__=='__main__':build()

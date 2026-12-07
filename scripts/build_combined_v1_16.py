"""Compose synchronized V1.14 feeder and V1.15 traffic results into V1.16."""
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
BASE=ROOT/'可视化页面'


def read_script(path):
    return json.loads(path.read_text(encoding='utf-8-sig').split(' = ',1)[1].strip().rstrip(';'))


def build():
    feeder=read_script(BASE/'v1_14/feeder-data.js')
    traffic=read_script(BASE/'v1_15/traffic-data.js')
    assert len(feeder['frames'])==len(traffic['frames'])==720
    frames=[]
    for f,t in zip(feeder['frames'],traffic['frames']):
        assert f['timestamp']==t['timestamp'] and f['active']==t['active_links']
        frames.append(dict(timestamp=f['timestamp'],active=f['active'],failed=f['baseline']['failed'],
                           epfd=f['baseline']['epfd'],offered=t['offered'],delivered=t['delivered'],
                           satellites=t['satellites']))
    result=dict(version='V1.16',step_seconds=10,regions=traffic['regions'],receiver=feeder['receiver'],
                diameters_m=feeder['model']['diameters_m'],windows=feeder['model']['windows'],
                frames=frames,assumptions=traffic['assumptions'])
    out=BASE/'v1_16'
    out.mkdir(exist_ok=True)
    (out/'combined-data.js').write_text('globalThis.combinedReplay = '+json.dumps(result,ensure_ascii=False,separators=(',',':'))+';',encoding='utf-8')
    print('Combined 720 time-aligned feeder/traffic frames')


if __name__=='__main__':
    build()

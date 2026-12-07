"""Export frozen V1.5 active Starlink geometry for the offline V1.14 globe."""
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / '可视化页面/v1_5/data'
OUT = ROOT / '可视化页面/v1_14'


def build():
    stations = json.loads((ARCHIVE/'stations.json').read_text(encoding='utf-8'))
    gateways = [s for s in stations if s['constellation_id'] == 'starlink']
    index = {s['id']: i for i, s in enumerate(gateways)}
    frames = []
    for frame in range(720):
        with gzip.open(ARCHIVE/f'input_{frame:03d}.json.gz', 'rt', encoding='utf-8') as stream:
            slot = json.load(stream)
        links = [r for r in slot['links'] if r['constellation_id'] == 'starlink']
        protected = next(r for r in slot['protected_links'] if r['gateway_id'] == 'GSO-REF-SL-FCC-003')
        frames.append(dict(
            links=[[index[r['gateway_id']], *[round(v/6378137, 6) for v in slot['positions_ecef_m'][r['satellite_id']]]] for r in links],
            gso=[round(v/6378137, 6) for v in slot['positions_ecef_m'][protected['satellite_id']]]))
    land = json.loads((ROOT/'可视化页面/v1_6/land.geojson').read_text(encoding='utf-8'))
    data = dict(gateways=[dict(id=s['id'], name=s['name'], lat=s['latitude'], lon=s['longitude']) for s in gateways],
                frames=frames, land=land)
    (OUT/'globe-data.js').write_text('globalThis.globeReplay = '+json.dumps(data, ensure_ascii=False, separators=(',', ':'))+';', encoding='utf-8')


if __name__ == '__main__':
    build()

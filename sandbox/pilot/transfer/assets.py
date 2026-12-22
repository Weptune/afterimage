"""Restore only missing geometry caches using the pinned source descriptions."""
import json
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT))
from afterimage_wm.fresh_assets import PANEL, fetch

base=ROOT/'sandbox/pilot/unfamiliar'
assets=ROOT/'sandbox/test-output/unfamiliar/assets'
original=json.loads((base/'sources.json').read_bytes())
if any(not (assets/(r['id']+('.obj' if r['url'].endswith('.obj') else '.gltf'))).is_file()
       for r in original):
    subprocess.run([sys.executable,'-B',str(base/'fetch.py')],check=True)
PANEL.mkdir(parents=True,exist_ok=True)
for record in json.loads((ROOT/'docs/evidence/afterimage-fresh-delivery/sources.json').read_bytes()):
    if not record.get('excluded') and fetch(record['id'])!=record:
        raise ValueError('Asset mismatch: '+record['id'])
print('Geometry cache ready. The panel builder checks all source and mesh hashes.')

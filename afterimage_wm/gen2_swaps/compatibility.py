"""Check the V2 input contract against real saved scenes, without changing them."""
from pathlib import Path
import json
from ..gen2.scene import encode_world

ROOT=Path(__file__).resolve().parents[2]
DOC=ROOT/'docs/evidence/afterimage-gen2-swaps'
rows=[]
for file in sorted((ROOT/'sandbox/examples').glob('*.afterimage')):
    scene=json.loads(file.read_bytes())['scene']
    # Preserve floor semantics. The first guard runs before mesh decoding.
    # Fail loudly if a future change makes the rest of the adapter necessary.
    assert scene['floor'] is True
    scene_header=dict(floor=scene['floor'],systems=scene.get('systems',{}),meshes={})
    try:
        encode_world(scene_header,'cpu')
    except ValueError as e:
        assert 'explicit geometry' in str(e)
        reason=str(e)
    else:
        raise AssertionError('Re-evaluate after the geometry contract changes')
    kinds=sorted({o['kind'] for o in scene['items']})
    rows.append(dict(example=file.name,floor=scene['floor'],items=len(scene['items']),
                     hasMesh='Mesh' in kinds,kinds=kinds,firstGuard=reason))
print(len(rows),'saved examples require floor handling before V2 scene encoding')
(DOC/'compatibility.json').write_text(json.dumps(rows,indent=2)+'\n')

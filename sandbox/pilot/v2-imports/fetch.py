"""Download pinned public GLB files and retain geometry in the local cache only."""
import base64
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import struct
from urllib.request import urlopen

BASE=Path(__file__).resolve().parents[2]
DOC=BASE.parent/'docs/evidence/afterimage-v2-imports'
CACHE=BASE/'test-output/v2-imports'
CACHE.mkdir(parents=True,exist_ok=True)
BAB='BabylonJS/Assets/881909ba06e6fb040ff7cd3df7f218e1bab7472e/meshes/'
sources={'playground':'pmndrs/react-three-rapier/ae5c3fede5ca489fd7eaa8271e9d9c5eabc88e98/demo/src/models/map.glb',
         'forest-house':'mrdoob/three.js/f2b903c060e469a1cf84b6b65745065ad546338d/examples/models/gltf/AVIFTest/forest_house.glb',
         'road-corner':BAB+'Buildings/Road%20corner.glb','road-gap':BAB+'Buildings/road%20gap.glb',
         'marine':BAB+'Demos/underWaterReflections/marineGround.glb',
         'pine-ruins':BAB+'PineForest/pine-forest-ruins-f35-b10-casters.glb',
         'graveyard':BAB+'graveYardPack/graveyardScene/graveyardScene.glb',
         'valley-village':BAB+'valleyvillage.glb','two-houses':BAB+'both_houses_scene.glb'}
def sha(x):
    return hashlib.sha256(x).hexdigest()

def fetch(pair):
    name,path=pair
    url='https://raw.githubusercontent.com/'+path
    return download(name,url,CACHE)

def download(name,url,folder,expected=None):
    with urlopen(url,timeout=30) as response:
        data=response.read()
    assert data[:4]==b'glTF'
    end=20+struct.unpack_from('<I',data,12)[0]
    doc=json.loads(data[20:end])
    row=dict(id=name,url=url,file=sha(data))
    compressed=set(doc.get('extensionsUsed',[]))&{'KHR_draco_mesh_compression','EXT_meshopt_compression'}
    if compressed:
        return dict(**row,excluded=sorted(compressed))
    assert len(doc['buffers'])==1 and 'uri' not in doc['buffers'][0]
    raw=data[end+8:][:doc['buffers'][0]['byteLength']]
    doc['buffers'][0]['uri']='data:application/octet-stream;base64,'+base64.b64encode(raw).decode()
    for k in ['textures','samplers','images','materials','animations']:
        doc.pop(k,None)
    for mesh in doc['meshes']:
        for prim in mesh['primitives']:
            prim.pop('material',None)
    clean=json.dumps(doc,separators=(',',':')).encode()
    if expected:
        assert sha(clean)==expected,name
    (folder/(name+'.gltf')).write_bytes(clean)
    return dict(**row,geometry=sha(clean))

def archive(row):
    dest=BASE/'test-output/unfamiliar/fresh-v1'
    dest.mkdir(parents=True,exist_ok=True)
    file=dest/(row['id']+'.gltf')
    if file.exists():
        assert sha(file.read_bytes())==row['geometry_sha256']
    else:
        download(row['id'],row['url'],dest,row['geometry_sha256'])

if __name__=='__main__':
    older=json.loads((DOC.parent/'afterimage-fresh-delivery/sources.json').read_bytes())
    with ThreadPoolExecutor(3) as pool:
        list(pool.map(archive,[row for row in older if not row.get('excluded')]))
        rows=list(pool.map(fetch,sources.items()))
    lock=DOC/'sources.json'
    if lock.exists():
        assert rows==json.loads(lock.read_bytes())
    else:
        lock.write_text(json.dumps(rows,indent=2)+'\n')
    for row in rows:
        print(row['id'],row.get('excluded','cached'))

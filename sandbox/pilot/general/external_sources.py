"""Verify immutable inputs. Only public geometry or XML is downloaded into the local cache."""
import hashlib
import json
from urllib.request import urlopen
import base64
import struct
from protocol import HERE,OUT,EVIDENCE

ROOT=OUT/'external-budget-v1'
SOURCE=EVIDENCE/'external-sources.json'
LOCK=EVIDENCE/'external-freeze.json'

def sha(data):return hashlib.sha256(data).hexdigest()

def verify():
    lock=json.loads(LOCK.read_bytes())
    for name,digest in lock['files'].items():
        assert sha((HERE/name).read_bytes().replace(b'\r\n',b'\n'))==digest,name
    assert lock['workers']==3 and lock['execution']=='overlap' and lock['policies']==['hybrid','adaptive','two']
    return lock

def prepare():
    verify()
    entries=json.loads(SOURCE.read_bytes())
    history=[EVIDENCE.parent/x/'sources.json' for x in ('afterimage-fresh-delivery','afterimage-v2-imports',
                           'afterimage-scenarios','afterimage-scenario-v2')]
    history.append(HERE.parent/'unfamiliar'/'sources.json')
    prior=''.join(p.read_text() for p in history)
    assert len(set(d['sha256'] for d in entries))==len(entries)
    for r in entries:
        assert r['sha256'] not in prior and r['url'] not in prior
        path=ROOT/r['file']
        path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():
            with urlopen(r['url'].replace(' ','%20'),timeout=90) as f:data=f.read()
            assert sha(data)==r['sha256']
            path.write_bytes(data)
        data=path.read_bytes()
        assert sha(data)==r['sha256']
        if path.suffix!='.glb':continue
        assert data[:4]==b'glTF'
        end=20+struct.unpack_from('<I',data,12)[0]
        gltf=json.loads(data[20:end])
        if set(gltf.get('extensionsUsed',[]))&{'KHR_draco_mesh_compression','EXT_meshopt_compression'}:continue
        assert len(gltf['buffers'])==1 and 'uri' not in gltf['buffers'][0]
        raw=data[end+8:][:gltf['buffers'][0]['byteLength']]
        gltf['buffers'][0]['uri']='data:application/octet-stream;base64,'+base64.b64encode(raw).decode()
        for key in ['textures','samplers','images','materials','animations']:gltf.pop(key,None)
        for mesh in gltf['meshes']:
            for prim in mesh['primitives']:prim.pop('material',None)
        path.with_suffix('.gltf').write_text(json.dumps(gltf,separators=(',',':')))
    print('Frozen implementation checked,',len(entries),'new files verified.')
if __name__=='__main__':prepare()

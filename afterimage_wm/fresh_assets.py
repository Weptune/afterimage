"""Fetch fixed external GLBs, retaining only embedded, static mesh geometry."""
import base64
from concurrent.futures import ThreadPoolExecutor
import json
import struct
import urllib.request
import time

from .freeze_delivery import DOC, PANEL, sha, verify

PLAY = "playcanvas/engine/02f355152a79ec95c50d1f9e6c80790df963746d/examples/assets/models/"
BABYLON = "BabylonJS/Assets/881909ba06e6fb040ff7cd3df7f218e1bab7472e/meshes/"
KHRONOS = "KhronosGroup/glTF-Sample-Assets/6927e3f720516e33929f0361d564a2c075f4b3d2/Models/"
SOURCES = {
    **{name:PLAY+name for name in ("apartment","area-lights-room","car-showroom","fps-map",
                                    "terrain","tropical-island","vr-gallery")},
    "snowfield": BABYLON+"Demos/Snow_Man_Scene/snowField",
    "underwater": BABYLON+"Demos/UnderWaterScene/underwaterScene",
    "church": BABYLON+"RomanesqueChurch/romanesque-church",
    "village": BABYLON+"village",
    "virtual-city": KHRONOS+"VirtualCity/glTF-Binary/VirtualCity",
}


def geometry(raw):
    assert raw[:4]==b"glTF" and struct.unpack_from("<I",raw,8)[0]==len(raw)
    stop=20+struct.unpack_from("<I",raw,12)[0]
    doc=json.loads(raw[20:stop])
    assert len(doc["buffers"])==1 and "uri" not in doc["buffers"][0]
    binary=raw[stop+8:]
    # Remove materials and image payloads. Keep original accessor and node indices.
    for key in ("textures","samplers","materials","animations","cameras"):
        doc.pop(key,None)
    for node in doc["nodes"]:
        node.pop("camera",None)
    for mesh in doc["meshes"]:
        for p in mesh["primitives"]:
            p.pop("material",None)
    images={im["bufferView"] for im in doc.pop("images",[]) if "bufferView" in im}
    packed=bytearray()
    for i,bv in enumerate(doc["bufferViews"]):
        if i in images:
            doc["bufferViews"][i]={"buffer":0,"byteOffset":0,"byteLength":4}
            continue
        offset=bv.get("byteOffset",0)
        packed.extend(bytes(-len(packed)%4))
        bv["byteOffset"]=len(packed)
        packed.extend(binary[offset:offset+bv["byteLength"]])
    doc["buffers"]=[dict(byteLength=len(packed),uri="data:application/octet-stream;base64,"+base64.b64encode(packed).decode())]
    return json.dumps(doc,separators=(",",":")).encode()


def fetch(name):
    url="https://raw.githubusercontent.com/"+SOURCES[name]+".glb"
    unsupported={"church":"EXT_meshopt_compression (multiple buffers)",
                 "tropical-island":"KHR_draco_mesh_compression"}
    if name in unsupported:
        return dict(id=name,url=url,excluded=unsupported[name])
    path=PANEL/(name+".gltf")
    if path.exists():
        return dict(id=name,url=url,geometry_sha256=sha(path.read_bytes()))
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url,timeout=65) as r:
                raw=r.read()
            break
        except OSError:
            if attempt==2:
                raise
            time.sleep(2)
    data=geometry(raw)
    entry=dict(id=name,url=url,geometry_sha256=sha(data))
    path.write_bytes(data)
    print(name,len(raw),len(data),flush=True)
    return entry


if __name__=="__main__":
    verify()
    PANEL.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        assets=list(pool.map(fetch,SOURCES))
    path=DOC/"sources.json"
    if path.exists():
        assert json.loads(path.read_text())==assets
    else:
        path.write_text(json.dumps(assets,indent=2)+"\n")


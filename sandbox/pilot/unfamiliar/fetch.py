"""Cache geometry only. Run from sandbox with python pilot/unfamiliar/fetch.py."""
import base64
import hashlib
import json
import struct
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1] / "test-output" / "unfamiliar" / "assets"
CACHE.mkdir(parents=True, exist_ok=True)
MANIFEST = json.loads((HERE / "sources.json").read_text())


def fetch(entry):
    hashes = {}

    def download(url):
        for attempt in range(3):
            try:
                with urllib.request.urlopen(url, timeout=35) as response:
                    data = response.read()
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2)
        key = url.rsplit("/", 1)[1]
        hashes[key] = hashlib.sha256(data).hexdigest()
        if entry["sha256"].get(key) != hashes[key]:
            raise ValueError(f"Unexpected content for {url}")
        return data

    url = entry["url"]
    source = download(url)
    if url.endswith(".obj"):
        suffix = ".obj"
        data = source
    else:
        suffix = ".gltf"
        if url.endswith(".glb"):
            end = 20 + struct.unpack_from("<I", source, 12)[0]
            doc = json.loads(source[20:end])
            binary = source[end + 8:]
        else:
            doc = json.loads(source)
        for buf in doc["buffers"]:
            uri = buf.get("uri")
            if uri and uri.startswith("data:"):
                continue
            if uri and ("/" in uri or "\\" in uri or not uri.endswith(".bin")):
                raise ValueError(uri)
            raw = download(url.rsplit("/", 1)[0] + "/" + uri) if uri else binary[:buf["byteLength"]]
            if len(raw) != buf["byteLength"]:
                raise ValueError(url)
            buf["uri"] = "data:application/octet-stream;base64," + base64.b64encode(raw).decode()
        for key in ("images", "textures", "samplers", "materials"):
            doc.pop(key, None)
        for mesh in doc["meshes"]:
            for prim in mesh["primitives"]:
                prim.pop("material", None)
        data = json.dumps(doc, separators=(",", ":")).encode()
    hashes["geometry_file"] = hashlib.sha256(data).hexdigest()
    if hashes != entry["sha256"]:
        raise ValueError(entry["id"])
    (CACHE / (entry["id"] + suffix)).write_bytes(data)
    print(entry["id"], len(data), flush=True)


with ThreadPoolExecutor(4) as pool:
    list(pool.map(fetch, MANIFEST))


"""Seal the trained response, its dependencies and the fresh benchmark protocol."""
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT/"docs/evidence/afterimage-fresh-delivery"
LOCAL = ROOT/"runs/frozen-delivery-v1"
PANEL = ROOT/"sandbox/test-output/unfamiliar/fresh-v1"
WEIGHT = "runs/mesh-response-v1/response.pt"
SHA = "fa95018ee68eb1248990017c13cc995805d9b79babc6b624e8c7c32d7ca1c9df"
SOURCES = ["afterimage_wm/"+f+".py" for f in ("rigid_probe","mesh_rollout","profile_scale",
           "collision_response","mesh_session","mesh_inputs","score_mesh_comparison")]
SOURCES += ["sandbox/pilot/unfamiliar/"+f for f in ("physics.mjs","controls.mjs","generate.mjs",
            "delivery-v2/actions.mjs","delivery-v2/certify.mjs")]
SOURCES += ["sandbox/src/import.js","sandbox/src/physics.js","sandbox/src/world.js",
            "sandbox/pilot/world-model-state.mjs","sandbox/package-lock.json"]
PROTOCOL = dict(model="ResponseRollout",width=416,depth=2,params=5028328,pitch=.125,batch=512,
    precision="FP32 parameters and state with FP16 autocast and CUDA Graphs",
    task="Original Delivery v2 certification and goal ordering, 120/240/480 Hz, 14 cm radius",
    candidates=3553, horizon_ticks=144, ranks="stable ascending 3D target endpoint distance",
    start_seed="afterimage-fresh-v1/",starts="First 4 permissible layouts per mesh via placements, alternating velocity sign, no interception filter",
    selection="Freeze independent scene files before goal generation. Use 8 to 12 new scenes. Keep all up to 2 certified goals per start. Report exclusions and empty starts.",
    analytic="controls.mjs motion, unchanged", physics="Uniform random permutation without replacement per goal, seed 39701 plus goal index. No learned or analytic prior.",
    verification="Serial live Rapier, reject on first failure at 120 then 240 then 480 Hz. Stop on first joint success. No reuse of traces or rankings between queries.",
    primary="Cold scene excluded. Solved goals / summed elapsed wall seconds including all failed queries at 64 attempts. Three repeats, rotate method order.",
    secondary="Budget 16; continue first repeat to first success or exhaustion for all methods. Report setup costs separately.",
    scope="Two dynamic spheres, fixed imported collision environment, no new fitting, calibration or ranking changes.")


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def verify():
    lock=json.loads((DOC/"freeze.json").read_text())
    assert lock["protocol"]==PROTOCOL and lock["files"][WEIGHT]==SHA
    archive=LOCAL/"frozen.zip"
    assert sha(archive.read_bytes())==lock["archive_sha256"]
    with zipfile.ZipFile(archive) as z:
        for file,h in lock["files"].items():
            assert sha(z.read(file))==sha((ROOT/file).read_bytes())==h, file
    return lock


if __name__=="__main__":
    DOC.mkdir(parents=True,exist_ok=True)
    LOCAL.mkdir(parents=True,exist_ok=True)
    if not (DOC/"freeze.json").exists():
        files={file:sha((ROOT/file).read_bytes()) for file in SOURCES+[WEIGHT]}
        assert files[WEIGHT]==SHA
        with zipfile.ZipFile(LOCAL/"frozen.zip","x") as z:
            for file in files:
                z.write(ROOT/file,file)
        lock=dict(files=files,protocol=PROTOCOL,archive_sha256=sha((LOCAL/"frozen.zip").read_bytes()))
        (DOC/"freeze.json").write_text(json.dumps(lock,indent=2)+"\n")
    print("Verified",verify()["archive_sha256"])


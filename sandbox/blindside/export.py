"""Bake public nominal trajectories and frozen trunk once. No hidden outcomes in the app bundle."""
import base64
import hashlib
import json
import math
import sys
from pathlib import Path

import torch

root = Path(__file__).resolve().parents[2]
source = root
sys.path.insert(0, str(source))
from track_b.rapier_client import RapierTabletopBridge
from track_b_v4.model_v4 import extract_candidate_tokens, extract_public_geometry
from track_b_v5.model_v5 import extract_history_tokens_v5
from track_b_v6.models_v6 import CrossedRevisionModelV6

out = root / "sandbox/test-output/blindside"
out.mkdir(parents=True, exist_ok=True)
ckpt = source / "artifacts/revision/dense_small_seed137.pt"
sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
if sha != "317b68623d0f22b3200484d0d56703d8af512b388bc5a3569c60cdd10b9b74f9":
    raise ValueError("Expected frozen v6 dense_small seed 137")
model = CrossedRevisionModelV6(encoder_kind="dense", size_tier="small", domain_norm=True).eval()
model.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=True)["state_dict"])

# Hand-authored public board. Positive z points upwards on the display.
scene = dict(domain="tabletop", gravity=9.81, floor_friction=.215, floor_bounce=.15,
             seconds=2.4, actor_index=0, items=[
    dict(name="Disc", kind="Cylinder", pos=[0,.16,0], size=[.36,.30,.36], dynamic=True,
         mass=1., friction=.215, bounce=.38, drag=.04),
    dict(name="Pillar", kind="Box", pos=[2.1,.35,0], size=[.4,.7,.62], dynamic=False, friction=.25, bounce=.55),
    dict(name="Rail", kind="Box", pos=[2.7,.40,-2.25], size=[5.2,.8,.25], dynamic=False, friction=.22, bounce=.70)
])
probes = [[3.6,0,-1.5],[4.5,0,-1.85],[3.2,0,-1.1],[5.25,0,1.85]]
actions = []
for i in range(16):
    speed = math.sqrt((2.3 + i*.45)*2*.215*9.81)
    for angle in [-.48,-.32,.20,.29,.37,.45,.54,.62]:
        actions.append([round(speed*math.cos(angle),4),0,round(speed*math.sin(angle),4)])

def pack(tensor):
    return base64.b64encode(tensor.detach().numpy().astype("<f4").tobytes()).decode()

with torch.inference_mode(), RapierTabletopBridge() as engine:
    rows, _ = engine.simulate_batch(scene, actions)
    refs, _ = engine.simulate_batch(scene, probes)
    tokens, paths = extract_candidate_tokens(scene, actions, rows)
    cache = model.encode_nominal_cache(torch.from_numpy(tokens))
    data = dict(sha=sha, params=model.parameter_breakdown()["total"], scene=scene, probes=probes,
                actions=actions, geo=extract_public_geometry(scene).tolist(), cache=pack(cache),
                nominal=pack(torch.from_numpy(paths)), refs=[r["actor_path"] for r in refs],
                weights={k:pack(v) for k,v in model.state_dict().items() if not k.startswith("nominal_trunk.")})
    (out/"model.json").write_text(json.dumps(data,separators=(",",":")), encoding="utf8")

    # Separate test-only oracle. Never bundled or passed to the runtime.
    tests = []
    for wind in [-2.55,0,2.55]:
        truth = {**scene, "hidden_mechanism":dict(kind="localized_crosswind_zone", box=[1.1,3.5,.45,2.55],accel=[0,0,wind])}
        observed, _ = engine.simulate_batch(truth, probes)
        clips = [dict(actor_path=r["actor_path"],action=a) for a,r in zip(probes,observed)]
        hist,mask = extract_history_tokens_v5(scene,clips,refs)
        ctx = model.encode_evidence(torch.from_numpy(hist),torch.from_numpy(mask),domain="tabletop")
        pred = model.revise_from_cache(cache,ctx,torch.from_numpy(paths),domain="tabletop")
        tests.append(dict(wind=wind, clips=clips, paths=pred["revised_paths"].tolist()))
    (out/"reference.json").write_text(json.dumps(tests), encoding="utf8")
    print(data["params"], len(actions), "cached actions",list(data["weights"]))

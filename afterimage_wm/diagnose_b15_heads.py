"""Frozen readout controls on real MuJoCo endpoints. No new probe or optimizer."""
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from .build_gate_b15 import DEFAULT_ROOT as ROOT, digest, write_json
from .env_hidden_collision import HiddenCollisionEnv
from .eval_gate_b15 import (ALL_MODEL_SPECS, AfterimageWorldModel, FrozenDINOVisualProbe,
                            load_frozen, read_inputs)

OUT = ROOT.parent / "diagnostics"
DEVICE = torch.device("cuda")
DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def load_model(name, hashes):
    return load_frozen(AfterimageWorldModel(ALL_MODEL_SPECS[name]),
                       name+"_s1729.pt", DEVICE, hashes)


def validate(hashes):
    for name in ALL_MODEL_SPECS:
        p = ROOT/"predictions"/(name+".json")
        meta = json.loads(p.read_text())
        assert meta["dataset"] == digest(ROOT/"dataset.json")
        assert meta["sha256"] == digest(p.with_suffix(".npz"))
        for key, expected in meta["weights"].items():
            if key in hashes:
                assert hashes[key] == expected, key


class Encoder:
    def __init__(self, hashes):
        hub = Path(torch.hub.get_dir())
        path = hub/"checkpoints/dinov2_vits14_pretrain.pth"
        hashes[path.name] = digest(path)
        self.net = torch.hub.load(str(hub/"facebookresearch_dinov2_main"), "dinov2_vits14",
                                  source="local", pretrained=False)
        self.net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        self.net.eval().to(DEVICE)
        self.mean = torch.tensor([.485,.456,.406], device=DEVICE)
        self.std = torch.tensor([.229,.224,.225], device=DEVICE)

    def __call__(self, rgb):
        result = []
        for x in torch.from_numpy(np.asarray(rgb)).split(64):
            x = ((x.to(DEVICE).float()/255-self.mean)/self.std).permute(0,3,1,2)
            with torch.autocast("cuda", dtype=torch.float16):
                z = self.net.forward_features(x)["x_norm_patchtokens"]
            result.append(z.half())
        return torch.cat(result)


def outputs(head, z):
    with torch.autocast("cuda", dtype=DTYPE):
        result = head(z.float())
    return torch.cat([result[k].float().reshape(len(z), -1)
                      for k in ("exit_logit", "collision_logit", "exit_rel_xy")], dim=-1)


def terminal_images(env, meta, data, expected):
    lay = meta["layout"]
    spec = mj.mjtState.mjSTATE_INTEGRATION
    state = np.empty(mj.mj_stateSize(env.model, spec))
    rgb = []
    for j in range(4):
        env.reset_layout(lay["arch_xy"], lay["home_xy"], meta["starts"][j//2],
                         lay["dist0_xy"], lay["dist1_xy"], lay["light_scale"])
        for a in data["first"][j%2]:
            env.step(a, count_seg=False)
            mj.mj_forward(env.model, env.data)
        mj.mj_getState(env.model, env.data, state, spec)
        for k, shot in enumerate(data["menu"]):
            mj.mj_setState(env.model, env.data, state, spec)
            contacts = [env.step(a, count_seg=False).pusher_target_contact for a in shot]
            mj.mj_forward(env.model, env.data)
            xy = env.data.qpos[2:4] - lay["arch_xy"]
            exited = xy[0] > .13 and env.count_target_visible_pixels() >= 20
            np.testing.assert_allclose([any(contacts), exited, *xy], expected[j,k], atol=1e-7)
            rgb.append(env.render_rgb())
    return np.stack(rgb)


def audit_training():
    path = Path("runs/gate-b1/data/train.pt")
    # Read the original local dataset only. Do not run its generator.
    sd = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    result = {}
    for kind in ("t2_fork", "t1_matched_action"):
        pairs = [p for p in sd["pairs"] if p["kind"] == kind]
        rows = []
        for p in pairs:
            for b in p["branches"]:
                home = p["home_xy"][1]
                rows.append([b["actions"][0,1]-home, b["actions"][-1,1]-home,
                             b["hidden_stop_rel_xy"][1], b["phase3_collision"], b["exited_far_side"]])
        a, shot, y, hit, ex = np.array(rows).T
        result[kind] = dict(n=len(rows), distinct_initial_images_per_pair=int(sum(
            not torch.equal(*(sd["z_tokens_f16"][b["frame_slice"][0]] for b in p["branches"]))
            for p in pairs)), first_abs_mm=(1000*np.abs(a)).min().item(),
            first_max_abs_mm=(1000*np.abs(a)).max().item(),
            shot_range_abs_mm=[float(np.min(abs(shot))*1000),float(np.max(abs(shot))*1000)],
            hits_without_exit=int(((hit==1)&(ex==0)).sum()), hit_equals_exit=int((hit==ex).sum()),
            hit_by_lane=int(((shot*y>0)==hit).sum()), hit_by_commands=int(((-shot*a>0)==hit).sum()),
            central_stops_under_30mm=int((abs(y)<.03).sum()),
            hidden_abs_mm_quantiles=(np.quantile(abs(y), [0,.25,.5,.75,1])*1000).tolist())
    return result


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    OUT.mkdir(exist_ok=True)
    stats = audit_training()
    print(stats, flush=True)
    hashes = {}
    data = read_inputs(ROOT)
    meta = json.loads((ROOT/"dataset.json").read_text())
    assert digest(ROOT/"truth.npz") == meta["files"]["truth.npz"]
    labels = np.load(ROOT/"truth.npz")["rows"]
    enc = Encoder(hashes)
    heads = {name: load_model(name, hashes).outcome_head for name in ALL_MODEL_SPECS}
    heads["frozen_probe"] = load_frozen(FrozenDINOVisualProbe(),"frozen_visual_probe.pt",DEVICE,hashes)
    validate(hashes)
    records = {key:[] for key in heads}
    env = HiddenCollisionEnv(196)
    try:
        for i, f in enumerate(data):
            rgb = terminal_images(env,meta["families"][i],f,labels[i])
            z = enc(rgb)
            for name,head in heads.items():
                records[name].append(outputs(head,z).cpu().numpy().reshape(4,-1,4))
            if (i+1)%4 == 0:
                print("Families complete", i+1, flush=True)
    finally:
        env.close()
    np.savez_compressed(OUT/"oracle_heads.npz", **records)
    write_json(OUT/"inputs.json", dict(hashes=hashes, training=stats, torch=torch.__version__,
               dataset=digest(ROOT/"dataset.json"), fields=["exit_logit","contact_logit","x","y"]))


if __name__ == "__main__":
    main()

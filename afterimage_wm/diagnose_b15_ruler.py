"""A local position ruler from synthetic translations. No weights, thresholds or transforms fitted.

Each family gets a 2 mm reference grid rendered with known x and background, then
the same grid under a 5% light change. Compare observations only within a fixed
push, never give these privileged templates to a planning run.
"""
import json
import numpy as np
import mujoco as mj
import torch

from .diagnose_b15_heads import DEVICE, DTYPE, ROOT, OUT, Encoder, validate, load_model
from .eval_gate_b15 import read_inputs
from .env_hidden_collision import HiddenCollisionEnv

MM = np.arange(-12, 13, 2)


def render_bank(env, meta, controls):
    lay = meta["layout"]
    bank, y_stop = [], []
    for factor in (1., 1.05):
        for mm in MM:
            for a in controls:
                start = (meta["starts"][0][0], lay["home_xy"][1] + mm/1000)
                env.reset_layout(lay["arch_xy"], lay["home_xy"], start, lay["dist0_xy"],
                                 lay["dist1_xy"], lay["light_scale"]*factor)
                seq = [env.render_rgb()]
                for t, cmd in enumerate(a):
                    env.step(cmd, count_seg=False)
                    mj.mj_forward(env.model, env.data)
                    if t < 6:
                        seq.append(env.render_rgb())
                bank.append(seq)
                y_stop.append((env.data.qpos[3]-lay["home_xy"][1])*1000)
    return np.stack(bank), np.array(y_stop).reshape(2,len(MM),2)


def nearest(x):
    # queries [geometry, push, ...] and templates [exposure, location, push, ...].
    flat = x.float().flatten(1)
    a = flat[:4].reshape(2,2,-1)
    b = flat[4:].reshape(2,len(MM),2,-1)
    distances = (a[None,:,None,:,:]-b[:,None,:,:,:]).square().mean(-1)
    return distances.argmin(dim=2).cpu().numpy()


@torch.inference_mode()
def main():
    torch.set_num_threads(3)
    meta = json.loads((ROOT/"dataset.json").read_text())
    data = read_inputs(ROOT)
    env = HiddenCollisionEnv(196)
    hashes = {}
    enc = Encoder(hashes)
    model = load_model("persistent_mem",hashes)
    validate(hashes)
    results = []
    try:
        for i,f in enumerate(data):
            scene = meta["families"][i]
            bank, stops = render_bank(env, scene, f["first"])
            z = enc(np.concatenate([f["rgb"],bank]).reshape(-1,196,196,3)).view(-1,7,196,384).float()
            home = torch.as_tensor(f["home"],device=DEVICE).expand(len(z),2)
            a = torch.as_tensor(f["first"],device=DEVICE).repeat(len(z)//2,1,1)
            with torch.autocast("cuda",dtype=DTYPE):
                observed = model.observe_prefix(z,torch.cat((home[:,None],a[:,:6]),dim=1))
                initial = model.observe_prefix(z[:,:1],home[:,None])
                imagined = model.rollout_counterfactual(z[:,0],initial,a,home,n_groups=len(z))
                projected = model.in_proj(z[:,0])
            stages = dict(dino=z[:,0], projected=projected, initial_slots=initial,
                          imagined_slots=imagined["m_final"],observed_slots=observed)
            row = dict(stop_y_mm=stops)
            for name,features in stages.items():
                row[name] = nearest(features)
            results.append(row)
            if i%4==3:
                print("Ruler",i+1,flush=True)
    finally:
        env.close()
    np.savez_compressed(OUT/"ruler.npz", offsets_mm=MM,
                        **{key:np.stack([r[key] for r in results]) for key in results[0]})


if __name__ == "__main__":
    main()

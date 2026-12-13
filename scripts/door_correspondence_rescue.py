"""Does supplying the correct correspondence rescue an existing door model's hidden answer?

At the transition after the return glimpse (token r), the per-token gate assigns each
earlier token j a supersession weight s(r, j), and attention to j is penalized by
alpha * conf_r * s(r, j) from then on. This script overrides only that row while keeping
weights, inputs, the glimpse image and all downstream computation unchanged:

  native   the model's own s(r, j)
  correct  s = 1 on the earlier views of the door that actually returned, 0 on the other door
  wrong    the two groups exchanged
  permuted the native row permuted at random over the earlier tokens j < r
  ranked_correct / ranked_wrong  the native values of the row, reassigned so that the largest
           ones fall on the returned (or the other) door's views: same magnitudes, new routing
  hard_bay s = 1 on the second bay's views whatever returned (a hard version of the bay rule),
           which separates the effect of hard blocking from the effect of correspondence

Earlier view groups are defined from the shared camera schedule: frames 0..p+2 look toward
bay 0, frames p+4..p+6 toward bay 1, and the midway frame p+3 is treated as superseded in
every mode. Dark tokens keep their native weights. Retention before the glimpse is measured
on the same clips with the glimpse frame withheld (vision stays dark): the hidden fork then
asks about bay 0 and the visible fork about bay 1, scored against the statuses the model saw
earlier. Attention from the query step to each group is recorded to verify the override acts.

The whole-frame model has no per-token weights; its row is replaced the same way, which is a
faithful hook because its bias uses s = 1 for every earlier token natively.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

import afterimage.model as model_module
from afterimage import door_sequences
from afterimage.door_world_model import build_model, door_losses
from scripts.door_sequence_pilot import readout

MODES = ("native", "correct", "wrong", "permuted", "ranked_correct", "ranked_wrong", "hard_bay")


class Hooks:
    def __init__(self):
        self.mode = "native"
        self.r = None
        self.groups = None          # (g0 indices, g1 indices, midway index)
        self.returned = None        # (B,) 0 if A returned, 1 if B returned
        self.rng = np.random.default_rng(0)
        self.query_t = None
        self.step = 0
        self.attention = None
        self.applied = []
        self.original_bias = model_module._epistemic_v3_attn_bias
        self.original_block = model_module._CausalBlock.forward

    def bias(self, flags, s_kj=None, **kwargs):
        b, t = flags.shape
        if self.mode != "native" and self.r is not None and t > self.r:
            s = torch.ones(b, t, t, dtype=flags.dtype) if s_kj is None else s_kj.clone()
            row = s[:, self.r, :self.r].clone()
            g0, g1, mid = self.groups
            if self.mode == "permuted":
                perm = torch.from_numpy(self.rng.permutation(self.r))
                row = row[:, perm]
            elif self.mode == "hard_bay":
                row[:, g0] = 0.0
                row[:, g1] = 1.0
                row[:, mid] = 1.0
            elif self.mode.startswith("ranked"):
                ret = torch.as_tensor(self.returned, dtype=torch.bool)
                if self.mode == "ranked_wrong":
                    ret = ~ret
                views = g0 + [mid] + g1
                vals = torch.sort(row[:, views], dim=1, descending=True).values
                for i in range(len(row)):
                    order = ([mid] + g1 + g0) if ret[i] else ([mid] + g0 + g1)
                    row[i, order] = vals[i]
            else:
                ret = torch.as_tensor(self.returned, dtype=torch.bool)
                if self.mode == "wrong":
                    ret = ~ret
                a_ret = (~ret).float().unsqueeze(1)      # 1 where A (bay-0 views) returned
                row[:, g0] = a_ret
                row[:, g1] = 1 - a_ret
                row[:, mid] = 1.0
            s[:, self.r, :self.r] = row
            self.applied.append(float(s[:, self.r, :self.r].mean()))
            s_kj = s
        return self.original_bias(flags, s_kj, **kwargs)

    def install(self):
        model_module._epistemic_v3_attn_bias = self.bias

    def remove(self):
        model_module._epistemic_v3_attn_bias = self.original_bias


def attention_probe(model, store):
    """Record last-layer attention of the newest query position on every transition."""
    blocks = list(model.dynamics) if isinstance(model.dynamics, torch.nn.Sequential) else []
    last = blocks[-1]
    original = last.forward

    def forward(x, attn_mask=None, attn_bias=None):
        b, t, d = x.shape
        h = last.norm1(x)
        qkv = last.qkv(h).view(b, t, 3, last.nhead, last.head_dim)
        q, k, _ = qkv.unbind(dim=2)
        q, k = q.transpose(1, 2), k.transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (last.head_dim ** -0.5)
        if last.logit_cap is not None:
            scores = last.logit_cap * torch.tanh(scores / last.logit_cap)
        mask = torch.triu(torch.ones(t, t, dtype=torch.bool), diagonal=1)
        if attn_bias is not None:
            inf = torch.isneginf(attn_bias)
            scores = scores + torch.where(inf, torch.zeros_like(attn_bias), attn_bias)
            mask = mask | inf
        probs = torch.softmax(scores.masked_fill(mask, float("-inf")), dim=-1)
        store.append(probs[:, :, -1, :].mean(dim=1).detach())   # (B, T)
        return original(x, attn_mask, attn_bias)
    last.forward = forward
    return lambda: setattr(last, "forward", original)


def run_scene(model, hooks, inputs, actions, visible, meta, cands, mode, dark_glimpse=False, seed=0):
    m0 = meta[0]
    p, r, q = m0["pre_wait"], m0["return_index"], m0["query_index"]
    vis = [bool(v) for v in visible]
    if dark_glimpse:
        vis[r] = False
    hooks.mode = mode
    hooks.r = r
    hooks.groups = (list(range(0, p + 3)), list(range(p + 4, p + 7)), p + 3)
    hooks.returned = np.array([1 - m["swap"] for m in meta])
    hooks.rng = np.random.default_rng([seed, m0["scene"]])
    store = []
    undo = attention_probe(model, store)
    try:
        with torch.inference_mode():
            _, _, kept = door_losses(model, torch.from_numpy(np.ascontiguousarray(inputs)),
                                     torch.from_numpy(np.ascontiguousarray(actions)).long(), vis,
                                     train_conf_loss=False, keep_predictions={q})
    finally:
        undo()
    pred = (kept[q].clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).numpy()
    att = store[q - 1].numpy()      # transition q-1 predicts the query frame
    rows = []
    for c, m in enumerate(meta):
        status = readout(pred[c], cands[c])["status"]
        rows.append(dict(id=m["id"], query=m["query"], arm=m["arm"], scene=m["scene"], swap=m["swap"],
                         divergent=m["divergent"], prior=m["prior"], answer=m["answer"], status=status,
                         att_group0=float(att[c, :p + 3].sum()), att_group1=float(att[c, p + 4:p + 7].sum()),
                         att_glimpse=float(att[c, r]) if r < att.shape[1] else None))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--scenes", type=int, default=72)
    parser.add_argument("--stride", type=int, default=1, help="Score every n-th development scene")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    snap = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model = build_model(snap["variant"])
    model.load_state_dict(snap["model"])
    model.eval()
    inputs = np.load(args.data / "dev" / "inputs.npy", mmap_mode="r")
    actions = np.load(args.data / "dev" / "actions.npy", mmap_mode="r")
    visible = np.load(args.data / "dev" / "visible.npy", mmap_mode="r")
    cands = np.load(args.data / "dev" / "candidates.npy", mmap_mode="r")
    meta = json.loads((args.data / "dev" / "rows.json").read_text())
    per = inputs.shape[1]
    hooks = Hooks()
    hooks.install()
    out = []
    try:
        chosen = list(range(0, len(inputs), args.stride))[:args.scenes]
        for s in chosen:
            sl = slice(s * per, (s + 1) * per)
            for mode in MODES:
                for row in run_scene(model, hooks, inputs[s], actions[s], visible[s], meta[sl], cands[s], mode):
                    row.update(mode=mode, glimpse=True)
                    out.append(row)
            # Retention before recontact: same clips, glimpse withheld, native weights.
            for row in run_scene(model, hooks, inputs[s], actions[s], visible[s], meta[sl], cands[s], "native",
                                 dark_glimpse=True):
                m = row
                bay_status = m["prior"][0] if m["query"] == "hidden" else m["prior"][1]
                row.update(mode="no_glimpse", glimpse=False, retained=int(m["status"] == bay_status))
                out.append(row)
            print(f"scene {s}", flush=True)
    finally:
        hooks.remove()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(checkpoint=str(args.checkpoint), variant=snap["variant"],
                                        scenes=chosen, applied_rows=len(hooks.applied), rows=out)))
    print(json.dumps(summarize(out), indent=1))


def summarize(rows):
    by = {}
    for r in rows:
        by.setdefault((r["mode"], r["id"]), {})[r["query"]] = r
    ids = sorted({r["id"] for r in rows})
    retained = {i for i in ids if by[("no_glimpse", i)]["hidden"]["retained"] and by[("no_glimpse", i)]["visible"]["retained"]}
    out = {"episodes": len(ids), "retained_both_before_glimpse": len(retained)}
    for subset_name, subset in (("all", set(ids)), ("retained", retained)):
        for mode in MODES:
            for arm in ("stable", "repainted", "partly_covered", "fully_hidden", "any"):
                hs = [by[(mode, i)]["hidden"] for i in subset
                      if arm == "any" or by[(mode, i)]["hidden"]["arm"] == arm]
                if not hs:
                    continue
                def acc(sel):
                    xs = [float(h["status"] == h["answer"]) if h["status"] in (0, 1) else 0.5 for h in hs if sel(h)]
                    return (round(float(np.mean(xs)), 4), len(xs)) if xs else (None, 0)
                key = f"{subset_name}/{mode}/{arm}"
                out[key] = dict(divergent_swap=acc(lambda h: h["divergent"] and h["swap"]),
                                divergent_noswap=acc(lambda h: h["divergent"] and not h["swap"]),
                                convergent=acc(lambda h: not h["divergent"]),
                                att_g0_when_a_returned=round(float(np.mean([h["att_group0"] for h in hs if h["swap"]])), 4),
                                att_g1_when_a_returned=round(float(np.mean([h["att_group1"] for h in hs if h["swap"]])), 4),
                                att_g0_when_b_returned=round(float(np.mean([h["att_group0"] for h in hs if not h["swap"]])), 4),
                                att_g1_when_b_returned=round(float(np.mean([h["att_group1"] for h in hs if not h["swap"]])), 4))
    return out


if __name__ == "__main__":
    main()

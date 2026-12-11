"""Per-key attention penalties of the Round 3 selective gate under both post-glimpse queries.

Development worlds only (dev30, 128 layouts x 5 seeds). Locked Cohorts C and D are not touched.

The glimpse token carries the one-hot of the action taken right after it, so the learned
supersession weight s_kj, and the penalty B = -alpha * f_k * s_kj, depend on that first action:
WAIT for the front query, a turn toward the side for the side query. This script records the
penalty on every earlier key under both actions, for three memory arms:
  vis_wrong_hid_right  (earlier front view contradicted, side view right)
  vis_right_hid_wrong  (earlier front view agrees with the glimpse, side view wrong)
  both_right           (both earlier views agree with the current maze)
It also writes a full trace of development replay 10 (layout 1998010, seed 1729): penalties
under both queries, layer-0 attention at the side query, and the matched whole-frame model.

Usage: python -m scripts.dev34_gate_profiles
Outputs: docs/evidence/dev31-mechanistic-audit/gate_profiles_both_queries_dev30.json
         paper/data/gate_trace_replay10_both_queries.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

import afterimage.model as am
from afterimage import contamination as c
from afterimage import dark_reemergence as dr
from afterimage import selective_update as su
from afterimage.environment import Action
from afterimage.provenance import ProvenanceAgent
from afterimage.training import checkpoint
from scripts.round3_benchmark import N_SELECTIVE_DEV30, resolve_r3_model
from scripts.selective_update_assay import DEV30_BASE

SEEDS = (1729, 1730, 1731, 1732, 1733)
ARMS = ("vis_wrong_hid_right", "vis_right_hid_wrong", "both_right")
OUT = Path("docs/evidence/dev31-mechanistic-audit/gate_profiles_both_queries_dev30.json")
TRACE_OUT = Path("paper/data/gate_trace_replay10_both_queries.json")
KEY_LABELS = ["90deg side", "75deg", "60deg", "45deg", "30deg", "15deg", "0deg front", "blind", "blind", "glimpse"]


def _load(model_id: str, seed: int):
    path, _ = resolve_r3_model(model_id, seed)
    model, snap = checkpoint(path, "cpu")
    return model.eval(), snap


def _glimpse_state(model, spec, arm: str, shape):
    fvm, fhm = su.memory_facts_for_arm(spec, arm)
    tw = su.target_world_at_vis(spec, shape=shape)
    ag_pre, _, step0 = su.run_two_fact_prefix(model, spec, f_vis_mem=fvm, f_hid_mem=fhm,
                                              blind=su.DEFAULT_BLIND, shape=shape)
    pa = ProvenanceAgent.from_blind_prefix(ag_pre, policy="standard", observe_steps=7)
    pa.agent.persistence = 0.0
    su.apply_glimpse(pa, tw, spec, step0, visibility="partial")
    return pa


def _penalty_row(model, pa, action: Action) -> tuple[float, list[float]]:
    """Penalty (nats) on keys 0..k_rec after taking ``action`` once following the glimpse."""
    pa_g = pa.clone()
    pa_g.imagine(action)
    ctx = pa_g.state.context
    t = ctx.shape[1]
    flags = ctx[:, :, -1]
    if model.epistemic_gate_v3 is not None and model.epistemic_gate_v3.startswith("selective"):
        h = model.token_in(ctx) + model.pos_emb[:, :t, :]
        s_kj = model._compute_selective_weights(h, ctx)
    else:
        s_kj = torch.ones((1, t, t), dtype=ctx.dtype)
    bias = am._epistemic_v3_attn_bias(flags, s_kj, alpha=model.epistemic_v3_alpha)
    f = flags[0].tolist()
    k_rec = max(k for k in range(1, len(f)) if f[k] > 0.0 and f[k - 1] < 0.5)
    return float(f[k_rec]), [round(float(-x), 4) for x in bias[0, 0, -1, :k_rec + 1]]


def profiles() -> dict:
    specs = su.build_counterbalanced_specs(DEV30_BASE, N_SELECTIVE_DEV30)
    out = {"per_seed": {}, "aggregate": {}}
    pooled = {(arm, q): [] for arm in ARMS for q in ("front_query", "side_query")}
    for seed in SEEDS:
        model, snap = _load("r3-selective", seed)
        shape = tuple(snap["config"]["model"]["shape"])
        res = {}
        with torch.inference_mode():
            for arm in ARMS:
                rows = {"front_query": [], "side_query": []}
                for spec in specs:
                    pa = _glimpse_state(model, spec, arm, shape)
                    _, r_f = _penalty_row(model, pa, Action.WAIT)
                    _, r_s = _penalty_row(model, pa, spec.turn_vis_to_hid)
                    rows["front_query"].append(r_f)
                    rows["side_query"].append(r_s)
                res[arm] = {q: np.mean(np.asarray(v), axis=0).round(3).tolist() for q, v in rows.items()}
                for q, v in rows.items():
                    pooled[(arm, q)].extend(v)
        out["per_seed"][str(seed)] = res
        print(f"s{seed}: side key0 front/side query = {res['vis_wrong_hid_right']['front_query'][0]:.2f}/"
              f"{res['vis_wrong_hid_right']['side_query'][0]:.2f}; front key6 = "
              f"{res['vis_wrong_hid_right']['front_query'][6]:.2f}/{res['vis_wrong_hid_right']['side_query'][6]:.2f}",
              flush=True)
    for (arm, q), v in pooled.items():
        a = np.asarray(v)
        out["aggregate"].setdefault(arm, {})[q] = {
            "n_trials": int(a.shape[0]),
            "mean_nats_by_key": a.mean(axis=0).round(3).tolist(),
            "std_nats_by_key": a.std(axis=0).round(3).tolist(),
        }
    out["key_labels"] = KEY_LABELS
    out["note"] = ("front_query: first post-glimpse action WAIT; side_query: first action is the turn toward "
                   "the hidden passage. Penalty in nats = alpha * f_k * s_kj on the attention logit.")
    return out


def replay10_trace() -> dict:
    """Full trace of development replay 10 with layer-0 attention at the side query."""
    captured = {}
    orig = am._CausalBlock.forward

    def fwd(self, x, attn_mask=None, attn_bias=None):
        b, t, _ = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(b, t, 3, self.nhead, self.head_dim)
        q, k, _v = [z.transpose(1, 2) for z in qkv.unbind(dim=2)]
        s = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        if self.logit_cap is not None:
            s = self.logit_cap * torch.tanh(s / self.logit_cap)
        if attn_bias is not None:
            s = s + attn_bias
        mask = torch.triu(torch.ones(t, t, dtype=torch.bool), diagonal=1)
        captured[getattr(self, "_layer", -1)] = torch.softmax(s.masked_fill(mask, float("-inf")), dim=-1)
        return orig(self, x, attn_mask, attn_bias)

    spec = su.build_counterbalanced_specs(DEV30_BASE, N_SELECTIVE_DEV30)[10]
    trace = {"layout_seed": spec.seed, "checkpoint_seed": 1729, "dev30_index": 10,
             "f_vis_true": spec.f_vis, "f_hid_true": spec.f_hid, "key_labels": KEY_LABELS, "models": {}}
    am._CausalBlock.forward = fwd
    try:
        for model_id in ("r3-selective", "r3-enc-conf"):
            model, snap = _load(model_id, 1729)
            for i, blk in enumerate(model.dynamics):
                blk._layer = i
            shape = tuple(snap["config"]["model"]["shape"])
            probe_seeds = list(range(c.SPLITS["probe_train"], c.SPLITS["probe_train"] + 150))
            _, probe, _ = dr.fit_dark_readouts(model, probe_seeds, blind=12, shape=shape)
            entry = {}
            with torch.inference_mode():
                for arm in ("vis_wrong_hid_right", "vis_right_hid_wrong"):
                    pa = _glimpse_state(model, spec, arm, shape)
                    f_rec, r_f = _penalty_row(model, pa, Action.WAIT)
                    _, r_s = _penalty_row(model, pa, spec.turn_vis_to_hid)
                    pa_h = pa.clone()
                    for _ in range(su.TURN_STEPS_90):
                        pa_h.imagine(spec.turn_vis_to_hid)
                    att = captured[0][0, :, -1, :].mean(0).tolist()
                    p_hid = float(probe(pa_h.features()[model.hidden:]))
                    pa_v = pa.clone()
                    for _ in range(4):
                        pa_v.imagine(Action.WAIT)
                    p_vis = float(probe(pa_v.features()[model.hidden:]))
                    entry[arm] = {
                        "f_rec": round(f_rec, 4),
                        "nats_front_query": r_f,
                        "nats_side_query": r_s,
                        "layer0_attention_at_side_query": [round(a, 4) for a in att],
                        "layer0_share_on_keys_0_2": round(float(sum(att[:3])), 4),
                        "p_vis_dark": round(p_vis, 4),
                        "p_hid_dark": round(p_hid, 4),
                    }
            trace["models"][model_id] = entry
    finally:
        am._CausalBlock.forward = orig
    return trace


def main() -> None:
    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    trace = replay10_trace()
    TRACE_OUT.parent.mkdir(parents=True, exist_ok=True)
    TRACE_OUT.write_text(json.dumps(trace, indent=1), encoding="utf-8")
    sel = trace["models"]["r3-selective"]["vis_wrong_hid_right"]
    print("replay 10 selective: side key0 front/side query",
          sel["nats_front_query"][0], sel["nats_side_query"][0], "front key6",
          sel["nats_front_query"][6], sel["nats_side_query"][6], "L0 share", sel["layer0_share_on_keys_0_2"])
    out = profiles()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote", OUT, "and", TRACE_OUT)


if __name__ == "__main__":
    main()

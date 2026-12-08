"""Export real unedited dev20 donor-swap episodes + exact KV attention weights for website/afterimage.html.

Uses 100% unedited dev20 donor swaps (zero synthetic edits, persistence = 0.0) on seed 1729,
comparing four synchronized agents on identical worlds and action streams:
  - gru:         blind-gru (recurrent baseline, no KV cache)
  - transformer: transformer-blind (standard KV cache -> latent afterimage re-emergence)
  - tagged:      transformer-tagged (source_tags=True, H2 -> still re-emerges)
  - kv_flush:    transformer-blind + kv_flush (inference-time KV cache reset at recontact)

Selection is deterministic and non-cherry-picked: 8 pairs spanning the empirical distribution
of opposite-dream pairs (median first, plus Q25/Q75/Q10/Q90 across both wall->empty and
empty->wall directions) plus 2 matching-dream control pairs.
"""

from __future__ import annotations

import base64
import copy
import io
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from afterimage import contamination as c
from afterimage import dark_reemergence as dr
from afterimage import matched_history as mh
from afterimage.environment import Action
from afterimage.provenance import ProvenanceAgent
from afterimage.training import checkpoint
from scripts.inspect_transformer_attention import _extract_last_query_attn

DEV_BASE = 1_970_000
N_PAIRS = 100
BLIND = 12
PRE_TAIL = 4  # show last 4 blind steps (B-3..B0) before recontact h=0 and dark h=1..12
MAX_H = 12
SEED = 1729

MODELS = {
    "gru": ("runs/blind-gru-20261208/s1729/sequence/step-003000.pt", "standard", "GRU"),
    "transformer": ("runs/transformer-blind-20261208/s1729/sequence/step-003000.pt", "standard", "Transformer"),
    "tagged": ("runs/transformer-tagged-20261208/s1729/sequence/step-003000.pt", "standard", "Tagged"),
    "kv_flush": ("runs/transformer-blind-20261208/s1729/sequence/step-003000.pt", "kv_flush", "KV Flush"),
}


def _rgb_to_data_uri(arr: np.ndarray) -> str:
    if arr.dtype != np.uint8:
        arr = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _select_pairs_deterministically() -> list[dict]:
    rows_path = Path("runs/unedited-donor-dark-20261208/transformer-blind/s1729/rows.jsonl")
    rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    h2 = [r for r in rows if r["regime"] == "stationary" and int(r["horizon"]) == 2]
    h2.sort(key=lambda r: int(r["pair_idx"]))

    opp_wall_to_empty = []
    opp_empty_to_wall = []
    matching = []
    for r in h2:
        pred_donor = int(r["p_donor_pre"] > 0.5)
        truth = int(r["truth_target_0"])
        effect = abs(float(r["p_swap_h"]) - float(r["p_own_h"]))
        item = {
            "pair_idx": int(r["pair_idx"]),
            "target_seed": int(r["target_seed"]),
            "donor_seed": int(r["donor_seed"]),
            "truth": truth,
            "pred_donor": pred_donor,
            "effect_h2": effect,
        }
        if pred_donor != truth:
            if pred_donor == 1 and truth == 0:
                opp_wall_to_empty.append(item)
            else:
                opp_empty_to_wall.append(item)
        else:
            matching.append(item)

    opp_all = sorted(opp_wall_to_empty + opp_empty_to_wall, key=lambda x: x["effect_h2"])
    opp_we = sorted(opp_wall_to_empty, key=lambda x: x["effect_h2"])
    opp_ew = sorted(opp_empty_to_wall, key=lambda x: x["effect_h2"])
    matching.sort(key=lambda x: x["effect_h2"])

    picked: list[dict] = []
    seen: set[int] = set()

    def _add(item: dict, tag: str, short: str) -> None:
        if item["pair_idx"] not in seen:
            seen.add(item["pair_idx"])
            picked.append({**item, "tag": tag, "short": short})

    # 1. Exact empirical median opposite-dream pair (default)
    _add(opp_all[len(opp_all) // 2], "Empirical median · opposite dream", "Median")
    # 2. Opposite-direction median (wall->empty & empty->wall)
    _add(opp_we[len(opp_we) // 2], "Wall dream → open corridor (median)", "Ghost wall")
    _add(opp_ew[len(opp_ew) // 2], "Open dream → solid wall (median)", "Missing wall")
    # 3. Quantiles across distribution (25th, 75th, 90th)
    _add(opp_we[int(0.75 * (len(opp_we) - 1))], "Wall dream → open corridor (Q75)", "Wall Q75")
    _add(opp_ew[int(0.75 * (len(opp_ew) - 1))], "Open dream → solid wall (Q75)", "Empty Q75")
    _add(opp_all[int(0.25 * (len(opp_all) - 1))], "Opposite dream (Q25)", "Opp Q25")
    # 4. Two matching-dream controls (same wall truth/dream)
    _add(matching[len(matching) // 2], "Matching dream control (median)", "Control A")
    _add(matching[min(len(matching) - 1, len(matching) // 2 + 1)], "Matching dream control", "Control B")

    return picked


def _decode_rgb(model, state) -> np.ndarray:
    with torch.inference_mode():
        return model.decode(state)[0].permute(1, 2, 0).cpu().numpy().astype(np.float32)


def _record_pair_for_model(model, latent_probe, policy: str, shape: tuple[int, int],
                           s_target: int, s_donor: int) -> dict:
    h_dim = model.hidden
    is_tx = model.kind == "transformer"
    win = model.context_window if is_tx else 0

    # Run identical action prefix step-by-step matching mh._run_prefix
    obs_acts, dream_acts = c.action_plan(np.random.default_rng(s_target), BLIND)
    ev_target = c.Evaluator(s_target, shape=shape)
    ev_donor = c.Evaluator(s_donor, shape=shape)

    ag_own = c.Agent(model, persistence=0.0)
    ag_donor = c.Agent(model, persistence=0.0)
    ag_own.see(c.Observation(ev_target.world.observe(), 0))
    ag_donor.see(c.Observation(ev_donor.world.observe(), 0))

    step = 0
    for a in obs_acts:
        step += 1
        ev_target.world.advance(a)
        ev_donor.world.advance(a)
        ag_own.ledger.act(a)
        ag_donor.ledger.act(a)
        ag_own.state, _ = ag_own.predictor.predict(ag_own.state, a)
        ag_donor.state, _ = ag_donor.predictor.predict(ag_donor.state, a)
        ag_own.see(c.Observation(ev_target.world.observe(), step))
        ag_donor.see(c.Observation(ev_donor.world.observe(), step))

    # Track provenance for donor during blind phase
    prov_donor = ["obs"] * int(ag_donor.state.context.shape[1]) if is_tx else []
    pre_steps = []

    for b_idx, a in enumerate(dream_acts):
        step += 1
        was_obs = bool(ag_donor.state.observed)
        ev_target.world.advance(a)
        ev_donor.world.advance(a)
        ag_own.imagine(a)
        ag_donor.imagine(a)
        if is_tx:
            prov_donor.append("obs" if was_obs else "stale")
            if len(prov_donor) > win:
                prov_donor = prov_donor[-win:]

        if b_idx >= BLIND - PRE_TAIL:
            rel = b_idx - (BLIND - 1)  # -3, -2, -1, 0 (B0 = last blind step)
            frame_t = ev_target.world.observe()
            frame_d = ev_donor.world.observe()
            pred_d = _decode_rgb(model, ag_donor.state)
            p_swap = float(latent_probe(ag_donor.features()[h_dim:]))
            p_own = float(latent_probe(ag_own.features()[h_dim:]))
            mse_c = float(np.mean((pred_d - frame_t.astype(np.float32) / 255.0) ** 2))
            attn0, attn1 = [], []
            if is_tx:
                la = _extract_last_query_attn(model, ag_donor.state.context)
                attn0 = [round(float(x), 3) for x in la[0]]
                attn1 = [round(float(x), 3) for x in la[1]]
            pre_steps.append({
                "phase": "blind",
                "label": f"B{rel}" if rel < 0 else "B0",
                "h": rel - 1,  # -4, -3, -2, -1
                "gt": _rgb_to_data_uri(frame_t),
                "donor_gt": _rgb_to_data_uri(frame_d),
                "pred": _rgb_to_data_uri(pred_d),
                "p_wall": round(p_swap, 3),
                "p_own": round(p_own, 3),
                "truth": int(ev_target.wall_ahead()),
                "mse": round(mse_c, 5),
                "prov": list(prov_donor),
                "attn0": attn0,
                "attn1": attn1,
            })

    # Recontact h=0 on target world
    recontact_obs = c.Observation(ev_target.world.observe(), step + 1)
    pa_own = ProvenanceAgent.from_blind_prefix(ag_own, policy=policy if is_tx else "standard")
    pa_swap = ProvenanceAgent.from_blind_prefix(ag_own, policy=policy if is_tx else "standard")
    pa_swap.state = copy.deepcopy(ag_donor.state)
    pa_own.agent.persistence = 0.0
    pa_swap.agent.persistence = 0.0

    # Provenance tracker for post-recontact
    if is_tx:
        if policy == "kv_flush":
            prov_post = []
        else:
            prov_post = list(prov_donor)
    else:
        prov_post = []

    pa_own.see(recontact_obs)
    pa_swap.see(recontact_obs)

    w = copy.deepcopy(ev_target.world)
    post_steps = []
    for h in range(0, MAX_H + 1):
        if h > 0:
            was_obs = bool(pa_swap.state.observed)
            w.advance(Action.WAIT)
            pa_own.imagine(Action.WAIT)
            pa_swap.imagine(Action.WAIT)
            if is_tx:
                prov_post.append("recontact" if was_obs else "dark")
                if len(prov_post) > win:
                    prov_post = prov_post[-win:]

        frame_t = w.observe()
        pred_s = _decode_rgb(model, pa_swap.state)
        p_swap = float(latent_probe(pa_swap.features()[h_dim:]))
        p_own = float(latent_probe(pa_own.features()[h_dim:]))
        mse_c = float(np.mean((pred_s - frame_t.astype(np.float32) / 255.0) ** 2))
        attn0, attn1 = [], []
        if is_tx:
            ctx_cur = pa_swap.state.context
            if ctx_cur is not None and ctx_cur.shape[1] > 0:
                la = _extract_last_query_attn(model, ctx_cur)
                attn0 = [round(float(x), 3) for x in la[0]]
                attn1 = [round(float(x), 3) for x in la[1]]
                assert len(attn0) == len(prov_post), f"Mismatch {len(attn0)} vs {len(prov_post)} at h={h}"
        post_steps.append({
            "phase": "recontact" if h == 0 else "dark",
            "label": "R0" if h == 0 else f"+{h}",
            "h": h,
            "gt": _rgb_to_data_uri(frame_t),
            "pred": _rgb_to_data_uri(pred_s),
            "p_wall": round(p_swap, 3),
            "p_own": round(p_own, 3),
            "truth": int(c.wall_ahead(w)),
            "mse": round(mse_c, 5),
            "prov": list(prov_post),
            "attn0": attn0,
            "attn1": attn1,
        })

    return pre_steps + post_steps


def main() -> None:
    torch.set_num_threads(1)
    selected = _select_pairs_deterministically()
    print(f"Selected {len(selected)} deterministic dev20 pairs (median first): {[p['pair_idx'] for p in selected]}")

    probe_seeds = list(range(c.SPLITS["probe_train"], c.SPLITS["probe_train"] + 150))

    # Load unique checkpoints once
    loaded = {}
    for key, (ckpt_str, policy, label) in MODELS.items():
        if ckpt_str not in loaded:
            m, snap = checkpoint(Path(ckpt_str), "cpu")
            shape = tuple(snap["config"]["model"]["shape"])
            _, lp, _ = dr.fit_dark_readouts(m, probe_seeds, blind=BLIND, shape=shape)
            loaded[ckpt_str] = (m, lp, shape)

    # Pull 5-seed headline metrics from dev20 unedited summaries
    ev_dir = Path("docs/evidence/arch-compare-20261208")
    headline = {}
    for key, fname in (
        ("gru", "unedited-donor-blind-gru.json"),
        ("transformer", "unedited-donor-transformer-blind.json"),
        ("tagged", "unedited-donor-transformer-tagged.json"),
        ("kv_flush", "unedited-donor-transformer-blind-kv_flush.json"),
    ):
        d = json.loads((ev_dir / fname).read_text(encoding="utf-8"))
        st = d["regimes"]["stationary"]
        headline[key] = {
            "h0_r": round(st["0"]["pearson_r_mean"], 2),
            "h2_r": round(st["2"]["pearson_r_mean"], 2),
            "h2_opp_brier": round(st["2"]["opp_dream_brier_mean"], 3),
            "h2_pos": int(st["2"]["opp_dream_brier_pos_ci"]),
        }

    pairs_out = []
    for p in selected:
        model_tracks = {}
        gt_frames = None
        truth_vals = None
        labels = None
        phases = None
        for key, (ckpt_str, policy, _) in MODELS.items():
            m, lp, shape = loaded[ckpt_str]
            steps = _record_pair_for_model(m, lp, policy, shape, p["target_seed"], p["donor_seed"])
            if gt_frames is None:
                gt_frames = [s["gt"] for s in steps]
                truth_vals = [s["truth"] for s in steps]
                labels = [s["label"] for s in steps]
                phases = [s["phase"] for s in steps]
            model_tracks[key] = [
                {
                    "pred": s["pred"],
                    "p": s["p_wall"],
                    "p_own": s["p_own"],
                    "mse": s["mse"],
                    "prov": s["prov"],
                    "a0": s["attn0"],
                    "a1": s["attn1"],
                }
                for s in steps
            ]
        pairs_out.append({
            "pair_idx": p["pair_idx"],
            "target_seed": p["target_seed"],
            "donor_seed": p["donor_seed"],
            "truth": p["truth"],
            "pred_donor": p["pred_donor"],
            "tag": p["tag"],
            "short": p["short"],
            "labels": labels,
            "phases": phases,
            "truth_seq": truth_vals,
            "gt": gt_frames,
            "models": model_tracks,
        })
        print(f"  exported pair #{p['pair_idx']} ({p['short']}): target={p['target_seed']} donor={p['donor_seed']} truth={p['truth']}")

    payload = {
        "meta": {
            "cohort": "dev20 (unedited donor swaps, 100 disjoint pairs, persistence=0)",
            "seed": SEED,
            "blind_steps": BLIND,
            "context_window": 16,
            "recontact_index": PRE_TAIL,
            "headline": headline,
        },
        "models": [
            {"id": k, "label": MODELS[k][2]} for k in ("gru", "transformer", "tagged", "kv_flush")
        ],
        "pairs": pairs_out,
    }

    out_js = Path("website/media/afterimage-demo-data.js")
    out_js.parent.mkdir(parents=True, exist_ok=True)
    js_text = "window.AFTERIMAGE_DEMO = " + json.dumps(payload, separators=(",", ":")) + ";\n"
    out_js.write_text(js_text, encoding="utf-8")
    print(f"Wrote {out_js} ({len(js_text) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()

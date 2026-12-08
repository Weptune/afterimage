"""Export real unedited dev20 donor-swap episodes (R in {1, 2, 4, 8}) + exact KV attention weights.

Uses 100% unedited dev20 donor swaps (zero synthetic edits, persistence = 0.0) on seed 1729,
comparing four synchronized agents on identical worlds and action streams:
  - gru:         blind-gru (recurrent baseline, no KV cache)
  - transformer: transformer-blind (standard KV cache -> latent afterimage re-emergence)
  - tagged:      transformer-tagged (source_tags=True, H2 -> still re-emerges)
  - kv_flush:    transformer-blind + kv_flush (inference-time KV cache reset at recontact)

For each deterministically selected pair (empirical median first + opposite-direction medians,
quantiles, and matching control), exports R in {1, 2, 4, 8} consecutive real recontact frames
so users can watch R=4 cyan recontact tokens STILL get overpowered by stale crimson dream
tokens once darkness returns, until R=8 FIFO eviction or 1-frame KV Flush extinguishes it.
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

BLIND = 12
PRE_TAIL = 3          # B-2, B-1, B0 before recontact
R_COUNTS = (1, 2, 4, 8)
MAX_H = 8             # post-recontact dark steps +1..+8
SEED = 1729

MODELS = {
    "gru": ("runs/blind-gru-20261208/s1729/sequence/step-003000.pt", "standard", "GRU"),
    "transformer": ("runs/transformer-blind-20261208/s1729/sequence/step-003000.pt", "standard", "2L"),
    "tagged": ("runs/transformer-tagged-20261208/s1729/sequence/step-003000.pt", "standard", "Tagged"),
    "tx4l": ("runs/transformer-4L-blind-20261208/s1729/step-003000.pt", "standard", "4L"),
    "l0_flush": ("runs/transformer-blind-20261208/s1729/sequence/step-003000.pt", "l0_flush", "L0 Flush"),
    "kv_flush": ("runs/transformer-blind-20261208/s1729/sequence/step-003000.pt", "kv_flush", "KV Flush"),
}


def _rgb_to_data_uri(arr: np.ndarray) -> str:
    if arr.dtype != np.uint8:
        arr = np.clip(np.round(arr * 255.0), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _decode_rgb(model, state) -> np.ndarray:
    with torch.inference_mode():
        return model.decode(state)[0].permute(1, 2, 0).cpu().numpy().astype(np.float32)


def _select_pairs_deterministically() -> list[dict]:
    rows_path = Path("runs/unedited-donor-dark-20261208/transformer-blind/s1729/rows.jsonl")
    rows = [json.loads(line) for line in rows_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    h2 = [r for r in rows if r["regime"] == "stationary" and int(r["horizon"]) == 2]
    h2.sort(key=lambda r: int(r["pair_idx"]))

    opp_we, opp_ew, matching = [], [], []
    for r in h2:
        pred_donor = int(r["p_donor_pre"] > 0.5)
        truth = int(r["truth_target_0"])
        item = {
            "pair_idx": int(r["pair_idx"]),
            "target_seed": int(r["target_seed"]),
            "donor_seed": int(r["donor_seed"]),
            "truth": truth,
            "pred_donor": pred_donor,
            "effect_h2": abs(float(r["p_swap_h"]) - float(r["p_own_h"])),
        }
        if pred_donor != truth:
            (opp_we if pred_donor == 1 else opp_ew).append(item)
        else:
            matching.append(item)

    opp_all = sorted(opp_we + opp_ew, key=lambda x: x["effect_h2"])
    opp_we.sort(key=lambda x: x["effect_h2"])
    opp_ew.sort(key=lambda x: x["effect_h2"])
    matching.sort(key=lambda x: x["effect_h2"])

    picked: list[dict] = []
    seen: set[int] = set()

    def _add(item: dict, tag: str, short: str) -> None:
        if item["pair_idx"] not in seen:
            seen.add(item["pair_idx"])
            picked.append({**item, "tag": tag, "short": short})

    _add(opp_we[len(opp_we) // 2], "Wall dream → open corridor (median)", "Ghost wall")
    _add(opp_all[len(opp_all) // 2], "Empirical median · opposite dream", "Median")
    _add(opp_ew[len(opp_ew) // 2], "Open dream → solid wall (median)", "Missing wall")
    _add(opp_we[int(0.75 * (len(opp_we) - 1))], "Wall dream → open corridor (Q75)", "Wall Q75")
    _add(opp_ew[int(0.75 * (len(opp_ew) - 1))], "Open dream → solid wall (Q75)", "Empty Q75")
    _add(matching[len(matching) // 2], "Matching dream control (median)", "Control")
    return picked


def _record_pair_all_r(model, latent_probe, policy: str, shape: tuple[int, int],
                       s_target: int, s_donor: int) -> dict:
    h_dim = model.hidden
    is_tx = model.kind == "transformer"
    win = model.context_window if is_tx else 0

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

    prov_donor = ["obs"] * int(ag_donor.state.context.shape[1]) if is_tx else []
    pre_steps = []
    pre_gt = []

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
            rel = b_idx - (BLIND - 1)
            frame_t = ev_target.world.observe()
            pred_d = _decode_rgb(model, ag_donor.state)
            p_swap = float(latent_probe(ag_donor.features()[h_dim:]))
            p_own = float(latent_probe(ag_own.features()[h_dim:]))
            mse_c = float(np.mean((pred_d - frame_t.astype(np.float32) / 255.0) ** 2))
            attn0, attn1 = [], []
            if is_tx:
                la = _extract_last_query_attn(model, ag_donor.state.context)
                attn0 = [round(float(x), 3) for x in la[0]]
                attn1 = [round(float(x), 3) for x in la[1]]
            pre_gt.append(_rgb_to_data_uri(frame_t))
            pre_steps.append({
                "phase": "blind",
                "label": f"B{rel}" if rel < 0 else "B0",
                "pred": _rgb_to_data_uri(pred_d),
                "p": round(p_swap, 3),
                "p_own": round(p_own, 3),
                "mse": round(mse_c, 5),
                "prov": list(prov_donor),
                "a0": attn0,
                "a1": attn1,
            })

    # Target frame is stationary across recontact & dark steps
    target_frame = ev_target.world.observe()
    target_gt_uri = _rgb_to_data_uri(target_frame)
    truth_0 = int(ev_target.wall_ahead())

    pa_own = ProvenanceAgent.from_blind_prefix(ag_own, policy=policy if is_tx else "standard")
    pa_swap = ProvenanceAgent.from_blind_prefix(ag_own, policy=policy if is_tx else "standard")
    pa_swap.state = copy.deepcopy(ag_donor.state)
    pa_own.agent.persistence = 0.0
    pa_swap.agent.persistence = 0.0

    prov_run = list(prov_donor) if is_tx else []
    rec_steps_prefix = []
    by_r = {}
    cur_step = step

    for r_idx in range(1, max(R_COUNTS) + 1):
        if r_idx > 1:
            was_obs = bool(pa_swap.state.observed)
            pa_own.imagine(Action.WAIT)
            pa_swap.imagine(Action.WAIT)
            if is_tx:
                prov_run.append("recontact" if was_obs else "dark")
                if len(prov_run) > win:
                    prov_run = prov_run[-win:]
        cur_step += 1
        obs = c.Observation(target_frame, cur_step)
        pa_own.see(obs)
        pa_swap.see(obs)
        if is_tx and policy == "kv_flush":
            prov_run = []

        pred_s = _decode_rgb(model, pa_swap.state)
        p_swap = float(latent_probe(pa_swap.features()[h_dim:]))
        p_own = float(latent_probe(pa_own.features()[h_dim:]))
        mse_c = float(np.mean((pred_s - target_frame.astype(np.float32) / 255.0) ** 2))
        attn0, attn1 = [], []
        if is_tx and pa_swap.state.context is not None and pa_swap.state.context.shape[1] > 0:
            la = _extract_last_query_attn(model, pa_swap.state.context)
            attn0 = [round(float(x), 3) for x in la[0]]
            attn1 = [round(float(x), 3) for x in la[-1]]
        rec_steps_prefix.append({
            "phase": "recontact",
            "label": f"R{r_idx}" if r_idx > 1 else "R0",
            "pred": _rgb_to_data_uri(pred_s),
            "p": round(p_swap, 3),
            "p_own": round(p_own, 3),
            "mse": round(mse_c, 5),
            "prov": list(prov_run),
            "a0": attn0,
            "a1": attn1,
        })

        if r_idx in R_COUNTS:
            a_own = pa_own.clone()
            a_swap = pa_swap.clone()
            p_dark = list(prov_run)
            dark_steps = []
            for h in range(1, MAX_H + 1):
                was_obs = bool(a_swap.state.observed)
                a_own.imagine(Action.WAIT)
                a_swap.imagine(Action.WAIT)
                if is_tx:
                    p_dark.append("recontact" if was_obs else "dark")
                    if len(p_dark) > win:
                        p_dark = p_dark[-win:]
                pred_d = _decode_rgb(model, a_swap.state)
                p_sw = float(latent_probe(a_swap.features()[h_dim:]))
                p_ow = float(latent_probe(a_own.features()[h_dim:]))
                mse_d = float(np.mean((pred_d - target_frame.astype(np.float32) / 255.0) ** 2))
                da0, da1 = [], []
                if is_tx and a_swap.state.context is not None and a_swap.state.context.shape[1] > 0:
                    la = _extract_last_query_attn(model, a_swap.state.context)
                    if policy == "l0_flush":
                        # Reflect actual masked L0 attention (pre-recontact slots zeroed in L0 softmax)
                        raw0 = np.array(la[0], dtype=np.float64)
                        keep = np.array([p in ("recontact", "dark") for p in p_dark], dtype=np.float64)
                        m0 = raw0 * keep
                        if m0.sum() > 0:
                            m0 = m0 / m0.sum()
                        da0 = [round(float(x), 3) for x in m0]
                    else:
                        da0 = [round(float(x), 3) for x in la[0]]
                    da1 = [round(float(x), 3) for x in la[-1]]
                dark_steps.append({
                    "phase": "dark",
                    "label": f"+{h}",
                    "pred": _rgb_to_data_uri(pred_d),
                    "p": round(p_sw, 3),
                    "p_own": round(p_ow, 3),
                    "mse": round(mse_d, 5),
                    "prov": list(p_dark),
                    "a0": da0,
                    "a1": da1,
                })
            # For R=1 label is R0; for R>1 labels are R1..R<R>
            rec_labeled = [
                {**s, "label": "R0" if r_idx == 1 else f"R{idx + 1}"}
                for idx, s in enumerate(rec_steps_prefix)
            ]
            by_r[str(r_idx)] = pre_steps + rec_labeled + dark_steps

    return {"pre_gt": pre_gt, "target_gt": target_gt_uri, "truth": truth_0, "by_r": by_r}


def main() -> None:
    torch.set_num_threads(1)
    selected = _select_pairs_deterministically()
    print(f"Selected {len(selected)} deterministic dev20 pairs: {[p['pair_idx'] for p in selected]}")

    probe_seeds = list(range(c.SPLITS["probe_train"], c.SPLITS["probe_train"] + 150))
    loaded = {}
    for key, (ckpt_str, policy, _) in MODELS.items():
        if ckpt_str not in loaded:
            m, snap = checkpoint(Path(ckpt_str), "cpu")
            shape = tuple(snap["config"]["model"]["shape"])
            _, lp, _ = dr.fit_dark_readouts(m, probe_seeds, blind=BLIND, shape=shape)
            loaded[ckpt_str] = (m, lp, shape)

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
    layer_ab = json.loads((ev_dir / "unedited-layer-ablation.json").read_text(encoding="utf-8"))
    if "transformer-4L-blind" in layer_ab:
        c4 = layer_ab["transformer-4L-blind"]["configs"]["standard"]["2"]
        headline["tx4l"] = {
            "h0_r": round(layer_ab["transformer-4L-blind"]["configs"]["standard"]["0"]["pearson_r_mean"], 2),
            "h2_r": round(c4["pearson_r_mean"], 2),
            "h2_opp_brier": round(c4["opp_brier_mean"], 3),
            "h2_pos": int(c4["opp_brier_pos_ci"]),
        }
    if "transformer-blind" in layer_ab:
        cl0 = layer_ab["transformer-blind"]["configs"]["flush_L0_only"]["2"]
        headline["l0_flush"] = {
            "h0_r": headline["transformer"]["h0_r"],
            "h2_r": round(cl0["pearson_r_mean"], 2),
            "h2_opp_brier": round(cl0["opp_brier_mean"], 3),
            "h2_pos": int(cl0["opp_brier_pos_ci"]),
        }

    pairs_out = []
    for p in selected:
        model_tracks = {}
        pre_gt, target_gt, truth_0 = None, None, None
        meta_by_r = {}
        for key, (ckpt_str, policy, _) in MODELS.items():
            m, lp, shape = loaded[ckpt_str]
            rec = _record_pair_all_r(m, lp, policy, shape, p["target_seed"], p["donor_seed"])
            if pre_gt is None:
                pre_gt = rec["pre_gt"]
                target_gt = rec["target_gt"]
                truth_0 = rec["truth"]
                for rk, steps in rec["by_r"].items():
                    meta_by_r[rk] = {
                        "labels": [s["label"] for s in steps],
                        "phases": [s["phase"] for s in steps],
                        "recontact_start": PRE_TAIL,
                        "dark_start": PRE_TAIL + int(rk),
                    }
            model_tracks[key] = {
                rk: [
                    {
                        "pred": s["pred"],
                        "p": s["p"],
                        "p_own": s["p_own"],
                        "mse": s["mse"],
                        "prov": s["prov"],
                        "a0": s["a0"],
                        "a1": s["a1"],
                    }
                    for s in steps
                ]
                for rk, steps in rec["by_r"].items()
            }
        pairs_out.append({
            "pair_idx": p["pair_idx"],
            "target_seed": p["target_seed"],
            "donor_seed": p["donor_seed"],
            "truth": truth_0,
            "pred_donor": p["pred_donor"],
            "tag": p["tag"],
            "short": p["short"],
            "pre_gt": pre_gt,
            "target_gt": target_gt,
            "meta_by_r": meta_by_r,
            "models": model_tracks,
        })
        print(f"  exported pair #{p['pair_idx']} ({p['short']}): R={list(R_COUNTS)}")

    payload = {
        "meta": {
            "cohort": "dev20 (unedited donor swaps, 100 disjoint pairs, persistence=0)",
            "seed": SEED,
            "blind_steps": BLIND,
            "context_window": 16,
            "r_counts": list(R_COUNTS),
            "headline": headline,
        },
        "models": [{"id": k, "label": MODELS[k][2]} for k in ("gru", "transformer", "tagged", "tx4l", "l0_flush", "kv_flush")],
        "pairs": pairs_out,
    }

    out_js = Path("website/media/afterimage-demo-data.js")
    out_js.parent.mkdir(parents=True, exist_ok=True)
    js_text = "window.AFTERIMAGE_DEMO = " + json.dumps(payload, separators=(",", ":")) + ";\n"
    out_js.write_text(js_text, encoding="utf-8")
    print(f"Wrote {out_js} ({len(js_text) / 1024:.1f} KB)")


if __name__ == "__main__":
    main()

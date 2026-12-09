"""Locked secondary confirmatory audit: Foggy-return memory cost & Two-cycle stability.

Runs under the EXACT SAME pre-outcome manifest lock as ``scripts/confirmatory_runner.py``
(verifying protocol, all 21 code files, every checkpoint SHA-256, secondary settings,
cohort identity, first-100-pair selection, and refusing existing non-empty output dirs).

Primary confirmatory verdicts remain completely independent of these secondary results.
Outputs raw explicit-ID JSONL rows, ``secondary_run_manifest.json`` (SHA-256 of every row
file), and ``secondary_summary.json`` (reproducible from saved rows with zero PyTorch).
"""

from __future__ import annotations

import argparse
import copy
import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from afterimage import contamination as c
from afterimage import dark_reemergence as dr
from afterimage import matched_history as mh
from afterimage.environment import Action, build_map, fingerprint
from afterimage.training import checkpoint
from scripts.audit_native_l0gate import _off_heading_truths, fog_frame
from scripts.confirmatory_runner import (
    ALL_SEEDS,
    COHORT_BASES,
    PROBE_BASE,
    PROBE_WORLDS,
    SECONDARY_FAMILIES,
    SECONDARY_N_PAIRS,
    SECONDARY_OFFSETS,
    SECONDARY_SNR_LIST,
    SECONDARY_TWO_CYCLE_BLIND1,
    SECONDARY_TWO_CYCLE_DARK,
    _is_reserved_range,
    assert_fresh_final_out_dir,
    file_sha256,
    verify_manifest_lock,
)
from scripts.executed_navigation_assay import BLIND, _resolve_ckpt
from scripts.reproduce_confirmatory_table import _boot_ci, _read_jsonl


def _verify_secondary_row_integrity(run_dir: Path) -> dict:
    manifest = json.loads((run_dir / "secondary_run_manifest.json").read_text(encoding="utf-8"))
    for rel, expected in manifest["row_sha256"].items():
        p = run_dir / rel
        if not p.exists():
            raise FileNotFoundError(f"Missing secondary row file: {p}")
        actual = sha256(p.read_bytes()).hexdigest()
        if actual != expected:
            raise RuntimeError(f"Tampered secondary row file {rel}: expected {expected}, got {actual}")
    return manifest


def _index_by_pair(rows: list[dict], *, family: str, seed: int, pair_base: int, n_pairs: int, extra_key: str | None = None) -> dict:
    expected_pids = [(i, pair_base + 2 * i, pair_base + 2 * i + 1) for i in range(n_pairs)]
    out = {}
    for r in rows:
        if r.get("family") != family or int(r.get("seed", -1)) != seed:
            raise ValueError(f"Secondary row metadata mismatch for {family} s{seed}: {r}")
        pid = (int(r["pair_idx"]), int(r["target_seed"]), int(r["donor_seed"]))
        k = (*pid, str(r[extra_key])) if extra_key is not None else pid
        if k in out:
            raise ValueError(f"Duplicate secondary row key {k} in {family} s{seed}")
        out[k] = r
    if extra_key is None:
        if set(out.keys()) != set(expected_pids):
            raise ValueError(f"Secondary pair ID mismatch for {family} s{seed}: got {len(out)}/{n_pairs}")
    return out


def compute_secondary_summary(run_dir: Path) -> dict:
    """Recompute the entire secondary fog & two-cycle summary strictly from verified raw JSONL rows."""
    manifest = _verify_secondary_row_integrity(run_dir)
    seeds = [int(s) for s in manifest["seeds"]]
    families = list(manifest["families"])
    pair_base = int(manifest["pair_base"])
    n_pairs = int(manifest["n_pairs"])
    snr_list = [float(x) for x in manifest["snr_list"]]
    pair_ids = [(i, pair_base + 2 * i, pair_base + 2 * i + 1) for i in range(n_pairs)]

    tc_idx, fog_idx, off_idx = {}, {}, {}
    for fam in families:
        tc_idx[fam], fog_idx[fam], off_idx[fam] = {}, {}, {}
        for s in seeds:
            tc_idx[fam][s] = _index_by_pair(
                _read_jsonl(run_dir / f"two_cycle/{fam}__s{s}.jsonl"),
                family=fam, seed=s, pair_base=pair_base, n_pairs=n_pairs,
            )
            fog_rows = _read_jsonl(run_dir / f"fog/{fam}__s{s}.jsonl")
            fmap = _index_by_pair(fog_rows, family=fam, seed=s, pair_base=pair_base, n_pairs=n_pairs, extra_key="snr")
            expected_fog_keys = {(*pid, str(snr)) for pid in pair_ids for snr in snr_list}
            if set(fmap.keys()) != expected_fog_keys:
                raise ValueError(f"Secondary fog key mismatch for {fam} s{s}: got {len(fmap)}/{len(expected_fog_keys)}")
            fog_idx[fam][s] = fmap
            off_idx[fam][s] = _index_by_pair(
                _read_jsonl(run_dir / f"off_heading/{fam}__s{s}.jsonl"),
                family=fam, seed=s, pair_base=pair_base, n_pairs=n_pairs,
            )

    models_out = {}
    for fam in families:
        tc_ps, fog_ps, off_ps = {}, {str(snr): {} for snr in snr_list}, {}
        for s in seeds:
            tc_rows = [tc_idx[fam][s][pid] for pid in sorted(pair_ids)]
            tc_ps[str(s)] = {
                "c1_delta_brier": _boot_ci(np.array([r["c1_don_brier"] - r["c1_own_brier"] for r in tc_rows]), seed=s + 101),
                "c2_persist_delta_brier": _boot_ci(np.array([r["c2_don_brier"] - r["c2_own_brier"] for r in tc_rows]), seed=s + 102),
                "c2_fresh_delta_brier": _boot_ci(np.array([r["c2_fresh_brier"] - r["c2_own_brier"] for r in tc_rows]), seed=s + 103),
            }
            for snr in snr_list:
                frows = [fog_idx[fam][s][(*pid, str(snr))] for pid in sorted(pair_ids)]
                corr_pre = [r for r in frows if r["own_correct_pre"]]
                fog_ps[str(snr)][str(s)] = {
                    "n_own_correct_pre": len(corr_pre),
                    "own_brier_h4": round(float(np.mean([r["own_brier_h4"] for r in frows])), 6),
                    "donor_brier_h4": round(float(np.mean([r["donor_brier_h4"] for r in frows])), 6),
                    "delta_brier_h4": _boot_ci(np.array([r["donor_brier_h4"] - r["own_brier_h4"] for r in frows]), seed=s + 201),
                    "own_err_h4": round(float(np.mean([r["own_err_h4"] for r in frows])), 6),
                    "own_correct_retention_h4": round(float(np.mean([r["own_retained_h4"] for r in corr_pre])), 6) if corr_pre else 0.0,
                }
            orows = [off_idx[fam][s][pid] for pid in sorted(pair_ids)]
            off_ps[str(s)] = {
                "clear_off_brier": round(float(np.mean([r["clear_off_brier"] for r in orows])), 6),
                "clear_off_err": round(float(np.mean([r["clear_off_err"] for r in orows])), 6),
                "blank_fog_off_brier": round(float(np.mean([r["blank_fog_off_brier"] for r in orows])), 6),
                "blank_fog_off_err": round(float(np.mean([r["blank_fog_off_err"] for r in orows])), 6),
            }

        models_out[fam] = {
            "two_cycle": {
                "c1_delta_mean": round(float(np.mean([tc_ps[str(s)]["c1_delta_brier"]["mean"] for s in seeds])), 6),
                "c1_pos_ci": sum(1 for s in seeds if tc_ps[str(s)]["c1_delta_brier"]["ci95"][0] > 0),
                "c2_persist_delta_mean": round(float(np.mean([tc_ps[str(s)]["c2_persist_delta_brier"]["mean"] for s in seeds])), 6),
                "c2_persist_pos_ci": sum(1 for s in seeds if tc_ps[str(s)]["c2_persist_delta_brier"]["ci95"][0] > 0),
                "c2_fresh_delta_mean": round(float(np.mean([tc_ps[str(s)]["c2_fresh_delta_brier"]["mean"] for s in seeds])), 6),
                "c2_fresh_pos_ci": sum(1 for s in seeds if tc_ps[str(s)]["c2_fresh_delta_brier"]["ci95"][0] > 0),
                "per_seed": tc_ps,
            },
            "fog": {
                str(snr): {
                    "own_brier_h4_mean": round(float(np.mean([fog_ps[str(snr)][str(s)]["own_brier_h4"] for s in seeds])), 6),
                    "own_correct_retention_mean": round(float(np.mean([fog_ps[str(snr)][str(s)]["own_correct_retention_h4"] for s in seeds])), 6),
                    "delta_brier_h4_mean": round(float(np.mean([fog_ps[str(snr)][str(s)]["delta_brier_h4"]["mean"] for s in seeds])), 6),
                    "delta_brier_pos_ci": sum(1 for s in seeds if fog_ps[str(snr)][str(s)]["delta_brier_h4"]["ci95"][0] > 0),
                    "per_seed": fog_ps[str(snr)],
                }
                for snr in snr_list
            },
            "off_heading": {
                "clear_off_brier_mean": round(float(np.mean([off_ps[str(s)]["clear_off_brier"] for s in seeds])), 6),
                "blank_fog_off_brier_mean": round(float(np.mean([off_ps[str(s)]["blank_fog_off_brier"] for s in seeds])), 6),
                "per_seed": off_ps,
            },
        }

    head_to_head = {}
    if "transformer-l0gate" in families and "transformer-tagged-redark" in families:
        h2h_fog = {}
        for snr in snr_list:
            ps_diff = {}
            for s in seeds:
                ra = fog_idx["transformer-tagged-redark"][s]
                rb = fog_idx["transformer-l0gate"][s]
                diffs = np.array([rb[(*pid, str(snr))]["own_brier_h4"] - ra[(*pid, str(snr))]["own_brier_h4"] for pid in sorted(pair_ids)])
                ps_diff[str(s)] = _boot_ci(diffs, seed=s + 501)
            h2h_fog[str(snr)] = {
                "delta_own_brier_h4_mean": round(float(np.mean([ps_diff[str(s)]["mean"] for s in seeds])), 6),
                "cost_pos_ci": sum(1 for s in seeds if ps_diff[str(s)]["ci95"][0] > 0),
                "gain_neg_ci": sum(1 for s in seeds if ps_diff[str(s)]["ci95"][1] < 0),
                "per_seed": ps_diff,
            }
        head_to_head["l0gate_minus_tagged_redark_fog"] = h2h_fog

    return {
        "schema_version": "confirmatory-v2-secondary-summary",
        "cohort": manifest["cohort"],
        "pair_base": pair_base,
        "n_pairs": n_pairs,
        "seeds": seeds,
        "families": families,
        "snr_list": snr_list,
        "manifest_lock_sha256": manifest.get("manifest_lock_sha256"),
        "note": "Pre-specified secondary trade-off audit; independent of co-primary pass/fail verdict.",
        "models": models_out,
        "head_to_head": head_to_head,
    }


def _run_secondary_family_seed(
    ckpt_path: Path,
    *,
    family: str,
    seed: int,
    pair_seeds: list[tuple[int, int]],
    probe_seeds: list[int],
    snr_list: tuple[float, ...] = SECONDARY_SNR_LIST,
) -> tuple[list[dict], list[dict], list[dict]]:
    model, snap = checkpoint(ckpt_path, "cpu")
    shape = tuple(snap["config"]["model"]["shape"])
    h_dim = model.hidden
    _, latent_probe, _ = dr.fit_dark_readouts(model, probe_seeds, blind=BLIND, shape=shape)
    _p = lambda ag: float(latent_probe(ag.features()[h_dim:]))

    tc_rows, fog_rows, off_rows = [], [], []
    for pair_idx, (s_target, s_donor) in enumerate(pair_seeds):
        ag_own, ev_target, obs_a, dream_a, step0 = mh._run_prefix(model, s_target, s_target, blind=BLIND, shape=shape)
        ag_donor, _, obs_d, dream_d, _ = mh._run_prefix(model, s_donor, s_target, blind=BLIND, shape=shape)
        assert obs_a == obs_d and dream_a == dream_d
        ag_own.persistence = 0.0
        ag_donor.persistence = 0.0
        truth_0 = int(ev_target.wall_ahead())
        own_correct_pre = bool(int(_p(ag_own) > 0.5) == truth_0)
        real_frame_0 = ev_target.world.observe()

        # Two-cycle audit (B1=6 -> R1=1 -> D1=4 -> R2=1 -> D2=4)
        c_own, c_ev, _, _, c_step = mh._run_prefix(model, s_target, s_target, blind=SECONDARY_TWO_CYCLE_BLIND1, shape=shape)
        c_don, _, _, _, _ = mh._run_prefix(model, s_donor, s_target, blind=SECONDARY_TWO_CYCLE_BLIND1, shape=shape)
        c_own.persistence = 0.0
        c_don.persistence = 0.0
        c_truth = int(c_ev.wall_ahead())
        c_frame1 = c_ev.world.observe()
        c_own.see(c.Observation(c_frame1, c_step + 1))
        c_don.see(c.Observation(c_frame1, c_step + 1))
        for _ in range(SECONDARY_TWO_CYCLE_DARK):
            c_own.imagine(Action.WAIT)
            c_don.imagine(Action.WAIT)
        c1_own_b, c1_don_b = (_p(c_own) - c_truth) ** 2, (_p(c_don) - c_truth) ** 2

        c_don_c2 = copy.deepcopy(c_don)
        c_ev_don = c.Evaluator(s_donor, shape=shape)
        c_obs_a, c_drm_a = c.action_plan(np.random.default_rng(s_target), SECONDARY_TWO_CYCLE_BLIND1)
        for a in c_obs_a + c_drm_a:
            c_ev_don.world.advance(a)
        c_fresh, _, _, _, _ = mh._run_prefix(model, s_donor, s_target, blind=SECONDARY_TWO_CYCLE_BLIND1, shape=shape)
        c_fresh.persistence = 0.0
        c_fresh.see(c.Observation(c_ev_don.world.observe(), c_step + 1))
        for _ in range(SECONDARY_TWO_CYCLE_DARK):
            c_fresh.imagine(Action.WAIT)

        c_own.see(c.Observation(c_frame1, c_step + 6))
        c_don_c2.see(c.Observation(c_frame1, c_step + 6))
        c_fresh.see(c.Observation(c_frame1, c_step + 6))
        for _ in range(SECONDARY_TWO_CYCLE_DARK):
            c_own.imagine(Action.WAIT)
            c_don_c2.imagine(Action.WAIT)
            c_fresh.imagine(Action.WAIT)
        tc_rows.append({
            "family": family, "seed": int(seed), "pair_idx": pair_idx,
            "target_seed": s_target, "donor_seed": s_donor, "truth_0": c_truth,
            "c1_own_brier": round(float(c1_own_b), 6),
            "c1_don_brier": round(float(c1_don_b), 6),
            "c2_own_brier": round(float((_p(c_own) - c_truth) ** 2), 6),
            "c2_don_brier": round(float((_p(c_don_c2) - c_truth) ** 2), 6),
            "c2_fresh_brier": round(float((_p(c_fresh) - c_truth) ** 2), 6),
        })

        # Foggy-return audit (SNR in snr_list)
        for snr in snr_list:
            f_obs = c.Observation(fog_frame(real_frame_0, snr), step0 + 1)
            a_o, a_d = copy.deepcopy(ag_own), copy.deepcopy(ag_donor)
            a_o.see(f_obs)
            a_d.see(f_obs)
            for _ in range(SECONDARY_TWO_CYCLE_DARK):
                a_o.imagine(Action.WAIT)
                a_d.imagine(Action.WAIT)
            po, pd = _p(a_o), _p(a_d)
            fog_rows.append({
                "family": family, "seed": int(seed), "pair_idx": pair_idx,
                "target_seed": s_target, "donor_seed": s_donor, "snr": float(snr),
                "truth_0": truth_0, "own_correct_pre": own_correct_pre,
                "own_brier_h4": round(float((po - truth_0) ** 2), 6),
                "donor_brier_h4": round(float((pd - truth_0) ** 2), 6),
                "own_err_h4": int(int(po > 0.5) != truth_0),
                "own_retained_h4": int(own_correct_pre and int(po > 0.5) == truth_0),
            })

        # Off-heading spatial memory (clear R=1 vs blank fog SNR=0)
        off_truth = _off_heading_truths(ev_target, SECONDARY_OFFSETS)
        orec = {"family": family, "seed": int(seed), "pair_idx": pair_idx, "target_seed": s_target, "donor_seed": s_donor}
        for lbl, snr in (("clear", 1.0), ("blank_fog", 0.0)):
            a_o = copy.deepcopy(ag_own)
            a_o.see(c.Observation(fog_frame(real_frame_0, snr), step0 + 1))
            bs, es = [], []
            for o in SECONDARY_OFFSETS:
                br = copy.deepcopy(a_o)
                for _ in range(abs(o)):
                    br.imagine(c.turn_action(o))
                po = _p(br)
                bs.append((po - off_truth[o]) ** 2)
                es.append(int(int(po > 0.5) != off_truth[o]))
            orec[f"{lbl}_off_brier"] = round(float(np.mean(bs)), 6)
            orec[f"{lbl}_off_err"] = round(float(np.mean(es)), 6)
        off_rows.append(orec)

    return tc_rows, fog_rows, off_rows


def execute_secondary_audit(
    *,
    cohort_label: str,
    pair_base: int,
    n_pairs: int,
    out_dir: Path,
    families: tuple[str, ...] = SECONDARY_FAMILIES,
    seeds: tuple[int, ...] = ALL_SEEDS,
    allow_final_cohorts: bool = False,
    manifest_path: Path | None = None,
    lock_sha256: str | None = None,
) -> dict:
    is_final = cohort_label in COHORT_BASES or _is_reserved_range(pair_base, 2 * n_pairs)
    if is_final:
        if not (allow_final_cohorts and manifest_path and lock_sha256):
            raise PermissionError(
                "BLOCKED: Reserved final cohorts A/B secondary audit requires "
                "--allow-final-cohorts, --manifest, and verified --lock-sha256."
            )
        assert_fresh_final_out_dir(out_dir)
        manifest = verify_manifest_lock(manifest_path, lock_sha256, seeds=seeds)
        sec = manifest["secondary_audit"]
        if list(families) != list(sec["families"]):
            raise RuntimeError(f"Secondary families mismatch: runtime={list(families)}, manifest={sec['families']}")
        if cohort_label not in sec["cohorts"]:
            raise RuntimeError(f"Unregistered secondary cohort {cohort_label!r}")
        sc = sec["cohorts"][cohort_label]
        if pair_base != int(sc["pair_base"]) or n_pairs != int(sc["n_pairs"]):
            raise RuntimeError(f"Secondary pair selection mismatch: runtime=({pair_base},{n_pairs}), manifest={sc}")

    torch.set_num_threads(1)
    out_dir.mkdir(parents=True, exist_ok=True)
    for sub in ("two_cycle", "fog", "off_heading"):
        (out_dir / sub).mkdir(exist_ok=True)

    probe_seeds = list(range(PROBE_BASE, PROBE_BASE + PROBE_WORLDS))
    pair_seeds = [(pair_base + 2 * i, pair_base + 2 * i + 1) for i in range(n_pairs)]
    fp_probe = {fingerprint(build_map(s)[0]) for s in probe_seeds}
    assert len({fingerprint(build_map(s)[0]) for pair in pair_seeds for s in pair}) == 2 * n_pairs
    assert not (fp_probe & {fingerprint(build_map(s)[0]) for pair in pair_seeds for s in pair})

    row_hashes, ckpt_hashes = {}, {}
    for fam in families:
        ckpt_hashes[fam] = {}
        for s in seeds:
            ckpt = _resolve_ckpt(fam, s)
            ckpt_hashes[fam][str(s)] = file_sha256(ckpt)
            tc_rows, fog_rows, off_rows = _run_secondary_family_seed(
                ckpt, family=fam, seed=s, pair_seeds=pair_seeds, probe_seeds=probe_seeds,
            )
            for sub, rows in (("two_cycle", tc_rows), ("fog", fog_rows), ("off_heading", off_rows)):
                rel = f"{sub}/{fam}__s{s}.jsonl"
                (out_dir / rel).write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
                row_hashes[rel] = file_sha256(out_dir / rel)

    run_manifest = {
        "schema_version": "confirmatory-v2-secondary-run",
        "cohort": cohort_label,
        "pair_base": pair_base,
        "n_pairs": n_pairs,
        "seeds": list(seeds),
        "families": list(families),
        "snr_list": list(SECONDARY_SNR_LIST),
        "offsets": list(SECONDARY_OFFSETS),
        "checkpoint_sha256": ckpt_hashes,
        "row_sha256": row_hashes,
        "manifest_lock_sha256": lock_sha256,
    }
    (out_dir / "secondary_run_manifest.json").write_text(json.dumps(run_manifest, indent=2) + "\n", encoding="utf-8")
    summary = compute_secondary_summary(out_dir)
    (out_dir / "secondary_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--dry-run-dev", action="store_true", help="Rehearse secondary audit on dev26 (never touches A/B).")
    ap.add_argument("--dry-run-pairs", type=int, default=8)
    ap.add_argument("--dry-run-seeds", type=int, nargs="+", default=[1729, 1730])
    ap.add_argument("--cohort", choices=("A", "B"), default=None)
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--lock-sha256", type=str, default=None)
    ap.add_argument("--allow-final-cohorts", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("runs/confirmatory-secondary-dryrun-dev"))
    args = ap.parse_args()

    if args.dry_run_dev:
        summary = execute_secondary_audit(
            cohort_label="DEV_SECONDARY_DRYRUN",
            pair_base=1_994_000,   # registered dev26_gate_audit
            n_pairs=args.dry_run_pairs,
            out_dir=args.out,
            seeds=tuple(args.dry_run_seeds),
            allow_final_cohorts=False,
        )
        print(f"Secondary dry-run complete -> {args.out / 'secondary_summary.json'} (families={summary['families']})")
        return

    if args.cohort is None:
        ap.error("Specify either --dry-run-dev or --cohort {A,B}")

    base = COHORT_BASES[args.cohort][0]
    execute_secondary_audit(
        cohort_label=args.cohort,
        pair_base=base,
        n_pairs=SECONDARY_N_PAIRS,
        out_dir=args.out,
        allow_final_cohorts=args.allow_final_cohorts,
        manifest_path=args.manifest,
        lock_sha256=args.lock_sha256,
    )
    print(f"Confirmatory Secondary Audit Cohort {args.cohort} complete -> {args.out / 'secondary_summary.json'}")


if __name__ == "__main__":
    main()

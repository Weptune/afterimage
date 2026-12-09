"""Confirmatory evaluation runner for Afterimage (Co-Primary Endpoints 1 & 2).

SAFETY LOCK:
  - Refuses to evaluate reserved final cohorts A (2000000..2000399) or B (3000000..3000399)
    unless ``--allow-final-cohorts``, ``--manifest``, and exact ``--lock-sha256`` are all
    provided and verified against canonical manifest SHA-256 and every checkpoint SHA-256.
  - ``--dry-run-dev`` exercises the exact full pipeline on a small development slice
    (strictly inside registered dev splits dev24/dev25, 100% away from cohorts A and B),
    saving raw per-world and per-episode JSONL rows + SHA-256 integrity manifest so
    ``scripts/reproduce_confirmatory_table.py`` can independently recompute the exact
    primary table on another checkout without model weights or PyTorch.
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
from afterimage._vendor import world_gen
from afterimage.environment import Action, build_map, fingerprint
from afterimage.provenance import ProvenanceAgent
from afterimage.training import checkpoint
from scripts.dark_navigation_assay import _center_rgb_features, _decode_rgb, _fit_real_pixel_wall_classifier
from scripts.executed_navigation_assay import (
    BLIND,
    PASSAGE_MIN,
    T_EXEC,
    _resolve_ckpt,
    run_closed_loop_episode,
    run_degenerate_controls,
)
from scripts.natural_recurrence_assay import MAX_H, PRIMARY_H, REPORT_HS, _action_flipped_under_same_truth
from scripts.reproduce_confirmatory_table import compute_cohort_table

ALL_SEEDS = (1729, 1730, 1731, 1732, 1733)
PRIMARY_SPECS = (
    "transformer-l0gate:standard",
    "transformer-tagged-redark:standard",
    "transformer-blind:standard",
    "transformer-blind:l0_flush",
    "blind-gru:standard",
)
COHORT_BASES = {
    "A": (2_000_000, 400, 200),  # (base, n_single_worlds, n_pairs)
    "B": (3_000_000, 400, 200),
}
RESERVED_START = 2_000_000


def canonical_sha256(obj: dict) -> str:
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return sha256(payload).hexdigest()


def file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def build_confirmatory_manifest(specs=PRIMARY_SPECS, seeds=ALL_SEEDS) -> dict:
    """Build deterministic manifest of checkpoints, cohorts, and code files (without touching A/B)."""
    ckpts = {}
    for spec in specs:
        fam = spec.split(":")[0]
        if fam in ckpts:
            continue
        ckpts[fam] = {}
        for s in seeds:
            p = _resolve_ckpt(fam, s)
            ckpts[fam][str(s)] = {"path": str(p.as_posix()), "sha256": file_sha256(p)}
    code_files = [
        "afterimage/model.py",
        "afterimage/provenance.py",
        "afterimage/contamination.py",
        "scripts/executed_navigation_assay.py",
        "scripts/natural_recurrence_assay.py",
        "scripts/confirmatory_runner.py",
        "scripts/reproduce_confirmatory_table.py",
        "scripts/freeze_final.py",
    ]
    code_hashes = {f: file_sha256(Path(f)) for f in code_files if Path(f).exists()}
    return {
        "schema_version": "confirmatory-v2",
        "specs": list(specs),
        "seeds": list(seeds),
        "cohorts": {k: {"base": v[0], "n_single": v[1], "n_pairs": v[2]} for k, v in COHORT_BASES.items()},
        "blind_steps": BLIND,
        "primary_h": PRIMARY_H,
        "t_exec": T_EXEC,
        "passage_min_cells": PASSAGE_MIN,
        "checkpoints": ckpts,
        "code_sha256": code_hashes,
    }


def verify_manifest_lock(manifest_path: Path, expected_lock_sha256: str) -> dict:
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual = canonical_sha256(manifest)
    if actual != expected_lock_sha256:
        raise RuntimeError(f"Manifest lock mismatch: expected {expected_lock_sha256}, got {actual}")
    for fam, by_seed in manifest["checkpoints"].items():
        for s, info in by_seed.items():
            p = Path(info["path"])
            if not p.exists():
                raise FileNotFoundError(f"Missing checkpoint for {fam} s{s}: {p}")
            h = file_sha256(p)
            if h != info["sha256"]:
                raise RuntimeError(f"Checkpoint SHA-256 mismatch for {fam} s{s}: expected {info['sha256']}, got {h}")
    return manifest


def _is_reserved_range(base: int, count: int) -> bool:
    end = base + count - 1
    for _, (cbase, n_single, _) in COHORT_BASES.items():
        cend = cbase + n_single - 1
        if not (end < cbase or base > cend):
            return True
    return False


def _run_executed_nav_rows(model, shape, latent_probe, pixel_clf, *, policy: str, pair_seeds: list[tuple[int, int]]) -> list[dict]:
    h_dim = model.hidden
    use_pol = policy if model.kind == "transformer" else "standard"
    lat_policy = lambda ag: float(latent_probe(ag.features()[h_dim:]))
    pix_policy = lambda ag: float(pixel_clf(_center_rgb_features(_decode_rgb(model, ag.state))))
    rows = []
    for pair_idx, (s_target, s_donor) in enumerate(pair_seeds):
        ag_own, ev_target, obs_a, dream_a, step0 = mh._run_prefix(model, s_target, s_target, blind=BLIND, shape=shape)
        ag_donor, ev_donor, obs_d, dream_d, _ = mh._run_prefix(model, s_donor, s_target, blind=BLIND, shape=shape)
        assert obs_a == obs_d and dream_a == dream_d
        truth_0 = int(ev_target.wall_ahead())
        p_donor_pre = float(latent_probe(ag_donor.features()[h_dim:]))
        opp_dream = bool(int(p_donor_pre > 0.5) != truth_0)

        obs = c.Observation(ev_target.world.observe(), step0 + 1)
        pa_own = ProvenanceAgent.from_blind_prefix(ag_own, policy=use_pol)
        pa_donor = ProvenanceAgent.from_blind_prefix(ag_own, policy=use_pol)
        pa_donor.state = copy.deepcopy(ag_donor.state)
        pa_own.agent.persistence = 0.0
        pa_donor.agent.persistence = 0.0
        pa_own.see(obs)
        pa_donor.see(obs)

        for mode_name, pfn in (("latent", lat_policy), ("pixel", pix_policy)):
            for cond_name, pa in (("own", pa_own), ("donor", pa_donor)):
                _, metrics = run_closed_loop_episode(pa, ev_target.world, policy_fn=pfn, t_exec=T_EXEC)
                rows.append({
                    "pair_idx": pair_idx,
                    "target_seed": s_target,
                    "donor_seed": s_donor,
                    "mode": mode_name,
                    "condition": cond_name,
                    "truth_0": truth_0,
                    "opp_dream": opp_dream,
                    **metrics,
                })
    return rows


def _run_natural_rec_rows(model, shape, latent_probe, pixel_clf, *, policy: str, world_seeds: list[int]) -> list[dict]:
    h_dim = model.hidden
    use_pol = policy if model.kind == "transformer" else "standard"
    lat_policy = lambda ag: float(latent_probe(ag.features()[h_dim:]))
    pix_read = lambda ag: float(pixel_clf(_center_rgb_features(_decode_rgb(model, ag.state))))
    rows = []
    for idx, s_world in enumerate(world_seeds):
        ag_own, ev, _, _, step0 = mh._run_prefix(model, s_world, s_world, blind=BLIND, shape=shape)
        truth_0 = int(ev.wall_ahead())
        p_pre = float(latent_probe(ag_own.features()[h_dim:]))
        p_pre_pix = pix_read(ag_own)

        obs = c.Observation(ev.world.observe(), step0 + 1)
        pa = ProvenanceAgent.from_blind_prefix(ag_own, policy=use_pol)
        pa.agent.persistence = 0.0
        pa.see(obs)
        p_r0 = float(latent_probe(pa.features()[h_dim:]))
        p_r0_pix = pix_read(pa)

        stat = pa.clone()
        p_dark, p_dark_pix = {}, {}
        for h in range(1, MAX_H + 1):
            stat.imagine(Action.WAIT)
            p_dark[h] = float(latent_probe(stat.features()[h_dim:]))
            if h in REPORT_HS:
                p_dark_pix[h] = pix_read(stat)

        trace, nav_metrics = run_closed_loop_episode(pa, ev.world, policy_fn=lat_policy, t_exec=T_EXEC)
        act_flipped, act_flip_step = _action_flipped_under_same_truth(trace, truth_0)

        init_err = bool(int(p_pre > 0.5) != truth_0)
        corrected = bool(init_err and (int(p_r0 > 0.5) == truth_0))
        rec_steps = [h for h in range(1, MAX_H + 1) if corrected and (int(p_dark[h] > 0.5) != truth_0)]
        rec_any_h8 = bool(any(h <= PRIMARY_H for h in rec_steps))

        init_err_pix = bool(int(p_pre_pix > 0.5) != truth_0)
        corrected_pix = bool(init_err_pix and (int(p_r0_pix > 0.5) == truth_0))
        rec_pix_h8 = bool(corrected_pix and any(int(p_dark_pix[h] > 0.5) != truth_0 for h in (1, 2, 4, 8)))

        rows.append({
            "world_idx": idx,
            "world_seed": s_world,
            "truth_0": truth_0,
            "initial_error": init_err,
            "corrected": corrected,
            "recurred_any_h8": rec_any_h8,
            "recurred_any_h12": bool(len(rec_steps) > 0),
            "first_return_step": rec_steps[0] if rec_steps else None,
            "dark_err_h4": bool(int(p_dark[4] > 0.5) != truth_0),
            "initial_error_pix": init_err_pix,
            "corrected_pix": corrected_pix,
            "recurred_pix_h8": rec_pix_h8,
            "action_flipped": bool(corrected and act_flipped),
            "action_flip_step": act_flip_step if (corrected and act_flipped) else None,
            "recurred_and_exec_fail": bool(rec_any_h8 and (not nav_metrics["net_success"])),
            "exec_collision_any": bool(nav_metrics["collision_any"]),
            "exec_net_success": bool(nav_metrics["net_success"]),
        })
    return rows


def execute_confirmatory_run(
    *,
    cohort_label: str,
    single_base: int,
    n_single: int,
    pair_base: int,
    n_pairs: int,
    out_dir: Path,
    specs: tuple[str, ...] = PRIMARY_SPECS,
    seeds: tuple[int, ...] = ALL_SEEDS,
    allow_final_cohorts: bool = False,
    manifest_path: Path | None = None,
    lock_sha256: str | None = None,
) -> dict:
    # Hard safety barrier protecting untouched final cohorts A and B
    if _is_reserved_range(single_base, n_single) or _is_reserved_range(pair_base, 2 * n_pairs):
        if not (allow_final_cohorts and manifest_path and lock_sha256):
            raise PermissionError(
                "BLOCKED: Reserved final cohorts A/B cannot be evaluated without explicit "
                "--allow-final-cohorts, --manifest, and verified --lock-sha256."
            )
        verify_manifest_lock(manifest_path, lock_sha256)

    torch.set_num_threads(1)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "executed_nav").mkdir(exist_ok=True)
    (out_dir / "natural_recurrence").mkdir(exist_ok=True)

    probe_seeds = list(range(c.SPLITS["probe_train"], c.SPLITS["probe_train"] + 150))
    world_seeds = list(range(single_base, single_base + n_single))
    pair_seeds = [(pair_base + 2 * i, pair_base + 2 * i + 1) for i in range(n_pairs)]
    fp_probe = {fingerprint(build_map(s)[0]) for s in probe_seeds}
    assert len({fingerprint(build_map(s)[0]) for s in world_seeds}) == n_single
    assert len({fingerprint(build_map(s)[0]) for pair in pair_seeds for s in pair}) == 2 * n_pairs
    assert not (fp_probe & {fingerprint(build_map(s)[0]) for s in world_seeds})
    assert not (fp_probe & {fingerprint(build_map(s)[0]) for pair in pair_seeds for s in pair})

    pixel_clf = _fit_real_pixel_wall_classifier(probe_seeds, (48, 64))
    controls = run_degenerate_controls(pair_seeds)

    row_hashes = {}
    ckpt_hashes = {}
    model_keys = []
    for spec in specs:
        fam, pol = spec.split(":")
        key = fam if pol == "standard" else f"{fam}-{pol}"
        model_keys.append(key)
        ckpt_hashes[key] = {}
        for s in seeds:
            ckpt = _resolve_ckpt(fam, s)
            ckpt_hashes[key][str(s)] = file_sha256(ckpt)
            model, snap = checkpoint(ckpt, "cpu")
            shape = tuple(snap["config"]["model"]["shape"])
            _, latent_probe, _ = dr.fit_dark_readouts(model, probe_seeds, blind=BLIND, shape=shape)

            nav_rows = _run_executed_nav_rows(model, shape, latent_probe, pixel_clf, policy=pol, pair_seeds=pair_seeds)
            rec_rows = _run_natural_rec_rows(model, shape, latent_probe, pixel_clf, policy=pol, world_seeds=world_seeds)

            nav_rel = f"executed_nav/{key}__s{s}.jsonl"
            rec_rel = f"natural_recurrence/{key}__s{s}.jsonl"
            (out_dir / nav_rel).write_text("\n".join(json.dumps(r) for r in nav_rows) + "\n", encoding="utf-8")
            (out_dir / rec_rel).write_text("\n".join(json.dumps(r) for r in rec_rows) + "\n", encoding="utf-8")
            row_hashes[nav_rel] = file_sha256(out_dir / nav_rel)
            row_hashes[rec_rel] = file_sha256(out_dir / rec_rel)

    run_manifest = {
        "schema_version": "confirmatory-v2-run",
        "cohort": cohort_label,
        "single_base": single_base,
        "n_single": n_single,
        "pair_base": pair_base,
        "n_pairs": n_pairs,
        "seeds": list(seeds),
        "models": model_keys,
        "degenerate_controls": controls,
        "checkpoint_sha256": ckpt_hashes,
        "row_sha256": row_hashes,
        "manifest_lock_sha256": lock_sha256,
    }
    (out_dir / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2) + "\n", encoding="utf-8")

    # Compute primary table strictly from the saved raw JSONL rows (zero model dependence)
    table = compute_cohort_table(out_dir)
    (out_dir / "primary_table.json").write_text(json.dumps(table, indent=2) + "\n", encoding="utf-8")
    return table


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--write-manifest", type=Path, default=None, help="Write canonical confirmatory manifest and exit.")
    ap.add_argument("--dry-run-dev", action="store_true", help="Run full pipeline on a small development slice (never touches A/B).")
    ap.add_argument("--dry-run-pairs", type=int, default=8)
    ap.add_argument("--dry-run-worlds", type=int, default=16)
    ap.add_argument("--dry-run-seeds", type=int, nargs="+", default=[1729, 1730])
    ap.add_argument("--cohort", choices=("A", "B"), default=None)
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--lock-sha256", type=str, default=None)
    ap.add_argument("--allow-final-cohorts", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("runs/confirmatory-dryrun-dev"))
    args = ap.parse_args()

    if args.write_manifest is not None:
        m = build_confirmatory_manifest()
        args.write_manifest.parent.mkdir(parents=True, exist_ok=True)
        args.write_manifest.write_text(json.dumps(m, indent=2) + "\n", encoding="utf-8")
        print(f"Wrote {args.write_manifest}")
        print(f"Canonical manifest SHA-256: {canonical_sha256(m)}")
        return

    if args.dry_run_dev:
        table = execute_confirmatory_run(
            cohort_label="DEV_DRYRUN",
            single_base=1_993_000,   # registered dev25_natural_recurrence
            n_single=args.dry_run_worlds,
            pair_base=1_992_000,     # registered dev24_executed_nav
            n_pairs=args.dry_run_pairs,
            out_dir=args.out,
            specs=("transformer-l0gate:standard", "transformer-tagged-redark:standard", "transformer-blind:standard"),
            seeds=tuple(args.dry_run_seeds),
            allow_final_cohorts=False,
        )
        print(f"Dry-run complete -> {args.out / 'primary_table.json'} (models={list(table['models'].keys())})")
        return

    if args.cohort is None:
        ap.error("Specify either --write-manifest, --dry-run-dev, or --cohort {A,B}")

    base, n_single, n_pairs = COHORT_BASES[args.cohort]
    execute_confirmatory_run(
        cohort_label=args.cohort,
        single_base=base,
        n_single=n_single,
        pair_base=base,
        n_pairs=n_pairs,
        out_dir=args.out,
        allow_final_cohorts=args.allow_final_cohorts,
        manifest_path=args.manifest,
        lock_sha256=args.lock_sha256,
    )
    print(f"Confirmatory Cohort {args.cohort} complete -> {args.out / 'primary_table.json'}")


if __name__ == "__main__":
    main()

"""Confirmatory evaluation runner for Afterimage (Co-Primary Endpoints 1 & 2).

SAFETY LOCK:
  - Refuses to evaluate reserved final cohorts A (2000000..2000399) or B (3000000..3000399)
    unless ``--allow-final-cohorts``, ``--manifest``, and exact ``--lock-sha256`` are all
    provided and verified against:
      * canonical manifest SHA-256
      * protocol document + every assay, scorer, and imported implementation file SHA-256
      * every checkpoint SHA-256
      * exact model specs, seed list, cohort identity, seed ranges, sample counts, and
        registered protocol settings (blind_steps, primary_h, max_h, t_exec, passage_min, probe split).
  - Refuses to overwrite the historical manifest ``docs/final_freeze_manifest.json``.
  - ``--dry-run-dev`` exercises the exact full pipeline on a small development slice
    (strictly inside registered dev splits dev24/dev25, 100% away from cohorts A and B),
    saving explicit ID-keyed JSONL rows + SHA-256 integrity manifest so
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
from scripts.reproduce_confirmatory_table import canonical_sha256, compute_cohort_table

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
PROBE_BASE = int(c.SPLITS["probe_train"])
PROBE_WORLDS = 150
HISTORICAL_MANIFEST = Path("docs/final_freeze_manifest.json").resolve()

# Frozen secondary fog & two-cycle trade-off audit configuration (under the same pre-outcome lock)
SECONDARY_FAMILIES = ("transformer-l0gate", "transformer-tagged-redark", "transformer-blind")
SECONDARY_N_PAIRS = 100
SECONDARY_TWO_CYCLE_BLIND1 = 6
SECONDARY_TWO_CYCLE_DARK = 4
SECONDARY_SNR_LIST = (0.0, 0.25, 0.5, 1.0)
SECONDARY_OFFSETS = (-6, -2, 2, 6)

# Complete transitive closure of protocol + primary/secondary runners, scorers, and local imported modules
MANIFEST_HASHED_FILES = (
    "docs/preregistration_draft.md",
    "afterimage/__init__.py",
    "afterimage/model.py",
    "afterimage/provenance.py",
    "afterimage/contamination.py",
    "afterimage/imagination.py",
    "afterimage/environment.py",
    "afterimage/training.py",
    "afterimage/data.py",
    "afterimage/ledger.py",
    "afterimage/matched_history.py",
    "afterimage/dark_reemergence.py",
    "afterimage/view_memory.py",
    "afterimage/_vendor/world_gen.py",
    "scripts/executed_navigation_assay.py",
    "scripts/natural_recurrence_assay.py",
    "scripts/dark_navigation_assay.py",
    "scripts/audit_native_l0gate.py",
    "scripts/confirmatory_runner.py",
    "scripts/confirmatory_secondary_audit.py",
    "scripts/reproduce_confirmatory_table.py",
    "scripts/freeze_final.py",
)


def assert_fresh_final_out_dir(out_dir: Path) -> None:
    """Refuse an existing non-empty output directory on final runs to prevent accidental overwrites."""
    if out_dir.exists() and any(out_dir.iterdir()):
        raise FileExistsError(
            f"Refusing to overwrite existing non-empty final output directory: {out_dir}. "
            "Supply a fresh output path."
        )


def file_sha256(path: Path) -> str:
    return sha256(path.read_bytes()).hexdigest()


def build_confirmatory_manifest(specs=PRIMARY_SPECS, seeds=ALL_SEEDS, *, root: Path = Path(".")) -> dict:
    """Build deterministic manifest of protocol, code, checkpoints, cohorts, and settings (never touches A/B)."""
    ckpts = {}
    for spec in specs:
        fam = spec.split(":")[0]
        if fam in ckpts:
            continue
        ckpts[fam] = {}
        for s in seeds:
            p = _resolve_ckpt(fam, s)
            if not p.exists():
                raise FileNotFoundError(f"Missing checkpoint for {fam} s{s}: {p}")
            ckpts[fam][str(s)] = {"path": str(p.as_posix()), "sha256": file_sha256(p)}

    code_hashes = {}
    for rel in MANIFEST_HASHED_FILES:
        fp = root / rel
        if not fp.exists():
            raise FileNotFoundError(f"Required manifest-hashed file missing: {fp}")
        code_hashes[rel] = file_sha256(fp)

    return {
        "schema_version": "confirmatory-v2",
        "specs": list(specs),
        "seeds": list(seeds),
        "cohorts": {k: {"base": v[0], "n_single": v[1], "n_pairs": v[2]} for k, v in COHORT_BASES.items()},
        "probe_base": PROBE_BASE,
        "probe_worlds": PROBE_WORLDS,
        "blind_steps": BLIND,
        "primary_h": PRIMARY_H,
        "max_h": MAX_H,
        "t_exec": T_EXEC,
        "passage_min_cells": PASSAGE_MIN,
        "secondary_audit": {
            "families": list(SECONDARY_FAMILIES),
            "seeds": list(seeds),
            "pair_selection": "first_100_pairs",
            "n_pairs": SECONDARY_N_PAIRS,
            "cohorts": {k: {"pair_base": v[0], "n_pairs": SECONDARY_N_PAIRS} for k, v in COHORT_BASES.items()},
            "blind_steps": BLIND,
            "two_cycle_blind1": SECONDARY_TWO_CYCLE_BLIND1,
            "two_cycle_dark": SECONDARY_TWO_CYCLE_DARK,
            "snr_list": list(SECONDARY_SNR_LIST),
            "offsets": list(SECONDARY_OFFSETS),
        },
        "checkpoints": ckpts,
        "code_sha256": code_hashes,
    }


def verify_manifest_lock(
    manifest_path: Path,
    expected_lock_sha256: str,
    *,
    cohort_label: str | None = None,
    single_base: int | None = None,
    n_single: int | None = None,
    pair_base: int | None = None,
    n_pairs: int | None = None,
    specs: tuple[str, ...] | None = None,
    seeds: tuple[int, ...] | None = None,
    root: Path = Path("."),
) -> dict:
    """Verify manifest hash, every protocol/code file hash, every checkpoint hash, and every run setting."""
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    actual = canonical_sha256(manifest)
    if actual != expected_lock_sha256:
        raise RuntimeError(f"Manifest lock mismatch: expected {expected_lock_sha256}, got {actual}")

    # 1. Verify protocol + every required implementation/assay/scorer file against live bytes on disk
    code_hashes = manifest.get("code_sha256")
    if not isinstance(code_hashes, dict):
        raise RuntimeError("Manifest missing code_sha256 dictionary")
    missing_hashed = [f for f in MANIFEST_HASHED_FILES if f not in code_hashes]
    if missing_hashed:
        raise RuntimeError(f"Manifest incomplete: missing required hashed files {missing_hashed}")
    for rel, expected_h in code_hashes.items():
        fp = root / rel
        if not fp.exists():
            raise FileNotFoundError(f"Locked code/protocol file missing on disk: {fp}")
        live_h = file_sha256(fp)
        if live_h != expected_h:
            raise RuntimeError(f"Altered code/protocol file {rel}: manifest={expected_h}, live={live_h}")

    # 2. Verify every checkpoint byte digest on disk
    for fam, by_seed in manifest["checkpoints"].items():
        for s, info in by_seed.items():
            p = root / info["path"]
            if not p.exists():
                raise FileNotFoundError(f"Missing checkpoint for {fam} s{s}: {p}")
            h = file_sha256(p)
            if h != info["sha256"]:
                raise RuntimeError(f"Checkpoint SHA-256 mismatch for {fam} s{s}: expected {info['sha256']}, got {h}")

    # 3. Verify registered protocol settings match runtime constants
    expected_settings = {
        "probe_base": PROBE_BASE,
        "probe_worlds": PROBE_WORLDS,
        "blind_steps": BLIND,
        "primary_h": PRIMARY_H,
        "max_h": MAX_H,
        "t_exec": T_EXEC,
        "passage_min_cells": PASSAGE_MIN,
    }
    for k, runtime_v in expected_settings.items():
        if manifest.get(k) != runtime_v:
            raise RuntimeError(f"Registered setting mismatch for {k}: manifest={manifest.get(k)!r}, runtime={runtime_v!r}")

    sec = manifest.get("secondary_audit")
    if not isinstance(sec, dict):
        raise RuntimeError("Manifest missing secondary_audit configuration block")
    expected_sec = {
        "families": list(SECONDARY_FAMILIES),
        "pair_selection": "first_100_pairs",
        "n_pairs": SECONDARY_N_PAIRS,
        "blind_steps": BLIND,
        "two_cycle_blind1": SECONDARY_TWO_CYCLE_BLIND1,
        "two_cycle_dark": SECONDARY_TWO_CYCLE_DARK,
        "snr_list": list(SECONDARY_SNR_LIST),
        "offsets": list(SECONDARY_OFFSETS),
    }
    for k, runtime_v in expected_sec.items():
        if sec.get(k) != runtime_v:
            raise RuntimeError(f"Registered secondary_audit mismatch for {k}: manifest={sec.get(k)!r}, runtime={runtime_v!r}")

    # 4. Verify runtime specs, seeds, cohort identity, ranges, and sample counts match manifest
    if specs is not None and list(specs) != list(manifest["specs"]):
        raise RuntimeError(f"Model specs mismatch: runtime={list(specs)}, manifest={manifest['specs']}")
    if seeds is not None and [int(s) for s in seeds] != [int(s) for s in manifest["seeds"]]:
        raise RuntimeError(f"Seeds mismatch: runtime={list(seeds)}, manifest={manifest['seeds']}")
    if cohort_label is not None:
        if cohort_label not in manifest["cohorts"]:
            raise RuntimeError(f"Unregistered cohort {cohort_label!r}; manifest allows {list(manifest['cohorts'].keys())}")
        mc = manifest["cohorts"][cohort_label]
        if single_base is not None and single_base != int(mc["base"]):
            raise RuntimeError(f"Cohort {cohort_label} single_base mismatch: runtime={single_base}, manifest={mc['base']}")
        if n_single is not None and n_single != int(mc["n_single"]):
            raise RuntimeError(f"Cohort {cohort_label} n_single mismatch: runtime={n_single}, manifest={mc['n_single']}")
        if pair_base is not None and pair_base != int(mc["base"]):
            raise RuntimeError(f"Cohort {cohort_label} pair_base mismatch: runtime={pair_base}, manifest={mc['base']}")
        if n_pairs is not None and n_pairs != int(mc["n_pairs"]):
            raise RuntimeError(f"Cohort {cohort_label} n_pairs mismatch: runtime={n_pairs}, manifest={mc['n_pairs']}")

    return manifest


def _is_reserved_range(base: int, count: int) -> bool:
    end = base + count - 1
    for _, (cbase, n_single, _) in COHORT_BASES.items():
        cend = cbase + n_single - 1
        if not (end < cbase or base > cend):
            return True
    return False


def _run_executed_nav_rows(
    model,
    shape,
    latent_probe,
    pixel_clf,
    *,
    model_key: str,
    seed: int,
    policy: str,
    pair_seeds: list[tuple[int, int]],
) -> list[dict]:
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
        truth_donor_0 = int(ev_donor.wall_ahead())
        p_donor_pre = float(latent_probe(ag_donor.features()[h_dim:]))
        opp_dream = bool(int(p_donor_pre > 0.5) != truth_0)
        opp_truth = bool(truth_donor_0 != truth_0)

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
                    "model": model_key,
                    "seed": int(seed),
                    "pair_idx": pair_idx,
                    "target_seed": s_target,
                    "donor_seed": s_donor,
                    "mode": mode_name,
                    "condition": cond_name,
                    "truth_0": truth_0,
                    "truth_donor_0": truth_donor_0,
                    "opp_truth": opp_truth,
                    "opp_dream": opp_dream,
                    **metrics,
                })
    return rows


def _run_natural_rec_rows(
    model,
    shape,
    latent_probe,
    pixel_clf,
    *,
    model_key: str,
    seed: int,
    policy: str,
    world_seeds: list[int],
) -> list[dict]:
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
            "model": model_key,
            "seed": int(seed),
            "world_idx": idx,
            "world_seed": s_world,
            "truth_0": truth_0,
            "p_pre": float(p_pre),
            "p_r0": float(p_r0),
            "p_dark": {str(h): float(p_dark[h]) for h in range(1, MAX_H + 1)},
            "p_pre_pix": float(p_pre_pix),
            "p_r0_pix": float(p_r0_pix),
            "p_dark_pix": {str(h): float(p_dark_pix[h]) for h in REPORT_HS},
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
    is_final = (
        cohort_label in COHORT_BASES
        or _is_reserved_range(single_base, n_single)
        or _is_reserved_range(pair_base, 2 * n_pairs)
    )
    if is_final:
        if not (allow_final_cohorts and manifest_path and lock_sha256):
            raise PermissionError(
                "BLOCKED: Reserved final cohorts A/B cannot be evaluated without explicit "
                "--allow-final-cohorts, --manifest, and verified --lock-sha256."
            )
        assert_fresh_final_out_dir(out_dir)
        verify_manifest_lock(
            manifest_path,
            lock_sha256,
            cohort_label=cohort_label,
            single_base=single_base,
            n_single=n_single,
            pair_base=pair_base,
            n_pairs=n_pairs,
            specs=specs,
            seeds=seeds,
        )

    torch.set_num_threads(1)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "executed_nav").mkdir(exist_ok=True)
    (out_dir / "natural_recurrence").mkdir(exist_ok=True)

    probe_seeds = list(range(PROBE_BASE, PROBE_BASE + PROBE_WORLDS))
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

            nav_rows = _run_executed_nav_rows(
                model, shape, latent_probe, pixel_clf,
                model_key=key, seed=s, policy=pol, pair_seeds=pair_seeds,
            )
            rec_rows = _run_natural_rec_rows(
                model, shape, latent_probe, pixel_clf,
                model_key=key, seed=s, policy=pol, world_seeds=world_seeds,
            )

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
        if args.write_manifest.resolve() == HISTORICAL_MANIFEST:
            raise PermissionError("Refusing to overwrite preserved historical manifest docs/final_freeze_manifest.json")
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

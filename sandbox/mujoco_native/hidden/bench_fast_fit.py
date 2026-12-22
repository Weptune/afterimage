"""Benchmark `hidden.fast_fit` on the exact archived 180-attempt panel (10 worlds x 3 shifts x 2 goals x 3 seeds).

Checks Gate A Task 1 requirements:
  1. Solve count within +/-2 of `second_demo.fit` (136/180 -> >= 134/180),
  2. Worst-case fit time < 3.0 s across all 30 archived worlds.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from blind_panel import SEEDS, SHIFTS, TASKS, manifest
from blind_search import measure, search
from second_demo import World
from hidden.fast_fit import FastBody, fast_fit

NAMES = list(TASKS)
OUT_DIR = Path(__file__).resolve().parents[3] / "docs" / "evidence" / "afterimage-hidden-mechanisms"
ARCHIVED_JSON = Path(__file__).resolve().parents[3] / "docs" / "evidence" / "afterimage-second-demo" / "archived.json"


def run_benchmark(nthread: int = 12, out_path: Path | None = None) -> dict:
    panel = manifest()
    archived_map: dict[tuple[str, str], dict] = {}
    if ARCHIVED_JSON.exists():
        for r in json.loads(ARCHIVED_JSON.read_text()):
            archived_map[(r["world"], r["shift"])] = r

    rows = []
    total_solved = 0
    total_attempts = 0
    archived_solved = 0
    fit_times = []
    old_fit_times = []
    by_world: dict[str, list[int]] = {n: [0, 0] for n in NAMES}  # [fast_fit, archived_fit]

    # Warm up ThreadPool / MuJoCo DLL once (not counted as a world)
    w0 = World(NAMES[0], 0, SHIFTS[0], rep=0, noise=0.0)
    with FastBody(w0.base, w0.ids, nthread=nthread) as b0:
        b0.run_batch([np.zeros(b0.n)], *w0.commands(0)[:1], np.zeros((int(w0.commands(0)[0][-1]), w0.base.nu)))

    t_all = perf_counter()
    for i, name in enumerate(NAMES):
        tasks = panel[name]["tasks"]
        for shift in SHIFTS:
            w = World(name, i, shift, rep=0, noise=0.0)
            first = w.record(0)
            sigma = 0.001
            draw = np.r_[np.log(w.draw["mass"]), np.log(w.draw["gravity"]), np.log(w.draw["friction"])]

            t0 = perf_counter()
            with FastBody(w.base, w.ids, nthread=nthread) as body:
                x1, info = fast_fit(body, [first], sigma)
                m1 = body.set(x1)
            fit_s = perf_counter() - t0
            fit_times.append(fit_s)

            solved_here = 0
            attempts_here = []
            for g in (0, 1):
                for seed in SEEDS:
                    plan, _ = search(m1, tasks[g], seed, "native")
                    proof = measure(w.truth, tasks[g], plan)
                    ok = bool(proof and proof.get("outcome", {}).get("ok"))
                    solved_here += int(ok)
                    total_solved += int(ok)
                    total_attempts += 1
                    attempts_here.append({"goal": g, "seed": seed, "ok": ok})
            by_world[name][0] += solved_here

            old_row = archived_map.get((name, shift))
            old_ok = None
            old_s = None
            if old_row is not None:
                old_ok = sum(1 for a in old_row["attempts"] if a["arm"] == "one" and a["ok"])
                old_s = float(old_row["seconds"]["fitOne"])
                archived_solved += old_ok
                by_world[name][1] += old_ok
                old_fit_times.append(old_s)

            mass_err = float(np.abs(x1 - draw)[:-2].mean())
            row = {
                "world": name,
                "index": i,
                "shift": shift,
                "fit_s": round(fit_s, 4),
                "core_fit_s": info["fit_s"],
                "simulations": info["simulations"],
                "score": round(info["score"], 4),
                "mass_err": round(mass_err, 5),
                "solved": solved_here,
                "attempts": 6,
                "archived_solved": old_ok,
                "archived_fit_s": round(old_s, 3) if old_s is not None else None,
            }
            rows.append(row)
            print(
                f"{name:18s} {shift:8s} | fit={fit_s:5.3f}s (old={old_s or 0:5.2f}s) | "
                f"sims={info['simulations']:4d} | solved={solved_here}/6 (old={old_ok}/6) | mass_err={mass_err:.4f}",
                flush=True,
            )

    summary = {
        "nthread": nthread,
        "total_attempts": total_attempts,
        "fast_fit_solved": total_solved,
        "archived_fit_solved": archived_solved,
        "delta_solved": total_solved - archived_solved,
        "within_pm2_of_136": abs(total_solved - 136) <= 2 or total_solved >= 134,
        "median_fit_s": round(float(np.median(fit_times)), 4),
        "max_fit_s": round(float(max(fit_times)), 4),
        "worst_world": max(rows, key=lambda r: r["fit_s"])["world"],
        "worst_shift": max(rows, key=lambda r: r["fit_s"])["shift"],
        "under_3s_worst": bool(max(fit_times) < 3.0),
        "archived_median_fit_s": round(float(np.median(old_fit_times)), 3) if old_fit_times else None,
        "archived_max_fit_s": round(float(max(old_fit_times)), 3) if old_fit_times else None,
        "speedup_median": round(float(np.median(old_fit_times) / np.median(fit_times)), 2) if old_fit_times else None,
        "speedup_max": round(float(max(old_fit_times) / max(fit_times)), 2) if old_fit_times else None,
        "total_wall_s": round(perf_counter() - t_all, 2),
        "by_world": by_world,
        "rows": rows,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print("\nSUMMARY:", json.dumps({k: v for k, v in summary.items() if k != "rows"}, indent=2))
    return summary


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    run_benchmark(nthread=12, out_path=OUT_DIR / "fast_fit_archived.json")

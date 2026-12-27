"""Pass 3C Combined System Evaluation:
Fair head-to-head comparison with course-clustered 95% bootstrap CIs and stratum breakdowns
across dev_id (480q), dev_ood (480q), and dev_unfamiliar (240q):
  1. analytical_frozen (1-film shipping baseline)
  2. demo1_refit_v2 (1-film pure-physics Demo-1 recovery of clicked/truncated surfaces)
  3. simple_collision_ridge (1-film non-neural control inside exact course-run physics)
  4. collision_physics_net (1-film 3-seed ensemble differentiable physics + learned collision impulse)
  5. always_two (2-film analytical)
  6. binary_nom_hit_untouched (selective 2-film on analytical_frozen)
  7. collision_physics_net + binary_nom_hit_untouched (learned 1-film + selective 2-film!)
"""
import csv, json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from build_dataset import score_uv_path
from train_and_eval import load_split

DATA_DIR = os.path.join(HERE, "data")
OUT_DIR = os.path.join(HERE, "outputs_v2")
REVIEW_DIR = os.environ.get("AFTERIMAGE_REVIEW_26DEC", os.path.join(HERE, "data", "review-26dec"))


def clustered_ci(a: np.ndarray, b: np.ndarray, cidx: np.ndarray, n_boot: int = 4000, seed: int = 2026):
    rng = np.random.default_rng(seed)
    n_q = len(a)
    n_c = int(cidx.max()) + 1
    d_c = np.array([(a[cidx == c].sum() - b[cidx == c].sum()) / n_q for c in range(n_c)])
    boots = np.empty(n_boot, dtype=np.float64)
    for i in range(n_boot):
        idx = rng.integers(0, n_c, size=n_c)
        boots[i] = d_c[idx].sum()
    return {
        "diff_pp": round(float((a.mean() - b.mean()) * 100.0), 2),
        "ci95_pp": [round(float(np.percentile(boots, 2.5) * 100.0), 2), round(float(np.percentile(boots, 97.5) * 100.0), 2)],
        "lower95_1sided_pp": round(float(np.percentile(boots, 5.0) * 100.0), 2),
    }


def load_novel_vec(split_name: str, n_q: int, start_seed: int):
    path = os.path.join(REVIEW_DIR, f"{split_name}_contacts.csv")
    if not os.path.exists(path):
        return None
    m = {}
    with open(path, "r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            m[(int(row["seed"]), int(row["q"]))] = int(row["novel"])
    out = np.full(n_q, -1, dtype=int)
    for i in range(n_q):
        s = start_seed + i // 6
        q = i % 6
        out[i] = m.get((s, q), -1)
    return out


def eval_split_combined(split_name: str):
    pred_path = os.path.join(OUT_DIR, f"collision_net_{split_name}_preds.npz")
    if not os.path.exists(pred_path):
        return None
    d_col = np.load(pred_path)
    ens_pass = d_col["ens_pass"].astype(bool)
    f1_pass = d_col["f1_pass"].astype(bool)
    N = len(f1_pass)
    cidx = np.arange(N) // 6

    row = {"split": split_name, "total_q": N, "methods": {}}
    row["methods"]["analytical_frozen"] = {"correct": int(f1_pass.sum()), "all30": round(float(f1_pass.mean()), 4)}
    row["methods"]["collision_physics_net_1film"] = {
        "correct": int(ens_pass.sum()), "all30": round(float(ens_pass.mean()), 4),
        "rescued_vs_f1": int(((~f1_pass) & ens_pass).sum()),
        "broken_vs_f1": int((f1_pass & (~ens_pass)).sum()),
        "vs_f1": clustered_ci(ens_pass, f1_pass, cidx),
    }

    # Combine with 2-film and binary_nom_hit_untouched where inputs/targets exist (dev_id, dev_ood)
    sp_dir = os.path.join(DATA_DIR, split_name)
    if os.path.exists(os.path.join(sp_dir, "inputs.npz")):
        inp, tgt, _ = load_split(sp_dir)
        f2_pass = np.where(tgt["film2_ok"], tgt["film2_all30"], tgt["film1_all30"]).astype(bool)
        flag = (inp["query_ok"] & inp["nom_hit_untouched"]).astype(bool)
        bin_base = np.where(flag, f2_pass, f1_pass)
        bin_plus_col = np.where(flag, f2_pass, ens_pass)

        row["methods"]["always_two"] = {
            "correct": int(f2_pass.sum()), "all30": round(float(f2_pass.mean()), 4),
            "vs_f1": clustered_ci(f2_pass, f1_pass, cidx),
        }
        row["methods"]["binary_rule_on_frozen"] = {
            "correct": int(bin_base.sum()), "all30": round(float(bin_base.mean()), 4),
            "asked": int(flag.sum()), "saved_second_pct": round(100.0 * (1.0 - flag.mean()), 2),
            "vs_f1": clustered_ci(bin_base, f1_pass, cidx),
            "vs_always_two": clustered_ci(bin_base, f2_pass, cidx),
        }
        row["methods"]["collision_net_plus_binary_2film"] = {
            "correct": int(bin_plus_col.sum()), "all30": round(float(bin_plus_col.mean()), 4),
            "asked": int(flag.sum()), "saved_second_pct": round(100.0 * (1.0 - flag.mean()), 2),
            "rescued_vs_bin_base": int(((~bin_base) & bin_plus_col).sum()),
            "broken_vs_bin_base": int((bin_base & (~bin_plus_col)).sum()),
            "vs_f1": clustered_ci(bin_plus_col, f1_pass, cidx),
            "vs_always_two": clustered_ci(bin_plus_col, f2_pass, cidx),
            "vs_binary_base": clustered_ci(bin_plus_col, bin_base, cidx),
        }

        # Stratum breakdown: prev_contact (novel==0) vs true_novel (novel==1)
        start_seed = 60000 if split_name == "dev_id" else 70000
        nov = load_novel_vec(split_name, N, start_seed)
        if nov is not None:
            strata = {}
            for name, mask in [("prev_contact_novel0", nov == 0), ("true_novel1", nov == 1),
                               ("start_queries", inp["query_kind"] == 0), ("moved_queries", inp["query_kind"] == 1)]:
                m = mask & inp["query_ok"]
                strata[name] = {
                    "n": int(m.sum()),
                    "f1": round(float(f1_pass[m].mean()), 4) if m.sum() else None,
                    "col_1film": round(float(ens_pass[m].mean()), 4) if m.sum() else None,
                    "col_rescued": int(((~f1_pass[m]) & ens_pass[m]).sum()),
                    "col_broken": int((f1_pass[m] & (~ens_pass[m])).sum()),
                    "bin_base": round(float(bin_base[m].mean()), 4) if m.sum() else None,
                    "col_plus_bin": round(float(bin_plus_col[m].mean()), 4) if m.sum() else None,
                }
            row["strata"] = strata
    return row


def main():
    out = {}
    for sp in ("dev_id", "dev_ood", "dev_unfamiliar"):
        r = eval_split_combined(sp)
        if r is not None:
            out[sp] = r
            print(f"\n=== COMBINED EVALUATION: {sp} ===", flush=True)
            for m, v in r["methods"].items():
                print(f"  {m:32s}: {v['correct']:3d}/{r['total_q']} ({v['all30']*100:5.1f}%) | { {k: x for k, x in v.items() if k not in ('correct', 'all30')} }", flush=True)
            if "strata" in r:
                for st, sv in r["strata"].items():
                    print(f"    [{st:20s} n={sv['n']:3d}] f1={sv['f1']*100:5.1f}% -> col1={sv['col_1film']*100:5.1f}% (+{sv['col_rescued']}/-{sv['col_broken']}) | bin={sv['bin_base']*100:5.1f}% -> col+bin={sv['col_plus_bin']*100:5.1f}%", flush=True)
    with open(os.path.join(OUT_DIR, "pass3c_combined_eval.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)


if __name__ == "__main__":
    main()

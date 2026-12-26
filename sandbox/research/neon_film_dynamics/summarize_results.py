"""Print full structured breakdown of outputs/results.json + inference wrapper smoke check +
paired CIs between acquisition policies (learned/nonneural vs heuristic_surefor and random_matched).
"""
import json, os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from inference import NeonFilmPredictor
from models import AnalyticalResidualLinear, extract_risk_tabular
from train_and_eval import load_split, clustered_paired_ci

res_path = os.path.join(HERE, "outputs", "results.json")
r = json.load(open(res_path, "r", encoding="utf-8"))

print("=== LATENCY (ms) ===")
print(json.dumps(r["latency"], indent=2))
print("=== JS TIMING on dev_id (ms) ===")
print(json.dumps(r["js_timing_dev_id"], indent=2))
print("=== CHECKPOINTS ===")
for k, v in r["checkpoints"].items():
    print(f"  {k:24s}: params={v['params']:,} bytes={v['bytes']/1e6:.2f}MB ep={v['best_epoch']:2d} "
          f"time={v['train_s']:5.1f}s vram={v['peak_vram_mb']:4.0f}MB sha256={v['sha256'][:16]}")

for sp in ("dev_id", "dev_ood"):
    print(f"\n=== {sp} DETAILED ===")
    s = r["splits"][sp]
    for m in ("analytical_frozen", "analytical_residual_linear"):
        mt = s[m]["metrics"]
        rk = s[m]["risk"]
        print(f"  {m:26s}: all30={mt['all30_rate']*100:.2f}% cond={mt['cond_all30']*100:.2f}% "
              f"tch={mt['touched_all30']*100:.2f}% unt={mt['untouched_all30']*100:.2f}% "
              f"pre={mt['pre_contact_med_mm']:.2f}mm post={mt['post_contact_med_mm']:.2f}mm "
              f"mean_med={mt['mean_med_mm']:.2f}mm p95={mt['peak_p95_mm']:.1f}mm")
        print(f"    fixed_hz={mt['fixed_horizon_med_mm']} | acc_at_cov={rk['acc_at_cov']}")
    pr = s["physics_residual"]
    mt = pr["ensemble_metrics"]
    rk = pr["ensemble_risk"]
    print(f"  {'physics_res_ens':26s}: all30={mt['all30_rate']*100:.2f}% "
          f"(seed mean={pr['seed_mean_all30']*100:.2f}%+-{pr['seed_std_all30']*100:.2f}%) "
          f"cond={mt['cond_all30']*100:.2f}% tch={mt['touched_all30']*100:.2f}% unt={mt['untouched_all30']*100:.2f}% "
          f"pre={mt['pre_contact_med_mm']:.2f}mm post={mt['post_contact_med_mm']:.2f}mm "
          f"mean_med={mt['mean_med_mm']:.2f}mm p95={mt['peak_p95_mm']:.1f}mm")
    print(f"    fixed_hz={mt['fixed_horizon_med_mm']} | acc_at_cov={rk['acc_at_cov']}")
    for sd in pr["per_seed"]:
        ci = [round(x * 100, 2) for x in sd["vs_analytical"]["ci95"]]
        print(f"    seed {sd['seed']}: all30={sd['all30_rate']*100:.2f}% vs_an={sd['vs_analytical']['diff']*100:+.2f}pp {ci} "
              f"auroc={sd['auroc']:.3f} brier={sd['brier']:.3f} ece={sd['ece']:.3f}")
    print("  ACQ budget_25pct (target ~1.25f) CIs:")
    for k, v in s["acquisition"]["by_budget"]["budget_25pct"].items():
        if "vs_always_one" in v:
            c1 = [round(x * 100, 2) for x in v["vs_always_one"]["ci95"]]
            c2 = [round(x * 100, 2) for x in v["vs_always_two"]["ci95"]]
            print(f"    {k:22s}: {v['all30']*100:.1f}% ({v['films_per_course']:.2f}f, saved {v['saved_second_films_pct']}%) "
                  f"vs_1f={v['vs_always_one']['diff']*100:+.2f}pp {c1} | vs_2f={v['vs_always_two']['diff']*100:+.2f}pp {c2}")

# Inspect top weights of the tiny 22-feature non-neural value regressor!
inp_tr, tgt_tr, _ = load_split(os.path.join(HERE, "data", "train"))
inp_cal, tgt_cal, _ = load_split(os.path.join(HERE, "data", "cal"))
lin = AnalyticalResidualLinear(alpha=150.0).fit(inp_tr, tgt_tr, inp_cal, tgt_cal)
feat_names = [
    "fit_off_px", "fit_off_m", "demo1_res_rms_m", "n_ways/14", "n_surf_fit", "n_surf_added",
    "lost_clicks", "sure_t", "sure_empty", "sure_frac", "max_ens_spread", "mean_ens_spread",
    "nom_hit_untouched", "nom_hit_tip", "nom_first_hit_t", "max_cum_hits", "max_cum_edges",
    "max_vn", "is_moved", "interv_mag", "e_std_max", "n_untouched_surf",
]
top_w = sorted(zip(feat_names, lin.value_reg[:-1]), key=lambda kv: abs(kv[1]), reverse=True)[:8]
print("\n=== TOP WEIGHTS IN NON-NEURAL 2ND-FILM GAIN REGRESSOR ===")
for name, w in top_w:
    print(f"  {name:20s}: {w:+.4f}")

# Smoke test clean inference wrapper
inp_id, _, _ = load_split(os.path.join(HERE, "data", "dev_id"))
pred = NeonFilmPredictor.from_checkpoint(os.path.join(HERE, "outputs", "checkpoints", "physics_residual_s11.pt"))
out = pred.predict_counterfactual(inp_id, query_idx=0)
print("\n=== INFERENCE WRAPPER SMOKE ===")
print({k: v for k, v in out.items() if not isinstance(v, list)})

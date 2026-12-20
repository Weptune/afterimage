# Model size helped most on two unseen laws

18 December 2026 · [All 32 validation measurements](pilot-scores.csv) · [Effects and replay hashes](pilot-effects.json) · [Protocol and baselines](PILOT.md) · [Verifier](../../../afterimage_wm/verify_scale_pilot.py)

The larger transformer improved decisions in all four matched comparisons. Training on more kinds of physics also helped in all four comparisons. Increasing the number of layouts produced little change at the same training exposure. These conclusions apply to one seed, one panel and two transfer-development laws.

## Main effects

Each effect averages four paired high-minus-low comparisons at update 4,800. The score is realized utility on a 0–1 scale minus the utility of the best action shared by the two indistinguishable twins, averaged equally over the two laws. The blind benchmark gets to see both true reward tables but must choose one action for both worlds. Higher is better.

| Change | Mean gain | Simultaneous 95% interval | Oscillating wind | Cubic spring |
|---|---:|---:|---:|---:|
| 105K → 4.86M parameters | +0.02438 | +0.02001 to +0.02875 | +0.03321 | +0.01555 |
| 3 → 12 laws | +0.00990 | +0.00553 to +0.01427 | +0.01387 | +0.00592 |
| 768 → 12,288 layouts | −0.00048 | −0.00485 to +0.00389 | −0.00291 | +0.00195 |

Size and diversity reinforced each other. The gain from extra laws rose from 0.00732 to 0.01247 as model size increased. The interaction was +0.00515 [0.00078, 0.00952], mostly from wind. The other three interaction intervals include zero. In an additional exploratory comparison, the size gain exceeded the diversity gain by 0.01448 [0.01130, 0.01766].

The predeclared intervals use 10,000 paired bootstrap resamples of whole twin pairs within each law with joint coverage across seven factorial effects. The additional comparisons form a separate family of three. All intervals condition on the trained models and two laws. They exclude uncertainty across training seeds and law choices. The changes in parameter count, layout count and mechanism count have different magnitudes and costs. This ranks the tested interventions only.

## Final checkpoints

| Parameters | Layout pairs | Laws | Transfer above blind | Matched minus swapped | Mean XY error | Fit time |
|---|---:|---:|---:|---:|---:|---:|
| 105K | 768 | 3 | −0.05078 | +0.02849 | 65.47 mm | 425 s |
| 105K | 768 | 12 | −0.04311 | +0.05170 | 55.96 mm | 400 s |
| 105K | 12,288 | 3 | −0.05172 | +0.02501 | 64.35 mm | 408 s |
| 105K | 12,288 | 12 | −0.04474 | +0.04530 | 58.47 mm | 413 s |
| 4.86M | 768 | 3 | −0.02939 | +0.04987 | 53.07 mm | 851 s |
| 4.86M | 768 | 12 | −0.01736 | +0.08955 | 41.11 mm | 873 s |
| 4.86M | 12,288 | 3 | −0.02950 | +0.04292 | 52.80 mm | 844 s |
| 4.86M | 12,288 | 12 | **−0.01659** | **+0.09188** | **39.96 mm** | 835 s |

**The best model used the demonstrations and still missed the main adaptation criterion.** Its utility was 0.65063 versus 0.66722 blind and 0.71032 fully informed. It exceeded the nominal simulator by 0.02705 and the 12-law source search by 0.02887. It fell below blind on both wind (−0.00993) and spring (−0.02325). The same model scored +0.05959 above blind on held-out layouts of the 12 training laws.

Transfer utility was slightly better at 2,400 steps (−0.01430) even though XY error continued improving from 44.20 to 39.96 mm. We kept the predeclared final step. The highest-volume 12-law model beat its smaller-bank counterpart by only 0.00077. The large bank received one pass versus sixteen on the small bank. More unique data with a larger update budget remains untested. The broad roster also adds constant wind and a linear spring, so its gain may depend on those close relatives. No fresh final-test laws were opened.

## Resources and reproducibility

All eight runs used one 4 GB RTX 3050 Laptop GPU sequentially, 38,400 optimizer steps and 4,915,200 supervised examples in total. Fitting took 84.2 minutes, about 96 minutes elapsed with generation, validation and saving. Peak PyTorch reserved memory was 546 MiB, excluding external GPU allocations. The GPU reported thermal throttling and the smaller models ran first. Treat timing ratios as approximate. No rental was used.

The output directory is `runs/scale-pilot-v1` and is ignored by Git. Preserve that local directory for the weights and locked records. From the repository root, run `.\.venv\Scripts\python.exe -B -m afterimage_wm.verify_scale_pilot` on the same setup to rebuild the compact results. Verification checked the locked protocol, all individual logs and file digests, rebuilt the validation data and replayed every checkpoint. All forecast hashes, metrics and saved action choices matched. The verifier also recomputed the main effects from the paired decision records.

For follow-up work, compare verified search against direct simulation on real user scenes before committing to a larger scaling sweep. The [separate local 3D probe](../afterimage-world-search/DIRECTION.md) addresses a different capability.

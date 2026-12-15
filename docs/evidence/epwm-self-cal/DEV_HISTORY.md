# Path 2 development history (disclosed test-set contact)

Two architecture revisions were made AFTER viewing held-out test results. They are recorded here so the final test numbers can be read with this in mind.

| Version | Change | Test noise_stale EPWM-Full | Test combined_ood EPWM-Full | Evidence |
|---|---|---|---|---|
| v1 | Static slot encoder z_inst frozen after calibration; fast z_world GRU | 43.3% | 34.3% | console log only (overwritten JSON); GRU 31.7%, TF 29.6%, NoSelfCal 42.6%, Bayes-deconv 68.5% |
| v2 | Dynamic per-slot GRU + slot self-attention inside the room (diagnosed: Excl/Flash share calibration responses, static slots cannot separate them) | 50.8% | 35.4% | `path2_dev_history_v2_dynamic_slots_pooled_readout.json` |
| v3 | Q2/Q3 readouts additionally receive the model's own consequence predictions contrasted against calibration responses (diagnosed: v2 readouts defer 100%; Q1 heads separate y but pooled readout cannot) | decided on validation split only | | `path2_neural_epwm_val.json`, then one final test run |

**v3 validation result (decided before any v3 test contact):** `noise_stale` EPWM-Full 71.6% (Bayes-deconv 72.4%, Bayes-frozen 74.5%, Flat-TF 43.5%, GRU 43.7%); Q2 deferral fell from 100% (v2) to 65.8% with 4.0% wrong repairs (Bayes 62.9% / 5.2%). All four architectures received the same v3 readout inputs and readout refits (world-model weights frozen). **Decision: freeze v3 and run the test split exactly once** (`--eval-only`, no further changes).

The v2 diagnosis used clean synthetic score streams, not test RGB.

**Single v3 test run (frozen):** `noise_stale` EPWM-Full 64.3% (validation 71.6%; a 7.3 pp val-to-test drop), Bayes-deconv 68.5%, Flat-TF 35.0%, GRU 36.5%. Paired layout CIs: vs Flat-TF +29.3 [+19.3, +39.1]; vs exact Bayes −4.2 [−11.7, +3.1]; vs EPWM-NoSelfCal +3.4 [−3.5, +10.6]. The online self-calibration context is **not** established on test (all six visual regimes have CIs spanning zero). Silent remap remains a failure for every method. From v3 onward, every decision uses the validation split (2,048 calibration boards, distinct RNG stream). The test split is then run once.

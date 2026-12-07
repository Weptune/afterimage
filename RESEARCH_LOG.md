# Research log

## 2026-12-07

The paper direction is now a controlled study of dream contamination after sensory recontact, with an ambitious one-glance reality check. This follows from the existing separation between Dream and observation-conditioned prediction, but it is a new untested hypothesis. The key estimand will compare downstream predictions after counterfactually swapping/removing only a false dream trace while keeping post-recontact real observations and actions fixed. Natural model errors and controlled false-dream interventions must be analyzed separately. The current wall-memory study remains Study 0.

The initial literature check found close work on donor-memory transplantation, memory/revisit benchmarks, hallucination detection and correction, and evidence-conditioned generation. The candidate distinction is the causal temporal sequence `dream → matched real recontact → belief revision → limited verification`; novelty remains unverified until the related-work matrix is completed and the assay's exact overlap is checked.

The upstream CPU baseline confirmed that the offline collector stores the correct action and successor pose, with a source/target palette mismatch, while the evaluator and grounded playback receive the post-action frame they score. Pure Dream re-encodes generated pixels after its first movement and continues online optimization on real transitions once the buffer reaches 32. The playback trace and screenshots are in `runs/upstream`.

The pinned CPU reference run reduced the afterimage validation objective from 0.3311 to 0.1012. On eight starts the one-step recurrent MSE was 0.0109 versus persistence's 0.0031. By step 100, MSE favored the recurrent model (0.0075 versus 0.0091) and MAE and SSIM favored persistence (0.0451 and 0.596 versus 0.0626 and 0.548). The four-action comparison produced a near tie at step 100. The three different ways of ranking the outputs motivate keeping both a still-frame baseline and synchronized imagery.

The terminal counterfactual branches had pairwise MSE 0.000162 in the generated views and 0.02149 in the actual views. Verified loops returned to identical simulator images, while the trained predictions gave no clear endpoint memory advantage over the reset-state control. Unseen-world results changed order by horizon.

Windows locks an active NumPy memory-mapped file. The integrity test now releases its read mappings before corrupting the file on purpose. The current reference tests passed after that correction.

The CUDA wheel transfer needed resumption and a verified range assembly. The official SHA-256 matched. CUDA tensor arithmetic, the upstream smoke run, all six core afterimage experiments, and 14-update AMP calibrations on the local and extended configurations succeeded on the RTX 3050. A transient Windows error publishing the staged dataset cleared on retry. The collector now retries Windows permission errors during publication with a short bounded backoff while keeping the destination safe.

The eight memory-transplant pairs had 0.00571 mean RGB MSE between actual reveals. The posterior latents and hidden states remained exactly equal across each pair's observed history. The raw encodings differed in all eight paired reveals, but all 384 inspected posterior components were exactly ±1. The primary target for a controlled training change is the saturated posterior.

## 2026-12-07 (assay pilot)

First contamination pilot on the shipped 120-update GRU checkpoint (development worlds 500000+, probe-train 400000+, disjoint fingerprints). The wall-ahead readout is informative only when the state is rebuilt from a real frame (AUC 0.82 direct, 0.91 partial). From dream-carried states it is nearly constant, so the natural false-dream rate (0.46) simply equals the wall base rate. DCE versus the no-dream reset control is positive for direct recontact (0.056 Brier) with a bootstrap interval spanning zero; donor-swap DCE is about 1e-3. Two confounds could produce this: the probe is fitted on reset-state features, and the reset control also discards observed history. A first version of the persistence positive control was a no-op because `condition()` leaves hidden memory unchanged; it was fixed to blend the latent, after which DCE fell instead of rising. Interpretation: this model and readout are too weak to test the question. Next: train a longer or look-return-supervised checkpoint, fit the probe on carried states from a separate calibration cohort, then re-run the gate.

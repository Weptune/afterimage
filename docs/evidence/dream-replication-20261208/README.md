# What survives 12 blind actions?

Five replacement GRUs retained information from their initial view that helped distinguish which maze ended facing a nearby wall. After real vision returned, a donor-state transplant produced a small, inconsistent increase in wall-prediction error. Both results are exploratory.

![Five training seeds in the direct-recontact and matched-action experiments](carryover.png)

Dots are per-seed estimates. Lines give 95% bootstrap intervals over worlds on the left and over discordant maze pairs on the right. Each model was evaluated on the same worlds as the other models. The two panels use separate cohorts.

| Training seed | Correct wall ranking on 54 discordant pairs | Blind donor AUC on earlier 100 worlds | Ordinary recontact, Brier difference [95% interval] | Planted recontact, Brier difference [95% interval] |
|---|---:|---:|---:|---:|
| 1729 | 41/54 | .605 | +.0125 [−.0047, .0328] | +.1140 [.0866, .1445] |
| 1730 | 39/54 | .716 | +.0039 [−.0113, .0199] | +.0759 [.0473, .1079] |
| 1731 | 41/54 | .671 | +.0030 [−.0113, .0175] | +.0642 [.0451, .0861] |
| 1732 | 35/54 | .640 | +.0198 [.0007, .0404] | +.0663 [.0454, .0920] |
| 1733 | 34/54 | .518 | −.0011 [−.0034, .0012] | +.0117 [.0008, .0253] |

## Before recontact

Each of 100 fresh pairs contains two distinct mazes, one starting image per maze, and exactly the same 12 blind actions for both. A fixed logistic probe per model reads the recurrent state after the last action. We fitted it on 150 separate probe worlds. Simulator geometry supplies the endpoint label. The pair IDs are consecutive from 1600000 to 1600199. Pair membership and actions are set before reading the labels. No maze repeats within this cohort or across this cohort and the probe-training maps.

In 54 pairs the endpoint labels differ. A predictor using only the common actions would tie every pair, scoring 50% with half-credit for a tie. Average ranking accuracy across the five models was 70.4%. Four individual pair-bootstrap intervals cleared 50%. Scoring all 100 pairs, assigning each forecast to its own maze improved Brier error over exchanging forecasts by .049, .078, .085, .045 and .010 respectively. The fifth model's interval included zero. These measurements show that information from the starting pixels helps predict endpoint geometry. The starting image can contain predictive layout cues even when the endpoint wall itself has never been seen.

On the earlier 100-world donor cohort, blind readout AUC ranged from .518 to .716. Four readouts beat a constant probability fitted on the probe worlds in Brier error. Postcontact error differences were larger on worlds where the thresholded donor forecast conflicted with recipient truth in each seed. Those subgroups differ in wall prevalence and difficulty, and the weakest readout barely discriminated the classes. This exploratory split cannot identify an effect of inserting a specific belief.

## After recontact

The direct test swaps a full donor state into a recipient and scores the probability of a nearby wall after one real frame. Each arm has its own probe. Positive Brier differences mean the donor arm predicted the recipient wall less accurately than the mean-state control. Ordinary updates averaged +.0076 (1/5 positive lower limits) and deliberately retaining 90% of the prior latent at observation averaged +.0664 (5/5). The historical CPU training gave +.002 and 0/5 under ordinary updates. The corrected study reused those development cohorts, refitted the probes after a turn-handling fix, and used replacement CUDA mixed-precision weights. Differences between studies cannot be attributed to any single change.

Verification covered all 4,000 rows from ten runs, including all four recontact conditions. Recipient observation streams matched across arms on every row. The scores and checkpoint, manifest and row digests are recorded in [summary.json](summary.json). [blind-summary.json](blind-summary.json) includes precontact results, subgroup counts and raw diagnostic hashes. The historical intervals resample recipients even though a donor also appears elsewhere as a recipient. The paired blind test uses unique maps and resamples entire pairs. Neither analysis pools repeated worlds across the five training seeds.

## Restore the local handoff

Extract the archive into a fresh folder. From that folder run the following commands. The bundle contains the source and documentation. The sibling `runs` directory contains the five weights, dataset manifests, training histories and per-world outputs. Dataset frames can be regenerated with the stored training configuration.

```powershell
git clone -b codex/dream-study-handoff afterimage.bundle afterimage
Copy-Item -Recurse runs afterimage/
Set-Location afterimage
powershell -NoProfile -ExecutionPolicy Bypass -File scripts/setup.ps1 -Device cpu
$py = ".\.venv-cpu\Scripts\python.exe"
$r = "runs/replication-20261208"
& $py -m scripts.report_replication $r "$r/recomputed.json"
if ($LASTEXITCODE) { throw "Replication validation failed" }
& $py -c "import json,sys; from pathlib import Path; a,b=map(Path,sys.argv[1:]); assert json.loads(a.read_bytes())==json.loads(b.read_bytes())" "$r/recomputed.json" docs/evidence/dream-replication-20261208/summary.json
& $py -m scripts.plot_replication $r docs/evidence/dream-replication-20261208
```

## Reproduce an individual run

Use a fresh output directory for each assay. For the other training seeds, use their corresponding `dream-contamination-local-s<seed>.json`. For CUDA training, run the setup script with `-Device cuda` once to create `.venv`. Training used PyTorch 2.6.0+cu124, CUDA 12.4, an RTX 3050 Laptop GPU and AMP. Each seed used 3000 updates. Assays used PyTorch 2.6.0 on CPU. To evaluate the archived weights directly, create a fresh `$out`, set `$m` to the archived checkpoint path and run the four assay commands at the end.

```powershell
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$cfg = "configs/dream-contamination-local.json"
$out = "runs/replay-s1729"
& $py -m afterimage collect --config $cfg --out "$out/data"
& .\.venv\Scripts\python.exe -m afterimage train --config $cfg --device cuda --data "$out/data" --out "$out/sequence"
$m = "$out/sequence/step-003000.pt"
& $py -m scripts.dream_assay --checkpoint $m --out "$out/dev-0" --worlds 100 --probe-worlds 150 --blind 12 --dev-base 1400000 --persistence 0
& $py -m scripts.dream_assay --checkpoint $m --out "$out/dev-0.9" --worlds 100 --probe-worlds 150 --blind 12 --dev-base 1300000 --persistence 0.9
& $py -m scripts.check_blind_readout $m "$out/dev-0" "$out/blind-readout.json"
& $py -m scripts.paired_blind_readout $m "$out/paired-blind.json"
```

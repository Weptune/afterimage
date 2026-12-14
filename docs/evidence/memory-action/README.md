# From remembering to choosing a camera

Development evidence, 14 December 2026. Parent b268959. Plans 0adb251 and 003122b. Model implementation f1cbc7f, learned operators 53265dd. No reserved data. Run commands from the repository root. The local Python environment used Python 3.10, PyTorch 2.6.0 CPU, NumPy and Matplotlib. Use a fresh copy to retrain, since the training scripts write result files.

## Read the result correctly

The four-door filter learns to match visible signs from images. It receives timing, crop boxes and Bayesian update structure. The noisy memory tests and active planners see exact symbolic events. The latter have an explicit uniform future-photo prior and a supplied commitment value. The conditional repair networks and update operators receive no labels for which camera to pick. Planning under two unseen exchanges is successful in this small setting. This is not an end-to-end visual control result.

| Paper claim | Evidence and unit |
|---|---|
| Three versus four messages | future.json. Exact joint distribution, four early reports. One empirical partition fit and one gradient fit at each capacity for each of five paired seeds. Each seed draws 65,536 examples. Gradient fit uses a soft expectation of accuracy during training, a discrete message at test. |
| No universal 60% one-bit conflict ceiling | scripts/future_memory.py frontier exhausts all 256 deterministic code and decoder combinations. The 60% score is conditional at the maximum overall accuracy. There is also a 70% conflict score at 65% overall. |
| Visual replication | f0-filter-i2. Same 12,000 training framesets and 3,456 dev episodes by file hash as the archived first initialization. Second initialization, fold 0 only. 96 opposite pairs and 96 minimal opposite pairs held out. Joint and compact parity 192/192, pair table 0/192 and 192/384 individual. Identical layouts used across variants. |
| Hidden routing and reward | active/{blind,plain,routed,learned}-{1..5}.json with matching .pt weights and .npz conditional distributions. Each held tensor has 11,520 histories × two cameras × four photographs × four possible jammed identities. Adjacent rows are one matched pair. The scorer averages downstream success over all eight wheel states, subtracts the query price, and uses 0.25 on abstention. The independent reveal permutation only reindexes identity into bay. |
| 30 learned operators | active/learned-*.npz contains original matrices and alternate predictions with exchanges skipped or reversed. transfer.json records row-maximum permutations. Only 4/30 equal the physical move. All 30 induce the true change of opposite pairing on all 24 boards. The per-run rows_recovered count in active/*.json instead counts individual matrix rows. |
| Longer compositions | transfer.json contains separate soft and rounded model results. For each length of 4, 8, 16 and 32, sample 32 words with replacement from six exchange symbols, RNG [812+length], cross with all 384 histories and all wheels, share across models. Post-hoc. Hardening uses only row maxima. Each was a permutation in these runs. No guarantee for other training seeds. |
| Rendered replay | paper/figures/inspection_matched.json uses the first held-out pair, wheel 0, fixed reveal and first learned initialization. It is a simulator illustration of two actual saved decisions. |
| Earlier active test | docs/evidence/fourdoor-development/active_v2/rows.csv.gz, held_decisive_p1, 3 folds × 5 seeds × 600 cases per agent. Average predictive_net for end-to-end token reward. predictive_query_value grants oracle repair. This split admitted a shortcut. |
| Longer symbolic pilot | docs/evidence/fourdoor-development/symbolic_parity_long, opposite and opposite_minimal held pairs only. Fold 0 and seeds 1–2. Remaining folds missing. |

## Reproduce

Run the first command with NumPy only. It loads no weights and checks identities of recorded runs, raw hashes, recomputed values and agreement of each rounded move on every incoming board. It recomputes held inspection and repair scores independently of the trainer. The second command replays the learned weights and checks the two-step output against the archived probabilities. It regenerates the transfer file. Run it in a fresh copy for comparison.

    python -m scripts.check_memory_action
    python -m scripts.exchange_transfer
    python -m unittest tests.test_memory_action tests.test_fourdoor tests.test_fourdoor_models tests.test_fourdoor_active_noisy tests.test_compact tests.test_carousel_doors tests.test_carousel_pairs tests.test_carousel_score tests.test_carousel_folds tests.test_splits
    python paper/make_matched.py
    python paper/make_transfer.py
    tectonic paper/main.tex

To fit new weights, use a separate copy. For active policies choose a new output folder by assigning scripts.active_matched.OUT before calling run(), since existing .npz results are reused. Original active training was split across two commands. All models now run together by default. The image training data are regenerated from namespaces in afterimage/splits.py.

    python -m scripts.future_memory
    python -c "from pathlib import Path; import scripts.active_matched as a; a.OUT=Path('runs/replica/active'); a.run()"
    python -m scripts.fourdoor_structured pool --n 12000 --stream 0 --out runs/fourdoor/pools/parity-s0
    python -m scripts.fourdoor_structured devset --out runs/fourdoor/dev/parity-v1
    python -m scripts.fourdoor_structured train --pool runs/fourdoor/pools/parity-s0 --dev runs/fourdoor/dev/parity-v1 --model filter --fold 0 --init-seed 2 --predictions-commit 0adb251 --out runs/fourdoor/parity/f0-filter-i2

## Interpretation and remaining work

The rounded models solve a task in which four distinct physical permutations can induce the same operation on opposite pairs. The distinction matters if asked which cable actually moved. Probe a task that separates these permutations before claiming general physical prediction. The GRU was tried at one budget and failed on seen cases too. The structured comparison changes both the representation and update rule. The apparent advantage does not measure an intrinsic limit of recurrent networks. Reproduce across different data streams, expand image training beyond this second initialization on fold 0, and test learned visual routing without privileged tokens. Do not convert these development findings into a confirmatory verdict.

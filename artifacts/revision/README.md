# Local inference weights

These two PyTorch checkpoints come from the simulated revision experiments. Each serves a different model and input format. They contain no user recordings. The app can run the analytical warehouse workflow without PyTorch.

| File | Purpose | SHA-256 |
| --- | --- | --- |
| `dense_small_seed137.pt` | Track B v6 dense_small, seed 137, exported for [Blindside](../../sandbox/blindside/) and [Retry](../../sandbox/retry/). | `317b68623d0f22b3200484d0d56703d8af512b388bc5a3569c60cdd10b9b74f9` |
| `warehouse_revision_5m.pt` | Dedicated v5 warehouse network for the [Warehouse lab](../../sandbox/WAREHOUSE.md). | `cc1a0360f675743b600120f1d7bdac2a150a6fd32747011ae423e6c66edb6689` |

For inference, follow the linked instructions. Training is optional. The training entry points are `track_b_v6/run_crossed_study_v6.py` and `afterimage_core/train_warehouse_model.py`. Keep new runs separate from the archived summaries.

The [v5](../../outputs_track_b_v5/pilot_run/) and [v6](../../outputs_track_b_v6/crossed_study/) results describe simulated populations. The warehouse has its own training distribution. The two offline demos illustrate selected outcomes and do not estimate success rates.

The frozen research manifests preserve the original experiment hashes and local commit IDs from before integration. The v3 runner has since had its machine-specific paths removed. Its archived byte hash still describes the historical file. Reproduction requires matching the dependencies and source versions in each manifest. The training caches, unrelated checkpoints and external recordings are excluded.

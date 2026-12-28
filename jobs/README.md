# Job registry (tracked copy of the cloud queues)

Run a queue file with one slot; finished runs (with `summary.json`) are skipped, so a queue can be
restarted after an interruption:

    bash jobs/run_queue.sh jobs/recover_previous_cycle.txt
    bash jobs/run_queue.sh jobs/fourdoor_parity_images.txt

Inputs that must exist first (regenerable, deterministic):

    python -m scripts.carousel_pool --stream 0 --per-timing 6000 --identity fixed --out runs/carousel/pools/fixed-s0
    python -m scripts.carousel_pool --stream 1 --per-timing 6000 --identity matched --out runs/carousel/pools/matched-s1
    python -m scripts.fourdoor_structured pool --n 12000 --stream 0 --out runs/fourdoor/pools/parity-s0
    python -m scripts.fourdoor_structured devset --out runs/fourdoor/dev/parity-v1

`token_learners.sh` holds the exact commands of the symbolic, noisy and active learner runs.
Analysis commands (rescoring, projections, interventions, figures, numbers) are listed in the [archived handoff](../docs/archive/HANDOFF.md).

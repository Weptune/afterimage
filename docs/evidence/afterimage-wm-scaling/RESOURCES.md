# Where to run the Afterimage scaling study

**Historical planning note.** The pilot has since completed locally. See the [measured results](RESULTS.md) for actual times and memory before using these estimates.

**Use the laptop first.** A 24 GB rental becomes attractive for turnaround or if the actual training step cannot fit. The forward measurements provide no evidence that an 80 GB GPU is necessary.

## Measurements

The laptop has a Ryzen 5 6600H, 15.19 GiB usable RAM and a 4,096 MiB RTX 3050 Laptop GPU. After cleanup, the snapshot showed 3.09 GB free disk, 5.22 GiB available RAM and 3,962 MiB free GPU memory at idle. The PyTorch process saw 3,306 MiB of free GPU memory after CUDA initialization. Free memory fluctuates.

[Local profile](local-forward.json) · [Model shapes](../../../afterimage_wm/profile_scale.py) · [Scenario calculator](budget.json)

| Parameters | 25 candidates median / p95 | Peak allocated at 25 | Peak allocated at 128 | FP32 AdamW working state | Suggested first training location |
|---|---:|---:|---:|---:|---|
| 105K | 3.18 / 4.02 ms | 11 MiB | 17 MiB | 1.6 MiB | Local |
| 904K | 3.04 / 3.18 ms | 15 MiB | 36 MiB | 13.8 MiB | Local |
| 4.86M | 3.56 / 4.74 ms | 29 MiB | 77 MiB | 74 MiB | Local |
| 19.36M | 9.25 / 9.53 ms | 71 MiB | 168 MiB | 295 MiB | Try locally with accumulation |
| 52.15M | 22.18 / 23.21 ms | 150 MiB | 306 MiB | 796 MiB | Small local memory check, then consider 24 GB rental |

Measured on random FP16 inputs already on the GPU, 72 tokens per example, 10 warm-up passes and 50 synchronized calls per shape, PyTorch 2.6.0. These are untrained model timings. They exclude tokenization, perception, transfers, action scoring, UI, load time, gradients and optimizer operations. Allocated memory excludes external CUDA overhead and allocator reserves. The largest batch reserved 408 MiB. The 25-candidate measurement covers **one** 20-step trajectory per candidate, predicted together. Camera or video models require separate sizing.

The working-state column is a calculation at 16 bytes per parameter for FP32 weights, gradients and two Adam moments. It excludes saved activations, mixed-precision copies, attention workspaces, optimizer temporaries and system overhead. It is not a training peak estimate. When training is authorized, measure an actual step including the first optimizer allocation, then a sustained window. Start at microbatch 32 for the core and 8 for the extension. Reduce in powers of two and accumulate to 128. Prefer the same successful microbatch across compared cells. Keep at least 600 MiB device headroom measured over the full process. If microbatch 8 still exceeds that target or throttling makes the projected wall time unacceptable, move the matched block to a rental.

**Deployment** should be checked on actual [RTX 4050 Laptop, 6 GB](https://www.nvidia.com/en-us/geforce/laptops/compare/) and [RTX 3070, 8 GB](https://www.nvidia.com/en-us/geforce/graphics-cards/30-series/rtx-3070-3070ti/) hardware. Proposed interactive gate on the 6 GB device is peak whole-process VRAM below 5 GiB and p95 below 33 ms including encoding and scoring for 25 candidates, with a separate 16.7 ms stretch target. Record the maximum candidate count at each budget. No performance on those GPUs has been measured.

## Time and disk planning

The following scenarios multiply measured batch-128 median forward time by 4,800 and then by 3 or 6. These multipliers are planning assumptions, not confidence bounds. Real training may fall outside them. Gradient accumulation, simulation, validation, data loading and thermal limits can dominate.

| Work | Jobs | Local compute scenario | FP32 last weights |
|---|---:|---:|---:|
| Pilot | 8 | 19–38 min | 0.074 GiB |
| All corners including pilot | 96 | 3.8–7.6 h | 0.89 GiB |
| Full core including corners | 324 | 11.3–22.6 h | 2.36 GiB |
| Optional large extension alone | 24 | 6.8–13.6 h | 3.20 GiB |
| Everything | 348 | 18.1–36.2 h | 5.56 GiB |

Storage is the immediate constraint. A largest bank contains 614,400 trajectories × 20 frames × 2 FP32 coordinates, or 93.75 MiB for query labels. Store geometry and commands once per layout and stream one bank at a time. For the pilot keep one active resume checkpoint, final weights and compact metrics. Compute scores in chunks and retain seed summaries, choices, hashes and selected examples. Do not archive every forecast for every run. If test predictions must be committed before opening labels, hash them and replay deterministically for scoring, checking hashes before each batch, or use a separate evaluation process that commits choices before returning any scores. Keep the test split sealed until all checkpoints are locked.

Free disk rose to 3.09 GB after cleanup and then fell to 1.37 GB on two later checks. The design artifacts occupy under 0.1 MB. A compact pilot can fit on paper, but I recommend leaving 2 GB for the operating system and capping pilot artifacts at 0.5 GB. Recheck before fitting and prefer another drive or at least 2.5 GB free. For the larger study target 10–15 GB free or external storage and keep only one optimizer state per active job. Full-size cached banks for every replicate and phase can exceed that allowance. No existing files were deleted.

## Rental prices and decision rule

[Runpod's December 15, 2026 GPU pricing](https://www.runpod.io/pricing) was checked on December 18. These are posted hourly Pod rates in USD, before storage, tax, availability and any other charges. Confirm the displayed price before spending. A stopped volume may continue to incur storage charges.

| GPU | VRAM | USD/h | 10 billed hours | 20 billed hours |
|---|---:|---:|---:|---:|
| RTX 3090 | 24 GB | $0.50 | $5.00 | $10.00 |
| RTX 4090 | 24 GB | $0.89 | $8.90 | $17.80 |
| L40S | 48 GB | $1.09 | $10.90 | $21.80 |
| A100 PCIe | 80 GB | $2.09 | $20.90 | $41.80 |

Start with a 3090 for capacity or compare a 4090 for throughput. A 4090 must deliver over 1.78× as many completed updates per second as the 3090 to reduce compute cost at these rates. Move to 48 GB only if memory or measured cost per run warrants it. Use the same precision, data pipeline and effective batch. Avoid assigning every large model to one GPU and every small one to another for hardware-efficiency claims. Repeat representative cases on the same GPU.

Before committing to a sweep, time 200 steady-state updates per width on the chosen device once training is approved. Estimate GPU-hours as the sum across widths of jobs × 4,800 × measured seconds per update / 3,600. Add billed setup, generation, evaluation and checkpoint time. For example, if a rental averages 20 ms per complete update over the 96 balanced corner runs, training alone would take 2.56 GPU-hours or $2.28 on the 4090. At 100 ms that becomes 12.8 hours or $11.39. Neither throughput is measured. Renting a GPU for the duration of the laptop's projected runtime is not a cost estimate.

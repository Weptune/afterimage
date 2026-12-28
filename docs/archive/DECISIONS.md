> **Historical document.** For the current project, see the [README](../../README.md) and [contributor guide](../../CONTRIBUTING.md).

# Decisions

## 2026-12-08

The donor replay found 44/100 conflicting wall facts on the planted-control development cohort and 47/100 on the primary development cohort. The revised assay logs donor truth, the donor dream readout and recipient input agreement across arms. Outbound recontact turns now reach the agent. The revised final analysis checks run identities and recomputes its primary scores from the registered worlds. The original five model files were absent locally. No final outcomes were collected. [Commands and continuation priorities](GEMINI.md).

- Preserve a clean detached upstream checkout. Use an external harness for bounded, instrumented runs.
- Use Python 3.10 and the official PyTorch 2.6.0 CUDA 12.4 wheel on Windows. The current driver supports that runtime. CPU installation is an explicit setup option.
- Run bounded smoke workloads on this host. Leave longer presets available with measured estimates.
- Use a deterministic recurrent state-space model with a separately callable observation update and latent prior. Compare reset-state and contiguous training with the same GRU, sampled clips, number of supervised frames, optimizer and budget.
- Keep the vendored upstream renderer and movement mechanics intact. Use local RNGs, a consistent observation palette, map fingerprints, and contiguous disk-backed episode files.

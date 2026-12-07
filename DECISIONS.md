# Decisions

- Preserve a clean detached upstream checkout. Use an external harness for bounded, instrumented runs.
- Use Python 3.10 and the official PyTorch 2.6.0 CUDA 12.4 wheel on Windows. The current driver supports that runtime. CPU installation is an explicit setup option.
- Run bounded smoke workloads on this host. Leave longer presets available with measured estimates.
- Use a deterministic recurrent state-space model with a separately callable observation update and latent prior. Compare reset-state and contiguous training with the same GRU, sampled clips, number of supervised frames, optimizer and budget.
- Keep the vendored upstream renderer and movement mechanics intact. Use local RNGs, a consistent observation palette, map fingerprints, and contiguous disk-backed episode files.

# Frozen inference protocol

The [previous evaluation](../afterimage-fresh-delivery/README.md) defines the frozen two-body task. Its [source and weight lock](../afterimage-fresh-delivery/freeze.json), 5,028,328 parameters, 3,553 schedules, 8 sequential steps, geometry and goal set remain fixed. Scripts read the existing run directory, require the sealed archive, and perform no fitting. The new code is an opt-in inference path. Existing editor and default delivery runs keep their previous behavior.

## Measuring time

* [Profile](profile.json) records synchronized wall time for the original ranking path, GPU intervals with stream events, and a separate graph capture with external event markers. The latter splits a 7-batch replay into operator groups. The extra markers add overhead, so component timings are estimates. The transfer probe uses a pinned host buffer. Reference query wall times use the original CPU copy and stable NumPy ranking. Model loading and per-world initialization are separate.
* [Parity](parity.json) rotates the order of implementations, using all scored requests plus a diagnostic destination for each otherwise unused start. Each method recomputes all action outcomes for every request. The test requires equal bytes for both bodies' 13 terminal channels and identical order for all 3,553 plans. It separately tests interpolation at random and grid-aligned points, FP16 attention on synthetic inputs, and rejection of changed menus.
* [Stock attention](live.json) and [specialized attention](live-pair.json) repeat the original live protocol with the neural session replaced. The first pass continues beyond 64 until success. Second and third passes stop at 64. Successes, attempts, simulation counts, per-rate miss distances and complete permutations for all methods are compared with the original live run. No stored outcomes participate in ranking or verification. The original ranking arrays and timings stay separate.
* [Consecutive service](consecutive.json) is a secondary test of serving a stream of requests on the same scene. Each planner runs three passes per scene at the 64-attempt cap. The order of the planners rotates by scene. The original and optimized model both pay for a new prediction per request. CPU verification and transfer costs are included in throughput. No full-search continuations or competing planners run in between a planner's requests. Session setup is recorded separately.
* [Idle test](idle.json) holds the state, mesh, menu and destination fixed. After a full priming query, wait 0, 250, 1,000 or 3,000 ms, then measure a new query. Each condition is repeated three times. NVML reads graphics clocks before and after the measured query. This is a separate experiment. Per-query clock speeds were not recorded during the historical benchmark.

## Implementation

[PrefixSession](../../../afterimage_wm/prefix_session.py) groups schedules by exact input bits up to each step and gathers the resulting position, velocity, orientation and spin for each descendant. At the fifth step every schedule is distinct, so the last four steps run together. One query evaluates 25, 25, 625, 1,801 and then four groups of 3,553 distinct transitions. Batches stay padded to 512 for the same matrix multiplication shapes as the reference. This executes 37 batches of one step instead of 56. No cross-query prediction cache or candidate pruning is used.

[Surface interpolation](../../../afterimage_wm/surface_lookup.cu) indexes the same encoded features with a dense integer table of at most four million cells. It keeps the original empty-space row, trilinear interpolation, precision and reduction order. [Two-body attention](../../../afterimage_wm/two_body_attention.cu) packs four independent heads into a warp. The kernel keeps 13 heads, two tokens per head and 32 channels per token. It preserves the separate floating-point scaling operations, softmax and both tensor-core products. The reference backend's [attention computation](https://github.com/pytorch/pytorch/blob/v2.6.0/aten/src/ATen/native/transformers/cuda/mem_eff_attention/kernel_forward.h) and [output normalization](https://github.com/pytorch/pytorch/blob/v2.6.0/aten/src/ATen/native/transformers/cuda/mem_eff_attention/epilogue/epilogue_rescale_output.h) guided the arithmetic checks.

The specialized path targets the tested Windows CUDA 12 and PyTorch 2.6 runtime on the RTX 3050 Laptop GPU. NVRTC compiles the two kernels in memory. No compiler installation, power plan changes or artificial GPU keepalive are required. Use the original MeshSession for other shapes and platforms. Recheck numerical parity after changing GPU, runtime or library versions.

## Run locally

Use the original project environment, the archived checkpoint, and the [frozen delivery panel](../afterimage-fresh-delivery/protocol.md). From the repository root run these sequentially on an otherwise idle GPU.

```powershell
.\.venv\Scripts\python.exe -B -m afterimage_wm.freeze_delivery
.\.venv\Scripts\python.exe -B -m afterimage_wm.profile_delivery
.\.venv\Scripts\python.exe -B -m afterimage_wm.check_prefix
.\.venv\Scripts\python.exe -B -m afterimage_wm.time_prefix --stock-attention
.\.venv\Scripts\python.exe -B -m afterimage_wm.time_prefix
.\.venv\Scripts\python.exe -B -m afterimage_wm.check_idle
.\.venv\Scripts\python.exe -B -m afterimage_wm.serve_prefix
```

The benchmark commands replace the timing reports in this directory. To use the optimized session directly with an already frozen model, pass the same public state, mesh and CPU commands used by the reference session.

```python
from afterimage_wm.prefix_session import PrefixSession

session = PrefixSession(model, initial, mesh, commands)
terminal = session.predict(current_state, commands)
```

Rebuild the session when the scene geometry, material, menu or floor changes. The public state can change between calls. Sessions are serial. The result contains terminal states only.


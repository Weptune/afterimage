# Warehouse lab

The Warehouse lab connects the 3D viewer to the local Python world state, conveyor fit, branch planner and replay engine. A route is a two-second planar launch. The goal is to finish within 65 cm of the bay centre without contacting the barrier or fragile crate.

## Start locally

Use Node 22+, Python 3.10+ with NumPy and a WebGL2 browser. Run from the checkout containing both sandbox and afterimage_core. No PyTorch or GPU compute is required.

~~~powershell
npm.cmd --prefix sandbox ci
$env:AFTERIMAGE_PYTHON = (Get-Command python).Source
npm.cmd --prefix sandbox start
~~~

Open [Warehouse](http://127.0.0.1:4176/warehouse) or select **Labs → Warehouse**. The server checks AFTERIMAGE_PYTHON, then the checkout's .venv, then the system Python. Set PORT before launch to choose a different local port. The warehouse requires the server. Other browser-only tools still work offline.

## Try the full loop

1. Select **Test in reference simulation**. The initial best forecast on the sample floor misses because the simulated belt behaves differently from the initial estimate.
2. Select **Learn from this run**. The fitter receives the selected action and its 50 Hz replay sampled at 10 Hz. Inspect the new best path. The orange line shows the previous forecast for this same action. **Previous choice** lets you see the old winner under the revised physics.
3. Check the new winner at 50 and 100 Hz. A rate disagreement is flagged. Replay uses blue for the 50 Hz result.
4. Select **2× mass + shift** and check the new recommendation. One load does not establish how belt response scales with mass. Select **Run simulated probe** to add a second distinct load. Choose **Show routes** and repeat the check.
5. **Save world** writes the current world, estimates, observation history and branch metadata. **Open world** reconstructs the active branch and recalculates the bank. Checks must be repeated. Undo keeps up to 16 previous snapshots within the current tab. Undo history does not travel with the file.

Click the floor to move the bay. Drag to orbit and scroll to zoom. Use the dropdown to inspect any of the 256 commands. The scene is a 3D view of a planar model. Trails are schematic and heights are for display.

## Supply your own data

Open [warehouse-layout.json](examples/warehouse-layout.json) or an exported warehouse v2 snapshot. The layout uses [X, Z] in metres. The conveyor uses [centre X, centre Z, length X, width Z]. It supports one starting parcel, one straight conveyor, one barrier, one fragile crate and one bay. Dimensions of the parcel and obstacles are fixed for layout imports. General editor files, arbitrary meshes, rotated machinery and video need separate adapters.

Use **Save track** to get an example after a trial. For an independent recording, supply a JSON object with these fields.

- **action** is the three-component launch command [vx, 0, vz] in m/s for the 2 kg reference. Initial speed scales with the square root of 2 kg divided by parcel mass.
- **timestamps** are 5 to 601 strictly increasing sample times in seconds starting at 0 and ending at 2.
- **actor_path** contains one [x, y, z] parcel centre per time, in metres. Match the current starting point and keep height within 5 cm of the horizontal motion plane. Standard centre height is 0.2 m.
- **mass_kg** is optional. If present it must match the current parcel.

The local service handles requests up to 2 MiB. Loading a world or external track switches verification to replay in the fitted model. No hidden reference is available for an imported session. Reset returns to the synthetic example.

## What the result means

A deterministic analytical fit searches conveyor acceleration and sideways drift. It assumes the launch, floor friction and belt location are known. A discrepant trajectory does not establish a unique physical cause. Distinct loads at least 0.5 kg apart can identify a shared scalar load response under those assumptions. The fitter rejects incompatible tracks. A close endpoint can leave the existing model unchanged. The demo's simulated reference has separate drive parameters. It shares its integration equations with the planner. It is neither hardware validation nor a neural prediction. The separate Track B v5 model remains untrained.

The bridge reconstructs the bank for each request so tabs cannot overwrite each other's selections. Within a revision it can reuse routes that never entered the belt at any integration step. The browser draws the bank locally and scrubs without server calls. The data stays on the machine.

## Neural revision checkpoint & clean checkout behavior

The Warehouse lab uses a **persistent local Python worker** (`afterimage_core/warehouse_worker.py`) managed by `sandbox/warehouse-server.mjs` so Python and read-only neural weights stay resident across requests while every world snapshot remains isolated per request.

- **Analytical workflow (no PyTorch required):** Works out-of-the-box on any machine with Python 3.10+ and NumPy.
- **Neural 5M revision backend:** Loads `artifacts/revision/warehouse_revision_5m.pt` (identified by a SHA-256 fingerprint and checked for `domain == "warehouse_linear_and_nonlinear"` metadata; refuses substituting Track B benchmark checkpoints).
- **If the bundled checkpoint is unavailable:** Selecting `Neural 5M revision` when `warehouse_revision_5m.pt` is absent (or PyTorch is uninstalled) labels `missing_weights` / `missing_torch` cleanly and falls back to nominal trajectories without crashing.
- **Uncertainty & Δ-nom risk:** Neural mode displays estimated uncertainty scale (`± m`) and `Δ-nom %` (probability the nominal trajectory shifted `> 25 cm` or flipped obstacle/crate contact relative to nominal), with continuous swept-segment clearances explicitly marked approximate.
- **Verification binding:** Tickets bind world revision, raw observation history, backend, checkpoint SHA-256, scenario (`standard` vs. `nonlinear_belt`), goal, and replay mode; obsolete or cross-scenario checks are rejected.

## Regression checks

~~~powershell
python -m unittest afterimage_core.test_afterimage_core afterimage_core.test_warehouse_api
npm.cmd --prefix sandbox run test:warehouse
~~~

The browser test uses installed Chrome or Playwright Chromium. It checks the sample failure and recovery, a changed mass, a second recording, undo, layout and track imports, persistence in a fresh tab, retargeting and mobile width.

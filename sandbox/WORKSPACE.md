# Workspace

Workspace revises a bank of simulated tabletop trajectories after a surprising result. It includes a local v6 neural model, an analytical fit and a nominal Rapier comparison.

## Run locally

Use a full checkout, Node 22 or later, a Python 3.12 virtual environment and a WebGL2 browser. From the repository root, with the environment activated, run

```sh
npm --prefix sandbox ci
python -m pip install -r sandbox/requirements-hidden.txt
npm --prefix sandbox start
```

Open [Workspace](http://127.0.0.1:4176/workspace) or use **Labs → Workspace**. The server uses `AFTERIMAGE_PYTHON` if set, then the project virtual environment, then the system interpreter. The [checkpoint](../artifacts/revision/) runs on CPU or CUDA.

## Try a revision

1. Start with **Corridor Tabletop**, the rough patch and the v6 model. Verify the first recommendation in Rapier.
2. Click **Learn from this run & revise futures**. The model conditions on the observed trajectory and revises the cached forecasts without changing its weights.
3. Verify the new choice at 120 and 240 Hz. Move the goal or an obstacle, then replan. Save the session and reopen it to restore the observations.
4. Try the [custom scene JSON](examples/custom-lab-scene.json) or the unsupported sloped ramp. The model can decline scenes outside its supported range.

The simulator supplies the observations and checks. Agreement across rates is evidence about the simulation only. A revised route can still fail. This lab accepts a restricted tabletop scene format and does not provide general learned dynamics for arbitrary imported meshes.

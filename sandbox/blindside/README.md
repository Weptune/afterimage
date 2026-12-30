# Afterimage Blindside

Open `sandbox/dist/Afterimage-Blindside.html` directly. No local server, account, Python installation, internet connection or GPU is required to play the built file.

1. Keep the starting wind. Run the probe. Three previous glides stayed outside the wind. The fourth crosses it.
2. Switch between Physics, 3 slides and 4 slides. Physics shows the uncorrected paths. The other two views run the same trained model with and without the revealing trace.
3. Test both shots. The orange shot is picked by still-air physics. The green one is picked from the selected neural forecast bank (four slides by default). Try dragging the ring or using the arrow keys while the board is focused. Moving the goal only changes the ranking.
4. Reveal all 128 to inspect every forecast against the same 120 Hz simulation. Changing the acceleration invalidates the probe, results and audit.

## What is learned

The checkpoint is Track B v6 dense_small, seed 137, selected on validation. The export bakes the public board and action encoder outputs once. Only nominal still-air trajectories enter this cache. The browser runs the history encoder and conditioned revision head on the observed positions and predicts 24 time samples for each of 128 trajectories. This demo uses the position predictions only. It does not infer a labeled wind parameter, train on the fly or use the uncertainty head to rank shots.

The goal is horizontal distance to the requested point after 2.4 seconds. Each bank chooses its nearest predicted endpoint. The simulator runs the two selected commands at 120 and 240 Hz, flags disagreement and displays the worse distance. The animated path uses 120 Hz. The optional full reveal measures prediction errors at one rate, independent of the goal. It never feeds results back to the model. The default target and wind were chosen to illustrate a success. This hand-authored scene uses familiar simulated crosswinds and is not a new evaluation split. No claim is made about novel physical mechanisms or real footage.

## Build from source

Use a full checkout with the bundled v6 checkpoint. Install the sandbox dependencies with npm ci in sandbox and the Python dependencies from sandbox/requirements-hidden.txt in the project virtual environment. From the repository root on Windows run

```powershell
.\.venv\Scripts\python.exe -B sandbox/blindside/export.py
node sandbox/blindside/build.mjs
node sandbox/blindside/inference.test.mjs
node sandbox/blindside/browser.test.mjs
```

The generated public cache and separate PyTorch reference live under sandbox/test-output/blindside. Only model.json enters the HTML. The tests check trajectory parity, both control rates, the withheld-evidence control, offline browser interaction, full reveal, wind resets and mobile layout.

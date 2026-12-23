# External Cart-Pole Feedforward MLP Example

This folder provides an **independently supplied** MuJoCo model and deterministic feedforward MLP controller placed outside `sandbox/examples/*/policy_spec.json` auto-discovery. It tests loading a user-supplied policy **without editing the repository**.

## Files
- `cart_pole.xml` — 2-DOF cart-pole (`slider` X slide joint, `hinge` Y hinge joint, `slide_motor` actuator `[-1, 1]`, `dt = 0.01 s`, keyframe `Tilted start`).
- `cart_pole_mlp.aipolicy.json` — self-contained external policy bundle (`5 -> 16 (tanh) -> 16 (ReLU) -> 1 (tanh)`, `50 Hz` / `frame_skip = 2`) with SHA-256 weight verification and custom named trigonometric observation channels (`slider x`, `sin(hinge)`, `cos(hinge)`, `slider vx`, `hinge omega`).
- `cart_pole_policy_spec.json` + `cart_pole_mlp_weights.npz` — the same policy split into a paired spec + NumPy `.npz` upload.
- `cart_pole_wrong_channel.aipolicy.json` — negative-control bundle with swapped joint channels (`hinge` vs. `slider`) to verify explicit incompatibility rejection.

## How to load without editing the repository
1. Open Afterimage (`npm start` in `sandbox/`) → **Import** → select `cart_pole.xml`.
2. In the left panel, switch **Controller** to **Frozen AI policy** and click **Load policy…**.
3. Select either `cart_pole_mlp.aipolicy.json` (single file) or both `cart_pole_policy_spec.json` and `cart_pole_mlp_weights.npz` together.
4. Select `Tilted start`, set Duration `2.5 s`, click **Simulate from here**, set a goal (e.g. `Move cart by at least 0.45 m along +X and keep tip above 0.75 m`), and run a `2.0×` cart mass audit.
5. Click **Save .aiworld** and reopen the file: the external policy bundle is verified by SHA-256 and the comparison restores standalone.

## Scope note
MuJoCo supplies the physical dynamics; the MLP weights encode a deterministic analytic stabilizing and target-tracking feedback law in pure NumPy `float64`. This fixture tests external agent portability, channel contract enforcement, and counterfactual replay/feedback/stability auditing — it makes no claims about learned world modeling or mechanistic interpretability.

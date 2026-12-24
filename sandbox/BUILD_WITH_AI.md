# Build any 3D physics world with your own AI assistant

Afterimage simulates 3D rigid-body physics in your browser, searches hundreds of launches for one that achieves your goal, and verifies the winning launch at **120, 240, and 480 Hz**—all locally, with no account, server, or GPU required.

When you want a scene that is not one of the built-in starters (a table with plates and forks, hurdles spaced 8 m apart, a ramp, a pendulum, a domino chain, or a custom obstacle course), you can use **any AI assistant you already have** (ChatGPT, Claude, Gemini, or a local model) to draft the scene JSON, while **Afterimage physically checks every claim the assistant makes before searching**.

---

## How it works (3–4 clicks)

1. **Open the offline builder**
   Open `dist/Build-a-world.html` in any modern browser (or open the editor and click **Build from prompt**). Type the scene and goal you want in plain English, for example:
   > `Three hurdles between a ball and a crate 8 m away. Hit the crate without touching any hurdle`

2. **Copy instructions and paste into your AI assistant** *(Click 1)*
   Click **Copy instructions for any AI assistant**. Afterimage copies the scene format, all 17 supported goal checks, mechanism templates (ramps, hinges, wind fields, moving gates, openings), three complete examples, and your exact sentence. It automatically selects the input box so the next paste replaces it cleanly.
   Paste into ChatGPT, Claude, or Gemini and copy the JSON reply.

3. **Paste back into Afterimage — let Afterimage audit the reply** *(0 extra clicks to paste; Click 2 only if a repair is needed)*
   Press `Ctrl+V` into Afterimage. Immediately, Afterimage:
   - Compiles the 3D geometry and checks every collider for overlaps (`Preflight`).
   - Runs a live **2-second physics settle test** to catch floating, tipping, or exploding objects.
   - Measures every entry in the assistant's `claims` list against the actual compiled 3D bodies—checking exact **object counts, positions (`on`, `between`, `inside`, `behind`, `above`), sizes, distances, ramp angles, masses, gravity, and wind**.
   - Checks for **goal contradictions** (for example, if you said *"without touching any hurdle"* and the assistant wrote a check that hits Hurdle 1).
   - Underlines any uncovered or misbuilt words and numbers directly in **Your request**.

   ![Afterimage catching a broken assistant reply with underlined words, failed claims, and a one-click Copy repair prompt button](docs/ai-flow-claims-check.png)

   *If anything is wrong—missing parts, wrong count, wrong distance, wrong placement, missing `claims`, or an unparsed goal—Afterimage blocks automatic search and shows **Copy repair prompt**. Click it, paste the targeted error report back to your assistant, and `Ctrl+V` the fixed reply.*

4. **Confirm checks and search** *(Click 3–4)*
   When all claims pass and the 2-second settle check turns green, read the plain-English line **You asked / Afterimage will check**. If the assistant supplied structured `goal_checks`, tick the one-click confirmation checkbox and click **Build & search**.

   Afterimage tries **255 launch velocities** locally in parallel web workers, selects the lowest-speed solution, and automatically verifies it at **120, 240, and 480 Hz** before displaying **Goal met · replay verified**.

   ![Verified 3D replay after repair: 33 of 255 launches succeeded and the winning arc passed at 120, 240, and 480 Hz](docs/ai-flow-verified-replay.png)

---

## What Afterimage checks automatically (and what it refuses)

| Checked in the simulator before you trust a result | Refused instead of faked |
|---|---|
| Exact body counts, sizes, distances, ramp angles, masses, gravity, and wind from `claims` | Fluids, water, waves, fire, heat, smoke, cloth, ropes, soft bodies, breaking/shattering |
| Spatial relations (`on`, `between`, `inside` a ring/enclosure, `behind`, `in front of`, `left/right`, `above`) | Multi-jointed robot arms or continuous motor policies *(use the [MuJoCo guide](MUJOCO.md) for those)* |
| Exact collider penetration (including boxes, cylinders, cones, dominoes, and balls on sloped ramps) | Silent goal rewriting or answers without verifiable `claims` |
| 2-second live settle stability before launch | Chain-reaction shortcuts (for example, flying over middle dominoes when a sequential `causedBy` chain is requested) |
| Goal replay consistency across **120, 240, and 480 Hz** | Single-rate flukes that break under a finer timestep |

---

## Next steps

- **Edit & explore what-ifs:** After search finishes, click **Compare what-if…** to test how the winning launch behaves under different gravity, mass, friction, wind, or added obstacles, or click **Back to editor** to drag objects and save a portable `.afterimage` world.
- **Full sandbox manual:** See [GUIDE.md](GUIDE.md) for editor controls, 3D file imports (`.gltf`, `.glb`, `.obj`, `.stl`), and search methods.
- **Reproduce the end-to-end tests:** Run `npm run build` and `node ai-flow.test.mjs` inside `sandbox/`.

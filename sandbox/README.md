# Afterimage 3D sandbox

## Interactive examples

Run `npm run build` in this directory after installing dependencies. Open `dist/Afterimage-Studies.html` offline or choose **Live demo** in the editor. Each scene types a prompt, tries 256 ball launches in Rapier (including the original), filters the results and plays a matching launch. Click or type to take control. Reduced motion skips automatic typing and playback. The original `dist/High-arc.html` opens straight into the search.

| Scene | Goal | Matches |
| --- | --- | ---: |
| High arc | Hit the gold block without touching the wall | 26 |
| Chain reaction | Knock over all the dominoes | 10 |
| Bank shot | Bounce off the top rail then hit the red ball | 49 |

Switch between **Original** and **Best match**, filter the paths, and use the arrows to replay other matches. The drawn paths stop at the first contact for High arc and Chain reaction and the second contact for Bank shot. The simulation continues through the full replay. Drag to orbit. **Edit scene** opens the starting world in the full editor with the same physics and simpler rendering.

Try **Hit the wall** or **Hit brick 11 without touching the wall**. The prompt uses the sandbox launch grammar. Each replay checks the sampled path, contact events, goal score and final pose checksum against a repeat run in the same simulator. This demo runs in the browser without a neural model or CUDA.

With Playwright Chromium installed, `npm run test:showcase` exercises the examples. To export silent 1080p clips, install FFmpeg with libx264 and run `npm run record:showcase`. This records the prompt field and search with edited timing, then samples the verified replay at 30 fps. The clips and combined `Afterimage-Studies.mp4` are written to `dist/`.

[Generalization benchmark](../docs/evidence/afterimage-general/README.md) tests unfamiliar environments, mechanisms and objectives separately in Rapier and MuJoCo. [Explore its coverage](../docs/evidence/afterimage-general/coverage.html).

## Describe an outcome

In the local sandbox, import an actuated MJCF or [open the sweep arm](http://127.0.0.1:4176/#mujoco). Type **Knock over the orange parcel without touching the blue parcel** under the viewport and choose **Find actions**. Check the interpreted conditions, watch the verified motion, and save the scenario as an `.aiworld` file. See the [scenario guide](SCENARIOS.md), [saved contact relay](examples/Contact-relay.aiworld) and [external model results](../docs/evidence/afterimage-scenarios/README.md). The regular editor supports [launch goals](#find-an-action-from-an-english-goal).

## Native MuJoCo

The [incomplete-physics experiment](../docs/evidence/afterimage-incomplete-physics/README.md) gives frozen V2 and two conventional estimators one shared motor demonstration per hidden model. Run `npm run benchmark:incomplete` for the experiment or `npm run check:incomplete` for independent replay of the saved evidence.

The [frozen V2 diagnostic](../docs/evidence/afterimage-v2-diagnostic/README.md) traces the context encoder, varies motor pulse duration and swaps mass estimates in native search. Run `npm run diagnose:v2` to reproduce it on CUDA or `npm run check:diagnosis` to replay the saved interventions on CPU.

Run `npm run check:motor` for the [experimental motor context encoder](../docs/evidence/afterimage-motor-v2/README.md). It uses known controls, optional applied loads and one demonstration to estimate mass, gravity and sliding friction. The neural corrections are untrained. The current estimates come from physical probes and the interactive planner still uses the original methods.

The [four-way training study](../docs/evidence/afterimage-motor-study/README.md) compares two trained readouts against conventional and analytic estimation on held-out mechanisms and actuators. Run `npm run check:motor-study` for saved evidence, `npm run benchmark:motor-study` for a new evaluation with the trained checkpoints, or `npm run train:motor-study` to regenerate the training inputs and retrain all six readouts. The last two commands replace their corresponding study outputs.

The [frozen ranking diagnostic](../docs/evidence/afterimage-ranking/README.md) compares the same 49 actions under all four estimates and hidden physics. Run `npm run check:ranking` to check the saved scores or `npm run diagnose:ranking` for a fresh frozen evaluation on CUDA and five CPU workers.

The [experimental decision planner](../docs/evidence/afterimage-decision/README.md) ranks action sequences, estimates ambiguity, and chooses whether to explore, commit to a proposal or abstain. Run `npm run check:decision` for frozen replay and live MuJoCo tests. This Python API is opt-in. The browser keeps its existing planner.

The [decision head training study](../docs/evidence/afterimage-decision-study/README.md) compares the trained planner with conventional search at the same simulation cap on held-out mechanism families and actuators. Run `npm run check:decision-study` to replay saved submissions, `npm run benchmark:decision-study` to replace the measured results, or `npm run train:decision-study` to regenerate labels and replace the three decision heads.

The [shared action proposal planner](PLANNING.md) is available in the local browser under **Action proposals · experimental** in both search menus. It ranks 4,096 approximate futures and verifies a shortlist in the active simulator. Use `npm run test:planning` to exercise the adapters and browser imports. Use `npm run check:proposal` to replace the [MuJoCo profiling report](../docs/evidence/afterimage-proposal/README.md). Neither command trains the model.

The [cross-engine training benchmark](../docs/evidence/afterimage-cross-engine/README.md) pairs identical launch tasks in MuJoCo and Rapier, holds out 18 imported worlds and measures replay-verified success under a common simulation budget. [Explore the completed comparison offline](../docs/evidence/afterimage-cross-engine/results.html). Run `npm run build:transfer` for labels, `npm run benchmark:transfer` for untrained development comparisons and `npm run check:transfer` for replay. Only `npm run train:transfer` fits and replaces the nine local checkpoints. Use `npm run evaluate:transfer` to time the frozen models or `npm run verify:transfer` to audit a saved run. The browser planner is unchanged.

The prompt panel offers **Native physics**, **Fast physics** and experimental **V2 + physics**. See [how to choose a method](SCENARIOS.md#choose-a-search-method) and the [RTX 3050 transfer comparison](../docs/evidence/afterimage-scenario-v2/README.md). All accepted plans must pass full native replay.

Start the local server with `npm start` and use **Import → Try the sweep arm**, or select an MJCF file and its assets. The [native guide](MUJOCO.md) covers articulated models, controls, keyframes, branching, replay checks and [verified examples](../docs/evidence/afterimage-native-mujoco/README.md). The standalone HTML keeps the offline primitive converter.

## Portable worlds

[Open Parcel in the local editor](http://127.0.0.1:4176/#parcel) or drag [Parcel.aiworld](examples/Parcel.aiworld) onto the viewport. Choose **World → World data** to inspect the import and export a portable world. In **V2 Compare**, choose **Open bundled demo** to replay the example, or record a push and choose **Export world + demo**. The example uses synthetic source records.

See the [world format and importer guide](INTERCHANGE.md) for supported files, source coordinates, optional telemetry, native engine requirements and the adapter interface. Video, Unity, Unreal and full robotics integrations remain future work.

## Compare V2 in the editor

[Open the local demo](http://127.0.0.1:4176/#v2) or [start in the editor](http://127.0.0.1:4176/). The demo records a bank shot with hidden drag and predicts a different push. The V2 button is abbreviated on smaller screens.

1. Use **Import** to open a world. Add a ball or mark an object dynamic if you imported fixed scenery. Reset playback before entering **V2 Compare**.
2. Choose a moving object and the demonstration impulse in N·s. **As authored** uses the known scene. **Hidden drag** and **Hidden crosswind** simulate conditions omitted from both forecast inputs.
3. Click **Record 1.5 seconds**. This records the positions of moving bodies in the simulated scene at 12 Hz. Save or open the clip as JSON in the same starting world. Opening checks that the clip replays exactly.
4. Set a different test impulse and click **Compare forecasts**. The green dashed path is the simulated reference, purple is V2 with Rapier and orange is conventional Rapier. Click any label to see the entire corresponding scene at the same instant. Scrub, slow playback or click **Fit paths**. Try more test impulses without repeating inference. **Back to editor** restores the starting scene.

From this directory run `npm ci`, then `npm start`. For V2, install CUDA-enabled PyTorch (tested with 2.6.0+cu124) in the project root's `.venv`. For native MuJoCo, also install [the Python requirements](requirements.txt). The loopback service starts on first use. It checks the weights against the [frozen study arm](../docs/evidence/afterimage-gen2-factorial/d24p0w384r5.json) before inference and never starts training.

The [checkpoint](../artifacts/gen2-live/v2-5m.pt) is bundled. An existing local reproduction at `runs/gen2-live/v2-5m.pt` takes precedence and must pass the same check. The conventional editor runs offline in the self-contained HTML.

See the [live integration report](../docs/evidence/afterimage-gen2-live/README.md) for supported inputs, measurement limits and the GPU test.

The [physics transfer benchmark](pilot/diverse/README.md) crosses unfamiliar world layouts with hidden physical effects. Run `npm run benchmark:diverse` for the reference data, non-learning controls, replay checks and [offline trajectory viewer](test-output/diverse-v1/review.html).

[Delivery v2](pilot/unfamiliar/delivery-v2/README.md) tests two-step plans on ten imported worlds. Run `npm run benchmark:delivery` after the unfamiliar-world setup to generate an interactive replay of matched development goals.

The [unfamiliar-world benchmark](pilot/unfamiliar/README.md) is a separate offline tool for testing imported meshes, moving targets and multi-action plans. It includes a local command for user-supplied collision meshes and an optional GPU profiling script.

After selecting a future, click **Check timestep sensitivity** to compare that launch at 120, 240 and 480 Hz. Check goal changes and position shifts before relying on a close result. [Accuracy measurements and limitations](pilot/unfamiliar/ACCURACY.md) cover the updated solver and the earlier benchmark.

Open **dist/Afterimage.html** in a desktop browser with WebGL 2 and WebAssembly. The built page contains the renderer, physics engine, editor, icons and font. You can copy this single file to another computer. It runs offline without Python, CUDA, a model checkpoint, an account or a server. Chrome or Edge on a laptop or desktop is the initial target.

## Try it

Choose **Pendulum relay** from the scene menu and press **Space**. Reset and turn off **World → Acceleration zone 1 → Enabled** to see what changes. With the zone off, try **Knock over all the dominoes** in the goal box. The search varies the striker's launch velocity and replays the result with the same hinge. See [world systems](WORLD-SYSTEMS.md) to build your own mechanism on imported geometry.

1. Press **Space** to run the starter cascade. Grab the moving ball and release to throw. Pause and scrub along the timeline, then press Play to continue from that moment. Reset restores the starting scene. **Use pose as start** keeps the paused arrangement and clears velocity.
2. Click the scene name to open an empty world or tower. Drag objects from the library onto the grid or other surfaces. Click a shape to stack it at the center of the view.
3. Drop [Slide.afterimage](examples/Slide.afterimage) onto the canvas. Press Play. Reset and move the teal obstacles to try to get the ball to the orange end stop.
4. To start from the original geometry, import [Slide.gltf](examples/Slide.gltf) as a world at meter scale. Drop a ball near the top. Select individual parts to move them or change their body type. Toggle **Show collider** to see what the solver uses.
5. Use **Save world** to download the starting layout as a portable `.afterimage` file. It includes the model files and referenced resources, a copy of any supplied OBJ material library used during import, and your edits. Check the contents before sharing. Playback history and the camera are session-only. Save before closing the page.

## Find an action from an English goal

Click the scene name and choose **Goal search · Find the bumper**, or [open the one-click challenge on the local server](http://127.0.0.1:4176/#goal). The example loads an imported slide, asks the ball to hit the end bumper without touching the first obstacle and searches 512 futures. Click the bumper contact on the timeline to inspect the hit.

For your own world, import it, add a moving object if needed and select it. In edit mode, type into **What should happen?** directly below the 3D view. Press Enter or **Find actions**. **Try an example** fills the box with a scene-specific goal. To review the interpretation and launch settings before running, click **Explore futures** instead. Its left panel has **Try a goal** and **Insert #** for referencing a specific scene item even when several have the same name. The parser recognizes names, many simple aliases, solid colors and numbers such as “the first obstacle”. It has a limited English vocabulary and runs entirely on the device.

| Example | Test applied in the simulator |
|---|---|
| Hit the end bumper without touching obstacle 1 | Direct contact with the bumper and no direct contact with the obstacle over the entire search duration |
| Hit Goal via Relay | The selected object touches the movable Relay before Relay first touches the fixed Goal. A direct hit on Goal fails. Use this as a standalone request. |
| Make the ball hit obstacle 2 then hit the bumper | Launch the named ball. The first contact with obstacle 2 must precede the first contact with the bumper |
| Hit #4 within 2 seconds | First contact at or before 2 s |
| Move Target 2 by at least 20 cm | The target's center ends at least 20 cm from its start. The default movement threshold is 5 cm |
| Knock over at least six dominoes | At least six other dynamic dominoes finish tilted by 60° or more from their starting orientation |
| Finish within 2 m of #4 | Final 3D distance between centers is at most 2 m. “Finish near” uses 1 m |
| Land on Deck | At the end, the deck supports the launch object through an upward contact. “Stop on Deck” also requires a final linear speed of at most 0.1 m/s |
| Travel 5 m and rise 1 m | At least 5 m final horizontal displacement and at least 1 m peak rise above the start |

Use **and** to combine up to six conditions. Use **then** between ordered hits. **Avoid all obstacles** groups objects by their names. Check that the recognized group size matches your intent. For compound models, import the parts separately to reference individual obstacles. For unfamiliar or ambiguous names, try a scene number from **Insert #**. Clear the text to return to manual sampling.

The planner searches for one initial linear velocity for one moving body. It preserves all other initial velocities and settings. By default it searches all headings with speed limits estimated from gravity, target distances and duration. **Set launch limits** lets you constrain the search. The original launch is always evaluated separately and can be outside those bounds.

Half the budget goes to an initial set of aimed, ballistic and broad samples, including the original. Two further rounds perturb promising launches with progressively smaller changes while exploring additional directions. All attempts run in the simulator. A close approach helps guide search but cannot satisfy a collision condition. Successful launches are ordered by lowest initial speed among those found. Inspect the checks and contact times, compare the original, then download the chosen world or **Use launch in editor**. This preserves the full velocity precision even though the interface rounds values.

If no launch succeeds, the closest attempts remain available with unmet conditions marked. Increase the search budget, duration or bounds, or change the layout. A miss does not establish impossibility. The fractions reflect targeted samples, not probabilities. A goal can already hold in the unchanged world, and movement alone cannot establish which object caused it. The planner cannot currently change materials, plan a sequence of timed actions, or evaluate arbitrary prose.

## Compare search methods

[Try a bank shot](http://127.0.0.1:4176/#bank), [a ball-to-ball transfer](http://127.0.0.1:4176/#relay) or [a jump through a narrow opening](http://127.0.0.1:4176/#window). Each demo clears the saved example velocity and searches from rest. Click **Compare original launch** to inspect the baseline. The [scene-aware benchmark](pilot/SCENE.md) covers all three.

[Try adaptive search](http://127.0.0.1:4176/#adaptive) or choose **Adaptive search · Find one** in the scene menu. This opens the imported slide with **Geometry + neural** and a limit of 16 futures. Click **Compare original launch** to see why the initial shot misses.

For your own scene, open **Explore futures** and enter a goal. **Explore all** spends the full budget and lists successful launches by speed. **Find one** stops at the first changed launch that satisfies every rule over the simulation duration. It can return a fast or high-energy shot. The limit includes the original launch, which is checked separately even if it succeeds. A verification replay costs one extra simulation. The elapsed time includes that replay. With no solution, inspect the closest attempt or increase the limit.

**Find one** uses one worker that stays ready for further searches while the explorer is open. It checks proposals in order, then uses the observed misses to refine the search for up to two more rounds. For ranked launches it drops the speed penalty and keeps closely spaced alternatives.

[Open the neural comparison](http://127.0.0.1:4176/#hybrid) or choose **Neural search · Compare paths** from the scene menu. The dashed teal line shows the network's first two seconds of predicted motion. The solid orange trajectory comes from Rapier. Toggle the prediction in the right panel. Mean position error averages the 3D gap at eight corresponding times.

For a goal to hit one fixed target, optionally avoiding one fixed obstacle, select a ball as the launch object. Use a floor, positive gravity, a duration of at least two seconds and no explicit deadline. **Search method** then offers six options.

- **Guided physics** is the original general-purpose search and the default.
- **Geometry + physics** ranks initial launches by ballistic clearance and obstruction.
- **Scene-aware geometry** first tries up to three launches calculated from the relay ball or nearby box colliders. Remaining slots use the geometry ranking.
- **Scene-aware + neural** uses those same first launches and the hybrid ranking below for the remaining slots.
- **Neural + physics** ranks them with a small trained network. Its two-second contact predictions guide the first round, even for longer searches.
- **Geometry + neural** scores the best 16 geometric candidates with the same network and alternates between the two rankings, skipping duplicates.

For a relay, use **Hit Goal via Relay** with a stationary second ball. The physics engine checks both contacts. Contact order alone cannot prove causation in a world with other moving objects. The scene-aware methods use upright fixed boxes (including yaw rotation and imported objects with box colliders) for banks and openings. They approximate motion, skip unsupported geometry and fall back to ordinary ranking when they find no suitable route. The direct and neural rankings still see only the named target and optional obstacle. Rapier simulates the whole layout and determines success. The network ships inside the HTML and runs locally in JavaScript. See the [adaptive search comparison](pilot/ADAPTIVE.md) and [original pilot](pilot/README.md).

## Explore futures

**Quick demo** — Click the scene name and choose **Slide challenge · 512 launches**, or [launch the challenge on the local server](http://127.0.0.1:4176/#slide). This loads the example through the world importer and runs a four-second search. The goal is to hit `End_bumper` while avoiding `Obstacle_1`. It varies horizontal speed from 0 to 10 m/s and vertical speed from 0 to 5 m/s within ±32° of +X. Set **Must hit** to **Any** and **Avoid** to **None** to reveal all 512 paths.

1. Drop [Slide.afterimage](examples/Slide.afterimage) into the editor or open your own world. If all geometry is fixed, add a ball or make an object dynamic. Select that object and click **Explore futures**. If playback has started, reset first or pause and choose **Use pose as start**.
2. Pick **512** futures and **4 s**, then **Run search**. Each launch starts with the same scene, gravity, materials and other objects. Only the launch object's initial linear velocity changes. Heading runs from +X at 0° toward +Z at 90°. Spread extends to both sides of the heading. Vertical speed is independent of horizontal speed.
3. Click a trajectory or a result to replay the entire scene. Orange marks the selected path. Toggle the purple comparison icon to overlay the original path. **Compare original launch** plays the unchanged scene. Scrub the timeline or click a contact time to inspect a bounce. Use **Top 12** or **Selected only** to reduce clutter and the expand icon to frame the paths.
4. Try **Must hit** on one obstacle and **Avoid** on another. These filters check direct contact with the launch object, excluding the built-in floor. In the starter cascade, try **Moved** on a target while avoiding direct contact with it. This finds candidates for indirect effects. A body counts as moved if its center ends at least 5 cm from the start, including motion from gravity or other causes.
5. **Distinct routes** shows a representative of each order of first contacts, then different landing areas. **Most divergent** ranks by the greatest separation from the original path at matching times. Other options rank by bodies moved, objects hit, final horizontal displacement or peak rise. Reranking and filtering reuse completed simulations. Stop a running search to keep just the completed results.
6. Star favorites within the batch. Click the download icon next to a launch to save a portable world with its starting velocity and original assets. **Use launch in editor** changes the object's velocity and supports Undo. Leaving the explorer, changing launch settings or starting another search discards the batch and its stars.

The search uses a reproducible Halton sequence for up to 1,023 variations plus the unchanged launch. The original can lie outside the requested ranges. Results describe the sampled launches over the chosen duration. A zero count cannot rule out a solution, and match counts do not estimate real-world probabilities.

## Controls

| Action | Control |
|---|---|
| Orbit, zoom, pan | Drag empty space, scroll, right drag |
| Move an object horizontally | Drag it with the selection tool |
| Lift or lower an object | Alt + drag, the green Move handle, or the Y position field |
| Select, move, rotate, scale | Q, W, E, R |
| Frame selection or whole scene | F or H |
| Cycle top, front, side and perspective | Click the XYZ axes |
| Toggle grid | G |
| Play or pause, single step, reset | Space, period, Backspace |
| Toss a dynamic object | Drag during play or use Toss upward |
| Duplicate, delete | Ctrl D, Delete |
| Undo, redo, save | Ctrl Z, Ctrl Shift Z, Ctrl S |
| Help | ? |

Use **Inspector** to set position, rotation, dimensions, mass, friction, bounce and initial velocity. Spheres stay round and cylinders and cones keep a circular cross section. The **World** tab controls gravity, floor and title. The coordinate system is Y-up, in meters, kilograms, degrees and seconds. Pause and keep a pose or reset before editing. Pressing Play after scrubbing replaces the later timeline.

## Imports

Use Import or drop the model and its companion files together. Select the primary model if several are present. Companion filenames must be unique. Network requests for textures, buffers and decoders are disabled.

- **Open world** replaces the layout with fixed scenery. Mesh parts can be separated for editing. The initial collider uses the triangles of the imported mesh. **Add object** appends a model with a convex hull. Very thin parts start fixed. A single convex hull fills cavities, so keep a room fixed or split its walls. A box approximation is also available.
- Geometry intake covers GLB, glTF, OBJ with optional MTL, FBX, STL, triangular PLY, Collada DAE and 3MF. For external glTF resources, select the .bin and image files alongside the .gltf. Prefer ordinary uncompressed GLB with embedded textures. Units specify the conversion applied to the loaded coordinates. Inspect dimensions, especially for CAD assets. Fit to scene scales the longest axis to 10 m for a world or 1.6 m for an object.
- Geometry imports bake visible mesh transforms, recenter the group on XZ and place the bottom on the ground or drop point. This preserves relative placement. Hierarchy, animation, rigging, game scripts, native physics and exact shader appearance do not carry over. Point clouds and assets requiring external compression decoders are unsupported. This version caps a mesh import at 128 MiB and one million triangles, and a scene at 1,500 bodies. Practical performance depends on geometry and hardware.
- **MuJoCo XML / MJCF** opens in the native engine on the local server. Offline HTML uses a limited Rapier conversion for simple fixed and free boxes, spheres and cylinders and the [earlier block scene](../docs/evidence/afterimage-world-search/blocks.xml). Use the local server for articulation, includes and native contact dynamics.
- **Afterimage worlds** reopen the saved layout and its assets. Undo can recover the previous layout after opening a file. Avoid importing untrusted or unexpectedly large archives.

## Runtime and development

Three.js renders on WebGL. Rapier runs locally as CPU WebAssembly at a fixed 120 Hz with two substeps per displayed timeline frame. Playback can slow down under load. History retains up to 30 seconds, with a shorter window for large scenes. Scrubbing restores body poses and velocities. Solver contact caches are not part of a rewind snapshot, so a resumed trajectory can diverge slightly.

Future search restores a fresh physics snapshot per launch in up to four local Web Workers. It keeps the launch object's path at 30 Hz, checks contact events at 120 Hz and regenerates all moving objects at 60 Hz for the selected replay. The explorer compares the sampled path, first contacts, goal measurements and a checksum of final poses before enabling export. Start with a short duration and 32 futures for dense scenes. Large meshes, many moving bodies and longer durations increase compute and memory demand. The English interpreter, planner and Rapier simulation run independently of the learned research models.

From the repository root using Node.js 22 or newer, rebuild or start the optional loopback server.

```powershell
npm --prefix sandbox ci
npm --prefix sandbox run build
npm --prefix sandbox start
```

The server binds only to [127.0.0.1:4176](http://127.0.0.1:4176/) and serves the compiled HTML. Set PORT to choose another port. Distribution builds are generated locally under `sandbox/dist`. Third-party license notices are embedded in the build.

For automated checks, install Playwright Chromium once with `npx playwright install chromium` from inside the sandbox directory, then run `npm test` there. Tests check the cascade and rewind, desktop browser interactions, simple fixtures for each intake path, collision with a raised imported surface, round-trip saving, failed-import recovery and absence of HTTP requests from the offline page. Explorer tests compare moving poses with editor playback frame by frame and exercise a 512-launch imported scene, filtering, comparison, starring, export, undo and cancellation.

The goal tests cover the grammar, ambiguous requests, launch bounds, deterministic refinement, contact deadlines, support, tilt, an unreachable goal and reimport of a successful launch. To reproduce the manual comparison on the guided slide, clear the goal and use 512 futures, 4 seconds, horizontal speed 0–17 m/s, heading 0°, spread ±180° and vertical speed −4 to 9 m/s. Choose **Must hit** `End_bumper` and **Avoid** `Obstacle_1`. Both searches allocate one slot to the original. The manual match count includes it, while the guided view reports its result separately.

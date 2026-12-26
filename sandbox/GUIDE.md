# Sandbox guide

How to use the browser editor once it is [running](README.md). For robots and other MuJoCo models, read the [MuJoCo guide](MUJOCO.md) and the [scenario guide](SCENARIOS.md).

[Try it](#try-it) · [Goals in English](#find-an-action-from-an-english-goal) · [Explore futures](#explore-futures) · [Search methods](#compare-search-methods) · [Controls](#controls) · [Imports](#imports) · [Portable worlds](#portable-worlds) · [V2 model](#compare-v2-in-the-editor) · [Runtime](#runtime-and-development)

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
| Hit the target through the doorway | Cross the live doorway opening cleanly in the actor→target direction before first hitting the target |
| Hit the beacon then hit the target through the doorway | A route modifier attached to a `then` hit must be crossed strictly **after** the first hit and strictly **before** the second hit (`beacon < doorway < target`) |
| Hit #4 within 2 seconds | First contact at or before 2 s |
| Move Target 2 by at least 20 cm | The target's center ends at least 20 cm from its start. The default movement threshold is 5 cm |
| Knock over at least six dominoes | At least six other dynamic dominoes finish tilted by 60° or more from their starting orientation |
| Finish within 2 m of #4 | Final 3D distance between centers is at most 2 m. When the target came from an opened or imported model, the distance is from surface to surface. “Finish near” uses 1 m |
| Land on Deck | At the end, the deck supports the launch object through an upward contact. “Stop on Deck” also requires a final linear speed of at most 0.1 m/s |
| Travel 5 m and rise 1 m | At least 5 m final horizontal displacement and at least 1 m peak rise above the start |

Use **and** to combine up to six conditions. Use **then** between ordered hits. **Avoid all obstacles** groups objects by their names. Check that the recognized group size matches your intent. For compound models, import the parts separately to reference individual obstacles. For unfamiliar or ambiguous names, try a scene number from **Insert #**. Clear the text to return to manual sampling.

The planner searches for one initial linear velocity for one moving body. It preserves all other initial velocities and settings. By default it searches all headings with speed limits estimated from gravity, target distances and duration. **Set launch limits** lets you constrain the search. The original launch is always evaluated separately and can be outside those bounds.

Half the budget goes to an initial set of aimed, ballistic and broad samples, including the original. Two further rounds perturb promising launches with progressively smaller changes while exploring additional directions. All attempts run in the simulator. A close approach helps guide search but cannot satisfy a collision condition. Successful launches are ordered by lowest initial speed among those found. Inspect the checks and contact times, compare the original, then download the chosen world or **Use launch in editor**. This preserves the full velocity precision even though the interface rounds values.

If no launch succeeds, the closest attempts remain available with unmet conditions marked. Increase the search budget, duration or bounds, or change the layout. A miss does not establish impossibility. The fractions reflect targeted samples, not probabilities. A goal can already hold in the unchanged world, and movement alone cannot establish which object caused it. The planner cannot currently change materials, plan a sequence of timed actions, or evaluate arbitrary prose.

## Learn from a video

Choose **Learn**, then **Use a video**, or drop a video onto the page. Film it from the side, with the camera as still as you can: something thrown, dropped or bounced, something that rolls or slides down a slope, swings on a string or bobs on a spring, two balls that run into each other on a table or side by side on strings, a ball that rolls down a ramp and out over a table, a ball that falls from plank to plank, or two arms joined end to end. MP4 (H.264) and WebM work in every browser. Nothing is uploaded.

1. Afterimage finds what moves and draws its path. If it follows the wrong thing, click the right one. **Start here** and **End here** cut away a hand that still holds it. For two things, click the first one, choose **Follow a second thing too** and click the other, best in a picture in which they are apart.
2. Say what it is. Something that falls freely needs only one of its width and the slow motion, because falling itself is the ruler. The same goes for swinging: the length of the string comes out of how fast it swings. On a surface, a table or a spring it needs both.
3. **Learn from this** first learns from the first half and predicts the rest, and tells you how far off it was. Then it learns from the whole film.
4. Under **What if**, change the slope, the speed, the bounce, what is inside, the length of the string, the weight or the planet, or let the string break. The blue path is what would happen.
5. **Make it get somewhere** asks the other way round. Click a place in the picture, and it works out how to throw, when the string has to break, or how fast the first ball has to be so that the second stops there.
6. **Open it as a world** puts the thing and its floor or ramp into the editor.

For two arms joined end to end, choose **The last of two arms** under *Where is it?* and click the middle of that arm in a picture where all of it can be seen. It has to have a colour of its own. The first arm does not have to be clicked: its length and its joints follow from how the last one moves. Arms like these soon depend on the smallest differences, so it also says for how long it can be right. After that its arms are drawn dashed.

### Tell a ball where to stop

You need a ball, something to make a ramp from (a book, a strip of card, a toy track) and a level table with half a metre of room.

1. Put the phone on something steady, at the height of the table and to the side of it. The top of the ramp and the place where the ball stops should both be in the picture. Measure how wide the ball is.
2. Film, let the ball go **near the top of the ramp** without a push, and keep filming until it has stopped. A finger in the picture does no harm.
3. Open the film, type in the width, and choose **Learn from this**. *Where is it?* should say **Down a ramp, then level**.
4. Choose **Make it stop somewhere** and click a place on the table. It says how far up the ramp to let the ball go, draws the place, and marks how far around the spot it may stop.
5. **Keep this prediction** saves it with the time and a fingerprint, so that nobody can say it was made afterwards. Then do it for real, film it from the same place, and choose **Open the film of the real try**. It compares both films, says where the ball was let go and where it stopped, and whether the prediction held.

**Into a cup.** If the ball rolls off the end of the table, the same button reads **Make it fall into a cup**. Click where the opening of the cup is, or will be, somewhere on the floor beyond the edge. A fall is a ruler of its own, so here you need not measure the ball. The table, the ramp and the place where the ball comes down all have to be in the picture. This is far more exact than stopping on a table, because it does not depend on how rough the table is.

It knows only the part of the ramp that the ball has rolled over. If you ask for a place that needs a higher start, it says so. On a cloth or a carpet balls stop sooner and more evenly than on glass.

### Move a plank

Film a ball that is let go on a plank, falls onto the next, bounces and ends on a table. Books, rulers and strips of card will do. Film from the side, at about the height of the planks, with the ball in the picture until it lies still. *Where is it?* should say **Over planks and a table**. Type in how wide the ball is, say whether it is solid or hollow if you know, and choose **Learn from this**. It draws the planks it has found over the film.

- **Drag a plank**, or one of its ends, and the blue path shows where the ball would go. The sentence above the sliders says which planks it would touch or miss and where it would come to rest.
- **Drag the ball** along the first plank to let it go somewhere else, or use the slider.
- **Add a plank**, then click an empty place for a new one. If there is a plank in the picture that the ball never touched, click that one: Afterimage cannot know about it otherwise. If the ball left the picture before it reached the table, click the table too, at the place where the ball would land. How the ball bounces off a plank it never touched is taken from the others.
- **Let it go so that it gets somewhere** looks for the place on the first plank from which the ball stops at, or passes, the spot you click.

The path is solid for as long as Afterimage is sure of it and dashed after that. Small differences grow with every bounce, and past everything the ball touched in the film it knows nothing. In [the test](benchmark/course/README.md) it was meant to be right nine times out of ten where the line is solid.

A film from a hand is held still first, but stand in one place and do not follow the thing with the camera. It cannot follow more than two things, or read a film taken from above unless two things meet on something level, and something very fast needs at least ten pictures. A weight can only be compared with that of the other thing: a film alone does not give kilograms. [What was measured, and what fails](benchmark/film/README.md).

## Learn what is different here

**Learn** also works without a film. Throw something for real, or in another simulator, and open the measured path as a recording:

```json
{ "format": "afterimage-recording", "version": 1,
  "launch": { "body": "Ball", "vel": [3, 2, 0] },
  "times": [0.033, 0.067, 0.1, 0.133, 0.167, 0.2],
  "tracks": { "Ball": [[0.1, 0.16, 0], [0.2, 0.22, 0], [0.3, 0.26, 0], [0.4, 0.3, 0], [0.5, 0.33, 0], null] } }
```

Positions are in metres, at the middle of the thing, with y up. A body is named by its name or id. `null` marks a moment when it was not seen. **Hide something** makes a mystery for practice.

## GPU previews

This is experimental and needs the local server, Windows, an NVIDIA GPU and CUDA-enabled PyTorch in the project's `.venv`. Without them the editor uses guided physics and says so.

Type a goal, choose **GPU preview · experimental** under **Search method** and pick how many **Rapier checks** to allow. The GPU tries about 4,600 approximate launches. Dashed grey paths are previews that nothing has checked. Rapier then runs the most promising ones, and only those appear as results. The status line shows how many promising previews Rapier confirmed. For a selected launch, the dashed teal line is its preview and the panel gives the average gap to Rapier.

Previews support moving balls among fixed meshes, boxes and ramps. They help most when few launches work. **Find one** also runs guided physics from the start, so easy goals do not wait for the GPU. See the [measurements and limits](../docs/evidence/afterimage-launch-preview/README.md).

## Explore futures

**Quick demo** — Click the scene name and choose **Slide challenge · 512 launches**, or [launch the challenge on the local server](http://127.0.0.1:4176/#slide). This loads the example through the world importer and runs a four-second search. The goal is to hit `End_bumper` while avoiding `Obstacle_1`. It varies horizontal speed from 0 to 10 m/s and vertical speed from 0 to 5 m/s within ±32° of +X. Set **Must hit** to **Any** and **Avoid** to **None** to reveal all 512 paths.

1. Drop [Slide.afterimage](examples/Slide.afterimage) into the editor or open your own world. If all geometry is fixed, add a ball or make an object dynamic. Select that object and click **Explore futures**. If playback has started, reset first or pause and choose **Use pose as start**.
2. Pick **512** futures and **4 s**, then **Run search**. Each launch starts with the same scene, gravity, materials and other objects. Only the launch object's initial linear velocity changes. Heading runs from +X at 0° toward +Z at 90°. Spread extends to both sides of the heading. Vertical speed is independent of horizontal speed.
3. Click a trajectory or a result to replay the entire scene. Orange marks the selected path. Toggle the purple comparison icon to overlay the original path. **Compare original launch** plays the unchanged scene. Scrub the timeline or click a contact time to inspect a bounce. Use **Top 12** or **Selected only** to reduce clutter and the expand icon to frame the paths.
4. Try **Must hit** on one obstacle and **Avoid** on another. These filters check direct contact with the launch object, excluding the built-in floor. In the starter cascade, try **Moved** on a target while avoiding direct contact with it. This finds candidates for indirect effects. A body counts as moved if its center ends at least 5 cm from the start, including motion from gravity or other causes.
5. **Distinct routes** shows a representative of each order of first contacts, then different landing areas. **Most divergent** ranks by the greatest separation from the original path at matching times. Other options rank by bodies moved, objects hit, final horizontal displacement or peak rise. Reranking and filtering reuse completed simulations. Stop a running search to keep just the completed results.
6. Star favorites within the batch. Click the download icon next to a launch to save a portable world with its starting velocity and original assets. **Use launch in editor** changes the object's velocity and supports Undo. Leaving the explorer, changing launch settings or starting another search discards the batch and its stars.

The search uses a reproducible Halton sequence for up to 1,023 variations plus the unchanged launch. The original can lie outside the requested ranges. Results describe the sampled launches over the chosen duration. A zero count cannot rule out a solution, and match counts do not estimate real-world probabilities.

After selecting a future, click **Check timestep sensitivity** to compare that launch at 120, 240 and 480 Hz. Check goal changes and position shifts before relying on a close result. [Accuracy measurements and limitations](pilot/unfamiliar/ACCURACY.md) cover the updated solver and the earlier benchmark.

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

- **Open world** with **Work out what can move** ticked reads the scene into separate things. Names decide first. A scene in one unnamed mesh is taken apart by shape. Things that touch side by side, such as a table and its legs, stay one thing. Whatever would fall, tip or burst apart at the start is held still, and the summary says why. Things modelled a little inside what they stand on are lifted onto it first. At most 80 things can move at once.
- Balls in an opened scene slow down as they roll. A push of 1 m/s rolls about 1.3 m, like a tennis ball on carpet. This is a guess too: select the ball and change **Rolling drag**, where 0.08 is the nearly free rolling of built scenes.
- The summary suggests goals. **Correct my guesses** sets the real longest side of one thing, any weight, and what can move. To see the summary again, choose **World → Review the guesses**.
- Units are guessed from the usual size of things with known names, such as "chair" or "mug", or else from the overall size. A glTF file is in metres by definition and is only overruled when it is far off. An unnamed STL or OBJ cannot say its unit, so check one size.
- Untick **Work out what can move** to open the model as fixed scenery in one piece or by mesh, as before.
- **Add object** appends a model that keeps its real shape. Very thin parts start fixed. A box approximation is also available.
- Geometry intake covers GLB, glTF, OBJ with optional MTL, FBX, STL, triangular PLY, Collada DAE and 3MF. For external glTF resources, select the .bin and image files alongside the .gltf. Draco and Meshopt compression are supported. KTX2 textures are not. Units specify the conversion applied to the loaded coordinates. Inspect dimensions, especially for CAD assets. Fit to scene scales the longest axis to 10 m for a world or 1.6 m for an object.
- Geometry imports bake visible mesh transforms, recenter the group on XZ and place the bottom on the ground or drop point. This preserves relative placement. Hierarchy, animation, rigging, game scripts, native physics and exact shader appearance do not carry over. Point clouds are unsupported. This version caps a mesh import at 128 MiB and one million triangles, or four million when it is read into things, and a scene at 1,500 bodies. Practical performance depends on geometry and hardware.
- **MuJoCo XML / MJCF** opens in the native engine on the local server. Offline HTML uses a limited Rapier conversion for simple fixed and free boxes, spheres and cylinders and the [earlier block scene](../docs/evidence/afterimage-world-search/blocks.xml). Use the local server for articulation, includes and native contact dynamics.
- **Afterimage worlds** reopen the saved layout and its assets. Undo can recover the previous layout after opening a file. Avoid importing untrusted or unexpectedly large archives.

## Portable worlds

[Open Parcel in the local editor](http://127.0.0.1:4176/#parcel) or drag [Parcel.aiworld](examples/Parcel.aiworld) onto the viewport. Choose **World → World data** to inspect the import and export a portable world. In **V2 Compare**, choose **Open bundled demo** to replay the example, or record a push and choose **Export world + demo**. The example uses synthetic source records.

See the [world format and importer guide](INTERCHANGE.md) for supported files, source coordinates, optional telemetry, native engine requirements and the adapter interface. Unity, Unreal and full robotics integrations remain future work.

## Compare V2 in the editor

[Open the local demo](http://127.0.0.1:4176/#v2) or [start in the editor](http://127.0.0.1:4176/). The demo records a bank shot with hidden drag and predicts a different push. The V2 button is abbreviated on smaller screens.

1. Use **Import** to open a world. Add a ball or mark an object dynamic if you imported fixed scenery. Reset playback before entering **V2 Compare**.
2. Choose a moving object and the demonstration impulse in N·s. **As authored** uses the known scene. **Hidden drag** and **Hidden crosswind** simulate conditions omitted from both forecast inputs.
3. Click **Record 1.5 seconds**. This records the positions of moving bodies in the simulated scene at 12 Hz. Save or open the clip as JSON in the same starting world. Opening checks that the clip replays exactly.
4. Set a different test impulse and click **Compare forecasts**. The green dashed path is the simulated reference, purple is V2 with Rapier and orange is conventional Rapier. Click any label to see the entire corresponding scene at the same instant. Scrub, slow playback or click **Fit paths**. Try more test impulses without repeating inference. **Back to editor** restores the starting scene.

V2 needs an NVIDIA GPU, the full repository and PyTorch with CUDA (tested with 2.6.0+cu124). In a sandbox-only clone run `git sparse-checkout disable` first. After the [MuJoCo setup](README.md#set-up-mujoco), run this from the repository root. On Linux use `.venv/bin/python`.

```powershell
.\.venv\Scripts\python.exe -m pip install "torch==2.6.0+cu124" --index-url https://download.pytorch.org/whl/cu124
```

The loopback service starts on first use. It checks the weights against the [frozen study arm](../docs/evidence/afterimage-gen2-factorial/d24p0w384r5.json) before inference and never starts training.

The [checkpoint](../artifacts/gen2-live/v2-5m.pt) is bundled. An existing local reproduction at `runs/gen2-live/v2-5m.pt` takes precedence and must pass the same check. The conventional editor runs offline in the self-contained HTML.

See the [live integration report](../docs/evidence/afterimage-gen2-live/README.md) for supported inputs, measurement limits and the GPU test.

## Runtime and development

Three.js renders on WebGL. Rapier runs locally as CPU WebAssembly at a fixed 120 Hz with two substeps per displayed timeline frame. Playback can slow down under load. History retains up to 30 seconds, with a shorter window for large scenes. Scrubbing restores body poses and velocities. Solver contact caches are not part of a rewind snapshot, so a resumed trajectory can diverge slightly.

Future search restores a fresh physics snapshot per launch in up to four local Web Workers. It keeps the launch object's path at 30 Hz, checks contact events at 120 Hz and regenerates all moving objects at 60 Hz for the selected replay. The explorer compares the sampled path, first contacts, goal measurements and a checksum of final poses before enabling export. Start with a short duration and 32 futures for dense scenes. Large meshes, many moving bodies and longer durations increase compute and memory demand. The English interpreter, planner and Rapier simulation run independently of the learned research models.

[Setup](README.md#run-it) covers installing and starting the local server. `npm --prefix sandbox run build` rebuilds the page without starting it. The server binds only to [127.0.0.1:4176](http://127.0.0.1:4176/) and serves the compiled HTML. Set PORT to choose another port. Distribution builds are generated locally under `sandbox/dist`. Third-party license notices are embedded in the build.

For automated checks, install Playwright Chromium once with `npx playwright install chromium` from inside the sandbox directory, then run `npm test` there. Tests check the cascade and rewind, desktop browser interactions, simple fixtures for each intake path, collision with a raised imported surface, round-trip saving, failed-import recovery and absence of HTTP requests from the offline page. Explorer tests compare moving poses with editor playback frame by frame and exercise a 512-launch imported scene, filtering, comparison, starring, export, undo and cancellation.

The goal tests cover the grammar, ambiguous requests, launch bounds, deterministic refinement, contact deadlines, support, tilt, an unreachable goal and reimport of a successful launch. To reproduce the manual comparison on the guided slide, clear the goal and use 512 futures, 4 seconds, horizontal speed 0–17 m/s, heading 0°, spread ±180° and vertical speed −4 to 9 m/s. Choose **Must hit** `End_bumper` and **Avoid** `Obstacle_1`. Both searches allocate one slot to the original. The manual match count includes it, while the guided view reports its result separately.

## AI-assistant scene workflow & local model evaluation notes

To author custom 3D scenes in `afterimage-scene` v1, type a description in **Build a world**, click **Copy the request for your assistant**, and paste the assistant's reply (including fenced code blocks, surrounding prose, or `{"refused": true, "reason": "..."}`) back into the box. Your original sentence remains visible above the JSON, and Afterimage checks coverage (every requested noun, exclusion, undeclared extra part, and verbatim goal) plus collision preflight and a 2-second settle test before enabling automatic search. Any mismatch or compiler/settle error can be copied via **Copy repair prompt**.

`createLocalModelWriter` in `src/scene-writers.js` is retained as an **experimental hidden adapter** (not exposed in the UI). Independent CPU Q4_K_M tests (thinking off, 1 repair round) showed small local models are not yet reliable enough to ship as the default scene writer:

| Test (CPU Q4_K_M, thinking off) | Result |
|---|---|
| `Qwen3.5-2B`, two-step writer, 6 prompts | 0 built correctly (every object placed at `[0, 0, 0]`; 2 hit 5 min timeout) |
| `Qwen3.5-4B`, two-step writer, 1 prompt | 0 built correctly (ball left floating) |
| `Qwen3.5-2B` naming only objects/relations + code layout, 76 prompts | 19 passed automated checker (~7 of 19 genuinely right by hand) |
| Same layout-assisted method on those 19 prompts (`2B` vs `4B`) | 15 (`2B`) and 10 (`4B`; 4B often labeled hoops, goals, staircases as "other") |

Thinking mode and larger models were not tested.

# Native MuJoCo in Afterimage

[Open the sweep arm on the default port](http://127.0.0.1:4176/#mujoco) · [MJCF](examples/Sorter.xml) · [Saved run](examples/Sweep.aiworld) · [Verification](../docs/evidence/afterimage-native-mujoco/README.md)

[Install the Python packages](README.md#set-up-mujoco) first, then run `npm start` in `sandbox`. The tested versions are MuJoCo 3.17.0 and Gymnasium 1.4.0. Only the tests and benchmarks need Gymnasium. Set PORT to choose another port. If another server was started before this integration, use the new server's URL. A built standalone HTML file can still convert the limited primitive MJCF subset to Rapier offline.

## Import and control

1. In the served editor, choose **Import → Try the sweep arm**. For your own MJCF, choose **Choose files** and include the root XML, other XML files and assets together. **Choose model folder** preserves paths. Select the main XML if the package contains includes. Use a folder containing only the trusted model and its dependencies.
2. Choose a keyframe or the default state. The model's original timestep, integrator, actuators, joint limits and contact settings remain in effect. Reset clears the timeline and restores that state. The control panel keeps your current commands.
3. Select **Actuator controls** to set native ctrl values, including targets for MJCF position and velocity servos. **Joint PD + direct** computes feedback at every solver tick for hinge and slide motors with fixed gain, scalar joint transmission, no activation dynamics and no bias. Other channels retain native ctrl semantics. PD uses (Kp × position error − Kd × joint speed) divided by gear and actuator gain. The bridge clips commands to declared ctrlrange when limited. Radians and metres are used for joint targets. Gains are shared, without gravity compensation beyond what the model specifies. Defaults are for the example and may be unsuitable for another robot.
4. Use **Step** for one solver tick, or **Simulate from here** for a finite run followed by playback. Orbit, zoom, select a body to frame or choose a geometry group. **Space** plays or pauses. Drag the timeline, change commands and simulate again to replace the remainder of the timeline. The branch uses full native integration state at the cursor, including actuator activation, time and solver warm starts. Previously generated motion is played back without executing new controls.
5. **Save .aiworld** embeds the referenced XML and assets, selected start key, actual applied actuator inputs for every tick, end state, body hierarchy and current control mode, gains and targets. Open the file on the local server to replay and compare terminal joint coordinates, velocities and activations. Replay uses the command history. Pending edits to the sequence text are not saved. **Back to editor** or **Escape** closes the session and restores the previous Rapier world.

### Search from a prompt

Use the [scenario prompt](SCENARIOS.md) under the viewport to find actuator commands from the current state. Review the interpretation, choose the duration, trial budget and number of stages, then click **Find actions**. A successful search replays the controls and checks each requested condition before updating the timeline. Saved scenarios recheck the prompt when reopened.

### Command sequence

Expand **Command sequence**. Each row replaces the whole command vector from the specified zero-based solver tick relative to the cursor. Ticks must increase and fall within this run. The slider values apply before the first row. Values follow actuator order and the selected controller mode. **Step** only reads the current sliders.

For the demo, reset to Ready, keep PD enabled and run 2.4 seconds. Try this return sweep after the initial command.

```json
[
  {"tick": 540, "values": [0.25, 0, 0, 0.012]},
  {"tick": 800, "values": [-0.5, 0, 0, 0.012]}
]
```

## Integration boundary

The [registry](src/importers.js) creates a package requiring `mujoco.native`. The [bridge](mujoco-server.mjs) accepts same-origin requests on loopback. A dedicated Python worker compiles the selected files in memory, runs native CPU physics and returns sampled world poses, joint states, actuator force, sensor data and contact counts. The [renderer](src/mujoco-view.js) applies body poses and local geom transforms under a single Z-up to Y-up rotation. Geometry uses solid colors. Texture appearance, tendons, lights and sensor sites are not rendered as in the official viewer. Physics still uses the compiled model. Native mode uses its own action search and runs separately from V2 and the Rapier layout editor.

Open trusted MJCF only. The worker is a local process, not a security sandbox. Source paths must resolve inside the selection. Absolute paths, parent traversal, plugins, external callbacks, attach/model references, skin and flex are excluded. Includes and asset directories are resolved into an in-memory file map. Application code, arbitrary robot policies, proprietary controller binaries and ROS transport are outside this interface. Explicit command sequences and the built-in feedback controller are available.

The local viewer limits inputs to 512 files and 64 MiB, and supports up to 1,024 bodies, 5,000 geoms, 512 actuators and 3,000 velocity coordinates, subject to geometry and response-size budgets. Timelines are bounded to 30,000 solver steps and 2,401 sampled frames with additional memory limits for large models. Sessions expire after 30 minutes idle. Keep a saved file to resume later. An operation has a 60-second timeout. Save fidelity across different MuJoCo versions and platforms is not guaranteed.

Run `npm run test:mujoco` from the sandbox to test the live local browser workflow. From the root of a full clone run `.\.venv\Scripts\python.exe -B sandbox/mujoco_native/verify.py` (`.venv/bin/python` on macOS and Linux) for the independent numerical comparison. Neither command trains a model.

# World systems

[Open it on the local server](http://127.0.0.1:4176/#pendulum) or choose **Pendulum relay** from the scene menu. Press Space and watch the orange striker accelerate through the teal zone. The striker hits the blue paddle, which swings around its axle and tips the row. Reset, uncheck **Enabled** under **World → Acceleration zone 1**, then press Space again.

To search for a launch with the zone disabled, reset, select the striker and enter **Knock over all the dominoes**. The search varies the initial velocity of the selected body. **Check timestep sensitivity** compares that same action across three integration rates. Export a chosen future to save its starting world and launch.

## Build a mechanism

1. Open a model as fixed scenery or add a movable mesh. Place a dynamic object where it should start. Select **World → Connect bodies**.
2. Choose a moving body and a second object. A hinge permits rotation around a shared axis. A free pivot allows rotation in any direction. The pivot can sit at the center, top or bottom of the first body along its local Y axis. The second anchor is computed at the same world point. The connected pair ignores mutual collisions and can still hit other bodies.
3. To make a body pursue another, choose **Follow position**. Pick the world axis and an acceleration limit. Gravity, contacts and friction still act on the follower. A low limit can prevent it from reaching the target.
4. Select **Acceleration zone** to add a box centered on the selection. Edit its position, size and acceleration in world coordinates. Overlapping zones add together. Edit initial spin in **Inspector → Launch**.
5. Remove a connection in **World** before repositioning one side independently. Playback and search reject separated anchors or incompatible axes. Deleting a body removes dependent connections. Undo restores them. Duplicating a body copies its properties independently of the original connections.

## Saved world contract

Ordinary layouts still use the v1 JSON envelope. Files with spin or systems use `afterimage: 2`, with the same embedded asset sources and references. Older readers reject this version. Body IDs are stable inside the scene. Asset keys may change on import. Geometry import alone cannot recover authored joints, animation or scripts from external files.

The scene keeps gravity, ground, items, material parameters and asset references. Positions and sizes use meters, masses use kilograms, and Y is up. Body rotations are XYZ Euler angles in degrees. Linear velocity is in m/s. Optional `spin` is a world angular velocity vector in rad/s. Each body's friction and bounce remain inline.

Optional `scene.systems` contains three arrays. System IDs are unique across them. Each vector has three components.

| Array | Entry | Runtime meaning |
| --- | --- | --- |
| joints | id, type, a, b, anchorA, anchorB, axis for hinges | Body IDs a and b. Local anchors in meters. A hinge uses the same unit axis in each local frame. A spherical joint uses only the anchors. |
| fields | id, type acceleration, enabled, center, size, acceleration | Axis-aligned full dimensions and a uniform acceleration in m/s². Membership uses each body's origin at the start of the tick. |
| agents | id, type follow, body, target, axis, limit | One feedback controller per follower. Axis 0, 1 or 2 selects X, Y or Z. Acceleration is 16 times position error minus 8 times follower velocity, clamped to ±limit in m/s². |

The application validates these records in [systems.js](src/systems.js) and [document.js](src/document.js). At startup [runtime.js](src/runtime.js) creates Rapier constraints and applies spin. The snapshot carries those constraints. Live playback and [future search](src/branches.js) sample the same controllers and fields before each physics tick. An impulse equals body mass times acceleration times the tick duration. The existing learned ball-shot forecast is disabled for extended worlds.

## Evidence and scope

Run `npm test` in this directory. [Simulation tests](systems.test.mjs) compare every moving pose at 60 Hz against worker replay and check the anchor throughout the relay. [Browser tests](mechanisms.test.mjs) exercise the offline UI, an imported OBJ, controls, save and reload, undo, worker search and future export.

The four-second relay is a tuned regression fixture. The first layout left one domino upright at 480 Hz. Moving the row 32 cm farther from the paddle produced eight final tilts of at least 60° at 120, 240 and 480 Hz, versus zero when the field was disabled. The browser measured a maximum striker path difference of 2.7 cm and a maximum final body position difference of 28.5 cm across those comparisons. Matching the goal does not guarantee precise final placement.

In a separate offline browser run with the zone disabled, the prompt above searched 256 futures in 6.37 seconds on four workers. The selected velocity was approximately (3.48, 3.36, 0.40) m/s. Its replay met the goal at all three rates with a maximum striker path shift of 4.8 cm and a maximum final body position shift of 6.5 cm. The displayed velocity is rounded. Use the exported future to preserve full precision. This is a single local timing.

This version supports rigid bodies, up to 32 box zones, 1,500 joints and 1,500 controllers per scene, with a 1,500-body limit. These are validation limits. Practical throughput depends on the scene and device. The solver runs locally in CPU WebAssembly. Fields are prescribed accelerations, and followers are fixed control laws. Fluid flow, deformation, fracture and learned agent behavior remain outside this implementation. There is no evidence here about learned transfer to new physics or GPU throughput.

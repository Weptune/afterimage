# V2 comparison in the Afterimage sandbox

[Try the bank shot](http://127.0.0.1:4176/#v2) · [Editor instructions](../../../sandbox/GUIDE.md#compare-v2-in-the-editor) · [Measured runs](measured.json) · [Browser test](../../../sandbox/v2.test.mjs)

![Bank shot with three synchronized branches](demo.png)

## Local inference

The browser records a known impulse and 18 position samples for each moving body. It replays that impulse under nominal conditions. The [CUDA service](../../../afterimage_wm/gen2_live/service.py) receives the nominal scene features, demonstration command and these two tracks. Hidden drag or wind settings, the future test action and the reference outcome stay out of the model input.

V2 combines a ballistic prior with learned corrections to gravity, materials, mass, acceleration and torque. The [browser](../../../sandbox/src/v2.js) applies its output each physics tick. Rapier integrates at 120 Hz on the CPU, with the editor's original colliders, joints and controllers. The comparison shows V2 directly, without the study's analytic fallback selector. A separate conventional simulation uses known scene settings. A third reference simulation includes the recorded conditions. All start from the same scene with the same test push. Changing the test push reuses the inferred program.

The [checkpoint reproduction](../../../afterimage_wm/gen2_live/checkpoint.py) reran the 5.24M model on 24 laws, 24,000 clips and seed 3181. The retained checkpoint in `runs/gen2-live/v2-5m.pt` matches the [original weight hash](../afterimage-gen2-factorial/d24p0w384r5.json).

## Browser verification on the RTX 3050 Laptop GPU

Run `npm run test:v2` in the sandbox folder. Chromium used software WebGL and real GPU inference. The test checks clip download and reopening, playback, scrubbing, program reuse, original scene restoration, and toolbar layout at ten widths. The ordinary sandbox regression suite also passed.

| Scene | Recorded condition | V2 endpoint error | Conventional endpoint error |
|---|---|---:|---:|
| Imported OBJ deck and ball | Hidden crosswind | 0.280 m | 1.985 m |
| Bank shot | Hidden drag | 0.744 m | 6.908 m |
| Bank shot | As authored | 0.612 m | 0 m |
| Slide | As authored | 0.250 m | 0 m |
| Relay | As authored | 5.169 m | 0 m |
| Window | As authored | 1.032 m | 0 m |
| Pendulum | As authored | 0.276 m | 0 m |

The first prediction took 252 ms after loading the weights. Seven subsequent predictions took 5.9–18.3 ms. The largest PyTorch peak allocation was 31.3 MiB. These numbers exclude driver overhead, WebGL, HTTP, loading and simulation. The synthetic examples check integration. In fully specified scenes, conventional physics should match the simulated reference exactly. Learned corrections can introduce large errors.

![Imported deck with crosswind](compare.png)

## Current limits

- A clip records a controlled impulse inside the sandbox. Video, external sensor data and freehand dragging are outside this version. Imported meshes supply geometry without custom scripts.
- The comparison supports 160 nodes including bodies, fields and the floor. V2 uses a local floor patch and at most 512 surface samples with mesh transforms applied. Dominoes and ramps use box features and cones use cylinder features. Rapier keeps the actual collision shapes. V2 accepts one joint per body pair.
- The panel compares individual pushes. The original future search and its separate shot scorer are unchanged.

# Afterimage sandbox

**[Workspace](WORKSPACE.md)** lets you test a shot, update 128 forecasts with the bundled v6 model and check the next choice in Rapier. For standalone offline examples see [Blindside](blindside/) and [Retry](retry/).

**[Warehouse lab](WAREHOUSE.md)** lets you test a delivery, fit a conveyor from a recorded track, and compare revised routes in 3D. Open Labs → Warehouse with the local Python bridge running.

Open a 3D scene in your browser and type what should happen. The sandbox simulates different actions until it finds one that does it, then replays that one from the start and checks every condition again before calling it solved. It all runs on your own computer.

![A robot arm is asked to knock over the orange parcel without touching the blue one, and does it](media/goal-search.gif)

*Recorded from the MuJoCo example below. The first attempt holds the arm still and fails. The second one works. Typing and waiting are trimmed.*

There are two physics engines, and you can start with only the first.

| | Browser editor | MuJoCo |
| --- | --- | --- |
| Good for | Balls, blocks, dominoes and imported 3D files | Robot arms, walkers and other MJCF models with motors |
| The search changes | The launch velocity of one object | Motor commands over time |
| You need | Node.js 22 or newer | The same, plus Python 3.10, 3.11 or 3.12 |

## Run it

You need [Git](https://git-scm.com/) and [Node.js](https://nodejs.org/) 22 or newer. No GPU, account or Python is needed for this part.

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/Weptune/afterimage.git
cd afterimage
git sparse-checkout set sandbox
npm --prefix sandbox ci
npm --prefix sandbox start
```

Open <http://127.0.0.1:4176/>. Leave the terminal running while you use it.

This downloads the sandbox and its npm dependencies. The full repository is around 1 GB because it includes the experiment data. If you want the rest later, run `git sparse-checkout disable`.

`npm start` also builds `sandbox/dist/Afterimage.html`. That one file is the whole browser editor. It works offline, without the server, and you can copy it to another computer.

## Build a world from a prompt

Open <http://127.0.0.1:4176/#build>, open `sandbox/dist/Build-a-world.html` offline, or click **Describe a world** above the object library. To build custom scenes with ChatGPT, Claude, or Gemini while Afterimage checks every claim and verifies replays at 120/240/480 Hz, see [BUILD_WITH_AI.md](BUILD_WITH_AI.md). Try typing this into the builder.

> A heavy blue ball, a red ball 2 m away and a yellow target 3 m ahead. Hit the target via the red ball.

Drag the preview to inspect it. Read the checks underneath. For this goal the blue ball has to hit the red ball, the red ball has to hit the target afterward, and a direct hit by the blue ball disqualifies the launch.

**Find a way** tries 255 launch velocities alongside the original stationary scene. The count shows how many alternatives met the goal at 120 Hz. The explorer replays the selected launch and checks its outcome against the simulation. Click another result to replay it, scrub the timeline, or switch to **Unmet goals** to see misses.

In a generated world, **Explore all** also checks the first solution at 240 and 480 Hz. If the goal changes, it tries the next launch in speed order, up to five solutions total. These extra replays are separate from the search count and time. The nominal ranking stays visible. Check the selected result for any timestep warnings. You can run **Check timestep sensitivity** on other launches. Agreement on the goal can still hide different contacts or positions, and replay agreement alone cannot establish accuracy in the real world.

**Open in editor** lets you move and resize the objects before searching. Both choices start a new scene. Go back to the editor and use Undo to recover the previous one. Save a world or a launch to retain its geometry, original builder prompt and current goal. Reopening loads the saved state. Building again from the original text regenerates the layout and discards later manual edits unless you undo.

### Prompt vocabulary

Use one sentence for the scene and an optional second sentence for the goal. With no second sentence the builder suggests a goal and displays its checks. Six examples are included. They use the same local parser and physics search as your text.

| Property | Examples and defaults |
| --- | --- |
| Objects | Balls, boxes, cylinders, cones and dominoes move. Walls, targets and ramps start fixed. Use `fixed` or `dynamic` to override. |
| Appearance and physics | `a large blue ball`, `a 2 kg red ball`, `a 1.5 m tall wall`, `a bouncy ball`, `a slippery box`. Heavy is 5 kg and light is 0.25 kg. |
| Layout | List objects in order along +X, separated by commas or “and”. `a target 4 m ahead offset 1 m right` is measured from the preceding object’s centre in the ground plane. Right adds to Z. `a ball and a target 8 m apart with a wall between them` puts the wall halfway. |
| Groups | `a row of 8 dominoes spaced 55 cm apart`, `a stack of four cubes`. Spacing is centre to centre. Up to 40 objects per row, 12 per stack and 64 total. |
| Gravity | Earth by default. End the scene with `in moon gravity`, `in Mars gravity` or `with gravity 5` (m/s²). |
| Goal | `Hit the target without touching the wall.` or `Knock over all the dominoes.` The first movable object launches by default. To choose another, try `Shoot the red ball at the target.` |

## Set up MuJoCo

Do this in a second terminal, from the `afterimage` folder. The virtual environment has to be called `.venv` and sit in that folder, because the server looks for it there.

**Windows (PowerShell)**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r sandbox\requirements.txt
```

If you have a different version, use `py -3.10` or `py -3.11`.

**macOS and Linux**

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r sandbox/requirements.txt
```

If you already made `.venv` with `scripts/setup.ps1`, skip the first line and only run the install.

To check that it works:

1. Open <http://127.0.0.1:4176/#mujoco>. A robot arm and three parcels should appear. The server doesn't need a restart.
2. The prompt already says **Knock over the orange parcel without touching the blue parcel**. Press **Find actions**.
3. Within a second or two it should say **Goal verified** and play the motion.

For your own model, choose **Import** and pick the MJCF file with its assets, or the whole model folder. Only open files you trust. The [MuJoCo guide](MUJOCO.md) covers the controls and the [scenario guide](SCENARIOS.md) lists the prompts it understands.

I develop this on Windows with Python 3.10. These steps were also checked on Linux with Python 3.10, 3.11 and 3.12. macOS hasn't been tested, and MuJoCo 3.17 only has packages for Apple silicon Macs.

## Audit a frozen agent

Use the local server after [setting up MuJoCo](#set-up-mujoco). The [bundled SAC actor](examples/half_cheetah_sac/README.md) runs in NumPy with its fixed weights. No GPU, PyTorch or training is needed for this example.

1. Open the [editor](http://127.0.0.1:4176/), choose **Import**, then **Try HalfCheetah + SAC agent**.
2. Select **Simulate from here** to record the baseline. The goal is to move the torso at least 8 metres along +X in 2.5 seconds.
3. In **Counterfactual controller audit**, choose **torso**, set mass and inertia to **1.5×** and select **Run audit**.
4. Compare the three runs and press **Check stability** to repeat the goal check at higher physics rates. The agent makes decisions at 20 Hz throughout.

On the default start the original reaches about 10.26 m. Replaying its commands with the heavier torso reaches 4.85 m. Letting the frozen agent respond to its new observations reaches 9.15 m. Replay verification checks whether MuJoCo reproduces the recorded motion. A verified replay can still miss the goal. Agreement across physics rates only describes the tested simulation.

To explore delayed feedback, use **Sweep handover**. It plays the original commands until the selected time, then returns control to the agent. Compare 750 ms and 1,000 ms on start 21, an illustrative example selected from the [32-start study](../docs/evidence/afterimage-feedback/README.md).

## Things to try

These links work while the server is running.

| Link | What it does |
| --- | --- |
| [Find the bumper](http://127.0.0.1:4176/#goal) | Hits a target without touching the first obstacle, out of 512 launches |
| [Slide challenge](http://127.0.0.1:4176/#slide) | Shows every path so you can filter and replay them |
| [Bank shot](http://127.0.0.1:4176/#bank) | Bounces off a wall to reach the goal |
| [Relay](http://127.0.0.1:4176/#relay) | Hits one ball into another |
| [Narrow opening](http://127.0.0.1:4176/#window) | Gets a ball through a gap |
| [Typed demos](http://127.0.0.1:4176/#showcase/arc) | The three scenes from the video, 256 launches each. [How they work](GUIDE.md#interactive-examples) |
| [GPU preview](http://127.0.0.1:4176/#gpu) | Previews thousands of launches on an NVIDIA GPU, then checks a few in Rapier. Experimental, Windows only. [Details](GUIDE.md#gpu-previews) |
| [Sweep arm](http://127.0.0.1:4176/#mujoco) | The robot arm in the clip above (needs MuJoCo) |

On the arm, try **Tool touches orange parcel then orange parcel touches gold parcel**.

## If something goes wrong

| What you see | What to do |
| --- | --- |
| `Missing Python environment` | There is no `.venv` in the `afterimage` folder. Check that you ran the MuJoCo steps from there and not from inside `sandbox`. |
| `Install the Python mujoco package` | The environment exists but the install didn't finish. Run the `pip install` line again. |
| `ensurepip is not available` | On Debian and Ubuntu, run `sudo apt install python3-venv`, delete `.venv` and try again. |
| pip spends minutes building NumPy, or fails while doing it | You are on Python 3.13 or newer. Delete `.venv` and make it with 3.10, 3.11 or 3.12. |
| `No matching distribution found for mujoco` | Usually an Intel Mac or a 32-bit Python. MuJoCo 3.17 has no package for either. |
| `EADDRINUSE` | Something else is using port 4176. Pick another port with `PORT=4180 npm --prefix sandbox start`, or in PowerShell `$env:PORT=4180` and then start it. |

If none of that helps, [open an issue](https://github.com/Weptune/afterimage/issues) with the message and your operating system.

## Limits

- The prompt has a fixed vocabulary and no language model behind it. It shows you how it read your sentence before anything runs, and rejects what it can't parse.
- In the browser editor the search changes one object's launch velocity. It can't plan a series of moves there.
- If it finds nothing, that means nothing worked within the attempts you allowed. It doesn't prove the goal is impossible.
- A plan is checked against the model you loaded. If the real masses or friction are different, the plan may not hold.
- The builder creates arrangements of rigid shapes on a floor. It cannot generate arbitrary scenery or reconstruct a scene from video.

## Tests

Install the test browser once, from inside `sandbox`, with `npx playwright install chromium`. Then:

| Command | Covers | Needs |
| --- | --- | --- |
| `npm test` | The browser editor | Full repository |
| `npm run test:builder` | Prompt parsing, offline preview, search, replay, undo and saved worlds | Sandbox and Chromium |
| `npm run test:audit` | Recording import, calibration, feedback, stability and saved-world verification | Full checkout and [hidden study dependencies](requirements-hidden.txt) |
| `npm run test:mujoco` | The arm example, replay, saving and importing | MuJoCo setup |
| `npm run test:scenarios` | 12 prompts on DeepMind Control models, which it downloads | MuJoCo setup |

`test:scenarios` writes its timings over `docs/evidence/afterimage-scenarios/results.json`. Run `git restore docs/evidence` afterwards if you don't want to keep them.

## More

- [Guide](GUIDE.md): the browser editor in detail, including goals, controls, imports and the optional V2 model
- [Scenario guide](SCENARIOS.md): prompts and search methods for MuJoCo models
- [MuJoCo guide](MUJOCO.md): controllers, command sequences, saving and limits
- [Action proposals](PLANNING.md): the experimental shared planner
- [World systems](WORLD-SYSTEMS.md): hinges, zones and other mechanisms
- [World format](INTERCHANGE.md): the `.aiworld` file and how to write an importer
- [Experiments](EXPERIMENTS.md): benchmark commands and where the results are

# GPU launch previews in the editor

**Status.** Runs in the editor and measured on an RTX 3050 laptop GPU. Development scenes only.

Open [the slide example](http://127.0.0.1:4176/#gpu) on the local server, or choose **GPU preview · experimental** under **Search method** after typing a goal. The GPU simulates about 4,600 approximate launches. Rapier then checks the few you allow under **Rapier checks**. Dashed paths are unchecked previews. Everything in the results list, and every goal marked as met, comes from Rapier. No neural model is involved.

## Does it help at equal budgets?

Eight goals on four bundled scenes, slide, bank, relay and window, each with eight starting positions. That gives 64 requests. Both methods get the same number of Rapier checks, including the original launch. The table is from the [first GPU run](rtx3050.json). The [second run](rtx3050-combined.json) gave the same solved counts and pass rates.

| Rapier checks | Guided physics solved | With previews solved | Guided launches that pass | Previewed launches that pass |
|---:|---:|---:|---:|---:|
| 16 | 35/64 | 63/64 | 16.8% | 86.3% |
| 32 | 44/64 | 63/64 | 17.9% | 85.7% |
| 128 | 60/64 | 64/64 | 19.8% | 68.4% |

In seven requests a moving target already meets the goal without a new launch. Without them, 16 checks solve 28/57 with guided physics and 56/57 with previews.

When a preview predicted success, Rapier agreed 94.2% of the time over an even slice of 32,704 launches. Previews found 91.4% of the launches Rapier would accept. The median gap between final positions was 12 cm, averaged over requests, and the 90th percentile was 59 cm. The weakest goal was finishing within 1 m of the bumper after touching an obstacle, at 71.0% and 57.9%.

The same run repeated an archived 256-action episode. The shortlist, all native scores and the 11 exhaustive winners matched the archive exactly.

## Is it faster?

**Find one** starts guided physics at once and requests previews at the same time. Easy goals finish before the GPU answers. When previews arrive they take over the remaining checks. Guided physics may use at most half the budget while it waits.

Time to one verified launch on the RTX 3050 laptop, with a warm GPU worker and a real replay. Rapier runs on one worker thread, as in the editor. Rendering is excluded.

| Rapier checks | Method | Solved | Median | 90th percentile | Within 1 s | Solves per second |
|---:|---|---:|---:|---:|---:|---:|
| 16 | Guided physics | 35/64 | 45 ms | 123 ms | 35 | 9.12 |
| 16 | Previews alone | 63/64 | 491 ms | 621 ms | 63 | 2.43 |
| 16 | **Combined** | 63/64 | 132 ms | 550 ms | 63 | 4.82 |
| 1,024 | Guided physics | 64/64 | 80 ms | 1,411 ms | 53 | 2.29 |
| 1,024 | Previews alone | 64/64 | 480 ms | 656 ms | 63 | 2.32 |
| 1,024 | **Combined** | 64/64 | 127 ms | 559 ms | 64 | 4.88 |

At 16 checks guided physics looks fast per second because it gives up quickly on the 29 requests it misses. With the larger budget all three solve everything, and the combined search takes 13.1 s in total against 27.9 s for guided physics. Its slowest request took 0.9 s against 3.1 s. It used previews on 29 of 64 requests.

It is not free. On the 37 requests that guided physics solves in under 200 ms, the median rose from 32 to 48 ms. These are single timings per request, and Rapier itself ran about 25% slower in this run than in the first.

The first preview after starting the server also loads PyTorch and compiles the kernel. One cold editor search took 7.3 s. **Explore all** still spends its whole budget on the preview shortlist, because there the aim is many working launches.

## What did not get faster

The kernel used to reserve eight GPU threads per launch. It now uses one per ball. Results are identical, but the GPU time did not measurably improve. It averaged 391 ms per request before and 437 ms after, in a run where the CPU was also slower. Launches on the slide take most of that time. The relay scene, with a single fixed object, takes about 30 ms, so collision tests against nearby triangles are the likely cost.

## Limits of this evidence

- These are development requests on four small scenes that ship with the editor. They say nothing yet about unfamiliar imports or large meshes.
- The gain comes from approximate physics and candidate selection. No learned model contributes.

## What it covers

- One to eight moving balls and up to 256 fixed objects made of meshes, boxes and ramps, with separate friction and bounce, plus the editor floor. At most 300,000 fixed triangles.
- Contact, avoidance, order, deadline, relay, distance, travel, rise and movement goals. The previews are scored by [the same evaluator](../../../sandbox/src/measure.js) as Rapier.
- Other moving shapes, joints, zones, fixed cylinders or cones, and goals about resting or tilting use guided physics. The editor says why.
- If nothing in the first half of the shortlist passes, the preview is probably wrong about the scene. The remaining checks go to guided refinement around the real results.
- If the GPU worker is missing or fails, the search continues with guided physics.

## What did not help

Ranking launches by how many of their neighbours were also predicted to pass solved 62/64 requests at 16 checks, against 63/64 for the plain order. It was removed. That comparison and the first run used target positions that sometimes overlapped an obstacle. The generator now keeps them clear, and the table above uses the corrected cases.

## How it works

[launch_screen.cu](../../../afterimage_wm/launch_screen.cu) reuses the swept triangle tests from [triangle_contact.cu](../../../afterimage_wm/triangle_contact.cu). The [earlier screening kernel](../afterimage-general/batched-futures.md) assumed one material, had no floor and did not report which object was touched. It is unchanged, so its saved evidence still applies. Work is sent in chunks of about 150 ms, because Windows resets a GPU that stays busy for two seconds.

| Part | File |
|---|---|
| Scene conversion, candidates, scoring, shortlist | [gpu-screen.js](../../../sandbox/src/gpu-screen.js) |
| Local worker and endpoint | [launch_service.py](../../../afterimage_wm/launch_service.py), [screen-server.mjs](../../../sandbox/screen-server.mjs) |
| CPU emulation for tests | [launch_emulator.cpp](../../../afterimage_wm/launch_emulator.cpp) |
| Requests and comparison | [cases.mjs](../../../sandbox/pilot/screen/cases.mjs), [compare.mjs](../../../sandbox/pilot/screen/compare.mjs), [timing.mjs](../../../sandbox/pilot/screen/timing.mjs) |

## Run it

On the Windows laptop with CUDA, from the repository root:

```powershell
npm --prefix sandbox run check:gpu-laptop
```

It repeats one archived 256-action episode, checks this kernel on the GPU, reruns the comparison and times all three searches. It takes about nine minutes, trains nothing and writes only to `sandbox/test-output/gpu-laptop`. The first step needs the local external benchmark files. Without them it reports a failure and the other three still run.

`npm run test:screen` covers the editor. Without a GPU, compile the emulator with the command at the top of its source and set `AFTERIMAGE_LAUNCH_EMULATOR` to the library.

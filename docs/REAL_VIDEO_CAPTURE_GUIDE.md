# Afterimage 0.3 — Fixed-Camera Real-Video Capture Card & Guide

**"Watch once. Predict what happens next."**

This card explains how to record **two short paired videos** on a flat surface using a phone or webcam and run Afterimage's local blind-forecast workflow directly inside `/workspace`.

> **Privacy & locality:** Videos are decoded and tracked **entirely inside your browser**. Raw video files never leave your machine.

---

## Quick Phone Capture Card (5 Minutes)

1. **Mark 4 rectangle corners + 1 independent 5th verification mark** on a flat table/floor:
   - Measure rectangle **Width (m)** (`TL → TR`) and **Depth (m)** (`TL → BL`) with a tape measure.
   - Place a **5th tape mark** inside the rectangle (e.g., center `(W/2, D/2)` or an off-center point `>= 5 cm` from all corners) and note its true `(X, Z)` in metres. A 4-point homography always reports `~0 px` algebraic round-trip error; only an independent 5th mark verifies physical centimetre accuracy.
2. **Fix the camera (do not move between clips):**
   - Tripod, clamped mount, or book stack looking down/obliquely (`35°–80°`).
   - Record at **`>= 20 fps` (30 or 60 fps recommended)** in `MP4 (H.264)` or `WebM`.
   - At low frame rates (`< 16 fps`), the fixed `0.25 s` blind release prefix contains fewer than 4 frames; Afterimage will **refuse to lengthen the window** and will ask for measured `vx / vz` or a higher-FPS clip.
3. **Record Clip 1 (observation) and Clip 2 (held-out test):**
   - Slide one high-contrast object (`Box` or `Cylinder`) cleanly across the surface; keep the path unobstructed.
   - Optional: place a thin rough/matte strip across part of the table so nominal physics predicts a longer slide than reality.
   - For **Clip 2**, launch the same object at a **different direction or speed** without moving the camera.
   - Trim each clip to **1–6 seconds** (`<= 12 s` max).

---

## Running the Blind Pause-and-Play Workflow in `/workspace`

1. Open `/workspace` and click **`Observe video`**.
2. **Clip 1 — Calibrate & Observe:**
   - Choose Clip 1, click the **4 rectangle corners** (`TL → TR → BR → BL`), and optionally click **`5th check mark`** and enter its true `(X, Z)` in metres.
   - Choose the physical table **Forward axis** (`+X`, `+Z`, `-X`, or `-Z`). This axis stays fixed across clips; Afterimage never rotates the world frame by Clip 1's throw direction.
   - Enter true **Shape**, **Mass (kg)**, **Size X/Y/Z (m)**, **Floor friction**, and requested **Forecast horizon (s)** (kept separate from observed duration — Afterimage never fabricates tail motion).
   - Click **`1. Calibrate & track Clip 1`** to inspect **Measured (purple) vs Nominal (teal)** directly on the video frame, then click **`2. Apply & freeze inference`** to lock the world, Clip 1 observation, and homography.
3. **Clip 2 — Watch Release → Freeze Blind Forecast → Play Reveal:**
   - Choose Clip 2. If your hand is visible before release, scrub to the first clean post-release frame and click **`Set release frame`**.
   - Click **`3a. Freeze blind forecast (pause)`**:
     - Afterimage tracks **strictly the fixed `0.25 s` prefix from release** (zero suffix frames are read).
     - It commits `nominal`, `analytical`, and `neural_v6` forecasts with a SHA-256 receipt bound to the source scene, evidence, model version, calibration, cutoff time, launch start, and source category.
     - The video **pauses right at the release cutoff** with all three frozen trajectories drawn over the unseen table.
   - Click **`3b. ▶ Play & reveal`**:
     - Watch Clip 2 play live over the frozen forecasts as reality unfolds.
     - Scores (`endpoint_err_m`, `mean_traj_err_m`, `max_traj_err_m`) are computed **strictly on the unseen future samples (`t > cutoff`)**.

---

## Handling Short Clips & Frozen `v6` Envelope Honestly

- **Zero auto-rescaling:** Never adjust mass or dimensions to force `neural_v6` support. Frozen `v6` covers rigid tabletop `Box`/`Cylinder` objects (`mass 0.25–5.0 kg`, `size 0.05–1.5 m`, horizontal speed `0.8–9.5 m/s`) with `>= 85%` coverage of the requested forecast horizon.
- **Short recordings:** If Clip 1 is shorter than `85%` of the requested forecast horizon (e.g., a `1.4 s` slide under a `2.4 s` horizon), **Analytical spatial** still computes residuals strictly over the valid observed interval (never zero-padded), while **frozen `v6`** explicitly reports **`ABSTAINED (fallback only)`** instead of extrapolating a fake tail. You may also match the requested forecast horizon to your clip's natural slide duration (`0.8–4.0 s`) *before* observing Clip 1 — never pick horizon or axis from Clip 2 errors.
- **Single-apparatus scope:** Real footage from one tabletop is labelled **`Local real-video evaluation (single apparatus)`**; synthetic WebM tests are labelled **`Synthetic video integration test — NOT physical validation`**.

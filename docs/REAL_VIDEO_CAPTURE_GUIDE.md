# Afterimage 0.3 — Fixed-Camera Real-Video Capture Guide

This guide describes how to record **two short paired videos** on a flat surface using a phone or webcam and test Afterimage's local observation → frozen inference → held-out Clip 2 evaluation workflow directly inside `/workspace`.

> **Privacy & locality:** Videos are decoded and tracked **entirely inside your browser**. Raw video files are never uploaded or transmitted off your machine.

---

## 1. What Is Supported (and What Is Not)

**Supported in this first real-video workflow:**
- **Fixed camera** (tripod, stack of books, or clamped phone mount — zero camera pan/zoom/tilt between Clip 1 and Clip 2).
- **Unobstructed flat horizontal surface** (table, counter, desk, or smooth floor with no obstacles blocking the camera view of the sliding object).
- **Single high-contrast sliding object** (a box, puck, or flat-bottomed cylinder whose colour contrasts clearly against the table).
- **Two launches from the same camera position** with **different launch speeds or directions** (Clip 1 = observation, Clip 2 = held-out test).

**Explicitly NOT supported yet:**
- Handheld/moving cameras, strong lens distortion, ramps/slopes, multi-object collisions, or occluded tracks.
- Automatic rescaling of object mass, dimensions, or launch speed. Enter **true physical measurements in metres and kilograms**.

---

## 2. How to Set Up and Record (5 Minutes)

1. **Mark a measured rectangle on the flat surface:**
   - Place four small tape markers (or use the four visible corners of a rectangular table/mat) forming a rectangle.
   - Measure the exact rectangle **Width (m)** (left-to-right, `TL → TR`) and **Depth (m)** (top-to-bottom, `TL → BL`) with a tape measure.
   - Keep all 4 corners clearly visible inside the camera frame.
2. **Mount the camera in a fixed position:**
   - Angle it cleanly looking down or obliquely at the marked rectangle (roughly 35°–80° above the table works best; avoid grazing angles where the rectangle covers < 10% of the frame).
   - Lock focus/exposure if your phone camera supports it, and record at **30 fps or 60 fps** (`MP4 / H.264` or `WebM`).
   - Do **not** touch or move the camera between Clip 1 and Clip 2.
3. **Optional surface anomaly (for testing adaptation):**
   - To test whether Clip 1 helps predict an unexpected surface effect, place a thin matte tape strip, cloth mat, or mildly tacky/rough patch across part of the path (or leave the table ordinary as a clean baseline control).
4. **Record Clip 1 (observation) and Clip 2 (held-out test):**
   - Slide the object cleanly across the marked rectangle, releasing your hand promptly so at least **0.5 s to 3.0 s** of unobstructed sliding is visible after release.
   - For **Clip 2**, launch the same object at a **different direction or speed** without moving the camera.
   - Trim each clip to **1–6 seconds** covering the single launch (maximum 12 s).

---

## 3. Running the Evaluation in `/workspace`

1. Open `/workspace` and click **`Observe video`** in the top bar.
2. **Load Clip 1:** Choose Clip 1 under *1. Clip 1 · Calibrate & Observe*.
3. **Click the 4 rectangle corners** directly on the video canvas in clockwise order: **`TL (0,0) → TR (+X) → BR → BL (+Z)`**.
   - If the tracker needs a hint on a busy background, click **`Seed object`**, scrub to a clean sliding frame, and click the object.
4. **Enter true measurements:**
   - Enter the measured rectangle **Width / Depth (m)**, **Shape**, **Size X / Y / Z (m)**, **Mass (kg)**, and nominal **Floor friction** (e.g., `0.21`).
   - Leave `vx / vz` blank to let Afterimage estimate launch velocity strictly from the **bounded early sliding window** (`min(0.25 s, 22% of clip)`, 4–9 frames — never fit to the outcome), or enter known launcher velocities if measured independently.
   - Keep **Source** set to **`Real video (local)`**.
5. Click **`1. Calibrate & track Clip 1`**:
   - Afterimage validates quad convexity, area, and corner reprojection error (`< 1.5 px`), tracks the object via `track.js`, rejects occluded or noisy tracks, and overlays the **Measured track (purple)** against **Nominal Rapier (teal)** directly on the video frame.
   - Inspect the **Compatibility audit**:
     - The frozen `v6 dense_small` checkpoint was trained on rigid tabletop `Box`/`Cylinder` objects with mass `0.25–5.0 kg`, dimensions `0.05–1.5 m`, horizontal launch speed `0.8–9.5 m/s`, and full-horizon trajectories (`>= 1.2 s`).
     - If your real object (e.g., a 30 g puck or slow 0.4 m/s push) falls outside that envelope, **Afterimage will NOT auto-scale your measurements** — `neural_v6` will honestly report **`ABSTAINED (fallback only)`**, while `nominal` and `analytical` still run and are scored cleanly.
6. Click **`2. Apply & freeze inference`**:
   - Imports the calibrated flat tabletop scene into `/workspace`, applies Clip 1 as an observation, and locks both the 4-corner homography `H` and the post-Clip-1 world state before Clip 2 is opened.
7. **Load held-out Clip 2** and click **`3. Predict Clip 2 (pre-outcome) & score vs. measured`**:
   - Afterimage tracks Clip 2 through the locked Clip 1 homography `H`, extracts **only** its initial position and bounded early-window launch velocity, and **commits predictions across `nominal`, `analytical`, and `neural_v6` (with a SHA-256 `prediction_digest`) BEFORE comparing against Clip 2's measured trajectory**.
   - It then scores every model strictly over overlapping timestamps (`endpoint_err_m`, `mean_traj_err_m`, `max_traj_err_m`), separates `ABSTAINED (fallback only)` from evaluated models, overlays all curves on Clip 2's video frame, and reports the lowest-error non-abstained model honestly — even when conventional physics wins.

---

## 4. Interpreting Results Honestly

- A single tabletop setup tests **local real-video evaluation (single apparatus)**, not general real-world mastery.
- If `nominal` or `analytical` achieves lower endpoint error than `neural_v6` (or `neural_v6` abstains due to tabletop scale/speed/mass), treat that as a genuine empirical finding about the frozen `v6` checkpoint's physical envelope — never tune mass or scale after seeing Clip 2.

"""Compose real playback and study figures into a local 72-second demonstration."""

import json
from pathlib import Path
import shutil
import subprocess

from PIL import Image, ImageDraw, ImageFont

from .environment import Action
from .figures import read_recording
from .imagination import FrozenPredictor
from .recording import Session
from .training import checkpoint

SIZE = (1280, 720)
BACKGROUND, PANEL, INK, MUTED, ACCENT = "#100d15", "#1a1421", "#f5edf8", "#baaac3", "#d5b4f3"
SAMPLE_RATE = 6
SCENE_SECONDS = 12
TITLES = ("Learning to see", "Disconnecting from reality", "Imagined navigation",
          "Measuring divergence", "Alternative futures", "Experimental results")


def _font(size, *, serif=False):
    try:
        return ImageFont.truetype("georgia.ttf" if serif else "consola.ttf", size)
    except OSError:
        return ImageFont.truetype("DejaVuSerif.ttf" if serif else "DejaVuSansMono.ttf", size)


def _composition(scene, subtitle):
    image = Image.new("RGB", SIZE, BACKGROUND)
    draw = ImageDraw.Draw(image)
    draw.text((42, 28), "AFTERIMAGE / WORLD-MODEL STUDY", fill=ACCENT, font=_font(18))
    draw.text((42, 54), TITLES[scene], fill=INK, font=_font(51, serif=True))
    draw.text((45, 119), subtitle, fill=MUTED, font=_font(17))
    draw.line((42, 153, 1238, 153), fill="#4b3b57", width=1)
    draw.line((42, 660, 1238, 660), fill="#4b3b57", width=1)
    draw.text((44, 677), "Smoke study / Mini Dreamer upstream by Tomasz Wietrzykowski (MIT)", fill=MUTED, font=_font(15))
    draw.text((1168, 677), f"{scene + 1:02d} / 06", fill=ACCENT, font=_font(15))
    return image, draw


def _panel(image, draw, x, y, w, h, label, frame=None):
    draw.rectangle((x, y, x + w, y + h), fill=PANEL)
    draw.text((x + 11, y + 9), label, fill=ACCENT, font=_font(16))
    if frame is not None:
        tile = Image.fromarray(frame)
        scale = min((w - 2) / tile.width, (h - 37) / tile.height)
        tile = tile.resize((int(tile.width * scale), int(tile.height * scale)), Image.Resampling.NEAREST)
        image.paste(tile, (x + (w - tile.width) // 2, y + 30 + (h - 30 - tile.height) // 2))


def _metric_text(frame):
    if frame["metrics"] is None:
        return "No model output"
    m = frame["metrics"]
    return f"Step {frame['horizon']:03d}   {Action(frame['action']).name}   MAE {m['mae']:.4f}   MSE {m['mse']:.4f}   SSIM {m['ssim']:.3f}"


def _learning_data(directory, device, meta):
    if directory is None:
        return [], []
    if device is None:
        raise ValueError("Choose --device for learning checkpoint playback")
    paths = sorted(Path(directory).glob("step-*.pt"))
    if not paths:
        raise FileNotFoundError(f"No checkpoints in {directory}")
    selected = [paths[0], paths[-1]]
    if len(paths) > 2:
        selected.insert(1, paths[len(paths) // 2])
    examples = []
    cut = []
    for path in selected:
        model, saved = checkpoint(path, device)
        session = Session(FrozenPredictor(model), meta["shape"], meta["seed"], angle=meta["angle"], mode="prediction")
        for frame in meta["frames"][:12]:
            session.step(frame["action"])
        validation = [row["validation"]["loss"] for row in saved["history"] if "validation" in row]
        examples.append((saved["step"], validation[-1] if validation else None, session.records))
        if path == selected[-1]:
            mixed = Session(session.predictor, meta["shape"], meta["seed"], angle=meta["angle"], mode="prediction")
            cut_at = min(6, len(meta["frames"]) // 2)
            for index, frame in enumerate(meta["frames"][:18]):
                if index == cut_at:
                    mixed.set_mode("dream")
                mixed.step(frame["action"])
            cut = mixed.records
    return examples, cut


def _metric_curve(draw, frames, index, x=838, y=260, w=352, h=230):
    values = [frame["metrics"]["mse"] for frame in frames]
    top = max(values) * 1.12 or 0.001
    draw.line((x, y, x, y + h, x + w, y + h), fill=MUTED, width=1)
    points = [(x + i * w / (len(values) - 1), y + h - float(value / top) * h)
              for i, value in enumerate(values[:index + 1])]
    if len(points) > 1:
        draw.line(points, fill=ACCENT, width=3)
    px, py = points[-1]
    draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill=INK)
    draw.text((x, y - 30), f"MSE · scale 0 to {top:.3f}", fill=MUTED, font=_font(15))
    draw.text((x + 38, y + h + 10), f"Autonomous steps  1–{len(frames)}", fill=MUTED, font=_font(15))


def _render(scene, fraction, arrays, meta, learning, cut, branches, study):
    frames = meta["frames"]
    index = min(len(frames) - 1, int(fraction * len(frames)))
    width, height = 388, 334
    if scene == 0:
        title = "Identical seed and actions across checkpoints"
        image, draw = _composition(scene, title)
        if not learning:
            draw.text((42, 295), "Checkpoint comparison unavailable for this recording.", fill=INK, font=_font(23))
            return image
        sample = min(11, int(fraction * 12))
        for i, (step, val, records) in enumerate(learning):
            real = records[sample]
            x = 42 + i * 402
            _panel(image, draw, x, 184, width, height, f"Prediction / update {step}", real["predicted"])
            validation = f"validation {val:.4f}" if val is not None else "validation unavailable"
            draw.text((x + 8, 545), f"{validation} / frame MSE {real['status']['metrics']['mse']:.4f}",
                      fill=MUTED, font=_font(15))
        draw.text((44, 596), f"World {meta['seed']} · identical frame target at step {sample + 1}", fill=INK, font=_font(18))
        return image
    if scene == 1:
        if cut:
            sample = min(len(cut) - 1, int(fraction * len(cut)))
            paired = cut[sample]
            current = {key: paired[key] for key in ("real", "predicted", "error")}
            status = paired["status"]
            subtitle = ("Prediction / real observations update the state after each scored transition"
                        if status["observation_input"] else "Dream / initialized from the last real frame")
        else:
            sample = min(len(frames) - 1, max(0, int((fraction - .42) * 25)))
            current = {key: arrays[key][sample] for key in ("real", "predicted", "error")}
            status = frames[sample]
            subtitle = "Dream / one initial observation, then actions alone"
        image, draw = _composition(scene, subtitle)
        for i, (key, label) in enumerate(zip(current, ("Reality", "Model output", "Absolute error / sqrt scale"))):
            _panel(image, draw, 42 + i * 402, 184, width, height, label, current[key])
        draw.text((44, 563), _metric_text(status), fill=INK, font=_font(19))
        return image
    if scene in (2, 3):
        image, draw = _composition(scene, f"Held-out world {meta['seed']} / parallel ground truth / model frozen")
        _panel(image, draw, 42, 184, width, height, "Reality", arrays["real"][index])
        _panel(image, draw, 444, 184, width, height, "Imagination", arrays["predicted"][index])
        if scene == 2:
            _panel(image, draw, 846, 184, width, height, "Absolute error / sqrt scale", arrays["error"][index])
        elif len(frames) > 1 and all(frame["metrics"] for frame in frames):
            _metric_curve(draw, frames, index)
        draw.text((44, 563), _metric_text(frames[index]), fill=INK, font=_font(20))
        return image
    if scene == 4:
        image, draw = _composition(scene, "One starting observation and latent state / four repeated actions")
        if not branches:
            draw.text((42, 295), "Counterfactual recordings unavailable.", fill=INK, font=_font(23))
        for i, (action, (recorded, branch)) in enumerate(branches):
            sample = min(len(branch["frames"]) - 1, int(fraction * len(branch["frames"])))
            x = 42 + i * 302
            _panel(image, draw, x, 186, 284, 201, f"{action.capitalize()} / reality", recorded["real"][sample])
            _panel(image, draw, x, 403, 284, 201, "Imagination", recorded["predicted"][sample])
        return image
    image, draw = _composition(scene, "All values measured from registered held-out starts and fixed action scripts")
    if not study:
        draw.text((42, 295), "Study results unavailable.", fill=INK, font=_font(23))
        return image
    summary, count = study["summary"]["horizon"], study["initial_states"]
    draw.text((44, 191), f"{count} held-out rollouts  /  normalized RGB mean squared error", fill=ACCENT, font=_font(22))
    rows = {(row["model"], row["horizon"]): row["mse"]["mean"] for row in summary}
    hs = study["config"]["evaluation"]["horizons"]
    draw.text((44, 250), "STEPS", fill=MUTED, font=_font(19))
    draw.text((44, 320), "CONTIGUOUS GRU", fill=MUTED, font=_font(19))
    draw.text((44, 390), "LAST FRAME", fill=MUTED, font=_font(19))
    for i, h in enumerate(hs):
        x = 320 + i * 135
        for y, text in ((250, str(h)), (320, f"{rows['sequence', h]:.4f}"), (390, f"{rows['persistence', h]:.4f}")):
            draw.text((x, y), text, fill=INK, font=_font(22))
    draw.text((44, 505), "Small smoke study. Low pixel error alone does not establish spatial memory.", fill=INK, font=_font(19))
    return image


def export(recording, study_path, output, fps, frames_only, learning_path=None, device=None):
    if not 1 <= fps <= 120:
        raise ValueError("FPS must be between 1 and 120")
    output = Path(output)
    study_path = Path(study_path) if study_path else None
    if recording is None and study_path is None:
        raise ValueError("Pass --study or --recording")
    recording = Path(recording) if recording else study_path.parent / "demo.npz"
    arrays, meta = read_recording(recording)
    study = json.loads(study_path.read_text(encoding="utf-8")) if study_path else None
    learning, cut = _learning_data(learning_path, device, meta) if study else ([], [])
    branches = []
    if study_path:
        for action in ("forward", "left", "right", "wait"):
            path = study_path.parent / f"counterfactual-{action}.npz"
            if path.is_file():
                branches.append((action, read_recording(path)))
    ffmpeg = shutil.which("ffmpeg")
    scenes = range(len(TITLES)) if study else (2,)
    if frames_only or ffmpeg is None:
        output.mkdir(parents=True, exist_ok=True)
        for number, image in enumerate(_timeline(scenes, arrays, meta, learning, cut, branches, study)):
            image.save(output / f"frame-{number:05d}.png")
        (output / "sequence.json").write_text(json.dumps(dict(source_fps=SAMPLE_RATE, scenes=[TITLES[s] for s in scenes])),
                                              encoding="utf-8")
    else:
        output.parent.mkdir(parents=True, exist_ok=True)
        pending = output.with_name(output.stem + ".tmp.mp4")
        command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                   "-pixel_format", "rgb24", "-video_size", f"{SIZE[0]}x{SIZE[1]}", "-framerate", str(SAMPLE_RATE),
                   "-i", "-", "-vf", f"fps={fps}", "-c:v", "libx264", "-preset", "fast", "-crf", "17",
                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(pending)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as process:
            for image in _timeline(scenes, arrays, meta, learning, cut, branches, study):
                process.stdin.write(image.tobytes())
            process.stdin.close()
            if process.wait() != 0:
                raise RuntimeError("FFmpeg video encoding failed")
        pending.replace(output)
    print(f"Exported {output}")


def _timeline(scenes, arrays, meta, learning, cut, branches, study):
    count = SAMPLE_RATE * SCENE_SECONDS
    for scene in scenes:
        print(f"Rendering {TITLES[scene]}", flush=True)
        for frame in range(count):
            yield _render(scene, frame / count, arrays, meta, learning, cut, branches, study)

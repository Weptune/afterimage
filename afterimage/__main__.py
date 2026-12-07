"""Command line entry points for collection, training, analysis and playback."""

import argparse
import os
from pathlib import Path

# cuBLAS requires this before the first CUDA context in deterministic training.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")


def cli():
    parser = argparse.ArgumentParser(prog="python -m afterimage")
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name, *, config=False, device=False, **options):
        entry = commands.add_parser(name, **options)
        if config:
            entry.add_argument("--config", default="configs/smoke.json", type=Path)
        if device:
            entry.add_argument("--device", default="cuda")
        return entry

    entry = command("collect", config=True)
    entry.add_argument("--out", required=True, type=Path)
    entry = command("train", config=True, device=True)
    entry.add_argument("--data", required=True, type=Path)
    entry.add_argument("--out", required=True, type=Path)
    entry.add_argument("--regime", choices=("sequence", "reset", "feedforward"), default="sequence")
    entry.add_argument("--observation-head", choices=("plain", "layernorm"),
                       help="Override the configured posterior head for this training run")
    entry.add_argument("--resume", type=Path)
    entry.add_argument("--stop-after", type=int)
    entry = command("smoke", device=True)
    entry.add_argument("--out", default=Path("runs/smoke"), type=Path)
    entry.add_argument("--upstream", type=Path)
    entry = command("experiments", device=True, aliases=["evaluate"])
    entry.add_argument("--checkpoint", required=True, type=Path)
    entry.add_argument("--reset", type=Path)
    entry.add_argument("--feedforward", type=Path)
    entry.add_argument("--upstream", type=Path)
    entry.add_argument("--out", required=True, type=Path)
    entry = command("memory", device=True, help="Evaluate matched histories and memory transplantation")
    entry.add_argument("--checkpoint", required=True, type=Path)
    entry.add_argument("--out", required=True, type=Path)
    entry.add_argument("--pairs", default=8, type=int)
    entry.add_argument("--delays", default=[0, 5, 20, 50], nargs="+", type=int)
    entry.add_argument("--seed-range", nargs=2, type=int, default=[901, 1157], metavar=("START", "STOP"))
    entry = command("calibrate-views", device=True, help="Fit the turn calibration")
    entry.add_argument("--checkpoint", required=True, type=Path)
    entry.add_argument("--out", required=True, type=Path)
    entry = command("train-view-codes", device=True, help="Train compact visual codes")
    entry.add_argument("--init-seed", type=int, help="Change only the codec weight initialization")
    entry.add_argument("--checkpoint", required=True, type=Path)
    entry.add_argument("--out", required=True, type=Path)
    entry = command("unseen-heading", device=True, help="Predict a deliberately withheld visual heading")
    entry.add_argument("--checkpoint", required=True, type=Path)
    entry.add_argument("--cohort", required=True, type=Path)
    entry.add_argument("--out", required=True, type=Path)
    entry = command("record", device=True)
    entry.add_argument("--checkpoint", required=True, type=Path)
    entry.add_argument("--seed", default=901, type=int)
    entry.add_argument("--actions", default="forward,right,left,backward,wait")
    entry.add_argument("--mode", default="dream", choices=("reality", "prediction", "dream"))
    entry.add_argument("--replay", type=Path)
    entry.add_argument("--out", required=True, type=Path)
    entry = command("launch", device=True)
    entry.add_argument("--checkpoints", required=True, type=Path)
    entry.add_argument("--recordings", default=Path("runs/interactive"), type=Path)
    entry.add_argument("--port", default=8765, type=int)
    entry = command("figures")
    entry.add_argument("--results", required=True, type=Path)
    entry.add_argument("--training", type=Path)
    entry.add_argument("--out", required=True, type=Path)
    entry = command("video")
    entry.add_argument("--recording", type=Path)
    entry.add_argument("--study", type=Path)
    entry.add_argument("--learning", type=Path, help="Directory of step checkpoints for the learning scene")
    entry.add_argument("--device", help="Explicit inference device for the learning scene")
    entry.add_argument("--out", required=True, type=Path)
    entry.add_argument("--fps", default=24, type=int)
    entry.add_argument("--frames-only", action="store_true")
    args = parser.parse_args()

    from .data import collect
    from .training import checkpoint, fit, read_config, select_device

    device = select_device(args.device) if getattr(args, "device", None) else None
    if args.command == "collect":
        collect(args.out, read_config(args.config))
        print(f"Collected {args.out}")
    elif args.command == "train":
        config = read_config(args.config)
        if args.observation_head is not None:
            config["model"]["observation_head"] = args.observation_head
        print(fit(config, args.data, args.out, device, regime=args.regime,
                  resume=args.resume, stop_after=args.stop_after))
    elif args.command == "smoke":
        from .experiments import run

        root = Path(__file__).resolve().parents[1]
        config = read_config(root / "configs/smoke.json")
        data = args.out / "data"
        collect(data, config)
        paths = [fit(config, data, args.out / regime, device, regime=regime)
                 for regime in ("sequence", "reset", "feedforward")]
        run(paths[0], device, args.out / "results", reset=paths[1], feedforward=paths[2], upstream=args.upstream)
    elif args.command in ("evaluate", "experiments"):
        from .experiments import run

        run(args.checkpoint, device, args.out, reset=args.reset, feedforward=args.feedforward, upstream=args.upstream)
    elif args.command == "memory":
        from .memory import run_memory

        run_memory(args.checkpoint, device, args.out, args.pairs, args.delays, range(*args.seed_range))
    elif args.command in ("calibrate-views", "train-view-codes"):
        from .calibration import calibrate, fit_codes

        if args.command == "calibrate-views":
            calibrate(args.checkpoint, args.out, device)
        else:
            fit_codes(args.checkpoint, args.out, device, args.init_seed)
    elif args.command == "unseen-heading":
        from .view_study import view_study

        view_study(args.checkpoint, args.cohort, args.out, device)
    elif args.command == "record":
        from .environment import Action
        from .experiments import identity
        from .imagination import FrozenPredictor
        from .recording import Session, replay

        model, snapshot = checkpoint(args.checkpoint, device)
        predictor = FrozenPredictor(model)
        metadata = dict(identity(args.checkpoint, snapshot["step"]), device=str(device))
        if args.replay:
            print(replay(predictor, args.replay, args.out, metadata))
        else:
            session = Session(predictor, snapshot["config"]["model"]["shape"], args.seed,
                              mode=args.mode, checkpoint=metadata)
            for name in args.actions.split(","):
                session.step(Action[name.strip().upper()])
            print(session.save(args.out))
    elif args.command == "launch":
        from .server import launch

        launch(args.checkpoints, args.recordings, device, args.port)
    elif args.command == "figures":
        from .figures import generate

        generate(args.results, args.training, args.out)
    elif args.command == "video":
        from .video import export

        export(args.recording, args.study, args.out, args.fps, args.frames_only, args.learning, device)


if __name__ == "__main__":
    cli()

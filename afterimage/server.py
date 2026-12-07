"""Loopback-only research interface with frozen inference."""

import base64
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO
import json
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit
import webbrowser

from PIL import Image

from .environment import Action
from .experiments import identity
from .imagination import FrozenPredictor
from .recording import Session
from .training import checkpoint

FRONTEND = Path(__file__).resolve().parents[1] / "frontend"
MAX_STEPS = 2000


def _png(image):
    stream = BytesIO()
    Image.fromarray(image).save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


class Lab:
    def __init__(self, checkpoints, recordings, device):
        self.paths = {p.name: p for p in sorted(Path(checkpoints).glob("step-*.pt"))}
        if not self.paths:
            raise FileNotFoundError(f"No afterimage checkpoints in {checkpoints}")
        self.recordings, self.device = Path(recordings), device
        self.experiment = "Live navigation"
        self.load(next(reversed(self.paths)))

    def load(self, name):
        model, saved = checkpoint(self.paths[name], self.device)
        predictor = FrozenPredictor(model)
        shape = saved["config"]["model"]["shape"]
        signature = identity(self.paths[name], saved["step"])
        self.session = Session(predictor, shape, 901, checkpoint=signature)

    def describe(self, index=None):
        session = self.session
        total = len(session.records)
        result = dict(checkpoints=list(self.paths), checkpoint=session.checkpoint, seed=session.world.seed,
                      device=str(self.device), mode=session.mode, observation_input=session.mode == "prediction",
                      shape=session.world.shape, frame_count=total, training="Frozen", online_learning=False,
                      live_mode=session.mode, live_input=session.mode == "prediction",
                      experiment=self.experiment)
        if not total or index == 0:
            return dict(result, step=0, real=_png(session.initial_real), viewing_history=bool(total))
        row = session.records[-1] if index is None else session.records[index - 1]
        if index is None and row["status"]["segment"] != session.segment:
            return dict(result, step=total, real=_png(session.real))
        result.update(row["status"])
        result["viewing_history"] = index is not None and (
            index != total or row["status"]["segment"] != session.segment
        )
        result["real"] = _png(row["real"])
        if result["horizon"]:
            result.update(predicted=_png(row["predicted"]), error=_png(row["error"]),
                          latent=row["latent"].tolist(), memory=row["memory"].tolist())
        return result

    def execute(self, body):
        command = body["command"]
        session = self.session
        if command == "mode":
            session.set_mode(body["mode"])
            return self.describe()
        if command == "step":
            if len(session.records) >= MAX_STEPS:
                raise ValueError("Timeline is full. Save the recording and reset the experiment.")
            if session.mode == "dream" and session.dream.horizon >= int(body.get("limit", 100)):
                raise ValueError("Dream horizon reached. Reset or increase the horizon.")
            session.step(body["action"])
        elif command == "seek":
            index = int(body["index"])
            if not 0 <= index <= len(session.records):
                raise ValueError("Timeline index is outside the recording")
            return self.describe(index)
        elif command == "reset":
            seed = int(body["seed"])
            if not 0 <= seed <= 2**32 - 1:
                raise ValueError("Use a seed between 0 and 4294967295")
            self.session = Session(session.predictor, session.world.shape, seed,
                                   mode=body.get("mode", session.mode), checkpoint=session.checkpoint)
            self.experiment = "Live navigation"
        elif command == "load":
            self.load(body["checkpoint"])
            self.experiment = "Live navigation"
        elif command == "branch":
            action = Action(body["action"])
            horizon = int(body["limit"])
            if not 1 <= horizon <= 100:
                raise ValueError("Use a counterfactual horizon from 1 to 100")
            self.session = Session(session.predictor, session.world.shape, session.world.seed,
                                   mode="dream", checkpoint=session.checkpoint)
            for _ in range(horizon):
                self.session.step(action)
            self.experiment = f"Counterfactual / {action.name.lower()}"
            return self.describe(1)
        elif command == "save":
            timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S-%fZ")
            path = self.session.save(self.recordings / f"{timestamp}.npz")
            return dict(self.describe(), saved=str(path))
        else:
            raise ValueError("Unknown command")
        return self.describe()


def launch(checkpoints, recordings, device, port):
    lab, lock = Lab(checkpoints, recordings, device), Lock()
    static = {"/": ("index.html", "text/html"), "/lab.js": ("lab.js", "text/javascript"),
              "/style.css": ("style.css", "text/css")}

    class Handler(BaseHTTPRequestHandler):
        def reply(self, code, body, mime="application/json"):
            self.send_response(code)
            self.send_header("Content-Type", f"{mime}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def json(self, code, body):
            self.reply(code, json.dumps(body, allow_nan=False).encode("utf-8"))

        def do_GET(self):
            path = urlsplit(self.path).path
            if path == "/api/state":
                with lock:
                    self.json(200, lab.describe())
            elif path in static:
                name, mime = static[path]
                self.reply(200, (FRONTEND / name).read_bytes(), mime)
            else:
                self.send_error(404)

        def do_POST(self):
            if (self.path != "/api/command" or self.headers.get_content_type() != "application/json"
                    or self.headers.get("Origin") not in (None, f"http://127.0.0.1:{self.server.server_port}")):
                self.send_error(403)
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 4096:
                    raise ValueError("Invalid control payload length")
                payload = json.loads(self.rfile.read(length))
                with lock:
                    self.json(200, lab.execute(payload))
            except (KeyError, ValueError, TypeError, OSError) as exc:
                self.json(400, {"error": str(exc)})

        def log_message(self, *_):
            pass

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        url = f"http://127.0.0.1:{server.server_port}"
        print(f"afterimage listening at {url}", flush=True)
        webbrowser.open(url)
        server.serve_forever()

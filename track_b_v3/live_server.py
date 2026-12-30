"""Live local HTTP server exposing the unified Afterimage Revision Studio (Arm + Tabletop).

Per-tab isolated LiveRevisionSession instances keyed by session_id (zero cross-tab state sharing!).
Zero pre-recorded answers — every interaction calls real Rapier 3D and MuJoCo 3.17.0.
Usage:
  python -m track_b_v3.live_server --port 8765
"""
from __future__ import annotations

import argparse
import json
import threading
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

from .live_flow import LiveRevisionSession


class SessionRegistry:
    """Thread-safe registry maintaining isolated LiveRevisionSession per browser tab."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: dict[str, tuple[LiveRevisionSession, threading.Lock]] = {}
        self._default_id = "default_session"

    def get_or_create(self, session_id: str | None) -> tuple[LiveRevisionSession, threading.Lock]:
        sid = (session_id or "").strip() or self._default_id
        with self._lock:
            if sid not in self._sessions:
                self._sessions[sid] = (LiveRevisionSession(session_id=sid), threading.Lock())
            return self._sessions[sid]

    def create_new(self) -> str:
        sid = f"tab_{uuid.uuid4().hex[:10]}"
        self.get_or_create(sid)
        return sid

    def close(self) -> None:
        with self._lock:
            for sess, slock in self._sessions.values():
                with slock:
                    sess.close()
            self._sessions.clear()


def make_handler(registry: SessionRegistry, ui_path: Path):
    class _Handler(BaseHTTPRequestHandler):
        def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def _read_json(self) -> dict[str, Any]:
            n = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(n) if n > 0 else b"{}"
            return json.loads(body.decode("utf-8"))

        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def do_GET(self) -> None:
            if self.path in ("/", "/index.html"):
                html = ui_path.read_bytes()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html)))
                self.end_headers()
                self.wfile.write(html)
            elif self.path == "/api/scenarios":
                sess, slock = registry.get_or_create(self.headers.get("X-Session-Id"))
                with slock:
                    self._send_json({"scenarios": sess.list_scenarios(), "session_id": sess.session_id})
            else:
                self._send_json({"error": f"Not found: {self.path}"}, status=404)

        def do_POST(self) -> None:
            try:
                body = self._read_json()
                if self.path == "/api/new_session":
                    sid = registry.create_new()
                    self._send_json({"session_id": sid})
                    return

                sid = body.get("session_id") or self.headers.get("X-Session-Id")
                sess, slock = registry.get_or_create(sid)
                with slock:
                    if self.path == "/api/load_pair":
                        res = sess.load_pair(str(body["scenario_key"]))
                    elif self.path == "/api/run_experiment":
                        res = sess.run_experiment()
                    elif self.path == "/api/retarget":
                        kw: dict[str, Any] = {
                            "target_coords": body.get("target_coords"),
                            "radius_m": body.get("radius_m"),
                        }
                        if "selected_action_id" in body:
                            kw["selected_action_id"] = body.get("selected_action_id")
                        res = sess.retarget_or_select(**kw)
                    elif self.path == "/api/verify":
                        res = sess.verify_action(
                            str(body["twin_slot"]),
                            body.get("action_id"),
                            expected_state_version=body.get("state_version"),
                            expected_pair_id=body.get("pair_id"),
                            expected_goal_hash=body.get("goal_hash"),
                            expected_experiment_run=body.get("experiment_run"),
                        )
                    else:
                        self._send_json({"error": f"Unknown endpoint: {self.path}"}, status=404)
                        return
                self._send_json(res)
            except ValueError as exc:
                msg = str(exc)
                status = 409 if ("Stale" in msg or "mismatch" in msg) else 400
                self._send_json({"error": msg}, status=status)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)

    return _Handler


def start_server(host: str = "127.0.0.1", port: int = 8765) -> tuple[ThreadingHTTPServer, SessionRegistry]:
    registry = SessionRegistry()
    ui_path = Path(__file__).parent / "live_ui.html"
    srv = ThreadingHTTPServer((host, port), make_handler(registry, ui_path))
    return srv, registry


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    srv, reg = start_server(args.host, args.port)
    actual_port = srv.server_address[1]
    print(f"Afterimage Live Revision Studio running at http://{args.host}:{actual_port}/", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
        reg.close()


if __name__ == "__main__":
    main()

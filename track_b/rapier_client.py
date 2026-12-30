"""Persistent Python client for track_b/rapier_worker.mjs (native Rapier 3D tabletop simulator)."""
from __future__ import annotations

import json
import subprocess
from pathlib import Path
from typing import Any


class RapierTabletopBridge:
    def __init__(self) -> None:
        worker_path = Path(__file__).resolve().parent / "rapier_worker.mjs"
        self._proc = subprocess.Popen(
            ["node", str(worker_path)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._seq = 0
        resp = self._rpc({"op": "ping"})
        if not resp.get("ok"):
            raise RuntimeError(f"Rapier worker failed to start: {resp}")

    def _rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        self._seq += 1
        payload["id"] = self._seq
        assert self._proc.stdin and self._proc.stdout
        self._proc.stdin.write(json.dumps(payload) + "\n")
        self._proc.stdin.flush()
        line = self._proc.stdout.readline()
        if not line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            raise RuntimeError(f"Rapier worker terminated unexpectedly: {err}")
        resp = json.loads(line)
        if not resp.get("ok"):
            raise RuntimeError(f"Rapier worker error: {resp.get('error')}")
        return resp

    def simulate_batch(
        self,
        world: dict[str, Any],
        actions: list[list[float]],
        *,
        rate_hz: int = 120,
        seconds: float | None = None,
    ) -> tuple[list[dict[str, Any]], float]:
        opts: dict[str, Any] = {"rate_hz": int(rate_hz)}
        if seconds is not None:
            opts["seconds"] = float(seconds)
        resp = self._rpc({"op": "batch", "world": world, "actions": actions, "opts": opts})
        return resp["results"], float(resp.get("elapsed_ms", 0.0))

    def simulate_one(
        self,
        world: dict[str, Any],
        action: list[float],
        *,
        rate_hz: int = 120,
        seconds: float | None = None,
    ) -> dict[str, Any]:
        rows, _ = self.simulate_batch(world, [action], rate_hz=rate_hz, seconds=seconds)
        return rows[0]

    def close(self) -> None:
        if self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.kill()

    def __enter__(self) -> "RapierTabletopBridge":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()

"""Permanent Playwright Chromium tests verifying authoritative UI state, stale response dropping, and tab isolation."""
from __future__ import annotations

import subprocess
import threading
import unittest
from pathlib import Path

from .live_server import start_server


class BrowserUITrustworthinessTests(unittest.TestCase):
    def test_authoritative_selection_stale_drop_and_two_tabs(self) -> None:
        srv, reg = start_server("127.0.0.1", 0)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            script = Path(__file__).with_name("browser_checks.cjs")
            shot = Path("outputs_track_b_v4/ui_fix_verified.png").resolve()
            proc = subprocess.run(
                ["node", str(script), str(port), str(shot)],
                capture_output=True,
                text=True,
                timeout=90,
            )
            if proc.returncode != 0:
                self.fail(f"Browser check failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}")
            self.assertIn("ALL_BROWSER_ASSERTIONS_PASSED", proc.stdout)
            self.assertTrue(shot.is_file())
        finally:
            srv.shutdown()
            srv.server_close()
            reg.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)

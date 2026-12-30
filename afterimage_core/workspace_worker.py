"""Persistent local JSON-lines worker for /api/workspace.

Keeps Python, the native Rapier 3D tabletop worker, and the frozen v6 dense_small (0.47M)
checkpoint warm in memory across requests while keeping every world snapshot stateless.
"""
from __future__ import annotations

import json
import sys
import traceback

from .workspace_engine import UnifiedWorkspaceService


def main() -> None:
    svc = UnifiedWorkspaceService()
    try:
        for raw_line in sys.stdin:
            line = raw_line.strip()
            if not line:
                continue
            req_id = None
            try:
                envelope = json.loads(line)
                if isinstance(envelope, dict) and "__req_id" in envelope and "payload" in envelope:
                    req_id = envelope["__req_id"]
                    msg = envelope["payload"]
                else:
                    msg = envelope
                result = svc.handle(msg)
            except (KeyError, TypeError, ValueError, IndexError, OverflowError, AttributeError) as exc:
                result = {"error": str(exc)[:300] or "Invalid workspace request"}
            except Exception as exc:
                traceback.print_exc(file=sys.stderr)
                result = {"error": f"Workspace worker error: {str(exc)[:240]}"}

            out_obj = {"__req_id": req_id, "result": result} if req_id is not None else result
            sys.stdout.write(json.dumps(out_obj, separators=(",", ":"), allow_nan=False) + "\n")
            sys.stdout.flush()
    finally:
        svc.close()


if __name__ == "__main__":
    main()

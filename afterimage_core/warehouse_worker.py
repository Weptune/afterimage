"""Persistent local JSON-lines worker for /api/warehouse.

Keeps Python and the read-only neural checkpoint warm across requests while keeping every
world snapshot completely stateless and isolated per request. Works without PyTorch when
serving analytical requests.
"""
from __future__ import annotations

import json
import sys
import traceback

from .warehouse_api import run


def main() -> None:
    # Signal ready on stderr/stdout protocol: process newline-delimited JSON requests until EOF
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
            result = run(msg)
        except (KeyError, TypeError, ValueError, IndexError, OverflowError, AttributeError, RecursionError) as exc:
            result = {"error": str(exc)[:240] or "Invalid warehouse request"}
        except Exception as exc:
            traceback.print_exc(file=sys.stderr)
            result = {"error": f"Worker error: {str(exc)[:200]}"}

        out_obj = {"__req_id": req_id, "result": result} if req_id is not None else result
        sys.stdout.write(json.dumps(out_obj, separators=(",", ":"), allow_nan=False) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()

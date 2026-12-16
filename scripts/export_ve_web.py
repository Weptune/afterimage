"""Export Afterimage-VE held-out test showcase replays & headline numbers for website/verifiable_exec.html."""
from __future__ import annotations

import base64
from io import BytesIO
import json
from pathlib import Path
import numpy as np
from PIL import Image

EV = Path("docs/evidence/verifiable-exec")
DEST = Path("website/data/verifiable_exec_demo.json")


def _png_b64(arr: np.ndarray) -> str:
    buf = BytesIO()
    Image.fromarray(arr.astype(np.uint8)).save(buf, format="PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def main():
    bench = json.loads((EV / "benchmark_test.json").read_text(encoding="utf-8"))
    rep = json.loads((EV / "showcase_replays_test.json").read_text(encoding="utf-8"))
    art = np.load(EV / "showcase_replays_test.npz")

    out_replays = {}
    for arch in ("flat_opaque", "stacked_notched", "stacked_opaque"):
        if arch not in rep:
            continue
        ex = rep[arch]
        out_replays[arch] = dict(
            kit_id=ex["kit_id"],
            archetype=arch,
            log_mode=ex["log_mode"],
            sockets=ex["sockets"],
            recover_only=dict(
                ret=round(ex["recover_only"]["ret"], 2),
                teardowns=int(ex["recover_only"]["teardowns"]),
                cost=round(ex["recover_only"]["cost"], 2),
                outcome=ex["recover_only"]["outcome"],
                steps=ex["recover_only"]["steps"],
                frames=[_png_b64(fr) for fr in art[f"{arch}_rec_frames"]],
            ),
            vawm=dict(
                ret=round(ex["vawm"]["ret"], 2),
                teardowns=int(ex["vawm"]["teardowns"]),
                cost=round(ex["vawm"]["cost"], 2),
                outcome=ex["vawm"]["outcome"],
                steps=ex["vawm"]["steps"],
                frames=[_png_b64(fr) for fr in art[f"{arch}_vaw_frames"]],
            ),
        )

    p100 = bench["conditions"]["actions_p100_noisy"]
    z100 = bench["conditions"]["zerolog_p100_noisy"]
    summary = dict(
        n_kits=bench["n_kits"],
        n_trials=bench["n_trials"],
        n_seeds=bench["n_seeds"],
        actions_p100=dict(
            vawm=p100["policies"]["vawm"],
            recover_only=p100["policies"]["recover_only_wm"],
            nominal_blind=p100["policies"]["nominal_blind_wm"],
            covers_last=p100["policies"]["covers_last_wm"],
            always_verify=p100["policies"]["always_verify_wm"],
            oracle_recover_only=p100["policies"]["oracle_recover_only"],
            oracle_vawm=p100["policies"]["oracle_vawm"],
            ci_vs_rec=p100["paired_cis"]["vawm_minus_recover_only_wm"],
            ci_vs_orcrec=p100["paired_cis"]["vawm_minus_oracle_recover_only"],
        ),
        zerolog_p100=dict(
            vawm=z100["policies"]["vawm"],
            recover_only=z100["policies"]["recover_only_wm"],
            ci_vs_rec=z100["paired_cis"]["vawm_minus_recover_only_wm"],
        ),
    )

    DEST.parent.mkdir(parents=True, exist_ok=True)
    DEST.write_text(json.dumps(dict(summary=summary, replays=out_replays)), encoding="utf-8")
    print(f"Exported {DEST} ({DEST.stat().st_size / 1024:.1f} KB, {len(out_replays)} archetypes)")


if __name__ == "__main__":
    main()

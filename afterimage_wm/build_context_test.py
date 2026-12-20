"""Draw a fresh test after locking all learned checkpoints."""
import json

from .build_cascade import digest
from .build_demo import OUT as PREVIOUS, archive, build
from .context_data import OUT
from .suite_worlds import HELD


def generate():
    lock = OUT/"locked.json"
    plan = json.loads(lock.read_text())["protocol"]
    root = OUT/"test"
    build(root, plan["test_per_world"], plan["test_seed"])
    starts = set()
    for folder in (PREVIOUS, root):
        for w in HELD:
            data = archive(folder, w, "inputs")
            for key in ("bodies", "demo_bodies"):
                for b in data[key]:
                    if b.tobytes() in starts:
                        raise ValueError("Repeated test or demonstration start")
                    starts.add(b.tobytes())
    file = root/"manifest.json"
    meta = json.loads(file.read_text())
    meta.update(primary=plan["primary"], controls=plan["secondary"], lock=digest(lock),
                previous=digest(PREVIOUS/"manifest.json"), unique_starts=len(starts))
    file.write_text(json.dumps(meta, indent=2)+"\n")


if __name__ == "__main__":
    generate()

"""Validate the exact material and run membership of a locked contamination study."""
import hashlib
import json
from pathlib import Path

from afterimage.environment import build_map, fingerprint


def digest(data):
    return hashlib.sha256(data).hexdigest()


def source_hash(path):
    # Git checks text out with LF or CRLF depending on the platform.
    return digest(Path(path).read_bytes().replace(b"\r\n", b"\n"))


def load_lock(path, expected):
    data = Path(path).read_bytes().replace(b"\r\n", b"\n")
    if digest(data) != expected:
        raise ValueError("Study manifest differs from the supplied lock digest")
    lock = json.loads(data)
    for name, value in lock["file_sha256"].items():
        if source_hash(name) != value:
            raise ValueError(f"Frozen file changed: {name}")
    return lock


def validate_run(lock, name, seed, persistence, run):
    group = lock["cohorts"][name]
    expected = {
        "checkpoint_sha256": lock["checkpoint_sha256"][f"seed-{seed}"],
        "dev_base": group["seed_start"], "worlds": group["n_worlds"],
        "blind_steps": lock["blind_steps"], "probe_worlds": lock["probe_worlds"],
        "persistence": persistence, "probe_mode": "mixed",
    }
    for field, value in expected.items():
        if run.get(field) != value:
            raise ValueError(f"{name}, seed {seed}: incorrect {field}")


def validate_rows(rows, group):
    maps = {s: fingerprint(build_map(s)[0]) for s in
            range(group["seed_start"], group["seed_start"] + group["n_worlds"])}
    if digest(json.dumps(sorted(maps.values())).encode()) != group["map_fingerprint_sha256"]:
        raise ValueError("Cohort map fingerprints differ from freeze")
    expected = {(s, view) for s in maps for view in ("direct", "partial", "indirect", "none")}
    for row in rows:
        key = row["seed"], row["recontact"]
        if key not in expected or row["fingerprint"] != maps[key[0]] or row["same_real_inputs"] is not True:
            raise ValueError("Duplicate, unexpected or mismatched episode")
        expected.remove(key)
    if expected:
        raise ValueError("Missing cohort rows")

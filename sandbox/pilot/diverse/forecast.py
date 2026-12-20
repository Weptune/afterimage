"""Forward-only JSONL adapter. No dependency on PyTorch or a physics runtime."""
import argparse
import copy
import importlib
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("public", type=Path, help="Directory with worlds.json and inputs.jsonl")
    parser.add_argument("module", help="Importable module exposing predict(request), or stationary")
    parser.add_argument("output", type=Path, help="New JSONL file")
    parser.add_argument("--blind", action="store_true", help="Remove the entire calibration clip")
    args = parser.parse_args()
    sys.path.insert(0, str(Path.cwd()))
    predict = stationary if args.module == "stationary" else importlib.import_module(args.module).predict
    worlds = json.loads((args.public / "worlds.json").read_text(encoding="utf8"))
    with (args.public / "inputs.jsonl").open(encoding="utf8") as src, args.output.open("x", encoding="utf8") as dst:
        for line in src:
            request = json.loads(line)
            key = request.pop("id")
            request["world"] = copy.deepcopy(worlds[request["world"]])
            if args.blind:
                request.pop("calibration")
            paths = predict(request)
            if hasattr(paths, "tolist"):
                paths = paths.tolist()
            print(json.dumps({"id": key, "paths": paths}, allow_nan=False, separators=(",", ":")), file=dst)


def stationary(request):
    positions = [b["pos"] for b in request["world"]["bodies"] if b["dynamic"]]
    return [[positions] * request["frames"] for _ in request["actions"]]


if __name__ == "__main__":
    main()

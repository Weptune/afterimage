"""Build the single Afterimage paper from its standalone source archive."""

from pathlib import Path
import re
from shutil import copyfile
import subprocess
import tempfile
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parent
# Keep the questions in the order that motivates each change of task.
STAGES = (
    "intro", "failure", "recurrence", "junction", "identity", "painted",
    "sequence", "latch", "principle", "carousel", "parity", "mechanism",
    "noisy", "capacity", "active", "matched", "transfer", "second",
    "camera", "calibration", "sensor", "recheck", "monitor", "restore", "twins", "scalecheck",
    "visualscale", "movie", "timingtest", "bay", "pool",
    "fallible", "excluded", "polarity", "stuck",
    "design", "dependence", "challenge",
    "push", "pushcost", "fifth", "outage",
    "unseen", "unnamed", "usestate", "relight", "adaptseq",
    "adaptbound", "delayedq", "rawvision", "recovery", "compose", "priorfull", "dqladder", "dqtrace", "epwmcal", "epwmlearn", "epwmstop", "physicalrecord", "limits", "conclusion",
)


def collect():
    files = {}

    def add(name):
        path = (ROOT / name).resolve()
        key = path.relative_to(ROOT).as_posix()
        files[key] = path.read_bytes()
        return files[key]

    def expand(name):
        source = add(name + ".tex").decode("utf-8-sig")
        source = re.sub(r"(?<!\\)%[^\n]*", "", source)
        for figure in re.findall(r"\\includegraphics(?:\[.*?\])?\{([^}]+)\}", source):
            add(figure)
        return re.sub(r"\\input\{([^}]+)\}", lambda m: expand(m[1]), source)

    body = expand("main")
    labels = re.findall(r"\\label\{([^}]+)\}", body)
    if len(set(labels)) != len(labels):
        raise ValueError("Repeated cross-reference label")
    order = [labels.index("sec:" + name) for name in STAGES]
    if order != sorted(order):
        raise ValueError("Check the experiment order and the reading guide")
    missing = set(re.findall(r"\\(?:page)?ref\{([^}]+)\}", body)) - set(labels)
    if missing:
        raise ValueError(f"Missing cross-references {missing}")
    citations = {key.strip() for group in re.findall(r"\\cite\{([^}]+)\}", body)
                 for key in group.split(",")}
    references = re.findall(r"\\bibitem\{([^}]+)\}", body)
    if citations != set(references) or len(references) != len(citations):
        raise ValueError(f"Check references {citations ^ set(references)} and duplicates")
    if re.search(r"\[\[[^\]]+\]\]|FIXME|TODO", body):
        raise ValueError("Unfinished manuscript placeholder")
    return files


def main():
    files = collect()
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp)
        archive = stage / "afterimage-tex.zip"
        with ZipFile(archive, "w") as bundle:
            for name, content in sorted(files.items()):
                bundle.writestr(ZipInfo(name), content, compress_type=ZIP_DEFLATED)
        clean = stage / "clean"
        with ZipFile(archive) as bundle:
            bundle.extractall(clean)
        subprocess.run(["tectonic", "--keep-logs", "main.tex"], cwd=clean, check=True)
        log = (clean / "main.log").read_text(encoding="utf-8", errors="replace")
        errors = [line for line in log.splitlines()
                  if re.search(r"Overfull|undefined|multiply defined|Missing character", line)]
        if errors:
            raise ValueError("\n".join(errors))
        copyfile(clean / "main.pdf", ROOT / "main.pdf")
        copyfile(archive, ROOT / archive.name)
        print(f"Built paper/main.pdf from {len(files)} source files. "
              f"Checked {len(STAGES)} research stages.")


if __name__ == "__main__":
    main()

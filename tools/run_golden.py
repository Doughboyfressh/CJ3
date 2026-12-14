"""Run one compiled golden program without the checkout's profile or out/ state."""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
NATIVE = Path("examples/native")
GOLDEN = NATIVE / "golden"


def stage_inputs(work, name):
    # Only stage runtime inputs. In particular a fresh Mind must never see
    # its expected transcript. Selfmodel analyzes that historical run.
    if name == "dataworld":
        data = NATIVE / "data/w4a"
        shutil.copytree(ROOT / data, work / data)
    elif name == "swasm":
        shutil.copytree(ROOT / NATIVE / "swasm", work / NATIVE / "swasm")
    elif name.startswith("sw") or name == "mindsvc":
        (work / GOLDEN).mkdir(parents=True)
        for pattern in ("*.sw", "*.json"):
            for fixture in (ROOT / GOLDEN).glob(pattern):
                shutil.copyfile(fixture, work / GOLDEN / fixture.name)
    elif name in ("replay", "replayscorecheck", "selfmodel"):
        (work / GOLDEN).mkdir(parents=True)
        fixture = GOLDEN / ("mind.out" if name == "selfmodel" else "replay-trace.txt")
        shutil.copyfile(ROOT / fixture, work / fixture)


def run(name):
    suffix = ".exe" if os.name == "nt" else ""
    binary = ROOT / "out" / f"t_{name}{suffix}"
    stdin = ROOT / GOLDEN / f"{name}.in"
    with tempfile.TemporaryDirectory(prefix="golden-", dir=ROOT / "out") as directory:
        work = Path(directory)
        (work / "out").mkdir()
        stage_inputs(work, name)
        with open(stdin if stdin.is_file() else os.devnull, "rb") as source:
            return subprocess.run([binary], cwd=work, stdin=source).returncode


if __name__ == "__main__":
    sys.exit(run(sys.argv[1]))

"""Capture one native Body explore episode and write a standalone HTML replay.

Run python3 tools/body_replay.py out/chat out/body.html from the repository.
Only the observations in Body trace enter the replay.
"""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile


LIMITS = {
    "x": (0, 11), "left_foot": (0, 11), "right_foot": (0, 11),
    "sound": (-1, 1), "loudness": (1, 13), "pressure": (0, 13),
    "reach": (0, 1), "contact": (0, 1), "grip": (0, 1),
    "raised": (0, 1), "fingers": (0, 10), "effort": (0, 12), "fresh": (0, 1),
    "shoulder": (0, 180), "elbow": (0, 180), "trunk": (-90, 90),
    "left_knee": (0, 180), "right_knee": (0, 180),
    "energy": (0, 100), "temperature": (0, 100), "balance": (0, 100),
    "fatigue": (0, 100), "tick": (0, 1_000_000),
}


def validate(trace):
    if not isinstance(trace, dict) or not isinstance(trace.get("summary"), str):
        raise ValueError("missing body summary")
    frames = trace.get("frames")
    if not isinstance(frames, list) or not 1 <= len(frames) <= 1024:
        raise ValueError("expected 1 to 1024 recorded frames")
    for i, frame in enumerate(frames):
        if (not isinstance(frame, dict) or not isinstance(frame.get("action"), str)
                or type(frame.get("steps")) is not int or not 0 <= frame["steps"] <= 1_000_000):
            raise ValueError(f"invalid motor command at frame {i}")
        sense = frame.get("sense")
        if not isinstance(sense, dict) or not isinstance(sense.get("event"), str) or "target" not in sense:
            raise ValueError(f"missing observations at frame {i}")
        fields = LIMITS if sense["target"] is None else {**LIMITS, "target": (1, 12)}
        for key, (lo, hi) in fields.items():
            value = sense.get(key)
            if type(value) is not int or not lo <= value <= hi:
                raise ValueError(f"invalid {key} at frame {i}")


def capture(chat):
    with tempfile.TemporaryDirectory() as folder:
        profile = Path(folder) / ".pi-profile"
        profile.mkdir()
        (profile / "active").write_bytes(b"1\n")
        result = subprocess.run([Path(chat).resolve()], cwd=folder, check=True, capture_output=True,
                                input="Body explore\nBody trace\n", encoding="utf-8", timeout=60)
    lines = [line for line in result.stdout.splitlines() if line.startswith("{")]
    if len(lines) != 1:
        raise ValueError("expected one Body trace response from the native chat binary")
    return json.loads(lines[0])


def render(trace):
    validate(trace)
    template = Path(__file__).with_suffix(".html").read_text(encoding="utf-8")
    # Even a literal closing script tag must remain data inside the document.
    data = json.dumps(trace, ensure_ascii=True, separators=(",", ":"), allow_nan=False)
    return template.replace("@@TRACE@@", data.replace("<", r"\u003c"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chat", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.suffix.lower() not in (".html", ".htm") or args.output.resolve() == args.chat.resolve():
        parser.error("choose a separate .html file for the replay")
    try:
        html = render(capture(args.chat))
        args.output.write_text(html, encoding="utf-8")
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

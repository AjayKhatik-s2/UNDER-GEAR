"""Break safeguards one at a time, in a temporary copy, and require a named test to fail each time.

    python scripts/mutation_check.py        # takes several minutes; needs no GPU, model or real video
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MUTANTS = [  # file, original text, broken text
    ("bogie/reconstruction.py", "if reference is None:\n            reasons.append", "if False:\n            reasons.append"),
    ("bogie/reconstruction.py", "status = UNCERTAIN if reasons else CONFIRMED", "status = CONFIRMED"),
    ("tracking/odometry.py", "-self.direction * (scene.cx(o) - p[0])", "(scene.cx(o) - p[0])"),
    ("tracking/odometry.py", "if nxt is not None and nxt - tail <= max_gap", "if nxt is not None"),
    ("tracking/wheel_tracker.py", "target = o\n", "target = None\n"),
    ("tracking/core.py", "    if best:\n            absorb", "    if False:\n            absorb"),
    ("tracking/core.py", "abs(v - m) > 0.5 * abs(m)", "False"),
    ("utils/geometry.py", "return d.bbox[2] - w / 2 if left else d.bbox[0] + w / 2", "return d.cx"),
    ("utils/types.py", "if not isinstance(t, WheelTrack):", "if False:"),
    ("association/engine.py", "if b.status != CONFIRMED:\n            why", "if False:\n            why"),
    ("pipeline.py", "wheel_dets = {f: [x for x in ds if x.class_name == wheel]",
     'wheel_dets = {f: [x for x in ds if x.class_name != "big_spring"]'),
    ("storage/store.py", 'bad = part[0]["frame"] != start + len(rows)', "bad = False"),
    ("input/video.py", 'yield Frame(j, j / info.fps, None, "DECODE_FAILED")\n            pending', "pass\n            pending"),
    ("validation/outputs.py", "if n != frames:", "if False:"),
    ("detection/checkpoint.py", "if missing or unexpected or differing:", "if False:"),
    ("detection/checkpoint.py", "if expected.numel() == 0 and same_tensor(held, expected):", "if True:"),
    ("detection/checkpoint.py", ".items() if k in loaded and same_tensor(loaded[k], v)}", ".items()}"),
    ("detection/rfdetr_detector.py", 'if requested == "auto" or allow_cpu:', "if True:"),
    ("scripts/validate_gcp.py", "need(mapping == EXPECTED_CLASSES,", "need(True,"),
    ("scripts/validate_gcp.py", 'need(res.get("statistics"),', "need(True,"),
    ("scripts/validate_gcp.py", "need(sorted(set(accept_undetected or [])) == missing,", "need(True,"),
    ("scripts/validate_gcp.py", 'at = [r for r in usable if r["precision"] == configured]', "at = usable"),
    ("scripts/validate_gcp.py", "if (x.conf >= thr) != (y.conf >= thr):", "if False:"),
]


def failed_tests(root: Path, *extra: str) -> tuple[int, list[str], str]:
    r = subprocess.run([sys.executable, "-m", "pytest", "tests", "-q", "-p", "no:cacheprovider", *extra], cwd=root,
                       capture_output=True, text=True, encoding="utf-8", errors="replace")
    return r.returncode, [x for x in r.stdout.splitlines() if x.startswith("FAILED")], r.stdout


def main() -> int:
    survived = 0
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / ROOT.name
        shutil.copytree(ROOT, work, ignore=shutil.ignore_patterns("__pycache__", "output", ".pytest_cache"))
        code, _, out = failed_tests(work)
        print("baseline:", out.strip().splitlines()[-1], flush=True)
        if code:
            print(out[-4000:])
            return 1
        for name, old, new in MUTANTS:
            p = work / name
            text = p.read_text(encoding="utf-8")
            if text.count(old) < 1:
                print(f"NO MATCH  {name}: {old[:50]!r}", flush=True)
                survived += 1
                continue
            p.write_text(text.replace(old, new, 1), encoding="utf-8")
            _, failed, _ = failed_tests(work, "-x")
            p.write_text(text, encoding="utf-8")
            survived += not failed
            print(f"{'caught   ' if failed else 'SURVIVED '} {name}: {old[:45]!r} {failed[0].split('::')[-1][:80] if failed else ''}", flush=True)
    print(f"{len(MUTANTS) - survived} of {len(MUTANTS)} caught")
    return 1 if survived else 0


if __name__ == "__main__":
    sys.exit(main())

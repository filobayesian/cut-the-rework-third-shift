"""Cross-fitting protocol for the frozen reference and candidate."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REFERENCE = ROOT / "reference/second_shift"
ENTRIES = {"second": REFERENCE, "third": ROOT}


def verify_reference():
    files = (ROOT / "reference/sha256.txt").read_text().splitlines()
    for line in files:
        expected, name = line.split("  ", 1)
        if hashlib.sha256((REFERENCE / name).read_bytes()).hexdigest() != expected:
            raise ValueError(f"Frozen Second Shift changed in {name}")
    expected_paths = {line.split("  ", 1)[1] for line in files}
    actual_paths = {
        p.relative_to(REFERENCE).as_posix()
        for p in REFERENCE.rglob("*")
        if p.is_file() and "__pycache__" not in p.parts
    }
    if expected_paths != actual_paths:
        raise ValueError(f"Unexpected reference files {actual_paths ^ expected_paths}")


def metadata(p):
    return json.loads((p / "company.json").read_bytes())


def fold(p, split):
    if split == "company":
        return "company-" + p.name
    if split == "industry":
        return "industry-" + metadata(p)["industry"]
    return "all"


def cmd(version, kit, model, entry=None):
    return [
        sys.executable,
        "-B",
        "-S",
        str(ROOT / "experiments/folds.py"),
        "--entry",
        str(entry or ENTRIES[version]),
        "--kit",
        str(kit),
        "--model",
        str(model),
    ]


def execute(args):
    env = dict(os.environ, PYTHONHASHSEED="47", PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONPATH", None)
    subprocess.run(args, check=True, env=env)


def refit(kit, work, versions, splits, workers):
    sources = sorted(p for p in (kit / "data/train").iterdir() if (p / "company.json").is_file())
    names = sorted({fold(p, split) for split in splits for p in sources})
    args = [
        cmd(v, kit, work / v / (name + ".json")) + ["--fold", name]
        for name in names
        for v in versions
    ]
    with ThreadPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(execute, args), 1):
            if i % 5 == 0 or i == len(args):
                print("Verified fits", i, "of", len(args), flush=True)
    return {
        v: {n: json.loads((work / v / (n + ".info.json")).read_bytes()) for n in names}
        for v in versions
    }

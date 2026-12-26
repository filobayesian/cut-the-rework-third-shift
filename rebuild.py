# Modified for Third Shift, Round 2. Based on Second Shift by Filippo Gombac.
"""Reproduce the model, comparison reports and submission from the official ZIP files."""
from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

from audit import fingerprint
from experiments.fit import ROOT, verify_reference
from shift.data import load, rows


def verify_inputs(target):
    if (target / "baselines/train_vocab.json").read_bytes() != (
        ROOT / "vocabulary.json"
    ).read_bytes():
        raise ValueError("Vocabulary differs from the original public kit")
    for folder, count in (("train", 14), ("dev", 4), ("open_round", 18)):
        companies = sorted(
            p for p in (target / "data" / folder).iterdir() if (p / "company.json").is_file()
        )
        if len(companies) != count:
            raise ValueError(f"{folder} has {len(companies)} companies")
        for p in companies:
            if (p / "truth").exists() != (folder != "open_round"):
                raise ValueError(f"Incorrect answer boundary for {p.name}")
            seq = [r["seq"] for r in rows(p / "context/approver/corrections.jsonl")]
            if seq != list(range(1, len(seq) + 1)):
                raise ValueError(f"{p.name} corrections out of order. Use the corrected kit.")


def unpack(kit, target):
    """Check all bytes before extracting the official archives into a clean tree."""
    target = Path(target).resolve()
    if target.exists() and any(target.iterdir()):
        raise FileExistsError("Use an empty directory for kit extraction")
    files = []
    for line in (ROOT / "kit.sha256").read_text().splitlines():
        expected, name = line.split()
        path = Path(kit) / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f"{name} differs from kit.sha256. Check the revision and the O09 fix.")
        files.append(path)
    if len(files) != 8:
        raise ValueError("Expected eight official archives")
    for path in files:
        with zipfile.ZipFile(path) as archive:
            for info in archive.infolist():
                resolved = (target / info.filename).resolve()
                if (
                    not resolved.is_relative_to(target)
                    or (info.external_attr >> 16) & 0o170000 == 0o120000
                ):
                    raise ValueError(f"Unsafe archive member {info.filename}")
                if not info.is_dir() and resolved.exists():
                    raise ValueError(f"Duplicate archive entry {info.filename}")
            archive.extractall(target)
    verify_inputs(target)
    print("Verified and unpacked eight archives including the corrected O09 file.", flush=True)


def check_release(out):
    """The measurements may vary. Every fitted byte and prediction must match."""
    reports = out / "reports"
    for filename in ("model.json", "reports/scorecard.html", "reports/BENCHMARKS.md"):
        if (out / filename).read_bytes() != (ROOT / filename).read_bytes():
            raise ValueError(f"Rebuild differs in {filename}")
    deterministic = (
        "dev",
        "standalone",
        "holdout",
        "comparison",
        "companies",
        "stress",
        "history",
        "wording",
        "example",
        "ablations",
        "audit",
        "isolation",
    )
    for name in deterministic:
        f = Path("reports") / (name + ".json")
        if load(out / f) != load(ROOT / f):
            raise ValueError(f"Different report {name}")
    released = load(ROOT / "reports/timing.json")
    fresh = load(reports / "timing.json")
    if fresh["differences"] != released["differences"]:
        raise ValueError("Different Round 2 prediction comparisons")
    for version in ("second", "third"):
        if fresh[version]["runs"][0]["fingerprint"] != released[version]["runs"][0]["fingerprint"]:
            raise ValueError(f"Timing run predictions changed for {version}")
    if fingerprint(out / "submission") != fingerprint(ROOT / "submission"):
        raise ValueError("Rebuilt submission differs from release")
    print(
        "Matched the model, reports, scorecard, both serial prediction sets and every submission file."
    )


def rebuild(kit, out, check=False, workers=4):
    verify_reference()
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Choose an empty output directory for a fresh build")
    out.mkdir(parents=True, exist_ok=True)
    env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    env.pop("PYTHONPATH", None)

    def run(*args):
        subprocess.run([sys.executable, "-B", "-S", *map(str, args)], cwd=ROOT, env=env, check=True)

    reports = out / "reports"
    model = out / "model.json"
    with tempfile.TemporaryDirectory() as work:
        source = Path(work) / "round-2"
        unpack(kit, source)
        env["ROUND_2_KIT"] = str(source)
        run("train.py", "--kit", source, "--out", model, "--report", reports / "training.json")
        if model.read_bytes() != (ROOT / "model.json").read_bytes():
            raise ValueError("Refitted model differs from release")
        run("-m", "unittest", "discover", "-s", "tests")
        run("export.py", "--data", source / "data/open_round", "--out", out, "--model", model)
        run(
            "audit.py",
            "--kit",
            source,
            "--root",
            out,
            "--model",
            model,
            "--replay",
            "--report",
            reports / "audit.json",
        )
        run("timing.py", "--kit", source, "--release", out, "--out", reports / "timing.json")
        run(
            "isolation.py",
            "--kit",
            source,
            "--root",
            out,
            "--model",
            model,
            "--workers",
            workers,
            "--out",
            reports / "isolation.json",
        )
        run("compare.py", "--kit", source, "--out", reports, "--workers", workers)
        run("wording_check.py", "--kit", source, "--out", reports / "wording.json")
        run(
            "history_check.py",
            "--kit",
            source,
            "--out",
            reports / "history.json",
            "--workers",
            workers,
        )
        run("benchmark.py", "--kit", source, "--model", model, "--out", reports)
        for test in ("stress", "ablations", "example"):
            run(
                test + ".py", "--kit", source, "--model", model, "--out", reports / (test + ".json")
            )
        run("scorecard.py", "--reports", reports)
    if check:
        check_release(out)
    print("Rebuilt", out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--kit", type=Path, required=True, help="Directory with the eight pinned ZIP files"
    )
    parser.add_argument("--out", type=Path, required=True, help="Fresh local output directory")
    parser.add_argument("--workers", type=int, default=4, help="Parallel evaluation workers")
    parser.add_argument(
        "--check", action="store_true", help="Compare the deterministic outputs with this entry"
    )
    args = parser.parse_args()
    rebuild(args.kit.resolve(), args.out.resolve(), args.check, args.workers)

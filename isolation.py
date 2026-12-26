"""Replay each condition with only its allowed files in a temporary working tree."""

from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import islice
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from audit import ROOT, fingerprint, require
from shift.data import ARMS, CURVE, dump, rows


def copy_inputs(source, target, arm):
    """Strip inputs before launching the predictor. Only the copy is altered."""
    omit = ["truth"]
    if arm == "card_off":
        omit.append("company_card.md")
    if arm == "off":
        omit.append("context")
    if arm in ("on", "untrained") or arm in CURVE:
        omit.append("approver")
    shutil.copytree(source, target, ignore=shutil.ignore_patterns(*omit))
    if arm in CURVE:
        n = int(arm.split("/n")[1])
        name = "context/approver/corrections.jsonl"
        (target / name).parent.mkdir()
        with (source / name).open("rb") as f:
            prefix = list(islice(f, n))
        require(len(prefix) == n, "Missing rows in the correction prefix")
        (target / name).write_bytes(b"".join(prefix))
    if arm == "off":
        # Retain row positions because event drafts refer to line numbers.
        for f in (target / "events").glob("*.jsonl"):
            dump(
                f,
                [
                    {"type": "person_context"} if row["type"] == "person_context" else row
                    for row in rows(f)
                ],
            )


def replay(kit, release, model, workers):
    companies = sorted(
        p for p in (kit / "data/open_round").iterdir() if (p / "company.json").is_file()
    )
    names = {p.name: "company-" + sha256(p.name.encode()).hexdigest()[:10] for p in companies}
    require(len(set(names.values())) == 18, "Expected 18 separate companies")
    env = {
        k: v
        for k, v in os.environ.items()
        if k in ("LANG", "LC_ALL", "PATH", "TMPDIR", "SYSTEMROOT")
    }
    checks = {}
    for arm in ARMS:
        expected = release / "submission" / arm
        require(
            set(p.name for p in expected.iterdir()) == set(names), f"Unexpected companies for {arm}"
        )
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / "shift").mkdir()
            for f in (ROOT / "shift").glob("*.py"):
                shutil.copyfile(f, work / "shift" / f.name)
            for name in ("run.py", "vocabulary.json"):
                shutil.copyfile(ROOT / name, work / name)
            if arm != "untrained":
                shutil.copyfile(model, work / "model.json")
            for p in companies:
                copy_inputs(p, work / "data" / names[p.name], arm)
            subprocess.run(
                [
                    sys.executable,
                    "-E",
                    "-s",
                    "-B",
                    "-S",
                    "run.py",
                    "--data",
                    "data",
                    "--out",
                    "predictions",
                    "--arm",
                    arm,
                    "--workers",
                    str(workers),
                ],
                cwd=work,
                env=env,
                check=True,
            )
            output = work / "predictions"
            require(
                set(p.name for p in output.iterdir()) == set(names.values()),
                "Missing renamed company",
            )
            for original, alias in names.items():
                (output / alias).rename(output / original)
            digest = fingerprint(output)
            require(
                digest == fingerprint(expected),
                f"Predictions differ with restricted inputs for {arm}",
            )
            checks[arm] = {"matches": len(companies), "sha256": digest}
            print(arm, len(companies), "matches", flush=True)
    return {
        "scope": "Renamed input directories and minimal file copies. No fitted model for untrained. Restricted files absent before inference. The test checks file dependencies within the copied working directory.",
        "matched_company_folders": sum(c["matches"] for c in checks.values()),
        "arms": checks,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", type=Path, required=True, help="Extracted kit")
    parser.add_argument("--root", type=Path, default=ROOT, help="Directory containing submission/")
    parser.add_argument("--model", type=Path, default=ROOT / "model.json")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    dump(args.out, replay(args.kit, args.root, args.model, args.workers))

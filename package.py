"""Build a reproducible local ZIP with a per-file manifest. No publication step."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import tempfile
import zipfile

from audit import fingerprint
from experiments.fit import ROOT, verify_reference
from scorecard import read
from shift.data import load

ENTRY = """
.gitignore LICENSE NOTICE README.md WRITEUP.md run.json cost.json
docs/.nojekyll docs/index.html
kit.sha256 vocabulary.json model.json
ablations.py audit.py benchmark.py compare.py example.py export.py history_check.py isolation.py
package.py rebuild.py reproduce.py review.py review_checks.py run.py scorecard.py stress.py timing.py train.py wording_check.py
reference/README.md reference/sha256.txt
experiments/rewrites.json experiments/scorecard.html experiments/sector_lock.sha256 experiments/freight_lock.sha256
experiments/archive/reading_before_freight.py.txt experiments/archive/freight_digests.json
experiments/archive/reading.py.txt experiments/archive/lexicon.py.txt experiments/archive/scan.py.txt experiments/archive/sector_digests.json
reports/scorecard.html reports/preview.png reports/BENCHMARKS.md
reports/ablations.json reports/audit.json reports/companies.json reports/comparison.json
reports/dev.json reports/example.json reports/history.json reports/holdout.json reports/standalone.json
reports/stress.json reports/timing.json reports/training.json
reports/wording.json reports/isolation.json
""".split()
MANIFEST = "release.sha256"


def files():
    """Only ship entry files. Keep the official input archives and all scratch files out."""
    verify_reference()
    reports = read(ROOT / "reports")
    if (ROOT / "docs/index.html").read_bytes() != (ROOT / "reports/scorecard.html").read_bytes():
        raise ValueError("Copy reports/scorecard.html to docs/index.html before packaging")
    audit = reports["audit"]
    model = sha256((ROOT / "model.json").read_bytes()).hexdigest()
    if any(load(ROOT / f)["model_sha256"] != model for f in ("cost.json", "reports/training.json")):
        raise ValueError("The measured or fitted model differs from this release")
    if load(ROOT / "run.json")["jobs"] != list(range(1, 9)):
        raise ValueError("Missing job declaration")
    if fingerprint(ROOT / "submission") != audit["submission_sha256"]:
        raise ValueError("Submission changed since audit")
    restricted = load(ROOT / "reports/isolation.json")
    if restricted["matched_company_folders"] != audit["replayed"] or any(
        result["sha256"] != audit["by_arm"][arm]["sha256"]
        for arm, result in restricted["arms"].items()
    ):
        raise ValueError("Restricted-input replays differ from the audited predictions")
    selected = {ROOT / name for name in ENTRY}
    for folder in ("shift", "tests", "experiments"):
        selected.update((ROOT / folder).glob("*.py"))
    for line in (ROOT / "reference/sha256.txt").read_text().splitlines():
        selected.add(ROOT / "reference/second_shift" / line.split("  ", 1)[1])
    predictions = {
        f
        for f in (ROOT / "submission").rglob("*")
        if f.is_file() and f.suffix in (".json", ".jsonl")
    }
    if len(predictions) != audit["files"]:
        raise ValueError("Unexpected submission files")
    selected.update(predictions)
    for f in sorted(selected):
        if not f.is_file() or f.is_symlink() or f.resolve() != f:
            raise ValueError(f"Missing file or link in release {f}")
        yield f.relative_to(ROOT).as_posix(), f


def manifest(entries):
    return "".join(f"{sha256(p.read_bytes()).hexdigest()}  {name}\n" for name, p in entries).encode(
        "utf-8"
    )


def check_zip(path, entries):
    expected = manifest(entries)
    with zipfile.ZipFile(path) as archive:
        if archive.namelist() != [n for n, p in entries] + [MANIFEST]:
            raise ValueError("Unexpected file list")
        if archive.read(MANIFEST) != expected:
            raise ValueError("Manifest differs from the release")
        for name, f in entries:
            if archive.read(name) != f.read_bytes():
                raise ValueError(f"Archive differs at {name}")
    print(f"Verified {len(entries)} files plus {MANIFEST}")
    print(f"{sha256(path.read_bytes()).hexdigest()}  {path.name}")


def package(path, check_only):
    entries = list(files())
    if not check_only:
        if path.suffix.lower() != ".zip" or path.exists():
            raise ValueError("Choose a fresh .zip output filename or use --check")
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            stage = Path(tmp) / path.name
            with zipfile.ZipFile(stage, "x", compression=zipfile.ZIP_DEFLATED) as archive:

                def add(name, data):
                    info = zipfile.ZipInfo(name, (2026, 12, 26, 0, 0, 0))
                    info.create_system = 3
                    info.external_attr = 0o100644 << 16
                    archive.writestr(
                        info, data, compress_type=zipfile.ZIP_DEFLATED, compresslevel=9
                    )

                for name, p in entries:
                    add(name, p.read_bytes())
                add(MANIFEST, manifest(entries))
            check_zip(stage, entries)
            stage.rename(path)
    else:
        check_zip(path, entries)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, required=True, help="Fresh ZIP path, or existing release with --check"
    )
    parser.add_argument(
        "--check", action="store_true", help="Verify all archived bytes against the current entry"
    )
    args = parser.parse_args()
    package(args.out.resolve(), args.check)

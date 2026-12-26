"""One isolated process per model or held-out group, invoked by compare.py."""

from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path


def fit(entry, kit, name, model_file):
    from shift.data import dump, load
    from train import train

    source = sorted(p for p in (kit / "data/train").iterdir() if (p / "company.json").is_file())
    if name.startswith("company-"):
        source = [p for p in source if p.name != name.removeprefix("company-")]
    elif name.startswith("industry-"):
        source = [
            p
            for p in source
            if load(p / "company.json")["industry"] != name.removeprefix("industry-")
        ]
    elif name != "all":
        raise ValueError(name)
    if not source or (name != "all" and len(source) >= 14):
        raise ValueError(f"Bad training split for {name}")
    params = train(kit, source)
    dump(model_file, params)
    if name == "all" and model_file.read_bytes() != (entry / "model.json").read_bytes():
        raise ValueError(f"{entry.name} did not reproduce its released weights")
    return dict(
        companies=[p.name for p in source],
        sha256=hashlib.sha256(model_file.read_bytes()).hexdigest(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--entry", type=Path, required=True)
    parser.add_argument("--kit", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--fold")
    parser.add_argument("--batch", type=Path)
    opt = parser.parse_args()
    sys.path.insert(0, str(opt.entry))
    from shift.data import dump, load
    from shift.predict import Prediction

    if opt.fold:
        record = fit(opt.entry, opt.kit, opt.fold, opt.model)
        dump(opt.model.with_suffix(".info.json"), record)
    if opt.batch:
        model = load(opt.model)
        for item in load(opt.batch):
            src = Path(item["input"])
            if (src / "truth").exists():
                raise RuntimeError(f"Reference answers present in inference directory {src}")
            try:
                pred = Prediction(src, model, item["arm"])
                pred.write(Path(item["out"]))
                del pred
            except (TypeError, AttributeError) as error:
                # The published code can assume column order when a flag is
                # all zero. Keep that failure visible on shuffled exports.
                if not item["legacy_columns"]:
                    raise
                dump(
                    Path(item["out"]) / "failure.json",
                    {"failure": type(error).__name__, "message": str(error)},
                )


if __name__ == "__main__":
    main()

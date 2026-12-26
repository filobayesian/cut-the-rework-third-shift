"""Reproduce the pension transfer example from the public D01 vocabulary test."""

from __future__ import annotations

import argparse
import tempfile
from pathlib import Path

from experiments.fit import ROOT, REFERENCE, verify_reference
from experiments.scenarios import transform
from shift.data import dump, index, load
from shift.lexicon import layout, signature, split
from shift.predict import Prediction
from reference.second_shift.shift.predict import Prediction as Frozen


def observed_label(pred, step, record):
    lex = pred.scan.lex
    labels = []
    for system, data in pred.co.logs.items():
        if not data:
            continue
        extract = layout(data, lex.title)
        for r in data:
            if (r["process"], r["entity"]) != (record["pid"], record["entity"]):
                continue
            desc, _, _, manual, runs, *_ = extract(r)
            text = desc.lower()
            a, o = signature(text) or split(text, lex.actions, lex.objects)
            if runs and (lex.actions[a], lex.objects[o]) == (step.act, step.obj):
                labels.append((manual not in (True, "yes", "Y", "1"), runs, desc))
    _, runs, desc = max(labels)
    return dict(log=desc, runs=runs)


def run(kit, model):
    verify_reference()
    src = kit / "data/dev/D01"
    key = "PR41-E1-01"
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        for case in ("original", "new_terms"):
            transform(src, root / case, case, model["vocab"])
        before = Frozen(root / "original", load(REFERENCE / "model.json"))
        second = Frozen(root / "new_terms", load(REFERENCE / "model.json"))
        third = Prediction(root / "new_terms", model)
    step = third.scan.mapping[key]
    base = index(before.co.checks, "src")
    current = index(third.co.checks, "src")
    records = []
    for s in step.srcs:
        row = current[s]
        records.append(
            dict(
                src=s,
                entity=row["entity"],
                old=base[s]["name"],
                name=row["name"],
                **observed_label(third, step, row),
            )
        )
    contract = third.jobs[4][step.key]
    capsule = third.jobs[5][step.key]
    history = [
        r
        for r in third.co.approved[4]
        if r["src"] in current and third.scan.mapping[r["src"]].act == step.act
    ]
    # Only now open the public key for a check. Nothing is passed back to inference.
    truth = src / "truth"
    source = load(truth / "map.json")["src"]
    cid = source[key]
    expected = {s for s, c in source.items() if c == cid}
    checks = dict(
        group=expected == set(step.srcs),
        mode=third.jobs[3][step.key] == load(truth / "job3.json")["rows"][cid],
        contract=contract == load(truth / "job4.json")[cid],
        capsule=capsule == load(truth / "job5.json")["rows"][cid],
    )
    if not all(checks.values()):
        raise ValueError(f"Example failed public checks {checks}")
    return dict(
        company=src.name,
        scenario="new_terms",
        process=third.co.procs[step.pid]["name"],
        records=records,
        approved_skills=[r["skill"] for r in history],
        found={
            "second_original": len(expected & before.scan.rows.keys()),
            "second_new": len(expected & second.scan.rows.keys()),
            "third_new": len(expected & third.scan.rows.keys()),
        },
        mode=third.jobs[3][step.key]["mode"],
        contract=contract,
        capsule=capsule,
        verified=checks,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--kit", type=Path, required=True)
    p.add_argument("--model", type=Path, default=ROOT / "model.json")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    dump(args.out, run(args.kit.resolve(), load(args.model)))

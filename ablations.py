"""Public practice ablations. The evaluator alone sees the answer directory."""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from compare import aggregate, evaluate
from benchmark import make_standalone
from experiments.fit import ROOT, REFERENCE, verify_reference
from experiments.scenarios import transform
from shift import alignment, uncertainty, plan
from reference.second_shift.shift.workload import forecast_volumes as old_forecast
from shift.data import dump, load
from shift.predict import Prediction
from shift.process import Processes
from reference.second_shift.shift.predict import Prediction as Frozen
from reference.second_shift.shift.process import Processes as OldProcesses

EXPERIMENTS = (
    ("original", "full", ["round_a_contract", "no_paper", "approval_only", "round_a_forecast"]),
    ("job4", "full", ["round_a_contract", "no_paper", "approval_only"]),
    ("rewrite_1", "full", ["no_reader"]),
    ("opaque", "off", ["no_reader"]),
    ("transfer", "off", ["no_signals", "actions_only", "objects_only"]),
    ("transfer", "full", ["no_reader", "approval_only", "no_signals"]),
)


def predict(source, model, arm, variant):
    params = dict(model)
    if variant == "second":
        return Frozen(source, load(REFERENCE / "model.json"), arm)
    if variant == "round_a_forecast":
        with patch.object(plan, "forecast_volumes", lambda scan, *args: old_forecast(scan)):
            return Prediction(source, params, arm)
    if variant == "round_a_contract":
        with patch.object(Processes, "contract", OldProcesses.contract):
            return Prediction(source, params, arm)
    if variant == "approval_only":
        from functools import partial

        with patch.object(uncertainty, "select", partial(uncertainty.select, safeguards=False)):
            return Prediction(source, params, arm)
    if variant == "no_paper":
        params.pop("paper_judgement")
    if variant == "no_reader":
        params.pop("reader")
    if variant in ("no_signals", "objects_only"):
        params.pop("behaviour")
    if variant in ("no_signals", "actions_only"):
        with patch.object(alignment, "evidence", return_value=()):
            return Prediction(source, params, arm)
    return Prediction(source, params, arm)


def run(kit, model):
    verify_reference()
    sys.path.insert(0, str(kit))
    companies = sorted(p for p in (kit / "data/dev").iterdir() if (p / "company.json").is_file())
    results = {}
    with tempfile.TemporaryDirectory() as work:
        for case, arm, variants in EXPERIMENTS:
            name = f"{case}/{arm}"
            result = {v: [] for v in ("second", *variants, "third")}
            for p in companies:
                src = Path(work) / name / "input" / p.name
                if case == "job4":
                    make_standalone(p, src, 4)
                else:
                    transform(p, src, case, model["vocab"])
                for version, records in result.items():
                    out = Path(work) / name / version / p.name
                    predict(src, model, arm, version).write(out)
                    records.append(evaluate(dict(input=src, out=out, truth=p / "truth")))
            results[name] = {k: aggregate(v) for k, v in result.items()}
            print(
                name,
                {k: r.get("out_of_90", r["graded"].get("4")) for k, r in results[name].items()},
                flush=True,
            )
    return dict(companies=[p.name for p in companies], results=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=ROOT / "model.json")
    opt = parser.parse_args()
    dump(opt.out, run(opt.kit.resolve(), load(opt.model)))

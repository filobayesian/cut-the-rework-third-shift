"""Paired CPU timing and output differences on the unlabelled Round 2 inputs.

Each invocation starts a new interpreter. Alternate order within pairs, use
one worker, and include loading inputs, inference and writing predictions.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

from audit import fingerprint
from experiments.fit import ENTRIES, verify_reference
from shift.data import dump, load, rows


def run_once(entry, data, out, seed):
    env = dict(os.environ, PYTHONHASHSEED=str(seed), PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONPATH", None)
    timing = out.with_suffix(".json")
    cmd = [
        sys.executable,
        "-B",
        "-S",
        str(entry / "run.py"),
        "--data",
        str(data),
        "--out",
        str(out),
        "--arm",
        "full",
        "--workers",
        "1",
        "--timings",
        str(timing),
    ]
    start = time.perf_counter()
    subprocess.run(cmd, check=True, env=env, cwd=entry, stdout=subprocess.DEVNULL)
    elapsed = time.perf_counter() - start
    return dict(
        batch_seconds=round(elapsed, 6), worker_seconds=load(timing), fingerprint=fingerprint(out)
    )


def logical_rows(company):
    """Match emitted rows by public key. Group labels are arbitrary strings."""
    result = defaultdict(dict)
    for f in sorted(company.rglob("*.json*")):
        path = f.relative_to(company).as_posix()
        job = path.split("/")[0].split("_")[0].split(".")[0]
        if f.suffix == ".json":
            obj = load(f)
            if job == "job2":
                for name, group in obj.items():
                    for k, v in group.items():
                        result[job][path, name, k] = v
            else:
                result[job][path] = obj
        else:
            data = rows(f)
            if job == "job1":
                groups = defaultdict(list)
                for r in data:
                    groups[r["process"], r["group"]].append(r["src"])
                for r in data:
                    r["group"] = sorted(groups[r["process"], r["group"]])
            for r in data:
                key = next(r[k] for k in ("src", "rid", "did") if k in r)
                if (path, key) in result[job]:
                    raise ValueError(f"Duplicated key in {f}")
                result[job][path, key] = r
    return result


def compare_files(a, b, names):
    totals = defaultdict(Counter)
    for name in names:
        x = logical_rows(a / name)
        y = logical_rows(b / name)
        for job in sorted(x.keys() | y.keys()):
            left, right = x[job], y[job]
            r = totals[job]
            r["companies"] += 1
            r["changed_companies"] += int(left != right)
            r["key_union"] += len(left.keys() | right.keys())
            r["only_second"] += len(left.keys() - right.keys())
            r["only_third"] += len(right.keys() - left.keys())
            r["different_values"] += sum(left[k] != right[k] for k in left.keys() & right.keys())
    return dict(sorted(totals.items()))


def measure(kit, pairs=4, release=None):
    if pairs <= 0 or pairs % 2:
        raise ValueError("An even number of pairs is required to balance order.")
    verify_reference()
    sys.path.insert(0, str(kit))
    from ctr2 import validate

    data = kit / "data/open_round"
    names = sorted(p.name for p in data.iterdir() if (p / "company.json").is_file())
    trials = defaultdict(list)
    order = []
    results = dict(
        device=platform.machine(),
        os=platform.system(),
        python=platform.python_version(),
        companies=len(names),
        order=order,
        workers=1,
        arm="full",
        scope="Local serial CPU wall time and prediction changes. No live labels or official cost.",
    )
    with tempfile.TemporaryDirectory() as work:
        paths = {}
        for i in range(pairs):
            order.append(list(ENTRIES)[:: 1 if i % 2 == 0 else -1])
            for v in order[-1]:
                path = Path(work) / str(i) / v
                run = run_once(ENTRIES[v], data, path, i + 173)
                if sorted(run["worker_seconds"]) != names:
                    raise RuntimeError(f"Incomplete run for {v}")
                if trials[v] and trials[v][0]["fingerprint"] != run["fingerprint"]:
                    raise RuntimeError(f"Unstable full predictions for {v}")
                paths[v] = path
                trials[v].append(run)
                print(v, i + 1, run["batch_seconds"], flush=True)
        for v, runs in trials.items():
            for name in names:
                errors = validate.check(str(data / name), str(paths[v] / name))
                if errors:
                    raise ValueError(f"{v}/{name} {errors}")
            wall = [r["batch_seconds"] for r in runs]
            weights = (ENTRIES[v] / "model.json").read_bytes()
            results[v] = dict(
                median_batch_seconds=round(statistics.median(wall), 6),
                median_seconds_per_company=round(statistics.median(wall) / len(names), 6),
                model_bytes=len(weights),
                model_sha256=hashlib.sha256(weights).hexdigest(),
                validated=len(names),
                runs=runs,
            )
        if release and trials["third"][0]["fingerprint"] != fingerprint(
            release / "submission/full"
        ):
            raise ValueError("Serial timing did not reproduce the submitted files")
        results["differences"] = compare_files(paths["second"], paths["third"], names)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=4)
    parser.add_argument("--release", type=Path)
    opt = parser.parse_args()
    dump(opt.out, measure(opt.kit.resolve(), opt.pairs, opt.release))

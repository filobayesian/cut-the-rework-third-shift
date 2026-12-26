"""Withhold authorised history as an unlabelled-industry diagnostic.

All target examples are past approvals. No live answers or draft verdicts
are available. None of the per-company predictions used here are submitted.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from experiments.fit import ROOT, REFERENCE, verify_reference
from shift.data import dump, index, load, rows
from shift.predict import Prediction as Third
from reference.second_shift.shift.predict import Prediction as Second

VERSIONS = {"second": (Second, REFERENCE), "third": (Third, ROOT)}
FOLDS = 4


def partition(keys):
    """Fixed, balanced allocation independent of any outcome."""
    order = sorted(keys, key=lambda x: hashlib.sha256(x.encode()).digest())
    return {k: i % FOLDS for i, k in enumerate(order)}


def stage(src, dst, fold):
    processes = rows(src / "processes.jsonl")
    requests = rows(src / "requests.jsonl")
    procs = partition(p["pid"] for p in processes if p["kind"] == "history")
    reqs = partition(q["rid"] for q in requests if q["kind"] == "history")
    held = {k for k, i in procs.items() if i == fold}
    teams = {k for k, i in reqs.items() if i == fold}
    if not held or not teams:
        raise ValueError("Not enough historical processes and requests for four folds")
    dst.mkdir(parents=True)
    # No given/, truth/, planted work, subsequent events, sponsor examples
    # or corrections can convey a held-out decision to the predictor.
    for name in (
        "company_card.md",
        "checklists.jsonl",
        "logs",
        "notes.jsonl",
        "rules.jsonl",
        "agents.jsonl",
        "agent_logs.jsonl",
        "context_items.jsonl",
        "people.jsonl",
        "context/human",
    ):
        source = src / name
        f = dst / name
        f.parent.mkdir(exist_ok=True, parents=True)
        if source.is_dir():
            shutil.copytree(source, f)
        else:
            shutil.copyfile(source, f)
    dump(
        dst / "company.json",
        dict(load(src / "company.json"), score_jobs=list(range(1, 7)), given=[]),
    )
    for p in processes:
        if p["pid"] in held:
            p["kind"] = "live"
    for r in requests:
        if r["rid"] in teams:
            r["kind"] = "live"
    dump(dst / "processes.jsonl", processes)
    dump(dst / "requests.jsonl", requests)
    for name in (
        "planted/drafts.jsonl",
        "context/approver/corrections.jsonl",
        "context/approver/sponsor_history.jsonl",
        *(f"events/m{i}.jsonl" for i in range(1, 7)),
    ):
        dump(dst / name, [])
    a = Path("context/approver")
    archive = {j: rows(src / a / f"approved_job{j}.jsonl") for j in range(1, 7)}
    source_process = {r["src"]: r["process"] for r in archive[1]}
    removed = {s for s, p in source_process.items() if p in held}
    targets = {}
    for j in range(1, 7):
        relevant = teams if j == 6 else removed
        key = "rid" if j == 6 else "src"
        targets[j] = [r for r in archive[j] if r[key] in relevant]
        retained = [r for r in archive[j] if r[key] not in relevant]
        if j != 6:
            assert all(source_process[r["src"]] not in held for r in retained)
        dump(dst / a / f"approved_job{j}.jsonl", retained)
    return targets, held


def freeze(v):
    if isinstance(v, list):
        return tuple(sorted(freeze(x) for x in v))
    if isinstance(v, dict):
        return tuple((k, freeze(v[k])) for k in sorted(v) if k != "src")
    return v


def compare_rows(output, targets, held):
    """Compare using the reference source groups, never the spelling of a group id."""
    stats = Counter()
    ref = index(targets[1], "src")
    groups = defaultdict(set)
    found = defaultdict(set)
    for s, r in ref.items():
        groups[r["group"]].add(s)
    first = index(rows(output / "job1.jsonl"), "src")
    for s, r in first.items():
        if r["process"] in held:
            found[r["group"]].add(s)
            stats["scan_extra"] += int(s not in ref)
    for s, r in ref.items():
        v = first.get(s, {})
        stats["scan_count"] += 1
        stats["scan_exact"] += int(
            found.get(v.get("group")) == groups[r["group"]]
            and all(
                freeze(v.get(f)) == freeze(r[f])
                for f in ("process", "owner", "reviewer", "system", "tags")
            )
        )
    pairs = index(rows(output / "job2.jsonl"), "src")
    # Each approved step contributes once, even with multiple source labels.
    scored = set()
    for r in targets[2]:
        s = r["src"]
        g = ref[s]["group"]
        if g in scored:
            continue
        scored.add(g)
        stats["priority_count"] += 1
        stats["priority_missing"] += int(s not in pairs)
        stats["priority_error_units"] += (
            round(100000 * abs(pairs[s]["score"] - r["score"])) if s in pairs else 100000
        )
    for j, label in ((3, "reset"), (4, "contract"), (5, "capsule"), (6, "staff")):
        field = "rid" if j == 6 else "src"
        data = index(rows(output / f"job{j}.jsonl"), field)
        for t in targets[j]:
            s = t[field]
            if j in (4, 5):
                matches = [data[k] for k in groups[ref[s]["group"]] if k in data]
                actual = matches[0] if len(matches) == 1 else None
            else:
                actual = data.get(s)
            stats[label + "_count"] += 1
            stats[label + "_exact"] += int(freeze(actual) == freeze(t))
    return stats


def evaluate(src):
    scores = {name: Counter() for name in VERSIONS}
    seen = set()
    with tempfile.TemporaryDirectory() as work:
        for i in range(FOLDS):
            path = Path(work) / str(i) / "input"
            targets, held = stage(src, path, i)
            assert not seen.intersection(held)
            seen.update(held)
            for name, (predictor, entry) in VERSIONS.items():
                out = path.parent / name
                predictor(path, load(entry / "model.json")).write(out)
                scores[name].update(compare_rows(out, targets, held))
    for j, name in ((1, "scan"), (3, "reset"), (4, "contract"), (5, "capsule"), (6, "staff")):
        assert all(
            r[name + "_count"] == len(rows(src / f"context/approver/approved_job{j}.jsonl"))
            for r in scores.values()
        )
    return load(src / "company.json")["industry"], len(seen), scores


def summary(data):
    result = {"companies": len(data), "historical_processes": sum(x[1] for x in data)}
    for name in VERSIONS:
        counts = Counter()
        for _, _, scores in data:
            counts.update(scores[name])
        counts["priority_mae"] = round(
            counts["priority_error_units"] / 100000 / counts["priority_count"], 6
        )
        result[name] = dict(counts)
    return result


def run(kit, out, workers):
    verify_reference()
    results = {}
    for split in ("dev", "open_round"):
        source = sorted(
            p for p in (kit / "data" / split).iterdir() if (p / "company.json").is_file()
        )
        with ProcessPoolExecutor(max_workers=workers) as pool:
            data = list(pool.map(evaluate, source))
        results[split] = summary(data)
        if split == "open_round":
            for industry in sorted({i for i, _, _ in data}):
                results[industry] = summary([x for x in data if x[0] == industry])
            results["new_industries"] = summary(
                [x for x in data if x[0] in ("education", "energy")]
            )
        print(split, results[split], flush=True)
    dump(out, dict(folds=FOLDS, scope="past approved examples only", results=results))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    run(args.kit.resolve(), args.out, args.workers)

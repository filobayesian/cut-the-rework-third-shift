"""Paired experiments with the same folds, inputs, validation and two official scorers."""

from __future__ import annotations

import argparse
import hashlib
import statistics
import sys
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

from benchmark import make_standalone
from experiments.fit import cmd, execute, fold, metadata, refit, verify_reference
from experiments.scenarios import CASES, transform
from experiments.sector import frozen, recorded
from shift.data import ARMS, dump, load

VERSIONS = ("second", "third")
SPLITS = ("dev", "industry", "company")
KEYS = [str(j) for j in range(1, 9)] + ["planted"]


def predictions_digest(path):
    h = hashlib.sha256()
    for f in sorted(path.rglob("*")):
        if f.is_file():
            h.update(f.relative_to(path).as_posix().encode())
            h.update(b"\0")
            h.update(hashlib.sha256(f.read_bytes()).digest())
    return h.hexdigest()


def aggregate(records):
    """Match the kit's rounding on the complete chain set, before applying weights."""
    from ctr2.score import W

    metrics = {}
    for field in ("graded", "strict"):
        metrics[field] = {
            k: round(statistics.mean(r[field][k] for r in records), 2)
            for k in KEYS
            if k in records[0][field]
        }
    if set(metrics["graded"]) == set(KEYS):
        metrics["out_of_90"] = round(sum(W[k] * metrics["graded"][str(k)] / 100 for k in W), 2)
    for count in ("controls_lost", "leaks"):
        if count in records[0]:
            metrics[count] = sum(r[count] for r in records)
    if "operations" in records[0]:
        metrics["operations"] = {
            k: round(statistics.mean(r["operations"][k] for r in records), 1)
            for k in records[0]["operations"]
        }
    return metrics


def paired(first, second):
    a, b = aggregate(first), aggregate(second)
    out = {"second": a, "third": b, "direction": {}}
    if "out_of_90" in a:
        out["difference"] = round(b["out_of_90"] - a["out_of_90"], 2)
        diff = [
            round(aggregate([y])["out_of_90"] - aggregate([x])["out_of_90"], 2)
            for x, y in zip(first, second)
        ]
        out["companies"] = {
            "higher": sum(d > 0 for d in diff),
            "same": diff.count(0),
            "lower": sum(d < 0 for d in diff),
            "differences": diff,
        }
    for k in a["graded"]:
        g, s = [round(b[f][k] - a[f][k], 2) for f in ("graded", "strict")]
        out["direction"][k] = (
            "third"
            if g > 0 and s > 0
            else "second" if g < 0 and s < 0 else "tie" if g == s == 0 else "mixed"
        )
    return out


def evaluate(item):
    from ctr2 import score, score_b, validate

    src, dest, ref = map(str, (item["input"], item["out"], item["truth"]))
    if (Path(dest) / "failure.json").exists():
        return load(Path(dest) / "failure.json")
    problems = validate.check(src, dest)
    if problems:
        raise ValueError(f"{dest}: {problems}")
    a = score.score_company(src, dest, ref)
    b = score_b.strict_company(src, dest, ref)
    result = dict(graded=a["scores"], strict=b, digest=predictions_digest(Path(dest)))
    if "3" in a["detail"]:
        result["controls_lost"] = a["detail"]["3"]["controls_lost"]
    if "5" in a["detail"]:
        result["leaks"] = a["detail"]["5"]["leaks"]
    if "operations" in a:
        result["operations"] = a["operations"]["entry"]
    return result


def scenarios(split, fast):
    if split == "dev":
        cases = list(CASES) if not fast else ["original", "rewrite_1", "combined"]
    elif split == "industry":
        cases = (
            [
                "original",
                "rewrite_2",
                "opaque",
                "combined_text",
                "combined",
                "partial_terms",
                "new_terms",
                "passive",
                "transfer",
                "dependencies",
                "label_format",
                "citations",
                "guides",
                "energy_words",
                "education_words",
                "freight",
                "codebook",
            ]
            if not fast
            else ["original", "combined_text", "combined"]
        )
    else:
        cases = ["original"]
    for case in cases:
        yield case, "full", 0
    if not fast and split == "dev":
        for arm in ARMS:
            if arm != "full":
                yield "original", arm, 0
        yield "omit_examples", "untrained", 0
        yield "codebook", "off", 0
        for arm in ("off", "on", "curve/n12"):
            for case in ("rewrite_1", "opaque", "combined", "transfer"):
                yield case, arm, 0
    elif not fast and split == "industry":
        yield "original", "on", 0
        for case in ("original", "transfer", "codebook"):
            yield case, "off", 0
    if not fast and split in ("dev", "industry"):
        yield "freight", "on", 0
        for j in range(2, 9):
            yield "original", "full", j


def prepare(kit, work, splits, fast):
    staged = {}
    targets = []
    inputs = {}
    vocab = load(kit / "baselines/train_vocab.json")
    for split in splits:
        folder = "dev" if split == "dev" else "train"
        data = sorted(
            p for p in (kit / "data" / folder).iterdir() if (p / "company.json").is_file()
        )
        for case, arm, job in scenarios(split, fast):
            key = f"{split}/{case}/{arm}" if not job else f"{split}/alone/job{job}"
            stats = Counter()
            for p in data:
                source = work / "inputs" / (f"alone{job}" if job else case) / p.name
                if source not in staged:
                    if job:
                        make_standalone(p, source, job)
                        staged[source] = {}
                    else:
                        staged[source] = transform(p, source, case, vocab)
                stats.update(staged[source])
                assert not (source / "truth").exists()
                targets.append(
                    dict(
                        input=str(source),
                        truth=str(p / "truth"),
                        company=p.name,
                        industry=metadata(p)["industry"],
                        arm=arm,
                        key=key,
                        fold=fold(p, split),
                    )
                )
            inputs[key] = dict(stats)
    return targets, inputs


def infer(kit, work, models, targets, workers):
    batches = defaultdict(list)
    records = []
    archive = recorded()
    before = {}
    for item in targets:
        replay = item["key"] in archive["outputs"]
        stage = "freight" if "/freight/" in item["key"] else "sector"
        if replay and stage not in before:
            before[stage] = frozen(work / "initial" / stage, stage)
        for v in (*VERSIONS, "initial") if replay else VERSIONS:
            name = item["fold"]
            base = "third" if v == "initial" else v
            info = load(models / base / (name + ".info.json"))
            if v == "initial" and info["sha256"] != archive["fits"][name]:
                raise ValueError(f"Different sector fit {name}")
            if item["company"] in info["companies"]:
                raise RuntimeError("The test company was used during this fit")
            if name.startswith("industry-") and any(
                metadata(kit / "data/train" / c)["industry"] == item["industry"]
                for c in info["companies"]
            ):
                raise RuntimeError("The test industry was used during this fit")
            dest = work / "results" / v / item["key"] / item["company"]
            batches[v, name, stage if v == "initial" else None].append(
                dict(
                    input=item["input"],
                    arm=item["arm"],
                    out=str(dest),
                    legacy_columns=v == "second"
                    and item["key"].split("/")[1] in ("columns", "combined"),
                )
            )
            records.append(dict(item, version=v, out=str(dest)))
    commands = []
    for (v, name, stage), items in batches.items():
        base = "third" if v == "initial" else v
        entry = before.get(stage)
        for i in range(0, len(items), 8):
            spec = work / "batches" / (stage or "release") / v / name / f"{i}.json"
            dump(spec, items[i : i + 8])
            commands.append(
                cmd(base, kit, models / base / (name + ".json"), entry) + ["--batch", str(spec)]
            )
    with ThreadPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(execute, commands), 1):
            if i % 20 == 0 or i == len(commands):
                print("Predicted batches", i, "of", len(commands), flush=True)
    return records


def score_init(kit):
    sys.path.insert(0, str(kit))


def measure(kit, records, inputs, fits, workers):
    scored = defaultdict(dict)
    originals = recorded()["outputs"]
    replays = Counter()
    with ProcessPoolExecutor(workers, initializer=score_init, initargs=(kit,)) as pool:
        for i, (r, result) in enumerate(zip(records, pool.map(evaluate, records, chunksize=4)), 1):
            key = r["key"]
            if r["version"] == "initial":
                if result["digest"] != originals[key][r["company"]]:
                    raise ValueError(f"Initial sector predictions changed for {key} {r['company']}")
                replays["freight" if "/freight/" in key else "sector"] += 1
            co = scored[key].setdefault(r["company"], dict(industry=r["industry"], fold=r["fold"]))
            co[r["version"]] = result
            if i % 100 == 0 or i == len(records):
                print("Scored", i, "of", len(records), flush=True)
    report = {}
    for k, by_company in scored.items():
        completed = {
            p: c for p, c in by_company.items() if not any("failure" in c[v] for v in VERSIONS)
        }
        failed = {
            p: {v: c[v] for v in VERSIONS if "failure" in c[v]}
            for p, c in by_company.items()
            if p not in completed
        }
        result = paired(*[[c[v] for c in completed.values()] for v in VERSIONS])
        if k in originals:
            result["initial"] = aggregate([c["initial"] for c in completed.values()])
        result["failures"] = failed
        result["n_paired"] = len(completed)
        if failed:
            result["third_all"] = aggregate([c["third"] for c in by_company.values()])
        split, case, arm = k.split("/", 2)
        if case != "alone":
            control = scored[f"{split}/original/{arm}"]
            for v in VERSIONS:
                result[v]["unchanged_companies"] = sum(
                    r[v]["digest"] == control[p][v]["digest"] for p, r in completed.items()
                )
        if split == "industry" and case != "alone":
            groups = {}
            for industry in sorted({c["industry"] for c in completed.values()}):
                group = [c for c in completed.values() if c["industry"] == industry]
                groups[industry] = paired(*[[c[v] for c in group] for v in VERSIONS])
                if k in originals:
                    groups[industry]["initial"] = aggregate([c["initial"] for c in group])
            result["by_industry"] = groups
        result["intervention_counts"] = inputs[k]
        result["order"] = list(completed)
        report[k] = result
        print(k, result["second"].get("out_of_90", "-"), result["third"].get("out_of_90", "-"))
    return {
        "initial_sector_replays": replays["sector"],
        "initial_freight_replays": replays["freight"],
        "fits": fits,
        "results": report,
        "company_runs": len(records) - sum(replays.values()),
        "completed": {
            v: sum("failure" not in c[v] for group in scored.values() for c in group.values())
            for v in VERSIONS
        },
    }, dict(scored)


def run(kit, work, output, splits, workers, fast):
    verify_reference()
    sys.path.insert(0, str(kit))
    fits = refit(kit, work / "models", VERSIONS, splits, workers)
    targets, inputs = prepare(kit, work, splits, fast)
    records = infer(kit, work, work / "models", targets, workers)
    report, companies = measure(kit, records, inputs, fits, workers)
    dump(output / "comparison.json", report)
    dump(output / "companies.json", companies)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        run(args.kit.resolve(), Path(work), args.out, args.splits, args.workers, args.fast)

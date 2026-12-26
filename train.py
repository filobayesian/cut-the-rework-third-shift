# Modified for Third Shift, Round 2. Based on Second Shift by Filippo Gombac.
"""Fit on training companies only. Scorers are never imported by the predictor."""

from __future__ import annotations

import argparse
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

from shift.data import Company, dump, load
from shift import behaviour
from shift.lexicon import Lexicon
from shift.reading import clause, fit_reader, supervision
from shift.process import POLICY, FEATURES, Catalogue, features
from shift.scan import Scan, template, relation
from shift.hotspots import Hotspots
from shift.review import calibration_error
from shift.trees import fit
from shift.staff import Personnel, train_ranker


def classes(path):
    return load(path / "truth/prefs.json")


def initialise(paths, vocab):
    instructions = defaultdict(Counter)
    rates, volumes, notes, priors = Counter(), set(), [], defaultdict(list)
    sponsor = {}
    relations = defaultdict(Counter)
    clauses = defaultdict(Counter)
    forwards = []
    cues = []
    for path in paths:
        co = Company(path)
        lex = Lexicon(co, vocab)
        mp = load(path / "truth/map.json")
        j3 = load(path / "truth/job3.json")["rows"]
        j4 = load(path / "truth/job4.json")
        j2 = load(path / "truth/job2.json")
        pr = classes(path)
        graph = load(path / "truth/job7.json")["P"]
        aligned = defaultdict(list)
        for r in co.rules:
            if r["source"] == "regulation":
                aligned[lex.mention(r["text"])].append(r["text"])
        by_step = {
            lex.mention(r["text"]): mp["src"][r["nid"]]
            for r in co.notes
            if r["nid"] in mp["src"] and mp["src"][r["nid"]]
        }
        for r in co.checks:
            cid = mp["src"].get(r["src"])
            if cid:
                by_step[(r["pid"], *lex.names[r["name"].lower()])] = cid
        for key, texts in aligned.items():
            if len(texts) != 1 or key not in by_step:
                continue
            label = "control" if mp["cid"][by_step[key]]["control"] else "regulated"
            clauses[clause(texts[0], lex, key)][label] += 1
        position = {p: i for i, p in enumerate(co.procs)}
        for note in co.notes:
            if note["kind"] != "memo" or note["entity"]:
                continue
            text = note["text"].lower()
            names = lex.proc_ids(text)
            if len(set(names)) != 2:
                continue
            a, b = names[:2]
            forward = a in graph.get(b, {}).get("deps", [])
            backward = b in graph.get(a, {}).get("deps", [])
            if forward != backward:
                relations[relation(text, lex)][forward] += 1
                forwards.append((position[a] < position[b]) == forward)
        for k in POLICY:
            priors[k].append(pr[k] == "P" if k == "rights" else pr[k])
        for dep, name in pr["sponsor"].items():
            sponsor[name] = j2["weights"][dep]
        for s, cid in mp["src"].items():
            if cid is None:
                continue
            info = mp["cid"][cid]
            volumes.add(info["volume"])
            rates[round(info["err"] * 100)] += 1
            if s.startswith("N"):
                notes.append(info["volume"])
        for r in co.checks:
            key = template(r["instruction"], lex, lex.names[r["name"].lower()][1])
            cid = mp["src"].get(r["src"])
            cues.append((key, supervision(j3.get(cid, {}), j4.get(cid, {}), cid is not None)))
            if cid is None:
                instructions[key]["routine"] += 1
            elif j3[cid]["mode"] == "automate":
                instructions[key]["clear"] += 1
            elif (
                cid in j4
                and "missing_evidence" not in j4[cid]["triggers"]
                and j4[cid]["evidence"] != "any"
            ):
                instructions[key]["judge"] += 1
    note_counts = Counter(notes)
    labels = {k: v.most_common(1)[0][0] for k, v in sorted(instructions.items())}
    return dict(
        vocab=vocab,
        instructions=labels,
        reader=fit_reader(cues, labels),
        clauses={k: v.most_common(1)[0][0] for k, v in sorted(clauses.items()) if len(v) == 1},
        volumes=sorted(volumes),
        errors=[min(rates), max(rates)],
        amendments=[0, 40],
        note_volume=round(statistics.mean(notes)),
        note_counts=[note_counts[v] for v in sorted(volumes)],
        note_minutes=24,
        cutoff=0.15,
        prior={k: round(statistics.mean(v), 6) for k, v in priors.items()},
        relations={k: c.most_common(1)[0][0] for k, c in sorted(relations.items())},
        earlier_parent=statistics.mean(forwards) if forwards else 0.5,
        sponsors=sponsor,
    )


def fit_processes(paths, params):
    samples = defaultdict(list)
    bands, workloads = [], []
    paper = Counter()
    families = []
    for path in paths:
        co = Company(path)
        scan = Scan(co, params)
        families.extend(
            (n, params["vocab"]["family"][a], rates)
            for a, n, rates in behaviour.behaviour(scan.steps.values())
        )
        cat = Catalogue(co, params["cutoff"])
        reference = load(path / "truth/job2.json")
        mp = load(path / "truth/map.json")
        bands.append(calibration_error(Hotspots(scan), reference, mp))
        workloads.extend(x.volume * x.minutes for x in scan.steps.values() if x.records)
        pr = classes(path)
        j3 = load(path / "truth/job3.json")["rows"]
        j4 = load(path / "truth/job4.json")
        j5 = load(path / "truth/job5.json")["rows"]
        for x in scan.steps.values():
            cid = mp["src"].get(x.src)
            if cid not in j3:
                continue
            mode = j3[cid]["mode"]
            f = features(x, pr, mode)
            for k in ("keep", "mode"):
                samples[k].append((f, j3[cid][k]))
            if cid in j4:
                t = j4[cid]
                # For an unlogged step, the evidence field is informative
                # only if certification was not compulsory for other reasons.
                if not x.records and "missing_evidence" not in t["triggers"]:
                    paper[t["evidence"] != "any"] += 1
                for k in ("autonomy", "evidence"):
                    samples[k].append((f, t[k]))
                if x.records:
                    samples["deadline"].append((f, "deadline_risk" in t["triggers"]))
                pol = scan.policy.get((x.dept, x.family))
                if (
                    mode != "automate"
                    and pol
                    and pol != x.reviewer
                    and x.owner not in (pol, x.reviewer)
                ):
                    samples["policy"].append((f, t["reviewer"] == pol))
            if cid in j5:
                all_agents = cat.choose(x.family, x.system, True)
                restricted = cat.choose(x.family, x.system, False)
                if restricted != all_agents:
                    samples["studio"].append((f, j5[cid]["agent"] == all_agents))
    params["paper_judgement"] = round((1 + paper[True]) / (2 + sum(paper.values())), 8)
    params["behaviour"] = behaviour.fit(families)
    params["median_workload"] = statistics.median(workloads)
    params["review_band"] = round(statistics.median(bands), 7)
    params["trees"] = {name: fit(samples[name], cols.split()) for name, cols in FEATURES.items()}


def train(kit, paths):
    params = initialise(paths, load(kit / "baselines/train_vocab.json"))
    fit_processes(paths, params)
    params["ranker"] = train_ranker(
        (Personnel(Company(p)), load(p / "truth/job6.json"), classes(p)["staffing"]) for p in paths
    )
    return params


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--kit", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("model.json"))
    ap.add_argument("--report", type=Path, help="Write a local record of this final CPU fit")
    args = ap.parse_args()
    start = time.perf_counter()
    companies = sorted(p for p in (args.kit / "data/train").iterdir() if p.is_dir())
    dump(args.out, train(args.kit, companies))
    elapsed = time.perf_counter() - start
    if args.report:
        from hashlib import sha256

        dump(
            args.report,
            dict(
                companies=[p.name for p in companies],
                device="cpu",
                elapsed_seconds=round(elapsed, 6),
                training_gpu_hours=0,
                model_sha256=sha256(args.out.read_bytes()).hexdigest(),
            ),
        )
    print(f"Fitted on {len(companies)} training companies in {elapsed:.3f}s (CPU).")

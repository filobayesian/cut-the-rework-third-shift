"""Produce a self-contained, interactive comparison and a printable Markdown record.

The published reports contain no inputs from a hidden target. Timing is local
and variable, so only deterministic measures are embedded in these two files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from shift.data import load

ROOT = Path(__file__).resolve().parent
MODELS = ("second", "third")
JOBS = {
    "1": "Scan",
    "2": "Find hotspots",
    "3": "Unify and sort",
    "4": "Work contracts",
    "5": "Agents and capsules",
    "6": "Staff and upskill",
    "7": "Transformation plan",
    "8": "Manage changes",
    "planted": "Review drafts",
}
SPLITS = {"dev": "Practice", "industry": "Hold out an industry", "company": "Hold out a company"}
CONTEXT = {
    "full": "Full context",
    "off": "No context",
    "on": "Human context only",
    "card_off": "No company card",
    "untrained": "Untrained base",
    **{f"curve/n{n}": f"First {n} corrections" for n in (0, 1, 3, 6, 12)},
}
CASES = {
    "original": ("Original inputs", "Use the public company records exactly as supplied."),
    "rewrite_1": (
        "Rewritten instructions",
        "Replace each instruction with its first archived Round A paraphrase. Task names and events stay the same.",
    ),
    "new_terms": (
        "New terminology",
        "Replace the names for eight actions and nine objects in checklists, logs and related text. No original alias is deliberately retained for those families.",
    ),
    "transfer": (
        "Combined rewrite",
        "Change the instructions, task vocabulary, regulations, staffing notes, event wording, process names and role titles together.",
    ),
    "codebook": (
        "Anonymous task codes",
        "Replace every action and object spelling with its own arbitrary token and turn instructions into procedure numbers. This deliberately removes meaning.",
    ),
    "energy_words": (
        "Energy wording",
        "Mix familiar terms with energy vocabulary such as meter account and crew change brief. Change selected instructions and legal clauses. The companies and their answers stay the same.",
    ),
    "education_words": (
        "Education wording",
        "Mix familiar terms with education vocabulary such as student dossier and tutorial booking. Change selected instructions and legal clauses. The companies and their answers stay the same.",
    ),
    "freight": (
        "Freight wording",
        "Change how staff describe 20 objects and 18 actions. Examples include carrier settlement and loading window. Rephrase instructions and rules, leaving the underlying companies unchanged.",
    ),
    "case_only": ("Capitalisation", "Change the opening capital in each instruction."),
    "rewrite_2": (
        "Second rewrite",
        "Use a different set of archived Round A instruction paraphrases.",
    ),
    "new_clear": (
        "Rule-based work",
        "Rephrase only instructions for work governed by clear rules.",
    ),
    "new_judgement": (
        "Judgement calls",
        "Rephrase only instructions for work that needs judgement.",
    ),
    "new_routine": ("Routine work", "Rephrase only the remaining routine instructions."),
    "opaque": (
        "Procedure numbers",
        "Replace instructions with arbitrary numbered procedures, keeping the object. Earlier decisions and the pattern of repeated work are still available.",
    ),
    "columns": (
        "Log columns",
        "Rename and reorder nine log columns per system, preserving their values.",
    ),
    "catalogue": (
        "Process and role names",
        "Change process and role titles throughout the company. Use terms that could also be mistaken for tasks, mixed punctuation and irregular spacing.",
    ),
    "guides": (
        "Data guides",
        "Give field definitions and update times new headings and sentence structures. Preserve each guide’s identity and purpose.",
    ),
    "partial_terms": (
        "Some familiar terms",
        "Change most aliases in the new terminology test while retaining the first public word for each affected family.",
    ),
    "passive": (
        "Passive voice",
        "Rewrite activity descriptions in the passive voice, keeping the original object.",
    ),
    "regulations": (
        "Legal requirements",
        "Rephrase who may decide and which checks must be kept. Preserve the affected activity and legal reference.",
    ),
    "workforce": (
        "Staffing language",
        "Add ticket numbers and timestamps to capacity notes and change how events describe their effects.",
    ),
    "citations": (
        "Citations and prices",
        "Change legal references, add prices and document versions to non-legal notes and put unrelated reference numbers before deadlines.",
    ),
    "dependencies": (
        "Process order",
        "Shuffle the process list and change how memos describe which work must go first.",
    ),
    "label_format": (
        "Object-first labels",
        "Put the object first in a subset of checklist and log titles.",
    ),
    "combined_text": (
        "Prose and titles",
        "Change instructions, regulations, workforce text, process names and role titles. Keep the original task vocabulary.",
    ),
    "combined": (
        "Prose, titles and columns",
        "Apply the prose and title changes, then rename and reorder log columns. Both versions use the same changed files.",
    ),
    "omit_examples": (
        "Matched untrained bases",
        "Remove the past examples from both inputs. This controls for the different ways the two releases interpret the untrained arm.",
    ),
}
MEASURES = [
    ["scan", "Source steps and groups"],
    ["priority", "Priority error"],
    ["reset", "Reset decisions"],
    ["contract", "Work contracts"],
    ["capsule", "Agent choices and capsules"],
    ["staff", "Staffing plans"],
]


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def verify(d):
    """Check that the independent evaluation, release and paired reports agree."""
    results = d["results"]
    for key, row in results.items():
        split, case, arm = key.split("/", 2)
        check(split in SPLITS and (case == "alone" or case in CASES and arm in CONTEXT), key)
        check(row["n_paired"] == len(row["order"]), key)
        if case != "alone":
            check(
                all(set(row[v]["graded"]) == set(JOBS) == set(row[v]["strict"]) for v in MODELS),
                key,
            )
        if split == "dev" and case == "original":
            record = d["dev"][arm]
        elif split == "company" and case == "original" and arm == "full":
            record = d["holdout"]
        elif split == "dev" and case == "alone":
            job = arm[3:]
            for metric in ("graded", "strict"):
                check(row["third"][metric][job] == d["standalone"][job][metric], key + " " + metric)
            continue
        else:
            continue
        for metric in ("graded", "strict", "out_of_90"):
            check(
                row["third"][metric] == record[metric],
                f"Independent score mismatch for {key} {metric}",
            )
    check(d["completed"]["third"] * 2 == d["company_runs"], "Incomplete Third Shift predictions")
    check(
        d.get("initial_sector_replays", 0)
        == sum(r["n_paired"] for k, r in results.items() if k.split("/")[1].endswith("_words")),
        "Initial sector comparisons missing",
    )
    check(
        d.get("initial_freight_replays", 0)
        == sum(r["n_paired"] for k, r in results.items() if "/freight/" in k),
        "Initial freight comparisons missing",
    )
    check(
        d["completed"]["second"] + sum(len(v["failures"]) for v in results.values())
        == d["completed"]["third"],
        "Failure count",
    )
    for v in MODELS:
        check(d["fits"][v]["all"]["sha256"] == d["timing"][v]["model_sha256"], "Model mismatch")
    audit = d["audit"]
    check(
        audit["repeats_equal_full"] and audit["validated_folders"] == 15 * audit["companies"],
        "Missing release arm",
    )
    check(all(d["example"]["verified"].values()), "Unverified example")
    for entry in d["history"]["results"].values():
        for k, _ in MEASURES:
            check(
                entry["second"][k + "_count"] == entry["third"][k + "_count"],
                "Mismatched history counts",
            )


def read(folder):
    d = load(folder / "comparison.json")
    for name in (
        "holdout",
        "standalone",
        "history",
        "wording",
        "stress",
        "example",
        "timing",
        "audit",
        "isolation",
        "dev",
        "ablations",
    ):
        d[name] = load(folder / (name + ".json"))
    verify(d)
    # Compare complete predictions, including draft decisions and monthly changes.
    # The unmodified Third Shift output is the reference for both reader versions.
    companies = load(folder / "companies.json")
    d["same_outputs"] = dict(second=0, initial=0, third=0)
    d["same_freight"] = dict(second=0, initial=0, third=0)
    for key, result in d["results"].items():
        if "initial" not in result:
            continue
        split, case, arm = key.split("/", 2)
        original = companies[f"{split}/original/{arm}"]
        counts = d["same_freight"] if case == "freight" else d["same_outputs"]
        for version in counts:
            base = "third" if version == "initial" else version
            matches = sum(
                companies[key][p][version]["digest"] == original[p][base]["digest"]
                for p in result["order"]
            )
            if version != "initial":
                check(matches == result[version]["unchanged_companies"], key)
            counts[version] += matches
    return d


def payload(d, folder):
    raw = load(folder / "companies.json")
    results = {}
    for key, x in d["results"].items():
        r = dict(x)
        r["sectors"] = [raw[key][p]["industry"] for p in r["order"]]
        results[key] = r
    return dict(
        results=results,
        jobs=JOBS,
        cases=CASES,
        arms=CONTEXT,
        splits=SPLITS,
        measures=MEASURES,
        history=d["history"]["results"],
        coverage=d["wording"]["results"],
        example=d["example"],
        changes=d["timing"]["differences"],
        requests=d["dev"]["observability"],
        audit={k: v for k, v in d["audit"].items() if k not in ("by_arm", "official_stability")},
        full=d["audit"]["by_arm"]["full"],
        fits=sum(len(x) for x in d["fits"].values()),
        runs=d["company_runs"],
        replays=d.get("initial_sector_replays", 0),
        sameOutputs=d["same_outputs"],
        freightReplays=d.get("initial_freight_replays", 0),
        sameFreight=d["same_freight"],
        ablation=d["ablations"]["results"]["original/full"],
    )


def decision(x):
    return {"tie": "Tie", "mixed": "No agreement", "second": "Second", "third": "Third"}[x]


def signed(x):
    return f"{x:+.2f}" if x else "0.00"


def markdown(d):
    lines = []
    add = lines.append

    def title(s):
        lines.extend(["", "## " + s, ""])

    def table(labels, rows, left=(0,)):
        add("| " + " | ".join(labels) + " |")
        add("|" + "|".join(" --- " if i in left else " ---: " for i in range(len(labels))) + "|")
        for r in rows:
            add("| " + " | ".join(map(str, r)) + " |")
        add("")

    results = d["results"]
    dev = results["dev/original/full"]
    hold = results["industry/original/full"]
    shifted = results["industry/transfer/full"]
    add("# Third Shift compared with Second Shift")
    add("")
    add(
        "The clearest gain came when the same work was described in different words. "
        f"On unchanged practice files the scores were **{dev['second']['out_of_90']:.2f} and {dev['third']['out_of_90']:.2f} out of 90**. "
        f"After a combined rewrite with each industry held out of fitting they were **{shifted['second']['out_of_90']:.2f} and {shifted['third']['out_of_90']:.2f}**."
    )
    add("")
    add(
        "In each paired comparison, Second Shift is the frozen Round A release. These are exploratory public chain scores with the official job weights. "
        "The competition also averages in job-alone companies and assigns up to 10 points for cost. Live outcomes, cost points and sealed performance are unknown."
    )
    title("Headline comparisons")
    rows = []
    for split in ("dev", "industry", "company"):
        for case in (
            "original",
            "rewrite_1",
            "rewrite_2",
            "new_terms",
            "transfer",
            "codebook",
            "energy_words",
            "education_words",
            "freight",
        ):
            r = results.get(f"{split}/{case}/full")
            if not r:
                continue
            c = r["companies"]
            rows.append(
                [
                    SPLITS[split],
                    CASES[case][0],
                    r["n_paired"],
                    *(f"{r[v]['out_of_90']:.2f}" for v in MODELS),
                    signed(r["difference"]),
                    f"{c['higher']} / {c['same']} / {c['lower']}",
                ]
            )
    table(
        ["Split", "Inputs", "Pairs", "Second", "Third", "Change", "Higher / tied / lower"],
        rows,
        (0, 1),
    )
    add(
        "Each comparison uses the same companies on both sides. The last column counts companies by change in rounded graded points. "
        "A gain on a job requires both the graded and strict scorers to improve. Changes in a rounded total can occur without a job win."
    )
    for label, record in (
        ("Practice with original inputs", dev),
        ("Practice with the combined rewrite", results["dev/transfer/full"]),
        ("Original inputs with each industry held out", hold),
        ("Combined rewrite with each industry held out", shifted),
    ):
        title(label)
        table(
            [
                "Job",
                "Weight",
                "Second graded",
                "Third graded",
                "Second strict",
                "Third strict",
                "Ahead on both",
            ],
            [
                [
                    (k + ". " if k != "planted" else "") + name,
                    {"planted": 10, "8": 17}.get(k, 9),
                    *(
                        f"{record[v][metric][k]:.2f}"
                        for metric in ("graded", "strict")
                        for v in MODELS
                    ),
                    decision(record["direction"][k]),
                ]
                for k, name in JOBS.items()
            ],
        )
        add(
            "Both scores are out of 100 per job. A tie means both scores match at the precision shown. No agreement includes one scorer tying."
        )
    title("What holding out an industry means")
    add(
        "For each of the seven training industries, fit both models from scratch on the other twelve companies and score the two omitted ones. "
        "The public vocabulary, algorithms and manually authored reading rules are shared across folds. Only the fitted parameters exclude the held-out industry. "
        "These tests reuse synthetic companies and cannot measure an independent population. Most transformations were available during development."
    )
    add("")
    table(
        [
            "Held-out industry",
            "Original Second",
            "Original Third",
            "Rewrite Second",
            "Rewrite Third",
            "Rewrite change",
        ],
        [
            [
                s.title(),
                *(
                    f"{x['by_industry'][s][v]['out_of_90']:.2f}"
                    for x in (hold, shifted)
                    for v in MODELS
                ),
                signed(shifted["by_industry"][s]["difference"]),
            ]
            for s in hold["by_industry"]
        ],
    )
    if "industry/energy_words/full" in results:
        title("A new wording test exposed a lost control")
        add(
            f"The [sector vocabulary](../experiments/sector.py) was written after [freezing the initial model](../experiments/sector_lock.sha256). All {d['initial_sector_replays']} original predictions are replayed and compared with their [recorded hashes](../experiments/archive/sector_digests.json). Both tests retain at least one familiar alias per family. They change two of three spellings for fifteen objects, two of four spellings for twelve actions, and a mixture of instruction and regulation templates."
        )
        add("")
        add(
            "The first test uses energy terms, the second education terms. These are synthetic changes to public companies. Both use the same positions. The three models see the same files for each test. Only the initial run was blind to these particular rewrites."
        )
        add("")
        rows = []
        for split in ("dev", "industry"):
            for case in ("energy_words", "education_words"):
                r = results[f"{split}/{case}/full"]
                u = r["intervention_counts"]
                rows.append(
                    [
                        SPLITS[split],
                        CASES[case][0],
                        f"{u['step_names']:,} / {u['checklists']:,}",
                        f"{100*u['step_names']/u['checklists']:.1f}%",
                        *(f"{r[v]['out_of_90']:.2f}" for v in ("second", "initial", "third")),
                        " / ".join(
                            str(r[v]["controls_lost"]) for v in ("second", "initial", "third")
                        ),
                    ]
                )
        table(
            [
                "Split",
                "Wording",
                "Changed titles",
                "Share",
                "Second",
                "Initial Third",
                "Third",
                "Lost controls in that order",
            ],
            rows,
            (0, 1),
        )
        add(
            "In each practice rewrite the initial reader mistook a required access check for a decision reserved to a person. The reset then discarded the check as duplicate entry. Similarity came from the law, task and process placeholders shared by both types of clause. That also removed agent assignments, putting the initial reader behind on Job 5."
        )
        add("")
        add(
            "The release removes that fallback. It uses exact learned clauses, local decisions and language indicating who can decide, including plural and inflected forms. Otherwise a regulatory duty is protected from removal. The education test also exposed an overlap between the process name ‘Withdrawal’ and the object ‘withdrawal risk index’. The reader now preserves the longer task object when identifying the process in a clause. Both fixes followed inspection of the tests. No training example, sector term or rule from the test was added to the fitted model."
        )
        add("")
        counts = d["same_outputs"]
        add(
            f"Across {d['initial_sector_replays']} rewrites of 18 public companies, **{counts['third']}** complete Third Shift outputs matched the unmodified Third Shift predictions byte for byte. The first reader matched **{counts['initial']}** of those same outputs. Second Shift matched its own original predictions **{counts['second']}** times. "
            "The [company records](companies.json) contain the prediction hashes. Identical predictions show consistency even where the original decision was wrong."
        )
        add("")
        table(
            [
                "Split",
                "Wording",
                "Job 5 Second",
                "Job 5 initial Third",
                "Job 5 Third",
                "Third leaks",
            ],
            [
                [
                    SPLITS[split],
                    CASES[case][0],
                    *(f"{r[v]['graded']['5']:.2f}" for v in ("second", "initial", "third")),
                    r["third"]["leaks"],
                ]
                for split in ("dev", "industry")
                for case in ("energy_words", "education_words")
                for r in [results[f"{split}/{case}/full"]]
            ],
            (0, 1),
        )
    if "industry/freight/full" in results:
        title("A second freeze before the freight test")
        add(
            "After the energy and education fixes, I [froze the reader again](../experiments/freight_lock.sha256) and wrote [a freight test](../experiments/freight.py). It changes one of three spellings for every object and two of four for every action. It changes six instruction patterns left intact by the earlier tests and rephrases the law. This is a new wording test on the same public companies. Only the first freight result preceded inspection of the errors."
        )
        add("")
        rows = []
        for split in ("dev", "industry"):
            for arm in ("full", "on"):
                r = results[f"{split}/freight/{arm}"]
                rows.append(
                    [
                        SPLITS[split],
                        CONTEXT[arm],
                        r["n_paired"],
                        *(f"{r[v]['out_of_90']:.2f}" for v in ("second", "initial", "third")),
                        " / ".join(
                            f"{r[v]['operations']['rules_followed_pct']:.1f}%"
                            for v in ("second", "initial", "third")
                        ),
                    ]
                )
        table(
            [
                "Split",
                "Context",
                "Pairs",
                "Second",
                "Third before fixes",
                "Third retest",
                "Simulated compliance in that order",
            ],
            rows,
            (0, 1),
        )
        add(
            "The first version sometimes retained a check but missed a requirement for a person to sign it off. In public company T10 this changed the pilot from PR15 to PR09. The reader also mistook a word in an activity name for speculation and disregarded some delay reports. The revision distinguishes explicit signature duties from waivers, and checks for speculation outside the resolved task and process names."
        )
        add("")
        n = d["initial_freight_replays"]
        counts = d["same_freight"]
        add(
            f"The harness verifies all {n} [original output hashes](../experiments/archive/freight_digests.json). In the retest {counts['third']} of {n} predictions matched the original wording byte for byte, up from {counts['initial']}. These are 18 companies each evaluated twice. Matching the original files also preserves any errors within them. Human context alone leaves many simulated rules unmet."
        )
        add("")
        r = results["industry/freight/full"]
        table(
            [
                "Industry folds with full context",
                "Second graded",
                "Third first graded",
                "Third final graded",
                "Second strict",
                "Third first strict",
                "Third final strict",
                "Ahead on both after fixes",
            ],
            [
                [
                    name,
                    *(
                        f"{r[v][metric][job]:.2f}"
                        for metric in ("graded", "strict")
                        for v in ("second", "initial", "third")
                    ),
                    decision(r["direction"][job]),
                ]
                for job, name in JOBS.items()
            ],
        )
    title("Individual jobs with earlier decisions supplied")
    add(
        "Each proxy supplies approved earlier outputs from the public answer files. The predictor receives the upstream files only. Job 1 has no earlier job. Each row is scored out of 100."
    )
    add("")
    rows = []
    for key, r in results.items():
        split, case, arm = key.split("/", 2)
        if case != "alone":
            continue
        k = arm[3:]
        rows.append(
            [
                SPLITS[split],
                k + ". " + JOBS[k],
                *(f"{r[v][metric][k]:.2f}" for metric in ("graded", "strict") for v in MODELS),
                decision(r["direction"][k]),
            ]
        )
    table(
        [
            "Split",
            "Job",
            "Second graded",
            "Third graded",
            "Second strict",
            "Third strict",
            "Ahead on both",
        ],
        rows,
        (0, 1),
    )
    title("Effects of context and training")
    rows = []
    for arm, name in CONTEXT.items():
        r = results[f"dev/original/{arm}"]
        rows.append([name, *(f"{r[v]['out_of_90']:.2f}" for v in MODELS), signed(r["difference"])])
    matched = results["dev/omit_examples/untrained"]
    rows.append(
        [
            "Untrained with matched inputs",
            *(f"{matched[v]['out_of_90']:.2f}" for v in MODELS),
            signed(matched["difference"]),
        ]
    )
    table(["Practice arm", "Second", "Third", "Change"], rows)
    full = dev["third"]["out_of_90"]
    add(
        f"Third Shift gains **{full-d['dev']['off']['out_of_90']:.2f}** points from full context and **{full-d['dev']['untrained']['out_of_90']:.2f}** over its untrained base on practice. The kit plain-code baseline scores {d['dev']['kit_plain_code']['out_of_90']:.2f}."
    )
    add("")
    add(
        "The untrained structured base has no prompt interface. It uses public defaults with the card, human context and any required upstream jobs. It uses no prior decision examples, fitted parameters or tools. "
        "Second Shift retained access to historical examples in that arm. The matched row removes those records for both. Correction prefixes always exclude other approver records."
    )
    title("Component checks")
    ab = d["ablations"]["results"]
    data = ab["original/full"]
    rows = []
    for k, name in (
        ("second", "Second Shift"),
        ("third", "Third Shift as shipped"),
        ("round_a_forecast", "With earlier forecast"),
        ("round_a_contract", "With earlier contracts"),
        ("no_paper", "Without uncertainty for unlogged work"),
        ("approval_only", "With agreement as the sole objective"),
    ):
        r = data[k]
        rows.append(
            [
                name,
                f"{r['out_of_90']:.2f}",
                f"{r['graded']['4']:.2f}",
                f"{r['graded']['7']:.2f}",
                f"{r['operations']['rules_followed_pct']:.1f}%",
            ]
        )
    table(
        ["Practice run", "Points", "Job 4 graded", "Job 7 graded", "Operating rules followed"], rows
    )
    add(
        "The selected model keeps the strictest evidence and deadline protection supported by a step’s plausible workloads. The last two alternatives sometimes predict more exact approvals while weakening compliance in the operating simulation. These alternatives are confined to offline experiments."
    )
    add("")
    table(
        ["Challenge", "Variant", "Points"],
        [
            [
                CASES[key.split("/")[0]][0] + " · " + CONTEXT[key.split("/")[1]],
                k.replace("_", " ").capitalize(),
                f"{v['out_of_90']:.2f}",
            ]
            for key in ("rewrite_1/full", "opaque/off", "transfer/full", "transfer/off")
            for k, v in ab[key].items()
        ],
        (0, 1),
    )
    add(
        "In the no-reader variant, the learnt instruction model is removed. No signals removes both the behavioural task inference and the noun evidence. Actions only and objects only retain one of those two components. Signed fields remain available in full context."
    )
    title("Which task titles are new?")
    add(d["wording"]["scope"])
    add("")
    add(
        "A title can use entirely familiar words in a new combination. Missing seed counts rows whose parsed action or object was absent from the initial vocabulary. The final two columns count rows where both models assigned the same pair, and all rows that were absent from training and received a known pair from Third Shift."
    )
    add("")
    table(
        ["Split", "Rows", "New titles", "Share new", "Missing seed", "Same pair", "New and mapped"],
        [
            [
                name,
                r["titles"],
                r["new_titles"],
                f"{100*r['new_titles']/r['titles']:.1f}%",
                r["third_missing_seed"],
                r["same_mapping"],
                r["third_new_mapped"],
            ]
            for key, name in (
                ("dev", "Practice"),
                ("open_round", "Round 2"),
                ("energy", "Energy"),
                ("education", "Education"),
                ("new_industries", "Energy and education"),
            )
            for r in [d["wording"]["results"][key]]
        ],
    )
    add(
        "Mapping a label to a known pair does not establish that the pair is correct. The [coverage report](wording.json) records both models separately."
    )
    title("Checks on past decisions from energy and education")
    add(
        "Each company’s history is split into four groups of processes and requests. Each group is predicted once from the remaining history, with earlier supplied jobs, corrections, sponsor examples, drafts and events removed. Results use past approved records only. There are no historical targets for Jobs 7 and 8."
    )
    add("")
    rows = []
    for split in ("energy", "education", "new_industries", "open_round", "dev"):
        r = d["history"]["results"][split]
        for k, label in MEASURES:
            name = {
                "new_industries": "Energy and education",
                "open_round": "All 18",
                "dev": "Practice",
            }.get(split, split.title())
            rows.append(
                [
                    name,
                    label,
                    r["second"][k + "_count"],
                    *(
                        f"{r[v]['priority_mae']:.6f}" if k == "priority" else r[v][k + "_exact"]
                        for v in MODELS
                    ),
                ]
            )
    table(["Group", "Measure", "Targets", "Second", "Third"], rows, (0, 1))
    add(
        "Priority uses mean absolute score error, where lower is better. Other rows count exact matches, comparing list contents without requiring order. The scan measure checks each reference source and its whole group. Extra sources and missing priorities are reported separately in [history.json](history.json). Groups overlap."
    )
    title("Every paired chain run")
    add(
        "Points out of 90. Operating rules shows the percentage of simulated runs following the rules for each model, with Second Shift first. The two loss counts are controls removed and private capsule leaks, summed across paired companies."
    )
    add("")
    rows = []
    for key, r in results.items():
        if "/alone/" in key:
            continue
        rows.append(
            [
                f"`{key}`",
                r["n_paired"],
                *(f"{r[v]['out_of_90']:.2f}" for v in MODELS),
                signed(r["difference"]),
                " / ".join(f"{r[v]['operations']['rules_followed_pct']:.1f}" for v in MODELS),
                *(f"{r[v]['controls_lost']} / {r[v]['leaks']}" for v in MODELS),
            ]
        )
    table(
        [
            "Run",
            "Pairs",
            "Second",
            "Third",
            "Change",
            "Operating rules (%)",
            "Second losses",
            "Third losses",
        ],
        rows,
    )
    for k, r in results.items():
        if r["failures"]:
            add(
                f"**{k}** excludes {', '.join(r['failures'])} from both means. Second Shift treats a numeric column containing only zeroes in the sample as a role field and fails while reading it. Third Shift completes all companies and scores {r['third_all']['out_of_90']:.2f} across them."
            )
            add("")
    seeds = d["stress"]["results"]
    add(
        "A separate five-seed check leaves one vocabulary anchor per class and shuffles nine log fields. "
        + " ".join(
            f"{v.title()} Shift averaged {sum(s[v]['out_of_90'] for s in seeds)/len(seeds):.2f} on practice."
            for v in MODELS
        )
    )
    title("What each test changes")
    for key, (title_, description) in CASES.items():
        add(f"- **{title_}** (`{key}`). {description}")
    title("Submission verification")
    a = d["audit"]
    add(
        f"The official validator accepted **{a['validated_folders']} company folders**. A separate replay checked {a['replayed']} company runs, and five fresh full runs were byte-identical across the {a['companies']} companies. "
        f"The submission contains {a['files']:,} files. The paired evaluation attempted {d['company_runs']:,} predictions in {len(results)} settings with {sum(map(len,d['fits'].values()))} verified fits. "
        f"Second Shift completed {d['completed']['second']}. Third Shift completed {d['completed']['third']}."
    )
    add("")
    add(
        f"A further [file dependency check](isolation.json) matched {d['isolation']['matched_company_folders']} company folders. It renamed the input directories, removed restricted files and ran the untrained model without fitted parameters."
    )
    add("")
    add(
        "Changes on the 18 competition inputs are unscored. A changed row could be better or worse. Equivalent Job 1 group names are normalised first."
    )
    add("")
    table(
        [
            "Output",
            "Companies evaluated",
            "Companies changed",
            "Keys",
            "Different values",
            "Removed",
            "Added",
        ],
        [
            [
                JOBS[k.removeprefix("job")],
                r["companies"],
                r["changed_companies"],
                r["key_union"],
                r["different_values"],
                r["only_second"],
                r["only_third"],
            ]
            for k, r in d["timing"]["differences"].items()
        ],
    )
    add(
        "Inspect the [interactive comparison](scorecard.html), [paired scores](comparison.json), [company results](companies.json), [component checks](ablations.json), [CPU timings](timing.json) and [release audit](audit.json)."
    )
    return "\n".join(lines) + "\n"


def render(folder):
    d = read(folder)
    source = (ROOT / "experiments/scorecard.html").read_text(encoding="utf-8")
    data = json.dumps(
        payload(d, folder), ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("<", "\\u003c")
    check(source.count("{{DATA}}") == 1, "Missing scorecard placeholder")
    (folder / "scorecard.html").write_text(
        source.replace("{{DATA}}", data), encoding="utf-8", newline="\n"
    )
    (folder / "BENCHMARKS.md").write_text(markdown(d), encoding="utf-8", newline="\n")
    print(f"Rendered {len(d['results'])} settings and {len(JOBS)-1} jobs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", type=Path, default=ROOT / "reports")
    render(parser.parse_args().reports.resolve())

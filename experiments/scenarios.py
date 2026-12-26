"""Public-only transfer tests. Change the inputs and never the answer keys.

The two wording sets were authored during Round A. The other interventions
are synthetic sensitivity checks. No fit or prediction imports this module.
"""

from __future__ import annotations

import hashlib
import json
import random
import re
import shutil
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
REWRITES = json.loads((HERE / "rewrites.json").read_text())
CASES = {
    "original": (),
    "case_only": ("case",),
    "rewrite_1": ("stress",),
    "rewrite_2": ("style",),
    "new_clear": ("clear",),
    "new_judgement": ("judgement",),
    "new_routine": ("routine",),
    "opaque": ("opaque",),
    "columns": ("columns",),
    "catalogue": ("catalogue",),
    "guides": ("guides",),
    "codebook": ("opaque", "codebook"),
    "energy_words": ("energy_words",),
    "education_words": ("education_words",),
    "freight": ("freight",),
    "partial_terms": ("partial_terms",),
    "new_terms": ("new_terms",),
    "passive": ("passive",),
    "regulations": ("regulations",),
    "workforce": ("workforce",),
    "citations": ("citations",),
    "dependencies": ("dependencies",),
    "label_format": ("object_first",),
    "combined_text": ("style", "regulations", "workforce", "catalogue"),
    "combined": ("style", "regulations", "workforce", "catalogue", "columns"),
    "transfer": ("style", "regulations", "workforce", "new_terms", "catalogue"),
}
BASE_CHECKS = {"omit_examples": ("omit_examples",)}


def read(path):
    return [json.loads(row) for row in path.read_bytes().splitlines() if row.strip()]


def write(path, data):
    if path.suffix == ".json":
        path.write_text(json.dumps(data) + "\n", encoding="utf-8")
    else:
        path.write_text("".join(json.dumps(r) + "\n" for r in data), encoding="utf-8")


def instructions(table, test, rng):
    ids = list(range(len(table)))
    rng.shuffle(ids)
    mapping = []
    for i, (kind, old, new) in enumerate(table):
        left, right = old.split("{}")
        if test == "case":
            new = old[:1].lower() + old[1:]
        elif test == "opaque":
            # Meaning can only be recovered by linking local forms to other records.
            new = "Use procedure %04d for the {}." % (ids[i] * 73 + 109)
        elif test in ("clear", "judgement", "routine") and test != kind:
            new = old
        mapping.append((left, right, new))

    def apply(text):
        for left, right, new in mapping:
            if text.startswith(left) and text.endswith(right):
                obj = text[len(left) : len(text) - len(right)]
                assert obj and left + obj + right == text
                return new.format(obj)
        raise ValueError(f"Unrecognised public template {text}")

    return apply


def columns(path, rng, stats):
    for f in sorted((path / "logs").glob("*.jsonl")):
        data = read(f)
        if not data:
            continue
        keys = list(data[0])
        rng.shuffle(keys)
        new = {k: k if k in ("entity", "process") else f"x{i}" for i, k in enumerate(keys)}
        changed = [{new[k]: r[k] for k in keys} for r in data]
        assert all({k: row[v] for k, v in new.items()} == old for old, row in zip(data, changed))
        stats["log_rows"] += len(data)
        write(f, changed)


# Move decision authority and preservation clauses to different positions.
# Each replacement keeps the original activity, process and legal reference.
DECISIONS = (
    "Under {law}, final say on {task} for {proc} rests solely with an authorised officer.",
    "For {proc}, {law} assigns {task} exclusively to a named colleague.",
    "{law} applies to {proc}. Only a member of staff may decide on {task}.",
    "The decision on {task} in {proc} must be made by a natural person under {law}.",
    "In {proc}, no automated decision is permitted for {task} under {law}.",
    "For {task} in {proc}, {law} restricts the final ruling to a qualified employee.",
)
CONTROLS = (
    "Retain {task} on {proc} in all cases to satisfy {law}.",
    "Removing {task} from {proc} would breach {law}.",
    "{law} makes {task} compulsory for {proc} regardless of the software used.",
    "In {proc}, keep {task} on the checklist under {law}.",
    "Under {law}, {task} must remain part of {proc} even after automation.",
    "The audit trail for {proc} must include {task} as specified by {law}.",
)


def regulation_rewriter(processes, vocab, decisions=DECISIONS, controls=CONTROLS):
    def pattern(words):
        return (
            "(?:" + "|".join(re.escape(w) for w in sorted(words, key=lambda x: (-len(x), x))) + ")"
        )

    act = [w for w in vocab["act"] if w.split()[0].endswith("ing")]
    tasks = re.compile(r"\b" + pattern(act) + " the " + pattern(vocab["obj"]) + r"\b", re.I)
    procs = re.compile(pattern([r["name"] for r in processes]), re.I)
    statute = re.compile(r"\b\w+ Rule \d+\.\d+", re.I)
    # Derive the intent from the twelve original public phrasings only.
    authority = re.compile(
        r"named human|qualified person|accountable individual|human decision|"
        r"forbids leaving|may not be delegated",
        re.I,
    )
    preserve = re.compile(
        r"mandatory control|named control|must stay|nobody may drop|"
        r"removal prohibited|makes it compulsory",
        re.I,
    )

    def apply(text, number):
        legal = statute.findall(text)
        task = tasks.findall(text)
        assert len(legal) == len(task) == 1, (legal, task, text)
        names = procs.findall(tasks.sub("...", text))
        assert len(names) == 1, (names, text)
        assert bool(authority.search(text)) != bool(preserve.search(text)), text
        forms = decisions if authority.search(text) else controls
        return forms[number % len(forms)].format(law=legal[0], task=task[0].lower(), proc=names[0])

    return apply


def workforce_event(text, kind):
    """Same staff change in a memo, with dates and request sizes preserved."""
    if kind == "memo":
        text = text.replace("is folded into", "is consolidated with")
        text = text.replace("is switched off this month.", "closes this month.")
        text = text.replace("system id ", "platform ")
        text = text.replace("staffing", "resourcing").replace("Staffing", "Resourcing")
        text = text.replace("joins the group this month", "enters the organisation this month")
    if kind == "hr":
        text = text.replace("clearance", "security access")
    if kind == "manager":
        text = re.sub(
            r"It needs (\d+) people from now on, where it had (\d+)\.",
            r"Increase headcount from \2 to \1 with immediate effect.",
            text,
        )
    return text


def catalogue(path, stats):
    """Rename processes and roles consistently, then vary typography in prose.

    Names deliberately share words with task families and regulatory language.
    Identifiers, task assignments and log role titles remain consistent.
    """
    processes = read(path / "processes.jsonl")
    company = json.loads((path / "company.json").read_bytes())
    stems = (
        "Human services",
        "Payment approval",
        "Calculation appeals",
        "Software admission",
        "Automated testing",
        "Client verification",
    )
    names = {}
    for i, r in enumerate(processes):
        names[r["name"].lower()] = f"{stems[i % len(stems)]} - site {i+1:03}"
        r["name"] = names[r["name"].lower()]
    for i, r in enumerate(company["roles"]):
        if r["dept"]:
            names[r["title"].lower()] = f"Verification desk - post {i+1:03}"
            r["title"] = names[r["title"].lower()]
    write(path / "processes.jsonl", processes)
    write(path / "company.json", company)
    rx = re.compile(
        r"(?<![\w-])(?:"
        + "|".join(re.escape(k) for k in sorted(names, key=lambda x: (-len(x), x)))
        + r")(?![\w-])",
        re.I,
    )

    def replace(m):
        stats["catalogue_mentions"] += 1
        return names[m[0].lower()].replace(" - ", "  –  ")

    for f in [
        path / f
        for f in (
            "notes.jsonl",
            "rules.jsonl",
            "context_items.jsonl",
            "context/human/presentation_items.jsonl",
        )
    ] + sorted((path / "events").glob("m*.jsonl")):
        data = read(f)
        for r in data:
            if "text" in r:
                r["text"] = rx.sub(replace, r["text"])
        write(f, data)
    for f in sorted((path / "logs").glob("*.jsonl")):
        data = read(f)
        for r in data:
            for k, v in r.items():
                if isinstance(v, str) and v.lower() in names:
                    r[k] = names[v.lower()]
                    stats["log_titles"] += 1
        write(f, data)


def transform(source, target, case, vocab):
    """Use a fresh input tree without truth. Always stage before modifying."""
    if source.parent.name not in ("train", "dev") or not (source / "truth").is_dir():
        raise ValueError("This test accepts labelled public companies only")
    if target.exists():
        raise FileExistsError(target)
    shutil.copytree(source, target, ignore=shutil.ignore_patterns("truth", "given"))
    rng = random.Random(int(hashlib.sha256(source.name.encode()).hexdigest()[:10], 16))
    stats = Counter()
    for test in (CASES if case in CASES else BASE_CHECKS)[case]:
        if test == "freight":
            from .freight import rewrite

            rewrite(source, target, vocab, stats)
        elif test in ("energy_words", "education_words"):
            from .sector import probe, verify_edits

            probe(target, vocab, test, rng, stats, read, write)
            verify_edits(source, target, read)
        elif test == "guides":
            from .documents import guides

            guides(target, rng, stats, read, write)
        elif test in ("citations", "dependencies"):
            from .documents import cites, reorder

            (cites if test == "citations" else reorder)(target, rng, stats, read, write)
        elif test == "omit_examples":
            # Keep the historical tasks but withhold their labels. This
            # permits an equal-input comparison of the two unfitted bases.
            for f in (target / "context/approver").glob("*.jsonl"):
                stats["prior_rows_removed"] += len(read(f))
                write(f, [])
        elif test in ("partial_terms", "new_terms", "passive", "object_first", "codebook"):
            from .terminology import reformulate

            reformulate(target, vocab, test, stats, read, write)
        elif test == "columns":
            columns(target, rng, stats)
        elif test == "catalogue":
            catalogue(target, stats)
        elif test == "regulations":
            path = target / "rules.jsonl"
            rules = read(path)
            render = regulation_rewriter(read(target / "processes.jsonl"), vocab)
            for i, r in enumerate(rules):
                if r["source"] == "regulation":
                    r["text"] = render(r["text"], i)
                    stats["regulations"] += 1
            write(path, rules)
        elif test == "workforce":
            path = target / "notes.jsonl"
            notes = read(path)
            for i, r in enumerate(notes):
                if r["author"] and r["kind"] == "checkin":
                    r["text"] = f"Ticket {i+500}. " + r["text"] + " Sent at 17:45."
                    stats["checkins"] += 1
            write(path, notes)
            for f in sorted((target / "events").glob("*.jsonl")):
                data = read(f)
                for r in data:
                    if "text" in r:
                        t = workforce_event(r["text"], r.get("kind", r["type"]))
                        stats["event_wording"] += t != r["text"]
                        r["text"] = t
                write(f, data)
        else:
            change = instructions(REWRITES.get(test, REWRITES["stress"]), test, rng)
            path = target / "checklists.jsonl"
            checks = read(path)
            for r in checks:
                new = change(r["instruction"])
                stats["instructions"] += new != r["instruction"]
                r["instruction"] = new
            write(path, checks)
    assert not (target / "truth").exists()
    return stats

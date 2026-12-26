"""Two synthetic sector-vocabulary probes authored after freezing the model.

Only the public surface forms change. Never apply these to the competition
inputs or to the answer keys. Both sector tests retain the same public
processes, permissions and industry labels.
"""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from pathlib import Path

from .terminology import Terms, conjugate, reformulate

ENERGY = {
    "identity": ("account holder credentials", "subscriber ID pack"),
    "payment": ("supply payment", "utility remittance"),
    "application": ("connection request", "service application"),
    "record": ("supply point file", "meter account"),
    "fee": ("network levy", "connection charge"),
    "risk": ("supply risk index", "outage risk band"),
    "contract": ("supply terms", "energy agreement"),
    "invoice": ("metered usage bill", "energy statement"),
    "appointment": ("engineer visit", "meter inspection slot"),
    "eligibility": ("tariff entitlement", "scheme qualification"),
    "complaint": ("supply dispute", "subscriber concern"),
    "report": ("operations bulletin", "service summary"),
    "access": ("portal entitlements", "control room privileges"),
    "consent": ("account holder approval", "meter data authorisation"),
    "handover": ("crew change brief", "control room transfer note"),
}
EDUCATION = {
    "identity": ("learner ID pack", "candidate credentials"),
    "payment": ("tuition remittance", "bursary payment"),
    "application": ("admissions packet", "enrolment request"),
    "record": ("student dossier", "learner file"),
    "fee": ("course charge", "tuition levy"),
    "risk": ("withdrawal risk index", "retention risk band"),
    "contract": ("study agreement", "enrolment terms"),
    "invoice": ("tuition statement", "course bill"),
    "appointment": ("advising slot", "tutorial booking"),
    "eligibility": ("bursary entitlement", "admissions qualification"),
    "complaint": ("student grievance", "learner concern"),
    "report": ("termly summary", "progress bulletin"),
    "access": ("campus portal privileges", "library system rights"),
    "consent": ("guardian authorisation", "learner permission"),
    "handover": ("tutor transfer note", "faculty handoff brief"),
}
VERBS = {
    "collect": ("assemble", "bring in"),
    "request": ("seek", "apply for"),
    "verify": ("substantiate", "attest to"),
    "assess": ("examine", "weigh up"),
    "record": ("register", "note down"),
    "update": ("change", "bring up to date"),
    "calculate": ("determine", "derive"),
    "approve": ("endorse", "sanction"),
    "send": ("transmit", "circulate"),
    "schedule": ("arrange", "reserve time for"),
    "resolve": ("remedy", "address"),
    "prepare": ("put together", "produce"),
}

# Leave two of four public checklist patterns intact for each instruction
# class. The other two each have two alternatives. The object stays explicit.
INSTRUCTIONS = {
    0: (
        "Refer to the unit handbook to complete the {} step.",
        "Finish the work on the {} as the team manual describes.",
    ),
    1: (
        "Accept the {} exactly when every field is filled and all entries agree.",
        "Reject the {} for any gap or inconsistency in the fields. Otherwise accept.",
    ),
    2: (
        "Decide for yourself whether the circumstances warrant accepting the {}.",
        "Is the {} acceptable here? That call is yours.",
    ),
    4: (
        "Follow local custom for the {} task.",
        "Carry out the work on the {} in the usual way for this office.",
    ),
    5: (
        "Continue on the {} only with a tick in every checklist box.",
        "If every item on the list for the {} is ticked, move ahead. If any is missing, stop.",
    ),
    9: (
        "Use what you have learnt from past cases to consider the {} in light of this person's situation.",
        "Deciding on the {} takes experience of the circumstances of the individual.",
    ),
}

DECIDE = (
    "{law} puts the final call on {task} for {proc} in the hands of a staff member alone.",
    "For {proc}, {task} needs an employee's own decision under {law}.",
    "A person must make the ruling on {task} in {proc}, as set out in {law}.",
    "In {proc}, {law} excludes machines from deciding on {task}.",
)
PRESERVE = (
    "For {proc}, {task} cannot be left out under {law}.",
    "To comply with {law}, {proc} has to include {task} every time.",
    "On {proc}, {task} is a required safeguard under {law}.",
    "{law} obliges the organisation to retain {task} in {proc}.",
)


def frozen(target, stage="sector"):
    """Restore the predictor frozen before each new set of public rewrites."""
    root = Path(__file__).resolve().parents[1]
    if stage not in ("sector", "freight"):
        raise ValueError(f"Unknown archive stage {stage}")
    manifest = root / "experiments" / f"{stage}_lock.sha256"
    files = [line.split("  ", 1) for line in manifest.read_text().splitlines()]
    saved = {"shift/scan.py": "scan.py.txt"}
    if stage == "sector":
        saved.update({"shift/reading.py": "reading.py.txt", "shift/lexicon.py": "lexicon.py.txt"})
    else:
        saved["shift/reading.py"] = "reading_before_freight.py.txt"
    for digest, name in files:
        path = Path(name)
        if path.is_absolute() or ".." in path.parts:
            raise ValueError(f"Unsafe manifest path {name}")
        source = root / "experiments/archive" / saved[name] if name in saved else root / name
        content = source.read_bytes()
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError(f"Different source for the {stage} comparison in {name}")
        (target / name).parent.mkdir(parents=True, exist_ok=True)
        (target / name).write_bytes(content)
    return target


def recorded():
    import json

    directory = Path(__file__).parent / "archive"
    initial = json.loads((directory / "sector_digests.json").read_bytes())
    freight = json.loads((directory / "freight_digests.json").read_bytes())
    if initial["fits"] != freight["fits"] or initial["outputs"].keys() & freight["outputs"].keys():
        raise ValueError("Inconsistent historical models or duplicate scenarios")
    initial["outputs"].update(freight["outputs"])
    return initial


def lexicon(vocab, sector, rng):
    terms = Terms(vocab, "sector")
    pairs = dict(zip(list(vocab["act"])[::2], list(vocab["act"])[1::2]))

    def select(entries, translations):
        forms = defaultdict(list)
        for word, label in entries.items():
            forms[label].append(word)
        result = {}
        for label, alts in translations.items():
            picked = rng.sample(forms[label], len(alts))
            result.update(zip(picked, alts))
            assert len(picked) < len(forms[label])
        assert len(set(result.values())) == len(result)
        return result

    terms.noun = select(
        vocab["obj"], {"energy_words": ENERGY, "education_words": EDUCATION}[sector]
    )
    terms.verb = select({w: vocab["act"][w] for w in pairs}, VERBS)
    terms.gerund = {pairs[w]: conjugate(z) for w, z in terms.verb.items()}
    return terms


def probe(target, vocab, mode, rng, stats, read, write):
    from .scenarios import regulation_rewriter, REWRITES

    table = REWRITES["stress"]
    left_right = [tuple(old.split("{}")) for _, old, _ in table]
    check = target / "checklists.jsonl"
    data = read(check)
    stats["checklists"] = len(data)
    for row in data:
        s = row["instruction"]
        matches = [
            (i, s[len(left) : len(s) - len(right)])
            for i, (left, right) in enumerate(left_right)
            if s.startswith(left) and s.endswith(right)
        ]
        assert len(matches) == 1
        i, obj = matches[0]
        if i in INSTRUCTIONS:
            row["instruction"] = rng.choice(INSTRUCTIONS[i]).format(obj)
            stats["instructions"] += 1
    write(check, data)
    f = target / "rules.jsonl"
    data = read(f)
    rewrite = regulation_rewriter(read(target / "processes.jsonl"), vocab, DECIDE, PRESERVE)
    for row in data:
        if row["source"] != "regulation":
            continue
        stats["regulations_total"] += 1
        s = row["text"]
        if not re.search(r"named human|qualified person|mandatory control|named control", s, re.I):
            row["text"] = rewrite(s, rng.randrange(4))
            stats["regulations"] += 1
    write(f, data)
    terms = lexicon(vocab, mode, rng)
    reformulate(target, vocab, mode, stats, read, write, terms)


def verify_edits(source, target, read):
    """Enforce the text-only intervention before evaluating a sector probe."""
    originals = {
        p.relative_to(source)
        for p in source.rglob("*")
        if p.is_file() and p.relative_to(source).parts[0] not in ("given", "truth")
    }
    copies = {p.relative_to(target) for p in target.rglob("*") if p.is_file()}
    if originals != copies:
        raise ValueError(f"Different inventory of input files for {source.name}")
    for path in sorted(copies):
        before = source / path
        after = target / path
        if before.read_bytes() == after.read_bytes():
            continue
        if path.name == "checklists.jsonl":
            permitted = {"name", "instruction"}
        elif path.parts[0] == "logs":
            permitted = {"activity", "task_label", "step_desc"}
        elif path.name in ("notes.jsonl", "rules.jsonl") or path.parts[0] == "events":
            permitted = {"text"}
        else:
            raise ValueError(f"Unexpected change to {path}")
        original = read(before)
        edited = read(after)
        for x, y in zip(original, edited, strict=True):
            if x.keys() != y.keys() or any(x[k] != y[k] for k in x.keys() - permitted):
                raise ValueError(f"Changed a protected field or reordered {path}")

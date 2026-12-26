"""Measure vocabulary coverage without labelling any competition answers."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

from experiments.fit import ROOT, REFERENCE, verify_reference
from reference.second_shift.shift.data import Company as CompanyA
from reference.second_shift.shift.lexicon import Lexicon as LexiconA
from shift.data import Company, dump, load, rows
from shift.lexicon import Lexicon


def surface(text):
    return " ".join(text.casefold().split())


def sources(kit, split):
    return sorted(p for p in (kit / "data" / split).iterdir() if (p / "company.json").is_file())


def tally(path, known, vocab):
    """Use all checklist rows, including history, drafts and inactive work."""
    a, b = CompanyA(path), Company(path)
    first, second = LexiconA(a, vocab), Lexicon(b, vocab)
    names = [r["name"] for r in a.checks]
    if names != [r["name"] for r in b.checks]:
        raise ValueError("Versions are reading different records")
    stats = Counter(companies=1, titles=len(names))
    for raw in names:
        key = raw.lower()
        novel = surface(raw) not in known
        stats["new_titles"] += novel
        stats["same_mapping"] += first.names[key] == second.names[key]
        for version, lex in (("second", first), ("third", second)):
            verb, noun = lex.raw[key]
            stats[version + "_missing_seed"] += verb not in vocab["act"] or noun not in vocab["obj"]
            act, obj = lex.names[key]
            maps = act in vocab["family"] and obj in vocab["domain"]
            stats[version + "_mapped"] += maps
            stats[version + "_new_mapped"] += novel and maps
    return a.meta["industry"], stats


def measure(kit):
    verify_reference()
    vocab = load(ROOT / "vocabulary.json")
    if vocab != load(REFERENCE / "vocabulary.json"):
        raise ValueError("Different seed dictionaries")
    train = sources(kit, "train")
    known = {surface(r["name"]) for p in train for r in rows(p / "checklists.jsonl")}
    groups = defaultdict(Counter)
    for split in ("dev", "open_round"):
        for p in sources(kit, split):
            industry, record = tally(p, known, vocab)
            groups[split].update(record)
            if split == "open_round":
                groups[industry].update(record)
                if industry in ("energy", "education"):
                    groups["new_industries"].update(record)
    return dict(
        train_companies=len(train),
        distinct_training_titles=len(known),
        scope="All checklist occurrences, including historical, review and inactive rows. Titles are compared with the 14 training companies after case folding and collapsing whitespace. A mapping means the inferred action and object both belong to the public vocabulary. Correctness is unknown.",
        results={k: dict(v) for k, v in sorted(groups.items())},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kit", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    measured = measure(args.kit.resolve())
    dump(args.out, measured)
    print("Round 2 title occurrences", measured["results"]["open_round"])

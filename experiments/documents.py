"""Public document reformatting tests. Use only visible wording, never labels."""

from __future__ import annotations

import re


def reorder(target, rng, stats, read, write):
    path = target / "processes.jsonl"
    original = read(path)
    names = sorted((r["name"] for r in original), key=lambda x: (-len(x), x))
    procs = re.compile(r"(?<![\w-])(?:" + "|".join(re.escape(s) for s in names) + r")(?![\w-])")
    rng.shuffle(original)
    write(path, original)
    file = target / "notes.jsonl"
    data = read(file)
    templates = (
        "{a} supplies the input required by {b}.",
        "{b} runs only after {a} has finished.",
        "Block {b} pending completion of {a}.",
        "Finish {a} before starting {b}.",
        "No change to {b} is authorised before {a} goes live.",
        "{a} is the prerequisite to launching {b}.",
    )
    for n in data:
        if n["entity"] or n["kind"] != "memo":
            continue
        words = procs.findall(n["text"])
        assert len(set(words)) == 2, n
        skeleton = procs.sub("@", n["text"])
        forward = any(x in skeleton for x in ("@ feeds @", "@ before @"))
        backward = any(
            x in skeleton
            for x in (
                "@ depends on @",
                "@ has to wait for @",
                "@ until the new @",
                "@ cannot be redesigned until @",
            )
        )
        assert forward != backward, skeleton
        a, b = words[:2] if forward else words[1::-1]
        n["text"] = rng.choice(templates).format(a=a, b=b)
        stats["dependencies"] += 1
    write(file, data)


def cites(target, rng, stats, read, write):
    # Relocate the document number. A clause and a price are both numbers
    # but only one is a reason for a local exception.
    statute = re.compile(r"\b(\w+) Rule (\d+)\.(\d+)\b")
    notes = target / "notes.jsonl"
    rules = target / "rules.jsonl"
    for file in (notes, rules):
        data = read(file)
        for row in data:
            t = row["text"]
            if file == notes and row["kind"] == "memo" and row["entity"]:
                if statute.search(t):
                    quote = rng.choice(
                        (
                            r"section \2(\3) of the \1 code",
                            r"\1 Act, art. \2 paragraph \3",
                            r"\1 regulations §\2(\3)",
                        )
                    )
                    row["text"] = statute.sub(quote, t)
                    stats["alternative_citations"] += 1
                else:
                    assert not re.search(r"\b\d+\.\d+\b", t)
                    row["text"] = rng.choice(("Roster version 3.2. ", "Budget impact £4.50. ")) + t
                    stats["ordinary_decimals"] += 1
            if row.get("source") == "sla":
                row["text"] = f"Ref {rng.randrange(500,900)}. " + t
                stats["deadline_references"] += 1
        write(file, data)


def guides(target, rng, stats, read, write):
    """Rephrase public glossary entries without changing their meaning or ids."""
    file = target / "context_items.jsonl"
    data = read(file)
    templates = (
        "The {domain} columns explained, together with the update schedule.",
        "Refresh times and definitions for each {domain} field.",
        "Interpreting {domain} values and when they are replaced.",
        "When {domain} data is reloaded and what its fields mean. A short dictionary.",
        "{domain} codebook. This lists each attribute and the frequency of updates.",
    )
    for row in data:
        if row["text"].startswith("How to read "):
            row["text"] = rng.choice(templates).format(domain=row["domain"].replace("_", " "))
            stats["data_guides"] += 1
    assert stats["data_guides"] > 0
    write(file, data)

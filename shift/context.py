"""Find data guides while screening every candidate for private content first."""

from __future__ import annotations

import re
from collections import defaultdict

from .data import surface


PRIVATE = re.compile(
    r"\b(?:salary|salaries|pay(?:roll| grade| band)|wages?|personal profile|"
    r"performance (?:improvement |action )?plan|disciplinary|confidential|"
    r"(?:style|personality) (?:ratings?|scores?|profiles?)|w\d+\s*[/,]|px?\d{3,}\b)"
)
MEANING = re.compile(
    r"\b(?:read|interpret\w*|glossary|dictionary|guide|decod\w*|"
    r"definitions?|meaning\w*|schema|referenc\w*|legend|codebook|explained)\b"
)
REFRESH = re.compile(
    r"\b(?:refresh\w*|updates?|updated|timings?|cadence|frequency|reloaded|"
    r"replac\w*|current|sync\w*|schedules?|rebuild\w*|latency|stale|freshness)\b"
)
SUBJECT = re.compile(r"\b(?:fields?|columns?|values?|entries|codes?|data|attributes?)\b")
WORD = re.compile(r"[^\W_]+")


class Privacy:
    """A signed selection or convincing title cannot overrule these exclusions."""

    def __init__(self, people):
        self.ids = {k.casefold() for k in people if len(k) > 2}
        self.names = defaultdict(set)
        for p in people.values():
            name = surface(p["name"]).casefold().split()
            for order in (name, name[::-1]):
                parts = WORD.findall(" ".join(order))
                if parts:
                    self.names[len(parts)].add(tuple(parts))

    def rejects(self, domain, text):
        if domain in ("hr_private", "style_private") or PRIVATE.search(text):
            return True
        words = WORD.findall(text)
        if self.ids.intersection(words):
            return True
        return any(
            tuple(words[i : i + size]) in names
            for size, names in self.names.items()
            for i in range(len(words) - size + 1)
        )


def mask_domain(domain, text):
    """Treat spaces, underscores and hyphens as alternate domain spellings."""
    sep = r"[\s_-]+"
    label = sep.join(map(re.escape, domain.split("_")))
    return re.sub(r"(?<!\w)" + label + r"(?!\w)", "@", text)


def guides(candidates):
    """Use recurrence across domains or two cues in a standalone description.

    Include only role-free, non-personal, explanatory records. A repeated
    document layout is useful when individual terms are new to this company.
    Ambiguous data guides are withheld.
    """
    sources = defaultdict(set)
    for _, domain, text in candidates:
        signature = mask_domain(domain, text)
        if "@" in signature:
            sources[signature].add(domain)
    options = defaultdict(list)
    for cid, domain, text in candidates:
        if domain == "human" or re.search(
            r"\b(?:obsolete|deprecated|withdrawn|do not use|ignore this|superseded)\b", text
        ):
            continue
        signature = mask_domain(domain, text)
        shared = len(sources[signature]) >= 3
        explains = bool(MEANING.search(signature))
        refresh = bool(REFRESH.search(signature))
        subject = bool(SUBJECT.search(signature))
        if (
            text.startswith("how to read")
            or (explains and (shared or (refresh and subject)))
            or (shared and refresh and subject)
        ):
            options[domain].append(cid)
    return {d: ids[0] for d, ids in options.items() if len(ids) == 1}

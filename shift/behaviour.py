"""Recognise a task family without an example contract or a familiar name."""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from itertools import combinations


def behaviour(steps):
    """Three rates measured at the level of distinct work, across processes."""
    groups = defaultdict(list)
    by_item = defaultdict(list)
    peers = defaultdict(Counter)
    for x in steps:
        if not x.records:
            continue
        groups[x.act].append(x)
        by_item[x.pid, x.obj].append(x.act)
    for acts in by_item.values():
        for a, b in combinations(acts, 2):
            peers[a][b] += 1
            peers[b][a] += 1
    for act, examples in groups.items():
        n = len(examples)
        # Symmetric overlap with the most frequent companion verb.
        twin = max(
            (c / math.sqrt(n * len(groups[other])) for other, c in peers[act].items()), default=0
        )
        yield act, n, dict(
            review=sum(bool(x.reviewer) for x in examples) / n,
            rekey=sum(x.rekey for x in examples) / n,
            twin=twin,
        )


def fit(samples):
    """Fit one-sided decision stumps with a pure high side across companies.

    A cue must identify the same family repeatedly. Select only the
    thresholds with at least half the family's observations above them.
    Unknown clusters outside those regions receive no structural vote.
    """
    learned = {}
    total = Counter(label for _, label, _ in samples)
    for field in ("review", "rekey", "twin"):
        for label in sorted(total):
            ceiling = max(f[field] for n, y, f in samples if y != label)
            beyond = sorted(f[field] for n, y, f in samples if y == label and f[field] > ceiling)
            if len(beyond) >= max(5, total[label] / 2):
                learned[field] = [round((ceiling + beyond[0]) / 2, 7), label]
    return learned


def apply(steps, vocabulary, params):
    """Signed skills and official seed meanings always take precedence."""
    rules = params.get("behaviour")
    missing = {x.act for x in steps if x.act not in vocabulary["family"]}
    if not missing or not rules:
        return vocabulary
    result = dict(vocabulary, family=dict(vocabulary["family"]))
    for act, n, rates in behaviour(steps):
        if act not in missing or n < 5:
            continue
        labels = {label for field, (threshold, label) in rules.items() if rates[field] >= threshold}
        if len(labels) == 1:
            result["family"][act] = labels.pop()
    return result


def stems(form):
    return {t for t in re.findall("[a-z]+", form) if len(t) >= 4}


def evidence(names, vocab, meanings):
    """Pool unambiguous content words across a company's object synonyms.

    A single 'customer' does not identify a domain. A second independent
    word, or an exact embedded long noun, supplies corroboration. Words
    shared by multiple objects have no vote.
    """
    keys = defaultdict(set)
    heads = defaultdict(set)
    for form, obj in vocab["obj"].items():
        heads[obj].add(form.split()[-1])
        heads[obj].add(obj)
        for word in stems(form):
            keys[word].add(obj)
    votes = defaultdict(Counter)
    corroborated = set()
    seen = set()
    for word in sorted(names):
        obj = names[word]
        if obj in meanings:
            continue
        for term in sorted(stems(word)):
            if term in keys:
                matches = keys[term]
            else:
                matches = {
                    k
                    for w, labels in keys.items()
                    if len(w) >= 4 and len(term) >= len(w) + 2 and term.startswith(w)
                    for k in labels
                }
            if len(matches) == 1:
                k = next(iter(matches))
                # "customer" and "client" could modify entirely different
                # things. At least one match must identify the head noun.
                if term in heads[k] or word.split()[-1] == term:
                    corroborated.add((obj, k))
                if (obj, term) in seen:
                    continue
                seen.add((obj, term))
                votes[obj][k] += 2 if len(term) >= 7 and vocab["obj"].get(term) == k else 1
    for key, v in votes.items():
        best, count = v.most_common(1)[0]
        if (key, best) in corroborated and count >= 2 and 2 * count > sum(v.values()):
            yield key, best

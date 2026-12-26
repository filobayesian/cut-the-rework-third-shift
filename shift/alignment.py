"""Company-local alias induction and grounding in previously signed fields."""

from __future__ import annotations

from collections import Counter, defaultdict

from .data import index
from .behaviour import evidence


def align(seed, nodes, pairs, namespace):
    """Build consistent clusters using the strongest compatible links first.

    Only direct, unambiguous co-occurrences can join two unlabelled groups.
    A conflict between seed labels blocks a merge. Unsupported labels stay
    local and are never passed to another company or back into the model.
    """
    if all(w in seed for w in nodes):
        return {w: seed[w] for w in nodes}
    links = Counter()
    for a, b, strength in pairs:
        if a != b and strength == 1:
            links[min(a, b), max(a, b)] += 1
    parent = {w: w for w in nodes}
    tag = {w: seed.get(w) for w in nodes}

    def root(w):
        while parent[w] != w:
            parent[w] = parent[parent[w]]
            w = parent[w]
        return w

    for (a, b), count in sorted(links.items(), key=lambda z: (-z[1], z[0])):
        x, y = sorted((root(a), root(b)))
        if x == y or (tag[x] and tag[y] and tag[x] != tag[y]):
            continue
        if count < 2:
            continue
        parent[y] = x
        tag[x] = tag[x] or tag[y]
    # Two independent links may be to different phrases for the same
    # anchored action. Pool these votes *after* strong groups have formed.
    # No transitive propagation across uncertain single edges.
    support = defaultdict(Counter)
    for (a, b), count in links.items():
        for u, v in ((root(a), root(b)), (root(b), root(a))):
            if not tag[u] and tag[v]:
                support[u][tag[v]] += count
    for node, votes in support.items():
        winner = unique_vote(votes)
        if winner and votes[winner] >= 2 and 2 * votes[winner] > sum(votes.values()):
            tag[node] = winner
    return {w: tag[root(w)] or f"{namespace}/{root(w)}" for w in nodes}


def unique_vote(counter):
    ranked = counter.most_common(2)
    if ranked and (len(ranked) == 1 or ranked[0][1] > ranked[1][1]):
        return ranked[0][0]
    return None


def residual_domain(objects, vocab, inferred, votes, allowed):
    """Complete one missing read only with independent escalation evidence.

    A human-only task can have a signed escalation but no agent read. Check
    whether the *whole* local inventory agrees with the public domain counts,
    including sensitivity and amount. A split cluster, additional family or
    contradictory trigger is a reason to abstain. Never infer a private read.
    """
    domains = inferred["domain"]
    unknown = objects - domains.keys()
    if len(unknown) != 1 or len(objects) != len(vocab["domain"]):
        return
    token = next(iter(unknown))
    flags = ("amount", "sensitive")
    if any(not votes.get((k, token)) or len(votes[k, token]) != 1 for k in flags):
        return

    def signature(v, obj):
        return v["domain"][obj], *(obj in v[k] for k in flags)

    counts = Counter(signature(vocab, o) for o in vocab["domain"])
    counts.subtract(signature(inferred, o) for o in objects - unknown)
    remainder = +counts
    if -counts or sum(remainder.values()) != 1:
        return
    domain, *expected = next(iter(remainder))
    if (
        domain in allowed
        and domain not in ("style_private", "hr_private")
        and expected == [token in inferred[k] for k in flags]
    ):
        domains[token] = domain


def attributes(co, names, vocabulary, objects=None):
    """Infer attributes of unanchored clusters, without guessing base names.

    An accepted skill is evidence about the verb. A signed read and explicit
    triggers describe the object. Nothing here changes the signed contracts.
    """
    if not any(a.startswith("a/") or o.startswith("o/") for a, o in names.values()):
        return vocabulary

    def observations(job):
        return {**co.decisions(job), **index(co.given.get(job, ()), "src")}

    j4, j5 = observations(4), observations(5)
    counts = defaultdict(Counter)
    for r in co.checks:
        a, o = names[r["name"].lower()]
        signed = j4.get(r["src"], {})
        if a.startswith("a/") and signed.get("skill") in co.meta["families"]:
            counts["family", a][signed["skill"]] += 1
        if o.startswith("o/"):
            if "triggers" in signed:
                for feature, code in (
                    ("amount", "amount_over_limit"),
                    ("sensitive", "sensitive_case"),
                ):
                    counts[feature, o][code in signed["triggers"]] += 1
            reads = j5.get(r["src"], {}).get("reads", [])
            if (
                len(reads) == 1
                and reads[0] in co.meta["data_domains"]
                and reads[0] not in ("style_private", "hr_private")
            ):
                counts["domain", o][reads[0]] += 1
    result = dict(
        vocabulary,
        family=dict(vocabulary["family"]),
        domain=dict(vocabulary["domain"]),
        amount=set(vocabulary["amount"]),
        sensitive=set(vocabulary["sensitive"]),
    )
    for (feature, token), votes in counts.items():
        value = unique_vote(votes)
        if feature in ("family", "domain") and value:
            result[feature][token] = value
        if feature in ("amount", "sensitive") and value is True:
            result[feature].add(token)
            if feature == "amount":
                result["domain"].setdefault(token, "financial")
    if objects and co.arm != "untrained":
        for token, base in evidence(objects, vocabulary, result["domain"]):
            result["domain"][token] = vocabulary["domain"][base]
            for flag in ("sensitive", "amount"):
                if base in vocabulary[flag] and not counts[flag, token]:
                    result[flag].add(token)
        residual_domain(set(objects.values()), vocabulary, result, counts, co.meta["data_domains"])
    return result

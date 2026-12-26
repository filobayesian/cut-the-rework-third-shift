"""Resolve a company's vocabulary from independent local evidence.

Parameter fitting pools labelled public training companies. At inference each
company gets its own, short-lived graph. A history row can vote on a pattern,
never on an unrelated source id or another company's predictions.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from functools import lru_cache
from itertools import combinations, permutations

from .data import index

CLASSES = ("clear", "judge", "routine")


def supervision(job3, job4, active):
    """High-precision observations. Silence carries no label."""
    if not active:
        return "absent"
    if job3.get("mode") == "automate":
        return "automated"
    if job4.get("evidence") in ("observed", "certified") and "triggers" in job4:
        if "missing_evidence" not in job4["triggers"]:
            return "discretion"
    return None


def evidence(co):
    """Historical corrections and signed upstream inputs, subject to the arm."""
    return tuple({**co.decisions(j), **index(co.given.get(j, ()), "src")} for j in (3, 4))


def fit_reader(sources, instructions):
    """Fit class frequencies and reliability of each kind of weak supervision."""
    counts = Counter()
    cues = defaultdict(Counter)
    for template, cue in sources:
        name = instructions.get(template)
        if name is None:
            continue
        if cue:
            cues[cue][name] += 1
        if cue != "absent":
            counts[name] += 1
    return {"live": dict(counts), "observations": {k: dict(v) for k, v in sorted(cues.items())}}


@lru_cache(maxsize=256)
def ngrams(s):
    """Character fragments shared by inflections. No language model or word list."""
    words = re.findall(r"[a-z]{3,}", s.replace("<item>", ""))
    return frozenset(
        word[i : i + n]
        for w in words
        for word in ("^" + w + "$",)
        for n in (3, 4)
        for i in range(len(word) - n + 1)
    )


def similarity(s, t):
    a, b = ngrams(s), ngrams(t)
    return len(a & b) / math.sqrt(max(1, len(a) * len(b)))


def separate(graph, frequencies, fixed, anchors, model):
    """Resolve disconnected instruction families when supervision is sparse.

    Only attempt a one-to-one assignment for three well-supported components,
    with no conflicts among their known meanings. A common label with no
    textual information is best matched to the common training class. Cues
    from signed work or a known wording are hard constraints.
    """
    remaining = set(frequencies)
    if not remaining or any(not graph[k] for k in remaining):
        return {}
    peaks = {k: max(graph[k].values()) for k in remaining}
    components = []
    while remaining:
        start = min(remaining)
        remaining.remove(start)
        pending = [start]
        group = []
        while pending:
            s = pending.pop()
            group.append(s)
            for t, n in graph[s].items():
                if t in remaining and n >= max(2, 0.15 * max(peaks[s], peaks[t])):
                    remaining.remove(t)
                    pending.append(t)
        if len(group) < 2:
            return {}
        components.append(sorted(group))
    if len(components) != len(CLASSES) or set(model["live"]) != set(CLASSES):
        return {}
    support = [{fixed[k] for k in group if k in fixed} for group in components]
    compatible = [
        p
        for p in permutations(CLASSES)
        if all(not seen or seen == {y} for seen, y in zip(support, p))
    ]
    if not compatible:
        return {}
    if len(compatible) > 1:
        # Compare *shares*, so aliases or a bigger entity do not increase
        # confidence just by repeating the same phrase many times.
        n = sum(frequencies.values())
        total = sum(model["live"].values())
        mass = [sum(frequencies[k] for k in group) / n for group in components]
        local = {
            (i, y): sum(
                max(
                    (similarity(k, other) for other, label in anchors.items() if label == y),
                    default=0,
                )
                for k in group
            )
            / len(group)
            for i, group in enumerate(components)
            for y in CLASSES
        }

        def score(order):
            return sum(
                local[i, y] + mass[i] * math.log(model["live"][y] / total)
                for i, y in enumerate(order)
            )

        compatible.sort(key=score, reverse=True)
        if score(compatible[0]) - score(compatible[1]) < 1e-6:
            return {}
    return {k: y for group, y in zip(components, compatible[0]) for k in group}


def infer_patterns(templates, groups, local, anchors, model):
    """Combine links, approved examples and text for each unfamiliar phrase.

    A pair of forms gets one vote per *distinct* physical step. Duplicate
    checklist lines add no extra reliability. Strong local evidence gets
    priority over a noisy alignment with a single opposite-class neighbour.
    """
    unknown = sorted(set(templates) - anchors.keys())
    if not unknown:
        return anchors
    graph = defaultdict(Counter)
    frequencies = Counter()
    for group in groups:
        frequencies.update(group)
        for a, b in combinations(sorted(set(group)), 2):
            graph[a][b] += 1
            graph[b][a] += 1
    fixed = dict(anchors)
    for form in unknown:
        votes = Counter()
        for event, amount in local.get(form, {}).items():
            counts = model["observations"].get(event, {})
            total = sum(counts.values())
            for y, n in counts.items():
                votes[y] += amount * math.log((n + 1) * len(CLASSES) / (total + len(CLASSES)))
        if votes:
            top, support = votes.most_common(1)[0]
            if support > 0 and support > sum(max(0, v) for y, v in votes.items() if y != top):
                fixed[form] = top
    if any(s not in fixed for s in unknown):
        fixed.update(separate(graph, frequencies, fixed, anchors, model))
    unresolved = [s for s in unknown if s not in fixed]
    if not unresolved:
        return fixed

    # Character overlap generalises to new phrasings. The strongest direct
    # links override this weak signal. Ignore isolated edges between groups
    # of very common patterns (e.g. a retired homonym beside a live step).
    score = {}
    for s in unresolved:
        text = Counter()
        for f, y in anchors.items():
            text[y] = max(text[y], similarity(s, f))
        score[s] = {
            y: text[y] + 0.02 * model["live"].get(y, 0) / max(1, sum(model["live"].values()))
            for y in CLASSES
        }
    belief = score
    for _ in range(5):
        nxt = {}
        for s in unresolved:
            mass = Counter(score[s])
            for t, w in graph[s].items():
                if w < 0.05 * max(graph[s].values()):
                    continue
                if t in fixed:
                    mass[fixed[t]] += w
                elif t in belief:
                    for y in CLASSES:
                        mass[y] += w * belief[t][y]
            total = sum(mass.values()) or 1
            nxt[s] = {y: mass[y] / total for y in CLASSES}
        belief = nxt
    for s in unresolved:
        fixed[s] = max(CLASSES, key=belief[s].get)
    return fixed


STATUTE = re.compile(
    r"\b\w+\s+rule\s+\d+\.\d+\b|"
    r"(?:§{1,2}|\b(?:art(?:icle)?|s(?:ec(?:tion)?)?|reg(?:ulation)?|rule|law|act)"
    r"\b\.?)\s*(?:no\.?\s*)?\d+(?:[.-]\d+|\([a-z0-9]+\))*"
)


def mandated(text):
    """Distinguish a citation or legal obligation from a date, price or version."""
    s = text.casefold()
    if re.search(
        r"\b(?:no legal (?:basis|requirement)|not (?:required|mandated) by|"
        r"no (?:law|rule|regulation) (?:requires|behind)|not a legal obligation)\b",
        s,
    ):
        return False
    return bool(
        STATUTE.search(s)
        or re.search(
            r"\b(?:required by law|legally (?:binding|required|mandated)|"
            r"statutory (?:requirement|duty|obligation)|by legal mandate)\b",
            s,
        )
    )


def precedes(masked):
    """Infer precedence from the two clauses, including negated 'before'."""
    left, link, tail = masked.split("@", 2)
    prefix = left.rsplit(".", 1)[-1]
    blocked = bool(
        re.search(
            r"\b(?:do not|don.t|cannot|can.t|mustn.t|must not|not permitted|not allowed|"
            r"no (?:change|work|redesign|start)|hold|block|defer|postpone|delay)\b",
            prefix + " " + link,
        )
    )
    if re.search(
        r"\b(?:after|until|pending|once|depends? (?:up)?on|prerequisite is|"
        r"has to wait|waits? for|downstream|relies on|consumes?|follows?|"
        r"requires?|receives? (?:inputs? )?from|fed by|preceded by)\b",
        link,
    ):
        return False
    if re.search(r"\bbefore\b", link):
        return not blocked
    if re.search(
        r"\b(?:feeds?|precedes?|upstream|prerequisite (?:for|of|to)|"
        r"precondition|unlocks?|supplies|provides? (?:an? )?inputs? to|followed by)\b",
        link,
    ):
        return True
    return None


def clause(text, lex, step):
    """Factor out the service name, statute number and the exact operation.

    'Inform people' is an operation. 'A person must decide' restricts
    authority. Mask the action along with its object before comparing rules.
    """
    masked, _ = lex.mask_processes(text.lower(), "<process>")
    s = STATUTE.sub("<law>", masked)
    _, act, obj = step
    actions = [m for m in lex.act_re.finditer(s) if lex.a[m[0]] == act]
    for o in lex.obj_re.finditer(s):
        if lex.o[o[0]] != obj:
            continue
        passive = lex.passive(s, o)
        if passive and passive[0] == act:
            return re.sub(r"\b(?:the|a|an|each) $", "", s[: o.start()]) + "<task>" + s[passive[1] :]
        for a in reversed(actions):
            if a.end() <= o.start() and s[a.end() : o.start()].strip() in ("", "the", "a", "each"):
                return s[: a.start()] + "<task>" + s[o.end() :]
    return s


POSSIBLE_CHANGE = re.compile(
    r"\b(?:rumou?rs?|(?:might|could|may) (?:be added|start|begin)|"
    r"next year|propos\w*|considering|suggest\w*|floated|"
    r"thinking (?:about|of)|talk of|nothing has happened|"
    r"(?:don't|do not) do it|not yet (?:live|in use))\b",
    re.I,
)


def speculative(text, lex, step):
    """Test what the note says about the activity, excluding its own name.

    A verb or process title can itself be about a proposal. Evidence that an
    activity is hypothetical must occur outside the identified task and title.
    Keep unmatched cues when the mention cannot be resolved completely.
    """
    if not POSSIBLE_CHANGE.search(text):
        return False
    return bool(POSSIBLE_CHANGE.search(clause(text, lex, step)))


# A modifier must qualify the exercise of authority. Personal information,
# manual records and a digital signature alone are insufficient evidence.
SIGNATURE = re.compile(
    r"\b(?:(?:personal|manual|handwritten|in[- ]person|wet[- ]ink)\s+"
    r"(?:signature|sign[- ]?off|authori[sz]ation|approval|assent|endorsement)s?|"
    r"(?:personally|manually)\s+(?:approv(?:e[sd]?|ing)|sign(?:s|ed|ing)?(?: off)?|"
    r"authori[sz](?:e[sd]?|ing))|"
    r"(?:signed(?: off)?|approved|authori[sz]ed)\s+(?:personally|in person|by hand|manually))\b",
    re.I,
)
WAIVER = re.compile(
    r"\b(?:waives?|waived|optional|need not|no longer|not (?:necessary|required|needed)|"
    r"(?:is|are) not mandatory|does not (?:need|require)|"
    r"(?:can|may) (?:\w+ ){0,3}without|"
    r"no (?:personal|manual|handwritten|in[- ]person|wet[- ]ink))\b",
    re.I,
)


def intent(form, learned):
    """Reserve authority on direct evidence. Preserve other required work.

    The process, task and law markers appear in both kinds of requirement.
    Their shared spelling supplies no evidence that a person must decide
    or that the reset may remove a step. Only reuse exact learned clauses.
    """
    if form in learned:
        return learned[form]
    if re.search(
        r"\b(?:retain|keep|remain|remov\w*|preserv\w*|drop|compulsory|"
        r"omitt?\w*|audit trail|mandatory control|named control)\b",
        form,
    ):
        return "control"
    if SIGNATURE.search(form) and not WAIVER.search(form):
        return "regulated"
    if re.search(
        r"\b(?:human\w*|people|software|automated|automation|staff|discretion|"
        r"(?:person|individual|machine|algorithm|computer|officer|employee|colleague|"
        r"practitioner|professional|decision)s?|decid(?:e[sd]?|ing)|"
        r"delegat(?:e[sd]?|ing|ion))\b",
        form,
    ):
        return "regulated"
    return "control"


def apply_rules(scan, data):
    """Transfer local authority decisions only where their cause is identifiable."""
    anchors = scan.params.get("clauses", {})
    modes = scan.co.decisions(3) if anchors else {}
    if anchors:
        modes.update(index(scan.co.given.get(3, ()), "src"))
    votes = defaultdict(Counter)
    pending = []
    for key, texts in data.items():
        step = scan.steps[key]
        for text in texts:
            form = clause(text, scan.lex, key)
            pending.append((step, form))
            # Several laws on one step obscure which one forced the outcome.
            # Approval of monetary items can itself require a human.
            if form in anchors or len(texts) != 1:
                continue
            observed = {modes[s]["mode"] for s in step.srcs if "mode" in modes.get(s, {})}
            if len(observed) != 1:
                continue
            if observed != {"humanize"}:
                votes[form]["control"] += 1
            elif not (step.reviewer and step.obj in scan.lex.vocab["amount"]):
                votes[form]["regulated"] += 1
    labels = dict(anchors)
    for k, c in votes.items():
        if c["control"] != c["regulated"]:
            labels[k] = c.most_common(1)[0][0]
    for step, form in pending:
        if form not in labels:
            labels[form] = intent(form, anchors)
        setattr(step, labels[form], True)

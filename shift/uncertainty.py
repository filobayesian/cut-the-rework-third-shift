"""Contract estimates when a real step is only attested in check-ins."""

from __future__ import annotations

from collections import Counter

from .trees import predict


def cases(step, params, median):
    """Distribution of two binary risks, retaining their dependence.

    A signed priority may leave several compatible volumes and error rates.
    Use conditional counts within each volume so that later workload evidence
    can reweight the volume without double counting that priority.
    """
    prior = dict(zip(params["volumes"], params["note_counts"]))
    counts = step.volume_counts or prior
    mass = Counter()
    for v, weight in counts.items():
        rates = step.rate_counts.get(v, {})
        if rates:
            high = sum(n for e, n in rates.items() if e > median) / sum(rates.values())
        else:
            high = max(0, step.hi - max(step.lo - 1, median)) / (step.hi - step.lo + 1)
        mass[v >= 800, True] += weight * high
        mass[v >= 800, False] += weight * (1 - high)
    return mass


def contract_options(step, scan, features):
    """Mass of each contract supported by the logs and signed priorities."""
    model = scan.params
    judge = model["paper_judgement"]
    options = Counter()
    for (busy, error), weight in cases(step, model, scan.median).items():
        if not weight:
            continue
        for discretion, probability in ((False, 1 - judge), (True, judge)):
            if not probability:
                continue
            f = dict(features, judge=discretion, high_volume=busy)
            level = min(5, 2 + discretion + step.regulated + error)
            evidence = predict(model["trees"]["evidence"], f)
            deadline = predict(model["trees"]["deadline"], f)
            if step.control or step.regulated:
                evidence = "certified"
            options[(level, evidence, deadline)] += weight * probability
    return options


def select(options, triggers, safeguards=True):
    """Protect evidence standards and escalation triggers across plausible cases.

    Every retained row must cover the strictest plausible evidence and deadline.
    Choose skill level by expected agreement. The offline ablation reports what
    would happen if agreement alone drove the decision.
    """
    proofs = ("any", "observed", "certified")

    def utility(row):
        level, proof, deadline = row
        total = 0.0
        for (lv, ev, risk), weight in options.items():
            overlap = 1.0 if deadline == risk else len(triggers) / (len(triggers) + 1)
            exact = level == lv and proof == ev and deadline == risk
            total += weight * (100 * exact + 5 * (level == lv) + 10 * (proof == ev) + 15 * overlap)
        return total, proofs.index(proof), level, deadline

    if safeguards:
        proof = max((p for _, p, _ in options), key=proofs.index)
        deadline = any(d for _, _, d in options)
        return max(((level, proof, deadline) for level, _, _ in options), key=utility)

    return max(options, key=utility)


def paper_contract(step, scan, features, triggers):
    return select(contract_options(step, scan, features), triggers)

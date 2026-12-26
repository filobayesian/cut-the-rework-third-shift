# Modified for Third Shift, Round 2. Based on Second Shift by Filippo Gombac.
"""Reconcile effort with a published, rounded share of automation."""

from __future__ import annotations

from bisect import bisect_left
from collections import Counter
from itertools import accumulate
from math import gcd, exp, fsum


def interval(automated, recorded, share, max_extra):
    """Integer totals producing this rounded share. Check the rounding endpoints too."""

    def start(inclusive):
        low, high = 0, max_extra + 1
        while low < high:
            mid = (low + high) // 2
            value = round(automated / (recorded + mid), 4)
            if value < share or (inclusive and value == share):
                high = mid
            else:
                low = mid + 1
        return low

    return start(True), start(False)


def combine(mass, weights, limits, stop):
    """Add one task to a workload histogram.

    Each volume spreads mass across regularly spaced totals. A sliding
    window counts a whole range of admissible minutes in one pass.
    """
    if len(mass) < 120:
        out = Counter()
        for v, w in weights.items():
            for m in limits:
                h = v * m
                for k, c in mass.items():
                    if k + h < stop:
                        out[k + h] += c * w
        return out
    unit = gcd(*weights, *mass)
    lower = min(mass)
    upper = max(mass)
    out = Counter()
    for v, w in weights.items():
        low = lower + v * limits.start
        high = min(stop, upper + v * limits[-1] + 1)
        if low >= high:
            continue
        width = v * len(limits)
        for start in range(low, min(low + v, high), unit):
            total = 0
            for k in range(start, high, v):
                x = k - v * limits.start
                total += mass.get(x, 0) - mass.get(x - width, 0)
                if total:
                    out[k] += total * w
    return out


def workload(papers, target, recorded, auto, lo, hi):
    """Condition each paper step on the same budget, including multi-step gaps.

    Each admissible volume has a frequency from the priority model. Its
    unobserved handling time ranges over the integer minutes seen at this
    company. Sum the workloads of the *other* steps by convolution, then
    count all compatible assignments without enumerating their products.
    """
    if not papers or not target or not auto:
        return
    support = [x.volume_counts or Counter(x.volume_choices) for x in papers]
    if not all(support):
        return
    low, stop = interval(auto, recorded, target, sum(max(vol) * hi for vol in support))
    if low >= stop:
        return
    limits = range(lo, hi + 1)
    for i, x in enumerate(papers):
        mass = {0: 1}
        for j, weights in enumerate(support):
            if j != i:
                mass = combine(mass, weights, limits, stop)
                if not mass:
                    return
        values = sorted(mass)
        prefix = [0, *accumulate(mass[z] for z in values)]
        minutes = volume = count = 0
        counts = Counter()
        for v, w in support[i].items():
            for m in limits:
                b = bisect_left(values, stop - v * m)
                a = bisect_left(values, low - v * m)
                freq = (prefix[b] - prefix[a]) * w
                if freq:
                    count += freq
                    volume += freq * v
                    minutes += freq * v * m
                    counts[v] += freq
        if count:
            x.volume_choices = tuple(sorted(counts))
            x.volume = volume / count
            x.minutes = minutes / volume
            x.volume_counts = counts


def forecast_volumes(scan, deadline_policy=False):
    """Update uncertain volumes using the reported company-wide rework rate.

    In public training data the rate is the volume-weighted error rate across
    all steps, rounded to four places. Thus the sum of (error - rate) times
    volume should be close to zero. For each paper step, approximate the
    residual from all *other* steps by a normal distribution and use the
    implied likelihood to reweight its volume choices.

    Return planning estimates only. No weights or gates in a work contract
    can be weakened by an aggregate company statistic.
    """
    prior = dict(zip(scan.params["volumes"], scan.params.get("note_counts", ())))
    if not any(prior.values()):
        return {}
    rate = scan.co.meta["current_rework_rate"]
    mu = variance = total = 0.0
    uncertain = []
    estimates = {}
    approvals = scan.co.decisions(4) if deadline_policy else {}
    for step in scan.steps.values():
        total += step.volume
        if step.records:
            mu += step.volume * (step.error - rate)
            # Uniform discrete error percentages observed through truncated counts.
            variance += step.volume**2 * ((step.hi - step.lo + 1) ** 2 - 1) / 120000
            continue
        mass = step.volume_counts or prior
        if approvals:
            # An unlogged step has no measured queue time. Where the company
            # uses deadline alerts, a signed trigger tells us its volume band.
            bands = {
                "deadline_risk" in approvals[src]["triggers"]
                for src in step.srcs
                if src in approvals and "triggers" in approvals[src]
            }
            if len(bands) == 1:
                busy = bands.pop()
                mass = {v: n for v, n in mass.items() if (v >= 800) == busy and n} or mass
        if len(mass) == 1:
            estimates[step.key] = next(iter(mass))
        size = sum(mass.values())
        options = []
        # A rounded priority can support a different set of error rates
        # for each volume. Condition on volume before reweighting by rework.
        joint = getattr(step, "rate_counts", {})
        for v, n in mass.items():
            if not n:
                continue
            rates = joint.get(v) or {e: 1 for e in range(step.lo, step.hi + 1)}
            denom = size * sum(rates.values())
            options.extend((v * (e / 100 - rate), v, n * c / denom) for e, c in rates.items())
        avg = fsum(x * w for x, v, w in options)
        var = fsum((x - avg) ** 2 * w for x, v, w in options)
        mu += avg
        variance += var
        if len(mass) > 1:
            uncertain.append((step.key, avg, var, options))
    # Uniform rounding uncertainty of half one reported unit in either direction.
    variance += (total * 0.00005) ** 2 / 3
    for key, avg, var, options in uncertain:
        denom = 2 * max(1.0, variance - var)
        samples = [(v, w * exp(-((mu - avg + x) ** 2) / denom)) for x, v, w in options]
        weight = fsum(w for v, w in samples)
        if weight > 1e-10:
            estimates[key] = fsum(v * w for v, w in samples) / weight
    return estimates

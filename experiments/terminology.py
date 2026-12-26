"""Public-input vocabulary interventions. Never available to either model."""

from __future__ import annotations

import re
import hashlib
from collections import defaultdict

# The exact substitutions are published to make the stress test contestable.
# Alias families keep the kit's ids and the decisions they refer to.
NOUN = {
    "payment": ("disbursement", "payout", "settlement sum"),
    "identity": ("personal credentials", "proof pack", "identification papers"),
    "record": ("case history", "client dossier", "customer file"),
    "invoice": ("billing notice", "supplier statement", "vendor charge sheet"),
    "appointment": ("reserved time", "meeting slot", "consultation date"),
    "consent": ("authorisation form", "assent", "recorded permission"),
    "risk": ("hazard level", "risk classification", "exposure band"),
    "stock": ("goods on hand", "warehouse tally", "inventory position"),
    "complaint": ("customer objection", "reported concern", "client protest"),
}
VERB = {
    "verify": ("inspect", "cross-check", "authenticate", "corroborate"),
    "calculate": ("derive", "quantify", "reckon", "figure out"),
    "record": ("document", "register", "write down", "key in"),
    "collect": ("acquire", "amass", "accumulate", "bring together"),
    "approve": ("ratify", "endorse", "sanction", "grant approval for"),
    "resolve": ("remedy", "address", "deal with", "take care of"),
    "assign": ("delegate", "distribute", "apportion", "allot"),
    "reconcile": ("harmonise", "align", "compare", "square up"),
}

# A separate voice test retains original vocabulary but changes grammatical order.
PAST = {
    "collect": "collected",
    "gather": "gathered",
    "obtain": "obtained",
    "pull together": "pulled together",
    "request": "requested",
    "ask for": "asked for",
    "call for": "called for",
    "verify": "verified",
    "check": "checked",
    "confirm": "confirmed",
    "validate": "validated",
    "assess": "assessed",
    "evaluate": "evaluated",
    "review": "reviewed",
    "appraise": "appraised",
    "record": "recorded",
    "enter": "entered",
    "log": "logged",
    "capture": "captured",
    "update": "updated",
    "amend": "amended",
    "revise": "revised",
    "refresh": "refreshed",
    "calculate": "calculated",
    "compute": "computed",
    "work out": "worked out",
    "approve": "approved",
    "sign off": "signed off",
    "authorise": "authorised",
    "send": "sent",
    "issue": "issued",
    "dispatch": "dispatched",
    "forward": "forwarded",
    "reconcile": "reconciled",
    "balance": "balanced",
    "match": "matched",
    "pair up": "paired up",
    "link": "linked",
    "map": "mapped",
    "schedule": "scheduled",
    "book": "booked",
    "plan": "planned",
    "assign": "assigned",
    "allocate": "allocated",
    "hand over": "handed over",
    "route": "routed",
    "escalate": "escalated",
    "refer": "referred",
    "raise": "raised",
    "resolve": "resolved",
    "fix": "fixed",
    "settle": "settled",
    "sort out": "sorted out",
    "prepare": "prepared",
    "draft": "drafted",
    "compile": "compiled",
    "archive": "archived",
    "file": "filed",
    "store": "stored",
    "shelve": "shelved",
}


def conjugate(phrase):
    first, space, rest = phrase.partition(" ")
    if first.endswith("e"):
        first = first[:-1]
    elif first == "allot":
        first += "t"
    return first + "ing" + space + rest


def pattern(choices):
    return "(?:" + "|".join(re.escape(s) for s in sorted(choices, key=lambda w: (-len(w), w))) + ")"


class Terms:
    def __init__(self, vocab, mode, salt=""):
        self.mode = mode
        nouns = defaultdict(list)
        verbs = defaultdict(list)
        for word, k in vocab["obj"].items():
            nouns[k].append(word)
        original = list(vocab["act"])
        pairs = dict(zip(original[::2], original[1::2]))
        assert all(
            vocab["act"][a] == vocab["act"][g] and g.split()[0].endswith("ing")
            for a, g in pairs.items()
        )
        for w in pairs:
            verbs[vocab["act"][w]].append(w)
        count = 1 if mode == "partial_terms" else 0
        self.noun = {
            w: new for k, forms in NOUN.items() for w, new in zip(nouns[k][count:], forms[count:])
        }
        self.verb = {
            w: new for k, forms in VERB.items() for w, new in zip(verbs[k][count:], forms[count:])
        }
        if mode == "codebook":
            # Map each *surface*, not each class, to an arbitrary new token.
            # No shared substring, ordering or ID encodes synonym membership.
            def word(part, text):
                b = hashlib.sha256((salt + "/" + part + "/" + text).encode()).digest()
                return "".join(chr(97 + i % 26) for i in b[:10])

            self.noun = {w: word("object", w) for w in vocab["obj"]}
            self.verb = {w: word("action", w) for w in pairs}
            words = [*self.noun.values(), *self.verb.values()]
            assert len(set(words)) == len(words) and not set(words).intersection(
                [*vocab["obj"], *vocab["act"]]
            )
        self.gerund = {pairs[w]: conjugate(x) for w, x in self.verb.items()}
        self.past = {pairs[w]: past for w, past in PAST.items()}
        self.names = re.compile(
            "(?P<prefix>to do: )?(?P<a>"
            + pattern(pairs)
            + ")(?P<link> (?:the |each )?)(?P<o>"
            + pattern(vocab["obj"])
            + ")",
            re.I,
        )
        self.front = re.compile(
            "(?P<o>"
            + pattern(vocab["obj"])
            + ")(?P<link>: | \\()(?P<a>"
            + pattern(pairs)
            + ")(?P<close>\\)?)",
            re.I,
        )
        self.activity = re.compile(
            r"\b(?P<a>"
            + pattern(pairs.values())
            + r") the (?P<o>"
            + pattern(vocab["obj"])
            + r")\b",
            re.I,
        )
        self.items = re.compile(r"\b" + pattern(vocab["obj"]) + r"\b", re.I)

    def note(self, text, sla=False):
        # Service-level rules can name the object with no action verb.
        if sla and self.mode != "passive" and not self.activity.search(text):
            return self.instruction(text)

        def replace(m):
            a, o = m["a"].lower(), m["o"].lower()
            if self.mode == "passive":
                if a not in self.past:
                    return m[0]
                return f"the {o} being {self.past[a]}"
            if a not in self.gerund and o not in self.noun:
                return m[0]
            return self.gerund.get(a, a) + " the " + self.noun.get(o, o)

        return self.activity.sub(replace, text)

    def label(self, text):
        m = self.names.fullmatch(text) or self.front.fullmatch(text)
        if not m:
            raise ValueError(f"Unknown public label syntax {text}")
        a, o = m["a"].lower(), m["o"].lower()
        if self.mode == "object_first":
            return f"{o} — {a}" if "each " in text.lower() else text
        if a not in self.verb and o not in self.noun:
            return text
        label = text
        for start, end, word in sorted(
            [(*m.span("a"), self.verb.get(a, a)), (*m.span("o"), self.noun.get(o, o))], reverse=True
        ):
            label = label[:start] + word + label[end:]
        return label

    def instruction(self, text):
        return self.items.sub(lambda m: self.noun.get(m[0].lower(), m[0]), text)


def reformulate(target, vocab, mode, stats, read, write, terms=None):
    terms = terms or Terms(vocab, mode, target.name)
    if mode != "passive":
        f = target / "checklists.jsonl"
        checks = read(f)
        for row in checks:
            new = terms.label(row["name"])
            stats["step_names"] += new != row["name"]
            row["name"] = new
            if mode != "object_first":
                new = terms.instruction(row["instruction"])
                stats["step_text"] += new != row["instruction"]
                row["instruction"] = new
        write(f, checks)
        for f in sorted((target / "logs").glob("*.jsonl")):
            data = read(f)
            for row in data:
                key = next(k for k in ("activity", "step_desc", "task_label") if k in row)
                new = terms.label(row[key])
                stats["log_labels"] += new != row[key]
                row[key] = new
            write(f, data)
    if mode != "object_first":
        for f in [
            target / "notes.jsonl",
            target / "rules.jsonl",
            *sorted((target / "events").glob("*.jsonl")),
        ]:
            data = read(f)
            for row in data:
                if "text" in row:
                    new = terms.note(row["text"], row.get("source") == "sla")
                    stats["references"] += new != row["text"]
                    row["text"] = new
            write(f, data)

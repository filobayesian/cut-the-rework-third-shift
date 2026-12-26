"""Domain guide recovery and adversarial privacy examples."""

import unittest
from types import SimpleNamespace

from shift.context import Privacy, guides
from shift.process import Capsule


class Context(unittest.TestCase):
    def test_domain_guide_needs_evidence(self):
        items = [
            ("a", "transfer_log", "transfer_log schema"),
            ("b", "loan_book", "loan-book schema"),
            ("c", "risk", "risk schema"),
            ("d", "audit", "audit rota"),
            ("e", "quality", "guide to the printer"),
            ("f", "billing", "dictionary of columns and their refresh cycle"),
            ("g", "asset", "do not use this dictionary of columns and refresh times"),
        ]
        self.assertEqual(
            guides(items), {"transfer_log": "a", "loan_book": "b", "risk": "c", "billing": "f"}
        )

    def test_ambiguous_guides_are_withheld(self):
        self.assertEqual(
            guides(
                [
                    ("one", "risk", "how to read risk data"),
                    ("two", "risk", "definitions of fields and timing of updates"),
                ]
            ),
            {},
        )

    def test_private_details_do_not_become_task_instructions(self):
        people = {"P0057": {"name": "Maya O’Neil"}, "P0108": {"name": "James Smith-Jones"}}
        private = Privacy(people)
        for msg in (
            "o'neil, maya",
            "p0057",
            "smith-jones, james",
            "james smith-jones-records",
            "salary band",
            "style profile",
            "performance improvement plan",
            "pay grade",
            "w2 / s3",
        ):
            with self.subTest(msg=msg):
                self.assertTrue(private.rejects("operational", "how to read the ledger for " + msg))
        self.assertFalse(private.rejects("case_notes", "how to read client information"))

    def test_private_items_never_enter_a_role_or_data_capsule(self):
        items = [
            dict(cid="a", domain="financial", text="How to read ledger entries"),
            dict(cid="b", domain="financial", text="How to read ledger entries for Sage, Alex"),
            dict(cid="c", domain="human", text="Approval reviewer instructions for Alex Sage"),
            dict(cid="d", domain="operational", text="Reviewer rejects approval records of P0057"),
            dict(cid="e", domain="style_private", text="Reviewer checks approval paperwork"),
        ]
        lex = SimpleNamespace(
            role_ids=lambda s: ["R"] if "reviewer" in s else [],
            fam=lambda s: "approval" if "approval" in s else None,
        )
        scan = SimpleNamespace(
            lex=lex, co=SimpleNamespace(people={"P0057": {"name": "Alex Sage"}}, items=items)
        )
        self.assertEqual(
            Capsule(scan).select("financial", dict(skill="approval", reviewer="R", escalation="H")),
            ["a"],
        )


class NegativeControl(unittest.TestCase):
    def test_blind_alias_is_per_spelling_and_per_company(self):
        from experiments.terminology import Terms
        from shift.data import load
        from pathlib import Path

        vocab = load(Path(__file__).resolve().parents[1] / "vocabulary.json")
        a = Terms(vocab, "codebook", "training-one")
        b = Terms(vocab, "codebook", "training-two")
        self.assertNotEqual(a.verb["verify"], a.verb["check"])
        self.assertNotEqual(a.verb["verify"], b.verb["verify"])
        self.assertEqual(
            a.label("Verify the consent"), a.verb["verify"] + " the " + a.noun["consent"]
        )
        self.assertNotIn("consent", a.note("verifying the consent"))


class IncompleteRead(unittest.TestCase):
    def test_inventory_requires_complete_and_consistent_evidence(self):
        from shift.alignment import residual_domain

        vocab = {
            "domain": {"a": "billing", "b": "risk", "c": "operational"},
            "amount": {"a"},
            "sensitive": {"b"},
        }
        held = {"domain": {"a": "billing", "y": "operational"}, "amount": {"a"}, "sensitive": {"z"}}
        known = {("amount", "z"): {False: 1}, ("sensitive", "z"): {True: 3}}
        for objects, votes, allowed in [
            ({"a", "z"}, known, ["risk"]),
            ({"a", "y", "z"}, {}, ["risk"]),
            ({"a", "y", "z"}, known, ["operational"]),
            ({"a", "y", "z", "extra"}, known, ["risk"]),
            ({"a", "y", "z"}, {**known, ("sensitive", "z"): {True: 1, False: 1}}, ["risk"]),
        ]:
            residual_domain(objects, vocab, held, votes, allowed)
            self.assertNotIn("z", held["domain"])
        residual_domain({"a", "y", "z"}, vocab, held, known, ["risk"])
        self.assertEqual(held["domain"]["z"], "risk")
        self.assertNotIn("z", vocab["domain"])

"""Transfer, counterexamples and company isolation for Third Shift."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from experiments.fit import verify_reference
from experiments.scenarios import transform
from history_check import stage
from shift.alignment import align, attributes
from shift import behaviour
from shift.data import Company, load, surface
from shift.events import event_type, new_approver, surge_request
from shift.lexicon import Lexicon, layout, signature, participles, phrase_regex
from shift.predict import Prediction
from shift.reading import (
    clause,
    infer_patterns,
    intent,
    mandated,
    precedes,
    speculative,
    supervision,
)
from shift.scan import Step
from shift.staff import available_hours
from shift.uncertainty import cases, paper_contract, select

ROOT = Path(__file__).resolve().parents[1]


class Alignment(unittest.TestCase):
    def test_reference_matches_archive_extract(self):
        verify_reference()

    def test_two_views_are_stronger_than_shared_context(self):
        links = [("sign", "endorse", 1)] * 3 + [("verify", "endorse", 0.5)] * 30
        seed = {"sign": "approve", "verify": "verify"}
        mapping = align(seed, ["sign", "verify", "endorse"], links, "a")
        self.assertEqual(mapping["endorse"], "approve")
        self.assertEqual(mapping["verify"], "verify")
        self.assertEqual(seed, {"sign": "approve", "verify": "verify"})

    def test_a_process_name_embedded_in_a_longer_object_is_not_a_second_process(self):
        lex = Lexicon.__new__(Lexicon)
        lex.process = {"enquiries": "q", "returns": "r", "returns audit": "a"}
        lex.o = {"returns ledger": "record", "audit": "sample"}
        lex.a = {"recording": "record"}
        lex.past = {"recorded": "record"}
        lex.by_pid = {"q": {("record", "record")}}
        for field, items in (
            ("proc_re", lex.process),
            ("obj_re", lex.o),
            ("act_re", lex.a),
            ("past_re", lex.past),
        ):
            setattr(lex, field, phrase_regex(items))
        key = "q", "record", "record"
        for text in (
            "Recording the returns ledger in Enquiries is compulsory.",
            "In Enquiries the returns ledger must be recorded.",
            "In Enquiries, recording the returns ledger is compulsory.",
        ):
            self.assertEqual(lex.mention(text), key)
            self.assertIn("<task>", clause(text, lex, key))
            self.assertEqual(clause(text, lex, key).count("<process>"), 1)
        self.assertEqual(
            lex.mask_processes("returns audit follows enquiries", "@"), ("@ follows @", "a")
        )
        self.assertEqual(lex.mask_processes("returns", "@"), ("@", "r"))

    def test_conflicting_seeds_never_collapse(self):
        edges = [("a", "c", 1)] * 4 + [("b", "c", 1)] * 3
        first = align({"a": "read", "b": "change"}, "abc", edges, "a")
        second = align({"a": "read", "b": "change"}, "abc", reversed(edges), "a")
        self.assertEqual(first, second)
        self.assertEqual(first, dict(a="read", b="change", c="read"))

    def test_pool_support_after_alignment(self):
        links = [("s", "x", 1), ("t", "x", 1), ("x", "y", 1)]
        labels = align({"s": "call", "t": "call"}, "stxy", links, "a")
        self.assertEqual(labels["x"], "call")
        self.assertEqual(labels["y"], "a/y")

    def test_unsupported_words_stay_local(self):
        labels = align({}, ["invoice", "document", "bill"], [("bill", "invoice", 1)] * 3, "o")
        self.assertEqual(labels["invoice"], labels["bill"])
        self.assertNotEqual(labels["bill"], labels["document"])
        self.assertEqual(align({}, ["invoice"], [], "o"), {"invoice": "o/invoice"})

    def test_generic_modifiers_do_not_grant_record_access(self):
        names = {"customer question": "o/request", "client inquiry": "o/request"}
        vocab = load(ROOT / "vocabulary.json")
        self.assertEqual(list(behaviour.evidence(names, vocab, {})), [])
        names["client file"] = "o/request"
        self.assertEqual(list(behaviour.evidence(names, vocab, {})), [("o/request", "record")])

    def test_structural_skill_cannot_replace_a_signed_one(self):
        steps = [Step(str(i), "a/task", "item", records=[1], reviewer="lead") for i in range(10)]
        params = {"behaviour": {"review": [0.8, "approval"]}}
        original = {"family": {}}
        inferred = behaviour.apply(steps, original, params)
        self.assertEqual(inferred["family"]["a/task"], "approval")
        self.assertEqual(original, {"family": {}})
        named = {"family": {"a/task": "verification"}}
        self.assertEqual(behaviour.apply(steps, named, params)["family"]["a/task"], "verification")

    def test_conflicting_structural_signals_abstain(self):
        steps = [
            Step(str(i), "a/task", "item", records=[1], reviewer="lead", rekey=True)
            for i in range(10)
        ]
        params = {"behaviour": {"review": [0.8, "approval"], "rekey": [0.1, "data_entry"]}}
        self.assertEqual(behaviour.apply(steps, {"family": {}}, params)["family"], {})

    def test_ground_unknowns_without_mutating_the_shared_vocabulary(self):
        co = SimpleNamespace(
            checks=[dict(name="Process the claim", src="s")],
            decisions=lambda j: {},
            given={
                4: [dict(src="s", skill="verification", triggers=["sensitive_case"])],
                5: [dict(src="s", reads=["case_notes"])],
            },
            meta={"families": ["verification"], "data_domains": ["case_notes", "hr_private"]},
        )
        v = dict(family={}, domain={}, amount=[], sensitive=[])
        names = {"process the claim": ("a/process", "o/claim")}
        local = attributes(co, names, v)
        self.assertEqual(local["family"]["a/process"], "verification")
        self.assertEqual(local["domain"]["o/claim"], "case_notes")
        self.assertIn("o/claim", local["sensitive"])
        co.given[5][0]["reads"] = ["hr_private"]
        self.assertFalse(attributes(co, names, v)["domain"])
        co.given = {}
        self.assertFalse(attributes(co, names, v)["family"])
        self.assertEqual(v, dict(family={}, domain={}, amount=[], sensitive=[]))

    def test_zero_manual_flag_is_distinct_from_absent_reviewer(self):
        records = [
            dict(
                z=i % 40,
                b="Desk  –  A",
                f=i % 20,
                a="check receipt",
                h=30 if i % 7 == 0 else 0,
                e=100,
                d=int(i >= 128),
                c="Lead" if i % 7 == 0 else None,
                j=8 + i % 25,
            )
            for i in range(148)
        ]
        decode = layout(records, {"desk-a", "lead"})
        for r in records:
            self.assertEqual(decode(r), tuple(r[k] for k in "abcdefzhj"))

    def test_titles_are_normalised_without_rewriting_task_words(self):
        self.assertEqual(surface("  O’Neil\u00a0  –  Central  "), "O'Neil-Central")
        self.assertEqual(signature("proof of identity — check"), ("check", "proof of identity"))
        for verb, word in [
            ("send", "sent"),
            ("give up", "given up"),
            ("verify", "verified"),
            ("map", "mapped"),
            ("approve", "approved"),
            ("log", "logged"),
        ]:
            self.assertIn(word, participles(verb))


class Wording(unittest.TestCase):
    def test_weak_labels_are_conservative(self):
        self.assertEqual(supervision({}, {}, False), "absent")
        self.assertEqual(supervision({"mode": "automate"}, {}, True), "automated")
        self.assertIsNone(supervision({}, {"evidence": "certified"}, True))
        self.assertIsNone(
            supervision({}, {"evidence": "certified", "triggers": ["missing_evidence"]}, True)
        )
        self.assertEqual(
            supervision({}, {"evidence": "observed", "triggers": []}, True), "discretion"
        )

    def test_known_phrase_overrides_weak_observation(self):
        anchors = {"checklist": "clear"}
        learned = {
            "live": dict(clear=50, routine=15, judge=35),
            "observations": {"absent": {"routine": 10}},
        }
        predicted = infer_patterns(
            ["checklist", "new"],
            [],
            {"checklist": {"absent": 20}, "new": {"absent": 12}},
            anchors,
            learned,
        )
        self.assertEqual(predicted, {"checklist": "clear", "new": "routine"})
        self.assertEqual(anchors, {"checklist": "clear"})

    def test_structure_can_resolve_anonymous_procedures(self):
        groups = [["a", "b"]] * 23 + [["c", "d"]] * 14 + [["e", "f"]] * 5
        learned = {"live": {"clear": 56, "judge": 33, "routine": 11}, "observations": {}}
        pred = infer_patterns(list("abcdef"), groups, {}, {}, learned)
        self.assertEqual(
            [pred[k] for k in "abcdef"], ["clear"] * 2 + ["judge"] * 2 + ["routine"] * 2
        )

    def test_differentiates_preservation_and_exclusive_human_authority(self):
        self.assertEqual(
            intent("This audit trail must remain even after automation.", {}), "control"
        )
        self.assertEqual(intent("Only an officer may decide the outcome.", {}), "regulated")

    def test_shared_clause_structure_is_not_decision_authority(self):
        known = "in <process> <task> has a statutory signatory under <law>."
        anchors = {known: "regulated"}
        self.assertEqual(intent(known, anchors), "regulated")
        for variant in (
            "in <process> <task> has a statutory status under <law>.",
            "in <process> <task> has a statutory mandate under <law>.",
            "in <process> <task> has a statutory basis under <law>.",
        ):
            self.assertEqual(intent(variant, anchors), "control")
        self.assertEqual(
            intent("only a human may authorise <task> in <process>.", anchors), "regulated"
        )

    def test_authority_cues_include_inflections(self):
        for phrase in (
            "only accountable officers may rule on <task>",
            "delegating <task> is forbidden",
            "no computers are permitted to perform <task>",
            "a practitioner is deciding on <task>",
            "reserve these decisions for senior colleagues",
        ):
            self.assertEqual(intent(phrase, {}), "regulated")

    def test_signature_requires_a_person_when_the_authority_is_explicit(self):
        for text in (
            "no release without a handwritten signature on <task>",
            "obtaining in-person authorisation is required",
            "the result must be signed off by hand",
            "the director has to personally approve <task>",
            "a wet-ink signature is a prerequisite",
            "the law requires personal sign-off for <task>",
            "the outcome must be approved in person",
        ):
            self.assertEqual(intent(text, {}), "regulated", text)

    def test_a_waiver_or_a_private_record_does_not_assign_authority(self):
        for text in (
            "personal information must be secured for <task>",
            "a digital signature on the file is required",
            "a personal signature is optional",
            "a wet ink signature is no longer needed",
            "manual approval is not required",
            "the work may proceed without personal approval",
            "no manual approval is necessary",
            "a handwritten signature must remain on file",
        ):
            self.assertEqual(intent(text, {}), "control", text)

    def test_the_activity_name_does_not_make_work_hypothetical(self):
        lex = Lexicon.__new__(Lexicon)
        lex.process = {"next year": "p"}
        lex.o = {"offer": "item"}
        lex.a = {"considering": "assess", "suggesting": "advise"}
        lex.past = {}
        for field, mapping in (("proc_re", lex.process), ("obj_re", lex.o), ("act_re", lex.a)):
            setattr(lex, field, phrase_regex(mapping))
        for word, action in lex.a.items():
            task = ("p", action, "item")
            report = f"The delay on Next Year was caused by {word} the offer."
            self.assertFalse(speculative(report, lex, task))
            self.assertTrue(speculative(f"Rumour about {word} the offer on Next Year.", lex, task))
            self.assertTrue(
                speculative(f"We are considering {word} the offer on Next Year.", lex, task)
            )
            self.assertTrue(
                speculative(f"Proposed change involves {word} the offer on Next Year.", lex, task)
            )

    def test_an_amount_is_not_a_legal_citation(self):
        for text in ("Service cost is £12.50", "Current copy 9.2", "No legal basis, see rule 3.2"):
            self.assertFalse(mandated(text))
        for text in ("Section 33(1) of the Act", "§ 14", "Local Rule 1.3", "Legally required."):
            self.assertTrue(mandated(text))

    def test_direction_never_assumes_first_mention_is_parent(self):
        for t in ("@ feeds @", "finish @ before launching @", "@ is a prerequisite for @"):
            self.assertTrue(precedes(t))
        for t in ("@ depends on @", "defer @ until @ is settled", "do not start @ before @"):
            self.assertFalse(precedes(t))
        self.assertIsNone(precedes("consider @ and @ together"))

    def test_capacity_is_anchored_to_hr_hours(self):
        for s in (
            "Ticket #417. Available 8h, down from 12. Sent at 17:45.",
            "After 12 years here, capacity 12 hours on paper, 8 in practice. 40 cases a week.",
            "In week 4 I can spare 8 hours, records say 12.",
        ):
            self.assertEqual(available_hours(s, 12), 8)
        self.assertEqual(available_hours("5 orders due in 3 weeks. Check at 09:00.", 12), 12)
        self.assertEqual(available_hours("Capacity could be 3 or 8.", 12), 12)

    def test_department_name_does_not_decide_the_approver(self):
        co = SimpleNamespace(depts={"d": {"name": "Technology"}, "e": {"name": "People"}})
        self.assertEqual(
            new_approver(co, "Resourcing in Technology will prioritise growth."), ("d", "hr")
        )
        self.assertEqual(
            new_approver(co, "People staffing will favour proof of skill."), ("e", "tech")
        )

    def test_target_count_and_increment_are_different(self):
        self.assertEqual(
            surge_request("Ref 87. RQ08 increased from 2 people to 4.", 2), ("RQ08", 4)
        )
        self.assertEqual(surge_request("Demand rose. For rq23 increase by 2.", 3), ("RQ23", 5))

    def test_memo_mentions_do_not_turn_work_into_mergers(self):
        self.assertIsNone(
            event_type(dict(type="note", kind="memo", text="E3 favours acquiring the payout."))
        )
        self.assertEqual(
            event_type(dict(type="note", kind="memo", text="The new entity E6 joins us.")), "merger"
        )
        self.assertEqual(
            event_type(dict(type="hr", text="Security access was withdrawn.")), "clearance"
        )


class Contracts(unittest.TestCase):
    def test_rare_obligations_survive_even_when_the_approval_mode_is_less_strict(self):
        options = {(2, "any", False): 98, (3, "observed", True): 1, (4, "certified", False): 1}
        self.assertEqual(select(options, [])[1:], ("certified", True))
        self.assertEqual(select(options, [], safeguards=False), (2, "any", False))

    def test_unsupported_deadline_is_not_added(self):
        options = {(2, "any", False): 80, (3, "observed", False): 20}
        self.assertEqual(select(options, [])[1:], ("observed", False))

    def test_marginalisation_preserves_joint_support(self):
        step = Step(
            "p", "a", "o", volume_counts={40: 2, 800: 6}, rate_counts={40: {28: 3}, 800: {5: 1}}
        )
        actual = cases(step, dict(volumes=[40, 800], note_counts=[1, 1]), 15)
        self.assertEqual(actual[False, True], 2)
        self.assertEqual(actual[True, False], 6)
        self.assertEqual(actual[True, True] + actual[False, False], 0)

    def test_explicit_control_cannot_be_waived_by_the_prior(self):
        scan = SimpleNamespace(
            params=dict(
                paper_judgement=0,
                volumes=[40],
                note_counts=[10],
                trees={"evidence": "any", "deadline": False},
            ),
            median=15,
        )
        x = Step("p", "a", "o", control=True)
        x.lo = x.hi = 1
        self.assertEqual(paper_contract(x, scan, {}, ["missing_evidence"]), (2, "certified", False))
        x.control = False
        x.regulated = True
        self.assertEqual(paper_contract(x, scan, {}, ["missing_evidence"]), (3, "certified", False))


@unittest.skipUnless(os.environ.get("ROUND_2_KIT"), "Set ROUND_2_KIT for public tests")
class TransferIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.src = Path(os.environ["ROUND_2_KIT"]) / "data/dev/D01"
        cls.model = load(ROOT / "model.json")
        cls.vocab = load(ROOT / "vocabulary.json")

    def test_history_holdout_is_process_and_request_disjoint(self):
        with tempfile.TemporaryDirectory() as work:
            for i in range(4):
                destination = Path(work) / str(i)
                targets, held = stage(self.src, destination, i)
                co = Company(destination)
                self.assertFalse(co.given or co.drafts or co.corrections or co.sponsor)
                self.assertFalse((destination / "truth").exists())
                self.assertTrue(all(co.procs[p]["kind"] == "live" for p in held))
                for j, withheld in targets.items():
                    key = "rid" if j == 6 else "src"
                    self.assertTrue(withheld)
                    self.assertFalse({r[key] for r in withheld} & co.decisions(j).keys())
                self.assertTrue(all(not co.events(m) for m in range(1, 7)))

    def test_rewrites_preserve_the_chain_without_any_answer_files(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work)
            transform(self.src, root / "reference", "original", self.vocab)
            base = Prediction(root / "reference", self.model)
            for name in (
                "rewrite_1",
                "passive",
                "dependencies",
                "citations",
                "label_format",
                "combined",
                "transfer",
            ):
                with self.subTest(case=name):
                    path = root / name
                    edits = transform(self.src, path, name, self.vocab)
                    self.assertGreater(sum(edits.values()), 0)
                    self.assertFalse((path / "truth").exists())
                    result = Prediction(path, self.model)
                    self.assertEqual(result.scan.deps, base.scan.deps)
                    self.assertEqual(result.drafts, base.drafts)
                    a = dict(base.files())
                    b = dict(result.files())

                    def names(rows):
                        # Group IDs are free labels. Compare their partitions.
                        by_group = {}
                        for r in rows:
                            by_group.setdefault(r["group"], []).append(r["src"])
                        return sorted(sorted(g) for g in by_group.values())

                    self.assertEqual(names(a.pop("job1.jsonl")), names(b.pop("job1.jsonl")))
                    for k in a:
                        self.assertTrue(a[k] == b[k], f"Mismatch in {name}, {k}")

    def test_off_can_group_opaque_procedures_without_approval_examples(self):
        with tempfile.TemporaryDirectory() as work:
            original, changed = (Path(work) / k for k in ("original", "opaque"))
            for k in (original, changed):
                transform(self.src, k, k.name, self.vocab)
            a, b = (Prediction(k, self.model, "off") for k in (original, changed))
            self.assertFalse(b.co.approved)
            self.assertEqual(a.scan.instr, b.scan.instr)


if __name__ == "__main__":
    unittest.main()

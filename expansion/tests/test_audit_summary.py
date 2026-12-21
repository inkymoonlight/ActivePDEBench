"""Regression fixtures for the boundary between scoring and operator permissions."""

import json
import unittest

from expansion.dataset_ext import Bank
from expansion.design_ext import DATA
from expansion.evaluation_ext import evaluate, summarize
from expansion.operator_protocol import audit_arm
from expansion.scoring_ext import canonicalize


def event(kind, terms, step=0):
    return dict(kind=kind, step=step, terms=terms, evidence_id="fixture")


def trace(rhs):
    return [event("use", list(canonicalize(rhs)["coefficients"]))]


class CompoundTests(unittest.TestCase):
    def test_factor_log_is_also_supported(self):
        r = audit_arm(
            "Fixed-Restricted",
            [event("use", ["u^2", "u_x"])],
            final_terms=["u^2*u_x"],
            status="wrong",
            is_null=True,
        )
        self.assertFalse(r["policy_violation"])
        self.assertEqual(r["outside_catalog_terms"], ["u^2*u_x"])

    def test_protected_factors_in_products(self):
        cases = {
            "u*sin(u)": "sin(u)",
            "u_x*cos(u)": "cos(u)",
            "cos(u)^2": "cos(u)",
            "u_x*exp(-u)": "exp(-u)",
            "u_x*exp(u)": "exp(u)",
            "u_x*(u/(1+k*u))^2": "u/(1+k*u)",
            "u*u_xxx": "u_xxx",
            "u^2*u_xxxx": "u_xxxx",
            "u^2*u_xx": "u*u_xx",
            "u_x^3": "u_x^2",
            "u^6*u_x": "u^4",
        }
        for term, needed in cases.items():
            with self.subTest(term=term):
                options = dict(final_terms=[term], status="wrong", is_null=True, strict=False)
                forbidden = audit_arm("Ours-Full", [event("use", [term])], **options)
                self.assertTrue(forbidden["policy_violation"])
                self.assertIn(needed, forbidden["policy_reason"])
                self.assertIsNone(forbidden["null_activation"])
                approved = [
                    event("propose", [needed]),
                    event("activate", [needed]),
                    event("use", [term]),
                ]
                permitted = audit_arm("Ours-Full", approved, **options)
                self.assertFalse(permitted["policy_violation"])
                self.assertEqual(permitted["outside_catalog_terms"], [term])
                self.assertEqual(permitted["final_additions"], [needed])
                self.assertTrue(permitted["null_false_accept_with_extra"])

    def test_later_permission_cannot_repair_an_earlier_violation(self):
        terms = ["sin(u)"]
        events = [event("use", ["u*sin(u)"]), event("propose", terms, 1), event("activate", terms, 1)]
        result = audit_arm(
            "Ours-Full", events, final_terms=None, status="abstain", is_null=True, strict=False
        )
        self.assertTrue(result["policy_violation"])
        self.assertEqual(result["outside_catalog_terms"], ["u*sin(u)"])

    def test_failed_run_has_unknown_null_flags(self):
        for events in ([], [event("propose", ["sin(u)"])]):
            result = audit_arm("Ours-Full", events, final_terms=None, status="failed", is_null=True)
            for name in (
                "null_proposal",
                "null_activation",
                "null_false_accept",
                "null_false_accept_with_extra",
            ):
                self.assertIsNone(result[name])

    def test_compound_violation_is_recorded_by_standalone_replay(self):
        result = audit_arm(
            "Fixed-Restricted",
            [event("use", ["u*sin(u)"])],
            final_terms=["u*sin(u)"],
            status="wrong",
            is_null=True,
        )
        self.assertTrue(result["policy_violation"])
        self.assertEqual(result["outside_catalog_terms"], ["u*sin(u)"])


@unittest.skipUnless(DATA.exists(), "Run python -m expansion build first")
class HostTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = Bank()

    def plan(self, start=0):
        return {
            key: task
            for key, task in self.bank.tasks.items()
            if task["group"] == "E03"
            and task["kind"] == "null"
            and task["start"] == start
            and task["profile"] != "P1"
        }

    def test_legal_compounds_do_not_interrupt_a_batch(self):
        s = self.bank.open(next(iter(self.plan())))
        for extra, normalized in (
            ("d_x(u^3)", "u^2*u_x"),
            ("u*sin(u)", "u*sin(u)"),
            ("d_x(sin(u))", "u_x*cos(u)"),
            ("sin(u)^2", "cos(u)^2"),
        ):
            with self.subTest(term=extra):
                pred = "0.07*u_xx + 0.21*" + extra
                for arm in ("Fixed-Complete", "Fixed-Restricted"):
                    r = evaluate(s, pred, arm=arm, events=trace(pred))
                    json.dumps(r, allow_nan=False)
                    self.assertEqual(r["outside_catalog_terms"], [normalized])
                    if arm == "Fixed-Complete" or extra == "d_x(u^3)":
                        self.assertEqual(r["status"], "wrong")
                        self.assertFalse(r["policy_violation"])
                    else:
                        self.assertEqual(r["status"], "failed")
                        self.assertTrue(r["policy_violation"])
                        self.assertEqual(r["raw_score"]["status"], "wrong")
                        self.assertFalse(r["certified_correct"])
                        self.assertIsNone(r["audit"]["null_false_accept"])

    def test_untrusted_events_fail_a_single_record(self):
        s = self.bank.open(next(iter(self.plan())))
        rhs = s._system["rhs"]
        for events in (
            [],
            None,
            [None],
            [{}],
            [event("use", [{}])],
            [event("use", ["u_xxxxxx"])],
            [event("activate", ["sin(u)"])],
            [event("use", ["u*sin(u)"])],
        ):
            r = evaluate(s, rhs, arm="Ours-Full", events=events)
            self.assertEqual(r["status"], "failed")
            self.assertTrue(r["policy_violation"])
            self.assertFalse(r["certified_correct"])
            self.assertEqual(r["raw_score"]["status"], "correct")
            self.assertIsNone(r["coefficient_l2"])
        self.assertTrue(
            evaluate(s, rhs, arm="Fixed-Restricted", events=trace(rhs))["certified_correct"]
        )

    def test_unrun_failed_and_unknown_rates(self):
        plan = self.plan()
        first_id, second_id = plan
        a = self.bank.open(first_id)
        b = self.bank.open(second_id)
        wrong = evaluate(a, "u", arm="Ours-Full", events=trace("u"))
        for rest in ({}, {second_id: evaluate(b, None, arm="Ours-Full", failed=True, events=[])}):
            summary = summarize({first_id: wrong, **rest}, plan)[0]
            self.assertEqual(summary["planned"], 2)
            self.assertEqual(summary["null_false_accept_rate"], 0.5)
            self.assertEqual(summary["false_or_overclaim_rate"], 0.5)
            self.assertEqual(summary["null_unknown_n"], 1)
            self.assertEqual(summary["null_false_accept_n"], 1)
            self.assertEqual(summary["null_activation_unknown_n"], 1)
            self.assertEqual(summary["null_false_accept_hits"], 1)
        complete = evaluate(a, "u", arm="Fixed-Complete", events=trace("u"))
        self.assertIsNone(summarize({first_id: complete}, plan)[0]["null_activation_rate"])
        unaudited = summarize({first_id: evaluate(a, "u")}, plan)[0]
        self.assertEqual(unaudited["null_false_accept_rate"], 0.5)
        self.assertEqual(unaudited["null_false_accept_unknown_n"], 1)
        self.assertIsNone(unaudited["null_false_accept_with_extra_rate"])
        self.assertEqual(unaudited["null_unknown_n"], 2)

    def test_budget_prefix_and_early_stop(self):
        plan = self.plan(2)
        first_id, second_id = plan
        a, b = [self.bank.open(key, budget=2) for key in plan]
        first = evaluate(a, None)
        b.query(0)
        second = evaluate(b, None)
        with self.assertRaises(ValueError):
            summarize({first_id: first, second_id: second}, plan)
        with self.assertRaises(ValueError):
            evaluate(a, None, checkpoint=1)
        with self.assertRaises(ValueError):
            evaluate(b, None, checkpoint=0)
        with self.assertRaises(ValueError):
            evaluate(b, None, checkpoint=3, stopped_early=True)
        for change in (
            dict(purchases=0),
            dict(actions=[]),
            dict(budget=2),
            dict(budget_cap=5),
            dict(split="fixed"),
        ):
            with self.assertRaises(ValueError):
                summarize(
                    {
                        first_id: dict(
                            second,
                            system=plan[first_id]["system"],
                            pair=plan[first_id]["pair"],
                            **change,
                        ),
                        second_id: second,
                    },
                    plan,
                )
        stopped = evaluate(a, None, checkpoint=1, stopped_early=True)
        summary = summarize({first_id: stopped, second_id: second}, plan)[0]
        self.assertEqual((summary["budget"], summary["early_stop_n"]), (1, 1))
        self.assertEqual(stopped["purchases"], 0)
        self.assertEqual(stopped["measured_values"], 25600)

    def test_null_event_rates_include_unrun_slots(self):
        plan = self.plan()
        key = next(iter(plan))
        session = self.bank.open(key)
        events = [event(op, ["sin(u)"]) for op in ("propose", "activate", "use")]
        decision = evaluate(session, "sin(u)", arm="Ours-Full", events=events)
        row = summarize({key: decision}, plan)[0]
        for field in (
            "null_proposal",
            "null_activation",
            "null_false_accept",
            "null_false_accept_with_extra",
        ):
            self.assertEqual(row[field + "_rate"], 0.5)
            self.assertEqual(row[field + "_unknown_n"], 1)
            self.assertEqual(row[field + "_hits"], 1)

    def test_higher_derivative_cannot_bypass_the_frozen_catalogue(self):
        key = next(iter(self.plan()))
        r = evaluate(
            self.bank.open(key), "u_xxxxxx", arm="Fixed-Complete", events=[event("use", ["u_xxxxxx"])]
        )
        self.assertTrue(r["policy_violation"])
        self.assertEqual(r["outside_catalog_terms"], ["u_xxxxxx"])
        self.assertEqual(r["status"], "failed")

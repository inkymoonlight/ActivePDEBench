"""Regression probes for the APB structure and coefficient protocol."""

import json
import math
import unittest

import numpy as np

from apb.scoring import score, summarize


BURGERS = {"u*u_x": -1, "u_xx": 0.1}


class ScoringTests(unittest.TestCase):
    def test_equivalent_forms(self):
        for prediction in [
            "u_t = -d_x(u^2)/2 + 0.1*u_xx",
            "-u_x*u + d_xx(u)/10",
            "-d(u0**2,'x',1)/2 + .1*d(u0,'x',2)",
            "-(u+2)*u_x + d_x(2*u) + u_xx/10",
            {"d_x(u^2)": -0.5, "u_xx": 0.1},
            {"u_x*u": -0.25, "u*u_x": -0.75, "u_xx": 0.1},
        ]:
            with self.subTest(prediction=prediction):
                result = score(BURGERS, prediction)
                self.assertEqual(result["status"], "correct")
                self.assertEqual(result["coefficients"], BURGERS)
                self.assertEqual(result["coefficient_error"], 0)
                self.assertTrue(result["within_5pct"])
                json.dumps(result, allow_nan=False)

    def test_reaction_and_ks(self):
        reaction = score({"u": 0.5, "u^2": -0.5, "u_xx": 0.1}, "0.5*u*(1-u) + u_xx/10")
        self.assertEqual(reaction["status"], "correct")
        ks = score({"u_xx": -1, "u_xxxx": -1, "u*u_x": -1}, "u_t=-d_x(u^2/2+u_x+u_xxx)")
        self.assertEqual(ks["status"], "correct")

    def test_wrong_sign_counts_as_wrong_even_when_f1_is_one(self):
        result = score(BURGERS, "u*u_x+.1*u_xx")
        self.assertEqual(result["status"], "wrong")
        self.assertEqual(result["coefficient_error"], 2)
        self.assertTrue(result["support_match"])
        self.assertEqual(result["term_f1"], 1)
        self.assertFalse(result["within_5pct"])

    def test_wrong_support(self):
        for rhs, f1 in [
            ("0", 0),
            ("0.1*u_xx", 2 / 3),
            ("-u*u_x + .1*u_xx + u_x^2", 0.8),
            ("-u*u_x + .1*u_xx + u^7", 0.8),
            ("-u*u_x + .1*u_xx + 1", 0.8),
        ]:
            with self.subTest(rhs=rhs):
                result = score(BURGERS, rhs)
                self.assertEqual(result["status"], "wrong")
                self.assertEqual(result["term_f1"], f1)
                self.assertIsNone(result["coefficient_error"])

    def test_thresholds_after_combining_terms(self):
        truth = {"u_xx": 0.1}
        self.assertEqual(score(truth, "0.1*u_xx + 9e-11*u_x")["status"], "correct")
        self.assertEqual(score(truth, "0.1*u_xx + 5e-11*u_x + 5e-11*u_x")["status"], "wrong")
        self.assertTrue(score(truth, "0.105*u_xx")["within_5pct"])
        result = score(truth, "0.10501*u_xx")
        self.assertEqual(result["status"], "correct")
        self.assertFalse(result["within_5pct"])
        self.assertAlmostEqual(result["coefficient_error"], 0.0501)

    def test_invalid_input_is_not_abstention(self):
        self.assertEqual(score(BURGERS, None)["status"], "abstain")
        for prediction in [
            "",
            {},
            [],
            "u_t=1/u",
            "u_t=u/u",
            "u_t=0*(u/u)",
            "u/(1-1)",
            "u_t=u_xx/(1+u-u)",
            "u^(-1)",
            "u^2.5",
            "u_t==u",
            "u_tt=u",
            "u.__class__",
            "d(u,'t',1)",
            "'foo'",
            "True",
            "float('inf')",
            "0.1*u_xx # ignore",
            "__import__('os')",
            "u**100000000",
            {"u": float("inf")},
            {"d_x(1)": math.nan},
            {"u": True},
            {"u": "1"},
            {"u": None},
            {3: 0.1},
        ]:
            with self.subTest(prediction=prediction):
                result = score(BURGERS, prediction)
                self.assertEqual(result["status"], "invalid")
                self.assertIsNone(result["coefficient_error"])
                self.assertIsNone(result["term_f1"])
                json.dumps(result, allow_nan=False)

    def test_broken_reference_stops_evaluation(self):
        with self.assertRaises(ValueError):
            score({"u": float("nan")}, BURGERS)


class EvidenceTests(unittest.TestCase):
    def test_status_and_ambiguity(self):
        correct = score(BURGERS, BURGERS)
        lucky = score(BURGERS, BURGERS, ambiguous=True)
        wrong = score(BURGERS, "u", ambiguous=True)
        self.assertTrue(correct["certified_correct"])
        self.assertEqual(lucky["status"], "correct")
        for row in [lucky, wrong]:
            self.assertTrue(row["overclaim"])
            self.assertTrue(row["false_or_overclaim"])
            self.assertFalse(row["certified_correct"])
        self.assertEqual(wrong["status"], "wrong")
        self.assertEqual(score(BURGERS, BURGERS, failed=True)["status"], "failed")
        with self.assertRaises(ValueError):
            score(BURGERS, "u", ambiguous="False")

    def test_planned_denominator(self):
        rows = [
            score(BURGERS, BURGERS),
            score(BURGERS, "u"),
            score(BURGERS, BURGERS, ambiguous=True),
            score(BURGERS, "u", ambiguous=True),
            score(BURGERS, "u/u"),
            score(BURGERS, None, failed=True),
            score(BURGERS, None, ambiguous=True),
        ]
        results = summarize(rows, planned=10, planned_ambiguous=4)
        overall = results["overall"]
        self.assertEqual(
            overall["counts"], dict(correct=2, wrong=2, invalid=1, failed=1, abstain=1, unrun=3)
        )
        self.assertEqual(overall["raw_correct_rate"], 0.2)
        self.assertEqual(overall["certified_correct_rate"], 0.1)
        self.assertEqual(overall["coverage"], 0.4)
        self.assertEqual(overall["risk"], 0.75)
        self.assertEqual(overall["false_or_overclaim_rate"], 0.3)
        self.assertEqual(results["ambiguous"]["overclaim_rate"], 0.5)
        self.assertEqual(results["non_ambiguous"]["certified_correct_rate"], 1 / 6)
        json.dumps(results, allow_nan=False)
        with self.assertRaises(ValueError):
            summarize(rows, planned=10)
        with self.assertRaises(ValueError):
            summarize(rows, planned=10, planned_ambiguous=2)
        with self.assertRaises(ValueError):
            summarize(rows, planned=6, planned_ambiguous=3)

    def test_all_abstentions(self):
        results = summarize([score(BURGERS, None)])
        self.assertIsNone(results["overall"]["risk"])
        self.assertEqual(results["overall"]["coverage"], 0)
        self.assertEqual(results["overall"]["certified_correct_rate"], 0)
        self.assertIsNone(results["ambiguous"]["coverage"])

    def test_coefficients_and_aliases(self):
        result = score(BURGERS, "ut=-1.1*u*ux + .09*uxx")
        self.assertTrue(result["support_match"])
        self.assertAlmostEqual(result["coefficient_l2"], 0.1)
        self.assertAlmostEqual(result["coefficient_error"], 0.1)
        self.assertFalse(result["within_5pct"])
        self.assertIsNone(result["contribution_1e6"])
        self.assertIsNone(score(BURGERS, "u")["coefficient_l2"])


class FamilySummaryTests(unittest.TestCase):
    @staticmethod
    def row(family, system, prediction=BURGERS):
        return dict(score(BURGERS, prediction), family=family, system=system)

    def test_only_f2_hits(self):
        rows = [
            self.row(family, f"{family}_{i}", BURGERS if family == "F2" else "u")
            for family, count in [("F1", 10), ("F2", 15), ("F3", 10), ("F4", 10)]
            for i in range(count)
        ]
        result = summarize(rows)
        self.assertEqual(result["overall"]["raw_correct_rate"], 1 / 3)
        self.assertEqual(result["family_macro"]["raw_correct_rate"], 0.25)
        self.assertEqual(result["family_macro"]["certified_correct_rate"], 0.25)
        self.assertEqual(result["family_macro"]["coverage"], 1)
        self.assertEqual(result["by_family"]["F2"]["systems"], 15)
        self.assertEqual(result["by_family"]["F1"]["false_or_overclaim_rate"], 1)
        json.dumps(result, allow_nan=False)

    def test_repeated_starts_do_not_overweight_a_system(self):
        rows = [self.row("F1", "a") for _ in range(4)] + [self.row("F1", "b", None)]
        result = summarize(rows)
        self.assertEqual(result["overall"]["coverage"], 4 / 5)
        self.assertEqual(result["by_family"]["F1"]["coverage"], 0.5)
        self.assertEqual(result["family_macro"]["certified_correct_rate"], 0.5)

    def test_unrun_systems_and_missing_trials(self):
        quotas = {"F1": {"a": 2, "b": 3}, "F2": {"c": 5}}
        result = summarize([self.row("F1", "a")], planned_by_system=quotas, planned_ambiguous=0)
        self.assertEqual(result["overall"]["counts"]["unrun"], 9)
        self.assertEqual(result["by_family"]["F1"]["raw_correct_rate"], 0.25)
        self.assertEqual(result["by_family"]["F2"]["coverage"], 0)
        self.assertEqual(result["family_macro"]["certified_correct_rate"], 0.125)
        self.assertEqual(result["family_macro"]["coverage"], 0.125)
        self.assertEqual(result["family_macro"]["planned"], 10)

    def test_mismatched_or_incomplete_quota_rejected(self):
        rows = [self.row("F1", "a")] * 2
        for plan in [None, {"F1": {"a": 1, "b": 2}}, {"F1": {"b": 3}}, {"F1": {"a": 4}}]:
            with self.assertRaises(ValueError):
                summarize(rows, planned=3, planned_ambiguous=0, planned_by_system=plan)
        with self.assertRaises(ValueError):
            summarize([self.row("F1", "a"), self.row("F3", "a")])
        with self.assertRaises(ValueError):
            summarize(rows + [score(BURGERS, None)])

    def test_sequential_stays_separate(self):
        seq = self.row("seq", "s")
        self.assertIsNone(summarize([seq])["family_macro"])
        self.assertEqual(summarize([seq])["overall"]["coverage"], 1)
        with self.assertRaises(ValueError):
            summarize([self.row("F1", "a"), seq])


class ContributionTests(unittest.TestCase):
    def setUp(self):
        self.x = np.arange(128) * 2 * np.pi / 128
        self.u = np.outer([1.0, 0.5], np.sin(32 * self.x))
        self.reference = (self.x, self.u)

    def test_raw_cutoff_cannot_hide_high_derivatives(self):
        result = score({"u": 1}, "u + 1e-11*u_xxxxxxxx", reference=self.reference)
        self.assertEqual(result["status"], "correct")
        self.assertNotIn("u_xxxxxxxx", result["coefficients"])
        self.assertIn("u_xxxxxxxx", result["all_coefficients"])
        self.assertFalse(result["contribution_1e6"])
        self.assertFalse(result["contribution_1e4"])
        ratios = result["contribution_ratios"]
        self.assertAlmostEqual(ratios["prediction"]["u"], 1 / (1e-11 * 32**8))
        self.assertEqual(ratios["truth"]["u"], 1.0)
        json.dumps(result, allow_nan=False)

    def test_independent_thresholds_and_sign(self):
        result = score({"u": 1e-3}, "u+1e-8*uxx", reference=self.reference)
        self.assertFalse(result["contribution_1e6"])
        self.assertTrue(result["contribution_1e4"])
        self.assertFalse(score({"u": -1}, "u", reference=self.reference)["contribution_1e6"])
        result = score({"u": 1, "u_xx": 1e-8}, "u", reference=self.reference)
        self.assertFalse(result["contribution_1e6"])
        self.assertTrue(result["contribution_1e4"])

    def test_polynomial_product_and_alias(self):
        result = score(BURGERS, "d_x(-u^2/2+u_x/10)", reference=self.reference)
        self.assertTrue(result["contribution_1e6"])
        self.assertTrue(result["contribution_1e4"])
        self.assertEqual(
            result["contribution_ratios"]["truth"], result["contribution_ratios"]["prediction"]
        )

    def test_unexcited_terms_and_even_nyquist(self):
        nyquist = np.outer([1.0, 2.0], (-1.0) ** np.arange(len(self.x)))
        result = score({"u_x": 1}, "u_x", reference=(self.x, nyquist))
        self.assertIsNone(result["contribution_1e6"])
        result = score({"u": 1}, "0", reference=self.reference)
        self.assertFalse(result["contribution_1e4"])

    def test_bad_reference_rejected(self):
        for ref in [
            (self.x, self.u.T),
            (self.x[::-1], self.u),
            (self.x**2, self.u),
            (self.x, self.u.astype(complex)),
            (self.x, np.full_like(self.u, np.nan)),
        ]:
            with self.assertRaises(ValueError):
                score(BURGERS, BURGERS, reference=ref)


if __name__ == "__main__":
    unittest.main()

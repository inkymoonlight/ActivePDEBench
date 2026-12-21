"""Canonical forms, domain guards, and evidence-aware outcomes on clean fixtures."""

import json
import math
import unittest

import numpy as np

from expansion.scoring_ext import canonicalize, score


E01 = "0.1*u_xx + 0.2*u*u_xx + 0.2*u_x^2"
E02 = "0.1*u_xx + 0.5*u/(1+2*u)"
E03 = "0.1*u_xx + 0.4*sin(u)"


class ScoringExtTest(unittest.TestCase):
    def setUp(self):
        x = np.arange(256) * 2 * np.pi / 256
        self.ref = x, np.array([1 + 0.5 * np.sin(x), 3 + 0.1 * np.cos(3 * x)])
        self.signed = x, np.array([3 * np.sin(x), 2 * np.cos(3 * x)])

    def check(self, truth, prediction, **kwargs):
        result = score(truth, prediction, reference=self.ref, **kwargs)
        json.dumps(result, allow_nan=False)
        return result

    def test_numpy_map_scalars_match_their_python_values(self):
        x = self.ref[0]
        ref = x, np.array([np.sin(4 * x), 2 * np.cos(4 * x)])
        rhs = "0.09*u_xx + sin(u)"
        for value in (np.float16(0.09), np.float32(0.09), np.float64(0.09)):
            with self.subTest(dtype=value.dtype):
                submitted = {"u_xx": value, "sin(u)": np.int64(1)}
                result = score(rhs, submitted, reference=ref)
                expected = score(rhs, {"u_xx": float(value), "sin(u)": 1}, reference=ref)
                self.assertEqual(result, expected)
                self.assertEqual(result["status"], "correct")
                self.assertLess(result["normalization_error"], 1e-12)
                self.assertEqual(canonicalize(submitted)["coefficients"]["u_xx"], float(value))
                json.dumps(result, allow_nan=False)

    def test_small_float32_coefficient_with_high_spatial_derivative(self):
        x = self.ref[0]
        ref = x, np.array([np.sin(32 * x)])
        for value, status in [(np.float32(2e-10), "correct"), (np.float32(7e-11), "wrong")]:
            result = score("2e-10*u_xxxxxxxx", {"u_xxxxxxxx": value}, reference=ref)
            self.assertEqual(result["status"], status)
            self.assertLess(result["normalization_error"], 1e-12)

    def test_reject_non_numeric_and_out_of_range_coefficients(self):
        for value in (
            True,
            np.bool_(True),
            np.float32(np.inf),
            np.float32(np.nan),
            np.int64(-(2**63)),
            np.complex64(1),
            np.timedelta64(1, "s"),
        ):
            with self.subTest(value=value):
                self.assertEqual(self.check(E03, {"u": value})["status"], "invalid")

    def test_flux_and_linear_reference(self):
        for pred in [
            "d_x((0.1 + 0.2*u)*u_x)",
            ".1*d(u0,'x',2) + .1*d_xx(u^2)",
            {"u_xx": 0.1, "u_x*u_x": 0.2, "u_xx*u": 0.2},
        ]:
            r = self.check(E01, pred)
            self.assertTrue(r["certified_correct"])
            self.assertEqual(r["relation_error"], 0.0)
            self.assertTrue(r["relation_within_5pct"])
            self.assertLess(r["normalization_error"], 1e-10)
        r = self.check("0.1*u_xx", E01)
        self.assertEqual(r["status"], "wrong")
        self.assertIsNone(r["relation_error"])
        self.assertIsNone(self.check(E01, "u*u_xx")["relation_within_5pct"])

    def test_flux_gap_has_its_own_denominator(self):
        r = self.check(E01, "0.1*uxx + 0.2*u*uxx + 0.19*ux**2")
        self.assertTrue(r["relation_within_5pct"])
        self.assertEqual(r["relation_error"], 0.05)
        self.assertTrue(r["within_5pct"])
        r = self.check(E01, "0.1*uxx + 0.208*u*uxx + 0.192*ux**2")
        self.assertTrue(r["certified_correct"])
        self.assertTrue(r["within_5pct"])
        self.assertFalse(r["relation_within_5pct"])

    def test_normalize_denominator(self):
        for pred in [
            "u_t = 0.1*u_xx + 0.25*u/(0.5+u)",
            "0.1*uxx + (-1*u)/(-2-4*u)",
            "0.1*u_xx + 0.25 - 0.25/(1+2*u)",
            "(.1*u_xx*(1+2*u)+.5*u)/(1+2*u)",
            {"u_xx": 0.1, "u/(1+2*u)": 0.5},
        ]:
            r = self.check(E02, pred)
            self.assertTrue(r["certified_correct"])
            self.assertEqual(r["coefficients"], {"u_xx": 0.1, "u/(1+k*u)": 0.5})
            self.assertEqual(r["denominator_k"], 2.0)
            self.assertEqual(r["coefficient_l2"], 0)
            self.assertLess(r["reference_relative_l2"], 1e-10)
            self.assertIsNone(r["relation_error"])

    def test_inner_coefficient_is_counted(self):
        r = self.check(E02, "0.1*u_xx + 0.5*u/(1+1.5*u)")
        self.assertEqual(r["status"], "correct")
        self.assertAlmostEqual(r["coefficient_l2"], 0.5 / math.sqrt(0.1**2 + 0.5**2 + 2**2))
        self.assertEqual(r["coefficient_error"], 0.25)
        self.assertFalse(r["within_5pct"])
        for rhs in ["0.1*u_xx + 0.5*u/(1-.05*u)", "0.1*u_xx + 0.5*u", E02 + " + 0.01*u^3"]:
            self.assertEqual(self.check(E02, rhs)["status"], "wrong")

    def test_trigonometric_parity_and_derivatives(self):
        for pred in [
            "ut = .1*uxx - .4*sin(-u)",
            ".1*uxx+.4*sin(u) + sin(u)^2 + cos(-u)^2 - 1",
            E03 + "+d_x(sin(u))-cos(u)*u_x",
            E03 + "+exp(-u)*exp(u)-1",
            E03 + "+d_x(exp(-u))+exp(-u)*u_x",
        ]:
            r = self.check(E03, pred)
            self.assertEqual(r["status"], "correct")
            self.assertLess(r["normalization_error"], 1e-12)
        for func in ["exp(-u)", "cos(u)", "-sin(u)"]:
            self.assertEqual(self.check(E03, ".1*uxx+.4*" + func)["status"], "wrong")

    def test_taylor_is_not_a_structure_match(self):
        x, u = self.ref
        pred = "0.1*uxx + 0.4*(u-u^3/6+u^5/120)"
        r = score(E03, pred, reference=(x, u * 1e-3))
        self.assertLess(r["reference_relative_l2"], 1e-10)
        self.assertEqual(r["status"], "wrong")
        self.assertFalse(r["support_match"])
        self.assertFalse(r["within_5pct"])
        poly = "0.1*uxx+0.5*u-u^2"
        self.assertEqual(self.check(E02, poly)["status"], "wrong")
        self.assertEqual(self.check(poly, "0.1*uxx+0.5*u*(1-2*u)")["status"], "correct")

    def test_abstention_failure_and_overclaim(self):
        self.assertEqual(self.check(E01, None)["status"], "abstain")
        self.assertEqual(self.check(E02, None, failed=True)["status"], "failed")
        for pred in (E03, E01):
            r = self.check(E03, pred, ambiguous=True)
            self.assertFalse(r["certified_correct"])
            self.assertTrue(r["overclaim"])
            self.assertTrue(r["false_or_overclaim"])
        with self.assertRaises(ValueError):
            score("zero", E01)

    def test_singularities_precede_cancellation(self):
        for pred in [
            "u/u",
            "(1-u)/(1-u)",
            "u/(1-0.2*u)",
            "0*(1/(u-1))",
            "0/(8-u)",
            "u/(u_x+1)",
            "u/(u-u)",
        ]:
            self.assertEqual(self.check(E02, pred)["status"], "invalid")
        self.assertEqual(score(E03, E02, reference=self.signed)["status"], "invalid")
        self.assertEqual(score(E03, E02, reference=self.ref, domain=(-4, 8))["status"], "invalid")

    def test_syntax_limits(self):
        for pred in [
            "",
            "u_t+u*u_t=u",
            "u_t=u_t",
            "u/(1+u)+u/(1+2*u)",
            "u**13",
            "u**-1",
            "u**1.5",
            "sin(2*u)",
            "u[4]",
            "math.sin(u)",
            "d_x(u_xxxxxxxx)",
            "False",
            "1e900",
            {},
            {"u": float("nan")},
            "u." + "_" * 2 + "dict__",
            "open('x')",
            "__import__('os')",
            "(u+u_x+u_xx+sin(u)+exp(u))^12",
        ]:
            with self.subTest(prediction=pred):
                self.assertEqual(self.check(E03, pred)["status"], "invalid")
                with self.assertRaises(ValueError):
                    canonicalize(pred)

    def test_reference_is_checked(self):
        x, u = self.ref
        for ref in [(x, u[0]), (x[::-1], u), (x, np.full_like(u, np.nan))]:
            with self.assertRaises(ValueError):
                score(E03, E03, reference=ref)
        self.assertIsNone(score(E03, E03)["normalization_error"])


if __name__ == "__main__":
    unittest.main()

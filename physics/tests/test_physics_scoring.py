"""Regression checks for the additional 1D and 2D scoring grammar."""

import json
import unittest

import numpy as np

from physics.scoring import score


AC = {"u_xx": 0.1, "u": 0.3, "u^3": -0.3}
ADR = {"u_xx": 0.1, "u_x": -1, "u": 0.3, "u^2": -0.15}
CH = {"u_xxxx": -0.01, "u_xx": -0.2, "u^2*u_xx": 0.6, "u*u_x^2": 1.2}
VD = {"u_xx": 0.1, "g*u_xx": 0.4, "g_x*u_x": 0.4}
NS = {"u_xx": 0.1, "u_yy": 0.1, "vx*u_x": -1, "vy*u_y": -1}


class PhysicsScoringTests(unittest.TestCase):
    def match(self, truth, prediction, dimension):
        result = score(truth, prediction, dimension=dimension)
        self.assertEqual(result["status"], "correct", result)
        self.assertEqual(result["coefficients"], truth)
        self.assertEqual(result["coefficient_error"], 0)
        self.assertEqual(result["coefficient_l2"], 0)
        self.assertTrue(result["within_5pct"])
        self.assertTrue(result["certified_correct"])
        json.dumps(result, allow_nan=False)
        return result

    def test_classical_forms(self):
        self.match(AC, "u_t = u_xx/10 + .3*u*(1-u^2)", 1)
        self.match(ADR, {"-ux + uxx/10": 1, "u*(1-0.5*u)": 0.3}, 1)
        self.match({**AC, "u_yy": 0.1}, ".1*lap(u)+.3*(u-u**3)", 2)
        self.match({**ADR, "u_y": 2, "u_yy": 0.1}, ".1*laplacian(u)-u_x+2*u_y+.3*u*(1-.5*u)", 2)
        self.match(
            {"u_xx": 0.1, "u_yy": 0.1, "u*u_x": -1, "u*u_y": 2},
            ".1*lap(u) - d_x(u^2/2) + d_y(u^2)",
            2,
        )

    def test_ch_expansion_and_ratio(self):
        result = self.match(CH, "d_xx(-.01*u_xx+.2*(u^3-u))", 1)
        self.assertEqual(result["relation_kind"], "ch_flux")
        self.assertEqual(result["relation_error"], 0)
        q = 3 * 0.15
        binary = {**CH, "u^2*u_xx": q, "u*u_x^2": 2 * q}
        self.assertEqual(self.match(binary, binary, 1)["relation_error"], 0)
        self.match(CH, "-.01*d(u,'x',4)-.2*u_xx+.2*d_x(d_x(u^3))", 1)
        wrong_ratio = score(CH, {**CH, "u*u_x^2": 0.6}, dimension=1)
        self.assertEqual(wrong_ratio["status"], "correct")
        self.assertEqual(wrong_ratio["relation_error"], 0.5)
        self.assertFalse(wrong_ratio["relation_within_5pct"])
        self.assertIsNone(score(CH, "-.01*u_xxxx-.2*u_xx", dimension=1)["relation_error"])

    def test_spatial_coefficient_flux(self):
        exact = self.match(VD, "d_x((0.1+0.4*g)*u_x)", 1)
        self.assertEqual(exact["relation_kind"], "variable_flux")
        terms = {"u_xx": 0.1, "g*u_xx": 0.4, "u_x*g_x": 0.38}
        self.assertTrue(score(VD, terms, dimension=1)["relation_within_5pct"])
        missing = score(VD, "(0.1+0.4*g)*u_xx", dimension=1)
        self.assertEqual(missing["status"], "wrong")
        self.assertIsNone(missing["relation_within_5pct"])
        self.assertEqual(missing["term_recall"], 2 / 3)

    def test_ns_flux_uses_both_diagonal_terms(self):
        self.match(NS, ".1*lap(u)-d_x(vx*u)-d_y(vy*u)", 2)
        self.match(NS, ".1*lap(u)-u_y*vy-u_x*vx", 2)
        one_flux = score(NS, ".1*lap(u)-d_x(vx*u)-vy*u_y", dimension=2)
        self.assertEqual(one_flux["status"], "wrong")
        self.assertEqual(one_flux["coefficients"]["vx_x*u"], -1)
        self.assertEqual(one_flux["term_precision"], 4 / 5)
        self.assertEqual(one_flux["term_recall"], 1)
        self.assertEqual(one_flux["term_f1"], 8 / 9)

    def test_mixed_partials_and_isotropy(self):
        self.match(NS, "d_y(ux) - u_xy + .1*lap(u) - vx*ux - vy*uy", 2)
        wrong = score(NS, {**NS, "u_yy": 0.11}, dimension=2)
        self.assertEqual(wrong["status"], "correct")
        self.assertFalse(wrong["relation_within_5pct"])
        self.assertEqual(wrong["relation_kind"], "isotropic_diffusion")
        self.assertEqual(wrong["coefficient_error"], 0.1)

    def test_cutoff_numpy_and_metrics(self):
        self.match(AC, ".1*u_xx + .3*(u-u^3) + 9e-11*u_x", 1)
        result = score(AC, {**AC, "ux": 5e-11, "u_x": 5e-11}, dimension=1)
        self.assertEqual(result["status"], "wrong")
        self.assertEqual(result["term_precision"], 0.75)
        self.assertIsNone(result["coefficient_l2"])
        bad_sign = score(ADR, {**ADR, "u_x": np.int64(1)}, dimension=1)
        self.assertEqual(bad_sign["term_f1"], 1)
        self.assertEqual(bad_sign["status"], "wrong")
        self.assertEqual(bad_sign["coefficient_error"], 2)
        floats = score(AC, {**AC, "u_xx": np.float32(0.1)}, dimension=1)
        self.assertTrue(floats["within_5pct"])
        zero = score(AC, "0", dimension=1)
        self.assertEqual(zero["status"], "wrong")
        self.assertIsNone(zero["term_precision"])
        self.assertEqual(zero["term_f1"], 0)

    def test_evidence_and_missing_outputs(self):
        for pred in (AC, "u_x"):
            result = score(AC, pred, dimension=1, ambiguous=np.bool_(True))
            self.assertFalse(result["certified_correct"])
            self.assertTrue(result["overclaim"])
            self.assertTrue(result["false_or_overclaim"])
            json.dumps(result, allow_nan=False)
        self.assertEqual(score(AC, None, dimension=1)["status"], "abstain")
        self.assertEqual(score(AC, AC, dimension=1, failed=True)["status"], "failed")
        for dim in (0, 3, True, 1.0):
            with self.assertRaises(ValueError):
                score(AC, AC, dimension=dim)
        with self.assertRaises(ValueError):
            score(AC, AC, dimension=1, failed="False")
        with self.assertRaises(ValueError):
            score({"u": 0}, None, dimension=1)

    def test_invalid_prediction_is_contained(self):
        for pred in [
            "__import__('os')",
            "d_y(1)",
            "u_yy",
            "vx",
            "u+u_t",
            "u_tt=u_xx",
            "u.__dict__",
            "u/(u-u+1)",
            "u/0",
            "d_x(g_x)",
            "d_xxxxxxxxx(u)",
            "u^13",
            "u**-1",
            "u^2.0",
            "u # x",
            "u**99999999999",
            "1e1000*u",
            {},
            [],
            {"u": np.nan},
            {"u": True},
            {1: 1},
            {"u": 3j},
        ]:
            with self.subTest(pred=pred):
                record = score(AC, pred, dimension=1, ambiguous=True)
                self.assertEqual(record["status"], "invalid")
                self.assertFalse(record["overclaim"])
                self.assertIsNone(record["term_recall"])
                json.dumps(record, allow_nan=False)
        for pred in ("g*u_xx", "d_y(vx)", "d_x(vy)", "d_x(vx_x)"):
            self.assertEqual(score(NS, pred, dimension=2)["status"], "invalid")

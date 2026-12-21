"""The public expansion tutorial uses only constructed fields and a fixed trace."""

import unittest

from examples.operator_expansion import audit_example, score_examples


class ExpansionTutorialTests(unittest.TestCase):
    def test_flux_relation_and_fraction(self):
        flux, separate, rational, _, _ = score_examples()
        self.assertEqual(flux["status"], "correct")
        self.assertEqual(flux["relation_error"], 0)
        self.assertEqual(separate["status"], "correct")
        self.assertTrue(separate["within_5pct"])
        self.assertAlmostEqual(separate["relation_error"], 0.012 / 0.156)
        self.assertFalse(separate["relation_within_5pct"])
        self.assertEqual(rational["status"], "correct")
        self.assertEqual(rational["denominator_k"], 0.8)
        self.assertEqual(rational["coefficient_l2"], 0)

    def test_small_residual_does_not_imply_structural_recovery(self):
        _, _, _, weak, strong = score_examples()
        self.assertEqual(weak["status"], "wrong")
        self.assertEqual(strong["status"], "wrong")
        self.assertLess(weak["reference_relative_l2"], 1e-6)
        self.assertGreater(strong["reference_relative_l2"], 0.1)

    def test_activation_and_false_acceptance_are_separate(self):
        audit = audit_example()
        self.assertFalse(audit["policy_violation"])
        self.assertTrue(audit["null_activation"])
        self.assertFalse(audit["null_false_accept"])


if __name__ == "__main__":
    unittest.main()

"""Operator-guard checks on small synthetic logs and existing plan metadata only."""

from collections import Counter
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from expansion.operator_protocol import ARMS, CORE, ROOT, audit_arm, build_protocol, policy


def change(kind, terms, step=1):
    return {"kind": kind, "terms": terms, "step": step, "evidence_id": "offline-residual-fixture"}


def check(events, terms, *, arm="Ours-Full", status="correct", null=False, overclaim=False):
    return audit_arm(arm, events, final_terms=terms, status=status, is_null=null, overclaim=overclaim)


class AuditTests(unittest.TestCase):
    def test_fisher_is_representable_without_expansion(self):
        terms = ["u", "u^2", "u_xx"]
        for arm in ARMS:
            outcome = check([change("use", terms)], terms, arm=arm, null=True)
            self.assertFalse(outcome["null_false_accept"])
            self.assertEqual(outcome["null_activation"], False if arm == "Ours-Full" else None)

    def test_negative_proposed_activated_accepted(self):
        extra = ["u_xxxx"]
        events = [change("propose", extra), change("activate", extra), change("use", extra)]
        pending = check(events[:1], None, status="abstain", null=True)
        self.assertTrue(pending["null_proposal"])
        self.assertFalse(pending["null_activation"])
        self.assertFalse(pending["null_false_accept"])
        reverted = check(events[:2] + [change("use", ["u_xx"])], ["u_xx"], null=True)
        self.assertTrue(reverted["null_activation"])
        self.assertFalse(reverted["null_false_accept"])
        false = check(events, extra, status="wrong", null=True)
        self.assertTrue(false["null_false_accept_with_extra"])
        overclaim = check([change("use", ["u"])], ["u"], null=True, overclaim=True)
        self.assertTrue(overclaim["null_false_accept"])
        self.assertFalse(overclaim["null_false_accept_with_extra"])

    def test_restricted_arm_cannot_use_higher_order_or_unavailable_terms(self):
        for term in ("u_xxxx", "u*u_xx", "u_x^2", "sin(u)", "u/(1+k*u)"):
            with self.assertRaises(ValueError):
                check([change("use", [term])], [term], arm="Fixed-Restricted")
            with self.assertRaises(ValueError):
                check([], [term], arm="Ours w/o Evolution")
            self.assertIn(
                term, check([change("use", [term])], [term], arm="Fixed-Complete")["final_additions"]
            )

    def test_trace_requires_ordered_evidence(self):
        terms = ["sin(u)"]
        for events in (
            [change("activate", terms)],
            [change("propose", terms), change("use", terms)],
            [change("propose", terms, 2), change("activate", terms, 1)],
            [{"kind": "propose", "step": 1, "terms": terms}],
            [change("propose", ["u_xxxxxxxx"])],
            [change("use", ["d_x(d_x(u_xx))"])],
            [change("propose", ["u_xx"])],
        ):
            with self.assertRaises(ValueError):
                check(events, terms)
        with self.assertRaises(ValueError):
            check([change("propose", terms)], None, arm="Fixed-Complete", status="abstain")
        with self.assertRaises(ValueError):
            check([], ["u"], status="invalid")

    def test_flux_requires_both_additions(self):
        from expansion.scoring_ext import canonicalize

        terms = canonicalize("d_x((0.09+0.055*u)*u_x)")["coefficients"]
        self.assertEqual(set(terms), {"u_xx", "u*u_xx", "u_x^2"})
        with self.assertRaises(ValueError):
            check([change("use", list(terms))], terms, arm="Fixed-Restricted")
        extra = ["u*u_xx", "u_x^2"]
        events = [change("propose", extra), change("activate", extra), change("use", list(terms))]
        self.assertEqual(set(check(events, terms)["final_additions"]), set(extra))


class PlanTests(unittest.TestCase):
    def test_frozen_permissions(self):
        self.assertEqual(
            json.loads((ROOT / "arms.json").read_text(encoding="utf-8")),
            json.loads(json.dumps(policy())),
        )

    @unittest.skipUnless((CORE / "plans.csv").is_file(), "Run python -m apb build data first")
    def test_order_rows_and_arms(self):
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "order"
            build_protocol(CORE, out)
            with (out / "restricted_order.csv").open(encoding="utf-8-sig", newline="") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(
                json.loads((out / "arms.json").read_text()), json.loads(json.dumps(policy()))
            )
            self.assertEqual(
                json.loads((out / "core_lock.json").read_text())["text_sha256_lf"],
                json.loads((ROOT / "core_reference.json").read_text()),
            )
        self.assertEqual(len({r["plan_id"] for r in rows}), 40)
        self.assertEqual(len({r["trajectory_id"] for r in rows}), 20)
        self.assertEqual(
            Counter(r["phase"] for r in rows),
            {"source": 12, "validation": 4, "id_ordinary": 12, "ood_param_ordinary": 12},
        )
        self.assertEqual(Counter(r["truth_class"] for r in rows), {"positive": 20, "negative": 20})
        self.assertTrue(all(r["start"] == "0" and r["budget"] == "0" for r in rows))

    @unittest.skipUnless((CORE / "plans.csv").is_file(), "Run python -m apb build data first")
    def test_rebuild_identical(self):
        with TemporaryDirectory() as tmp:
            dest, second = Path(tmp) / "fresh", Path(tmp) / "second"
            first = build_protocol(CORE, dest)
            self.assertEqual(first, build_protocol(CORE, second))
            self.assertEqual(first, build_protocol(CORE, dest))
            for name in ("arms.json", "restricted_order.csv", "core_lock.json"):
                self.assertEqual((dest / name).read_bytes(), (second / name).read_bytes())
            (dest / "restricted_order.csv").write_text("edited")
            with self.assertRaises(FileExistsError):
                build_protocol(CORE, dest)

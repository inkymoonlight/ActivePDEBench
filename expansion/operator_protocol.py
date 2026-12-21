"""Host-side operator policy and read-only APB 2.2 order-ablation manifest."""

from collections import Counter
import csv
from hashlib import file_digest, sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from apb.dataset import Bank as CoreBank
from apb.design import DATA as CORE

ROOT = Path(__file__).resolve().parent
OUT = ROOT.parent / "order_protocol"
ARMS = ("Fixed-Restricted", "Fixed-Complete", "Ours w/o Evolution", "Ours-Full")
BASIC = ("1", "u", "u^2", "u^3", "u_x", "u_xx", "u*u_x")
EXTRA = (
    "u*u_xx",
    "u_x^2",
    "u/(1+k*u)",
    "sin(u)",
    "u_xxx",
    "u_xxxx",
    "cos(u)",
    "exp(u)",
    "exp(-u)",
    "u^4",
)
COMPLETE = BASIC + EXTRA
# Higher orders are parseable for diagnostics, but only orders 1–4 are licensable.
DERIVATIVES = tuple("u_" + "x" * order for order in range(1, 9))
PHASES = {
    "source": ("P1", "P2", "P3"),
    "validation": ("P4",),
    "id_ordinary": ("I1", "I2", "I3"),
    "ood_param_ordinary": ("P5", "P6", "P7"),
}
ORDER_SYSTEMS = ("heat", "hyperdiffusion")


def policy():
    """Return a fresh policy. Only the initial whitelist may reach a method."""
    return {
        "version": "operator-policy-1.1",
        "compound_rule": "audit_normalized_generators",
        "null_rate_denominator": "planned",
        "arms": {
            arm: {
                "initial_terms": COMPLETE if arm == "Fixed-Complete" else BASIC,
                "may_expand": arm == "Ours-Full",
            }
            for arm in ARMS
        },
        "allowed_additions": EXTRA,
        "diagnostics": {
            "restricted_order": {"positive": "hyperdiffusion", "negative": "heat"},
            "E01": {"positive": "E01", "negative": "heat"},
            "E02": {"positive": "E02", "negative": "fisher", "extra_negative": "linear"},
            "E03": {"positive": "E03", "negative": "linear"},
        },
        "order_budget": [0],
        "ordinary_budget": [0],
        "challenge_budgets": [0, 1, 2, 3, 5, 10],
        "primary_noise_percent": [0, 1],
        "extension_noise_percent": [5],
        "audit_events": ["propose", "activate", "use"],
    }


class AuditViolation(ValueError):
    """A malformed operator trace or breach of the declared permissions."""


def _term_set(terms):
    if not isinstance(terms, (set, frozenset, tuple, list, dict)):
        raise AuditViolation("Supply a collection of normalized RHS terms")
    if not all(isinstance(term, str) and term for term in terms):
        raise AuditViolation("Invalid normalized term name")
    return set(terms)


def _generators(term):
    """Return the licences required by one normalized monomial.

    The rational generator's internal '*' is not a product separator. The
    scorer prints parentheses around this generator inside larger monomials.
    """
    if term in COMPLETE:
        return {term}
    rational = "u/(1+k*u)"
    if "@" in term:
        raise AuditViolation("Expected a canonical term")
    parts = term.replace(f"({rational})", "@").split("*")
    powers = {}
    for part in parts:
        base, _, power = part.partition("^")
        if base == "@":
            base = rational
        if base not in (
            "u",
            *DERIVATIVES,
            "sin(u)",
            "cos(u)",
            "exp(u)",
            "exp(-u)",
            rational,
        ):
            raise AuditViolation(f"No operator permission for {term}")
        if "^" in part and (
            not power.isascii() or not power.isdigit() or len(power) > 2 or not 2 <= int(power) <= 12
        ):
            raise AuditViolation("Invalid normalized power")
        powers[base] = powers.get(base, 0) + int(power or 1)
    if sum(powers.values()) > 12:
        raise AuditViolation("Monomial degree exceeds the scoring grammar")
    needed = set(powers)
    if powers.get("u", 0) >= 4:
        needed.add("u^4")
    if powers.get("u_x", 0) >= 2:
        needed.add("u_x^2")
    if "u" in powers and "u_xx" in powers:
        needed.add("u*u_xx")
    return needed


def _requirements(terms, outside):
    required = set()
    for term in sorted(terms):
        required.update(_generators(term))
        if term not in COMPLETE:
            outside.add(term)
    return required


def audit_arm(arm, events, *, final_terms, status, is_null, overclaim=False, strict=None):
    """Replay a trusted trace. Batch callers use strict=False for per-row violations.

    The standalone default reports compound violations and preserves the old
    strict checks for catalog-only logs. True raises on all trace errors.
    A failed run supplies no negative evidence about whether an operation occurred.
    """
    if arm not in ARMS or status not in ("correct", "wrong", "abstain", "invalid", "failed"):
        raise ValueError("Unknown arm or terminal status")
    if type(is_null) is not bool or type(overclaim) is not bool:
        raise ValueError("Host must set explicit boolean flags")
    current = set(COMPLETE if arm == "Fixed-Complete" else BASIC)
    proposed, activated, used, outside = set(), set(), set(), set()
    extra = set(EXTRA)
    violation = None
    additions = set()
    try:
        submitted = status in ("correct", "wrong")
        if not submitted and (final_terms or overclaim):
            raise AuditViolation("Only a valid submission can assert a law")
        final = _term_set(final_terms) if submitted else set()
        required = _requirements(final, outside)
        additions = required & extra
        if not isinstance(events, (list, tuple)):
            raise AuditViolation("Expected an ordered list of events")
        previous = -1
        for event in events:
            if not isinstance(event, dict):
                raise AuditViolation("Each operator event must be a mapping")
            step, op = event.get("step"), event.get("kind")
            terms = _term_set(event.get("terms"))
            if type(step) is not int or step < previous or not terms:
                raise AuditViolation("Require ordered nonnegative steps and nonempty event terms")
            previous = step
            if op == "use":
                requirements = _requirements(terms, outside)
                missing = requirements - current
                if missing:
                    raise AuditViolation(f"Unlicensed term use: {sorted(missing)}")
                used.update(requirements)
                # A trace may record the catalogue factors, e.g. u^2 and u_x
                # separately instead of one use event for u^2*u_x.
                if terms & {"u^2", "u^3", "u^4", "u*u_x", "u*u_xx"}:
                    used.add("u")
                if terms & {"u*u_x", "u_x^2"}:
                    used.add("u_x")
                if "u*u_xx" in terms:
                    used.add("u_xx")
                continue
            if op not in ("propose", "activate") or arm != "Ours-Full":
                raise AuditViolation("Operator change outside the adaptive arm")
            if not terms <= extra:
                raise AuditViolation("Only additions from the catalogue may be requested")
            if not isinstance(event.get("evidence_id"), str) or not event["evidence_id"].strip():
                raise AuditViolation("Every proposed or activated addition needs an evidence record")
            if terms & current:
                raise AuditViolation("Already active term")
            if op == "propose":
                proposed.update(terms)
            elif terms <= proposed:
                activated.update(terms)
                current.update(terms)
            else:
                raise AuditViolation("Activation without a proposal")
        if not required <= current:
            raise AuditViolation(f"Unlicensed final terms: {sorted(required - current)}")
        if not required <= used:
            raise AuditViolation(f"Missing term usage in host trace: {sorted(required - used)}")
    except AuditViolation as exc:
        if strict is True or (strict is None and not outside):
            raise
        violation = str(exc)

    known = status != "failed" and violation is None
    null_known = is_null and known
    adaptive_null = null_known and arm == "Ours-Full"
    false_accept = status == "wrong" or overclaim
    return dict(
        policy_violation=violation is not None,
        policy_reason=violation,
        outside_catalog_terms=sorted(outside),
        proposed=sorted(proposed),
        activated=sorted(activated),
        used_additions=sorted(used & extra),
        final_additions=sorted(additions),
        null_proposal=bool(proposed) if adaptive_null else None,
        null_activation=bool(activated) if adaptive_null else None,
        null_false_accept=false_accept if null_known else None,
        null_false_accept_with_extra=(false_accept and bool(additions)) if null_known else None,
    )


def _digest(path):
    with path.open("rb") as f:
        return file_digest(f, "sha256").hexdigest()


def _select(bank):
    """Read trusted metadata only. The same clean matrix underlies both noise levels."""
    data = bank.root
    bank.check("plans.csv")
    tasks = bank.tasks
    rows = []
    pairs = {}
    with (data / "plans.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            if row["tier"] not in ("development", "generalization") or row["subset"] != "fixed":
                continue
            if row["family"] != "F1" or row["kind"] != "ordinary":
                continue
            task = tasks[row["task_id"]]
            code, law, phase = row["parameter_set"], task["equation"], row["phase"]
            if (
                law not in ORDER_SYSTEMS
                or code not in PHASES.get(phase, ())
                or row["system"] != f"{law}_{code}"
                or row["split"] != "generalization"
                or row["stride"] != "1"
                or row["noise_percent"] not in ("0", "1")
                or row["start"] != "0"
                or row["budget"] != "0"
                or any(task[key] != row[key] for key in ("physics_id", "trajectory_id", "system"))
            ):
                raise ValueError("Unexpected order-ablation task")
            pair = (code, row["noise_percent"])
            control = tuple(row[k] for k in ("trajectory_seed", "observation_seed", "algorithm_seed"))
            if pairs.setdefault(pair, control) != control:
                raise ValueError("Unmatched preparation or random condition")
            filename = bank.systems[row["system"]]["file"]
            bank.check(filename)
            rows.append(
                dict(
                    **row,
                    truth_class="positive" if law == "hyperdiffusion" else "negative",
                    clean_matrix_sha256=bank.hashes[filename],
                )
            )

    expected = Counter(
        (f"{law}_{code}", noise)
        for law in ORDER_SYSTEMS
        for group in PHASES.values()
        for code in group
        for noise in ("0", "1")
    )
    if Counter((r["system"], r["noise_percent"]) for r in rows) != expected:
        raise ValueError("Missing or duplicated pair")
    if len({r["plan_id"] for r in rows}) != 40 or len({r["trajectory_id"] for r in rows}) != 20:
        raise ValueError("Unexpected plan or trajectory identity")
    return rows


def build_protocol(core_dir=CORE, out_dir=OUT):
    """Bind the order diagnostic to a verified local core build."""
    core, out = Path(core_dir).resolve(), Path(out_dir).resolve()
    if out.is_relative_to(core):
        raise ValueError("The reference tree is read-only")
    bank = CoreBank(core)
    # Text hashes tolerate LF/CRLF differences between Git checkouts.
    # Array hashes are checked against the local build, since FFT rounding
    # and the resulting binary files can differ across platforms.
    frozen = json.loads((ROOT / "core_reference.json").read_text(encoding="utf-8"))
    for name, expected in frozen.items():
        folder, filename = name.split("/", 1)
        path = (core if folder == "data" else ROOT.parent / "apb") / filename
        if sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != expected:
            raise ValueError(f"Core 2.2 reference mismatch: {name}")
    rows = _select(bank)
    lock = {"text_sha256_lf": frozen, "local_manifest_sha256": _digest(core / "checksums.json")}
    buf = StringIO(newline="")
    writer = csv.DictWriter(buf, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    files = {"restricted_order.csv": buf.getvalue().encode("utf-8-sig")}
    for name, obj in (("arms.json", policy()), ("core_lock.json", lock)):
        files[name] = (json.dumps(obj, indent=2) + "\n").encode("utf-8")
    out.parent.mkdir(parents=True, exist_ok=True)
    if out.exists():
        if any((out / name).read_bytes() != payload for name, payload in files.items()):
            raise FileExistsError("Protocol differs. Use a new destination.")
    else:
        with TemporaryDirectory(dir=out.parent) as handle:
            stage = Path(handle) / "protocol"
            stage.mkdir()
            for name, payload in files.items():
                (stage / name).write_bytes(payload)
            stage.rename(out)
    return {k: sha256(v).hexdigest() for k, v in files.items()}

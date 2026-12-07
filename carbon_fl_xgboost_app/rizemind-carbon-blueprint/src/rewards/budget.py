"""Supplementary research budgets: trusted content pins, never payment authority."""

import hashlib
import json
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from .schema import ArtifactReference, CalculationScope, RunIdentity, require

PROJECT = Path(__file__).resolve().parents[2]


def canonical_hash(payload):
    return hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=True,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def _json(path):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, "duplicate JSON budget key")
            result[key] = value
        return result

    return json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=pairs)


def required_pin(identity):
    catalog = _json(PROJECT / "reward_configs/budget_requirements_v1.json")
    require(
        catalog["schema_version"] == "budget_requirements_v1", "budget catalog version"
    )
    for entry in catalog["requirements"]:
        if (entry["experiment_id"], entry["run_id"], entry["scope"]) == (
            identity.experiment_id,
            identity.run_id,
            identity.scope.value,
        ):
            return entry["canonical_sha256"]
    return None


@dataclass(frozen=True, slots=True)
class BudgetBinding:
    manifest_locator: str
    canonical_sha256: str
    identity: RunIdentity
    policy_reference: ArtifactReference
    registry_reference: ArtifactReference
    run_reference: ArtifactReference
    evidence_root: str
    schedule: tuple[tuple[int, int], ...]
    total_units: int
    precision: Decimal
    unit_definition: str
    manifest_schema_version: str = "research_budget_approval_v1"
    schema_version: str = "supplementary_budget_binding_v1"
    nonpayable: bool = True

    def _versions(self):
        return "supplementary_budget_binding_v1", "research_budget_approval_v1"

    def __post_init__(self):
        binding_version, manifest_version = self._versions()
        require(
            self.schema_version == binding_version
            and self.manifest_schema_version == manifest_version
            and self.nonpayable is True,
            "unsupported or payable budget binding",
        )
        require(
            self.identity.scope is CalculationScope.SIMULATION,
            "research simulation only",
        )
        require(
            type(self.schedule) is tuple and bool(self.schedule),
            "empty budget schedule",
        )
        require(
            all(
                type(pair) is tuple
                and len(pair) == 2
                and type(pair[0]) is int
                and pair[0] > 0
                and type(pair[1]) is int
                and 0 <= pair[1] <= 2**63 - 1
                for pair in self.schedule
            ),
            "invalid budget schedule",
        )
        require(
            tuple(r for r, _ in self.schedule)
            == tuple(sorted(set(r for r, _ in self.schedule))),
            "duplicate or unordered budget rounds",
        )
        require(
            type(self.total_units) is int
            and self.total_units == sum(n for _, n in self.schedule)
            and self.total_units <= 2**63 - 1,
            "incorrect aggregate budget",
        )
        from .schema import validate_precision

        validate_precision(self.precision)
        ArtifactReference("budget.json", self.canonical_sha256)
        envelope = _json(self.manifest_locator)
        require(
            set(envelope) == {"payload", "canonical_sha256"}, "budget envelope fields"
        )
        payload = envelope["payload"]
        require(
            canonical_hash(payload)
            == envelope["canonical_sha256"]
            == self.canonical_sha256,
            "budget manifest canonical hash mismatch",
        )
        require(
            payload["schema_version"] == self.manifest_schema_version
            and payload["source_identity"]
            == {
                "experiment_id": self.identity.experiment_id,
                "run_id": self.identity.run_id,
                "policy_version": self.identity.policy_version,
                "scope": self.identity.scope.value,
                "seed": self.identity.seed,
            }
            and payload["policy_version"] == self.identity.policy_version
            and payload["calculation_scope"] == "simulation"
            and payload["nonpayable"] is True
            and payload["precision"] == str(self.precision)
            and payload["unit_definition"] == self.unit_definition
            and payload["executed_round_ids"] == [r for r, _ in self.schedule]
            and payload["budget_schedule"]
            == [{"round_id": r, "budget_units": n} for r, n in self.schedule]
            and payload["total_budget_units"] == self.total_units,
            "budget authorization context or schedule mismatch",
        )
        frozen = payload["frozen_policy_reference"]
        require(
            ArtifactReference(**frozen) == self.policy_reference,
            "budget policy mismatch",
        )
        policy_path = PROJECT / self.policy_reference.path
        require(
            hashlib.sha256(policy_path.read_bytes()).hexdigest()
            == self.policy_reference.sha256,
            "original frozen policy changed",
        )
        from .evidence import read_json, read_reference

        root = Path(self.evidence_root)
        header = read_json(read_reference(root, self.run_reference))
        require(
            header["identity"] == payload["source_identity"],
            "budget source run mismatch",
        )
        require(
            ArtifactReference(**header["references"]["registry.json"])
            == self.registry_reference,
            "budget registry reference mismatch",
        )
        read_reference(root, self.registry_reference)
        source = payload["source_run_manifest_reference"]
        require(
            source["sha256"] == self.run_reference.sha256
            and Path(source["path"]).resolve()
            == (root / self.run_reference.path).resolve(),
            "budget training reference mismatch",
        )
        pin = required_pin(self.identity)
        require(
            pin is None or pin == self.canonical_sha256, "required budget pin mismatch"
        )

    def validate_request(self, request, amount=None):
        self.__post_init__()
        require(
            request.identity == self.identity
            and request.run_reference == self.run_reference
            and request.policy.precision == self.precision,
            "budget request binding mismatch",
        )
        from .evidence import document, read_json, read_reference

        saved = read_json(
            read_reference(Path(self.evidence_root), self.registry_reference)
        )
        # General participant evidence may expose either supported registry encoding.
        if "agencies" in saved:
            expected = {
                p["agency_id"]: (p["participant_identity"], p["partition_id"])
                for p in saved["agencies"]
            }
            require(
                {
                    p.participant_id: (p.expected_identity, p.client_id)
                    for p in request.registry.participants
                }
                == expected,
                "budget registry mismatch",
            )
        else:
            require(saved == document(request.registry), "budget registry mismatch")
        schedule = dict(self.schedule)
        require(request.round_id in schedule, "round outside approved budget schedule")
        if amount is not None:
            require(
                type(amount) is int and amount == schedule[request.round_id],
                "allocation amount differs from approved schedule",
            )


def load_budget_binding(
    manifest, *, expected_canonical_sha256, identity, evidence_root
):
    """Caller supplies a trusted pin; the envelope cannot authorize itself."""
    from .evidence import read_json

    root = Path(evidence_root).resolve()
    header = read_json((root / "run_manifest.json").read_bytes())
    payload = _json(manifest)["payload"]
    return BudgetBinding(
        str(Path(manifest).resolve()),
        expected_canonical_sha256,
        identity,
        ArtifactReference(**payload["frozen_policy_reference"]),
        ArtifactReference(**header["references"]["registry.json"]),
        ArtifactReference(
            "run_manifest.json",
            hashlib.sha256((root / "run_manifest.json").read_bytes()).hexdigest(),
        ),
        str(root),
        tuple((p["round_id"], p["budget_units"]) for p in payload["budget_schedule"]),
        payload["total_budget_units"],
        Decimal(payload["precision"]),
        payload["unit_definition"],
    )


def verify_request_budget(request, amount=None):
    from .prospective import ResolvedBudgetBinding, required_prospective_pin

    binding = request.budget_binding
    require(
        (request.schema_version in ("framework_budget_v2", "framework_prospective_v3"))
        == (binding is not None),
        "versioned supplementary budget reference required",
    )
    pin = required_pin(request.identity)
    require(
        pin is None or (binding is not None and binding.canonical_sha256 == pin),
        "historical format downgrade: this run requires supplementary approval",
    )
    prospective_pin = required_prospective_pin(request.identity)
    require(
        prospective_pin is None
        or (
            type(binding) is ResolvedBudgetBinding
            and binding.prospective_sha256 == prospective_pin
        ),
        "prospective authorization downgrade or pin mismatch",
    )
    if binding is not None:
        require(
            type(binding) in (BudgetBinding, ResolvedBudgetBinding),
            "invalid supplementary budget type",
        )
        require(
            (request.schema_version == "framework_prospective_v3")
            == (type(binding) is ResolvedBudgetBinding),
            "budget binding format downgrade",
        )
        binding.validate_request(request, amount)

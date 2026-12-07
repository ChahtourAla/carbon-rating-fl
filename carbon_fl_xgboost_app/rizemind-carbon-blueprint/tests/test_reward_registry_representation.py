"""Exact byte compatibility; all mutations are confined to temporary fixtures."""

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from src.rewards import registry_representation as representation
from src.rewards.budget import canonical_hash
from src.rewards.evidence import digest, document, json_bytes
from src.rewards.schema import CalculationScope, RunIdentity
from tests.test_reward_runner import synthetic_context


class RegistryRepresentationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        _, registry = synthetic_context()
        self.lf = json_bytes(document(registry))
        self.crlf = self.lf.replace(b"\n", b"\r\n")
        self.approved = self.root / "approved.json"
        self.approved.write_bytes(self.crlf)
        self.identity = RunIdentity(
            "synthetic_registry",
            "capture_a",
            "adaptive_v1",
            CalculationScope.SIMULATION,
            2026,
        )
        self.auth = SimpleNamespace(
            identity=self.identity,
            payload={
                "registry_reference": dict(
                    path=str(self.approved), sha256=digest(self.crlf)
                )
            },
            canonical_sha256="a" * 64,
            __post_init__=lambda: None,
        )
        self.catalog = self.root / "catalog.json"
        self.catalog.write_bytes(
            json_bytes(
                dict(
                    schema_version="registry_representation_requirements_v1",
                    requirements=[],
                )
            )
        )
        self.proof = self.root / "proof.json"
        self.patch = patch.object(representation, "CATALOG", self.catalog)
        self.patch.start()
        self.addCleanup(self.patch.stop)

    def install(self, mutate=None):
        body = representation.proof_payload(self.auth, self.crlf)
        if mutate:
            mutate(body)
        pin = canonical_hash(body)
        self.proof.write_bytes(json_bytes(dict(payload=body, canonical_sha256=pin)))
        self.catalog.write_bytes(
            json_bytes(
                dict(
                    schema_version="registry_representation_requirements_v1",
                    requirements=[
                        dict(
                            identity=document(self.identity),
                            reference=dict(path=str(self.proof), sha256=pin),
                        )
                    ],
                )
            )
        )
        return body

    def test_default_strict_rejects_crlf_lf(self):
        with self.assertRaisesRegex(ValueError, "resolved registry mismatch"):
            representation.verify_authorized_representation(self.auth, self.lf)

    def test_default_strict_accepts_identical_bytes(self):
        self.assertIsNone(
            representation.verify_authorized_representation(self.auth, self.crlf)
        )

    def test_explicit_proof_accepts_exact_transform(self):
        self.install()
        result = representation.verify_authorized_representation(self.auth, self.lf)
        self.assertEqual(result["payload"]["evidence_registry_sha256"], digest(self.lf))
        self.assertEqual(self.approved.read_bytes(), self.crlf)

    def test_semantic_json_equivalence_is_insufficient(self):
        self.install()
        changed = json.dumps(json.loads(self.lf)).encode()
        with self.assertRaises(ValueError):
            representation.verify_authorized_representation(self.auth, changed)

    def test_participant_change_rejected(self):
        self.install()
        with self.assertRaises(ValueError):
            representation.verify_authorized_representation(
                self.auth, self.lf.replace(b"synthetic:calyx", b"forged:calyx")
            )

    def test_eligibility_change_rejected(self):
        self.install()
        with self.assertRaises(ValueError):
            representation.verify_authorized_representation(
                self.auth, self.lf.replace(b"false", b"true", 1)
            )

    def test_source_raw_hash_change_rejected(self):
        self.install()
        self.approved.write_bytes(self.lf)
        with self.assertRaisesRegex(ValueError, "source content changed"):
            representation.verify_authorized_representation(self.auth, self.lf)

    def test_wrong_run_proof_rejected(self):
        self.install(lambda b: b["source_identity"].update(run_id="another_run"))
        with self.assertRaisesRegex(ValueError, "source binding"):
            representation.verify_authorized_representation(self.auth, self.lf)

    def test_wrong_seed_proof_rejected(self):
        self.install(lambda b: b["source_identity"].update(seed=777))
        with self.assertRaises(ValueError):
            representation.verify_authorized_representation(self.auth, self.lf)

    def test_wrong_authorization_rejected(self):
        self.install(lambda b: b.update(prospective_sha256="b" * 64))
        with self.assertRaises(ValueError):
            representation.verify_authorized_representation(self.auth, self.lf)

    def test_proof_content_tamper_rejected(self):
        self.install()
        self.proof.write_bytes(
            self.proof.read_bytes().replace(b"crlf_to_lf_v1", b"crlf_to_lf_v2")
        )
        with self.assertRaisesRegex(ValueError, "proof content changed"):
            representation.verify_authorized_representation(self.auth, self.lf)

    def test_unknown_transform_rejected(self):
        self.install(lambda b: b.update(transformation="semantic_json"))
        with self.assertRaisesRegex(ValueError, "unsupported registry transformation"):
            representation.verify_authorized_representation(self.auth, self.lf)

    def test_missing_proof_rejected(self):
        self.install()
        self.proof.unlink()
        with self.assertRaises(FileNotFoundError):
            representation.verify_authorized_representation(self.auth, self.lf)

    def test_removed_proof_restores_strict_default(self):
        self.install()
        representation.verify_authorized_representation(self.auth, self.lf)
        self.catalog.write_bytes(
            json_bytes(
                dict(
                    schema_version="registry_representation_requirements_v1",
                    requirements=[],
                )
            )
        )
        with self.assertRaises(ValueError):
            representation.verify_authorized_representation(self.auth, self.lf)

    def test_bare_cr_rejected(self):
        with self.assertRaises(ValueError):
            representation.compare_registry_bytes(
                self.crlf.replace(b"\r\n", b"\r", 1),
                self.lf,
                transformation=representation.TRANSFORM,
            )

    def test_bom_rejected(self):
        with self.assertRaises(ValueError):
            representation.compare_registry_bytes(
                b"\xef\xbb\xbf" + self.crlf,
                self.lf,
                transformation=representation.TRANSFORM,
            )

    def test_extra_whitespace_not_authorized(self):
        with self.assertRaises(ValueError):
            representation.compare_registry_bytes(
                b" " + self.crlf,
                b" " + self.lf,
                transformation=representation.TRANSFORM,
            )

    def test_wrong_identity_cannot_reuse_proof(self):
        self.install()
        self.auth.identity = replace(self.identity, run_id="another")
        with self.assertRaises(ValueError):
            representation.verify_authorized_representation(self.auth, self.lf)

    def test_duplicate_requirement_rejected(self):
        self.install()
        data = json.loads(self.catalog.read_bytes())
        data["requirements"] *= 2
        self.catalog.write_bytes(json_bytes(data))
        with self.assertRaisesRegex(ValueError, "duplicate"):
            representation.verify_authorized_representation(self.auth, self.lf)

    def test_proof_deterministic(self):
        self.assertEqual(
            representation.proof_payload(self.auth, self.crlf),
            representation.proof_payload(self.auth, self.crlf),
        )

    def test_future_workflow_json_is_lf(self):
        from scripts.reward_workflow_v1 import save

        save(self.root, "canonical.json", {"line": "value"})
        self.assertNotIn(b"\r", (self.root / "canonical.json").read_bytes())


if __name__ == "__main__":
    unittest.main()

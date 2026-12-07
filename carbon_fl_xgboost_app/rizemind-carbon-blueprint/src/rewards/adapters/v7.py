"""Compatibility adapter for the original frozen V7 evidence format only.

Legacy rewards modules remain the V7 implementation, with their public APIs and
serialized formats unchanged. All imports of training/model/data code are lazy.
"""

from dataclasses import dataclass, field
from pathlib import Path

from ..framework import (
    CoalitionArtifact,
    ExactLimits,
    FrameworkPolicy,
    Participant,
    ParticipantRegistry,
    Participation,
    RoundRequest,
    UtilityScore,
    UtilitySet,
    VerifiedRound,
    enumerate_coalitions,
)
from ..metrics import EvaluationSpec
from ..schema import AgencyRegistry, ArtifactReference, record, require


def _validate_stopping_configuration(stopping):
    """Recognize metadata for V7's existing strict binary64 1e-12 rule.

    JSON numeric decoding must produce exactly the runtime's Python float
    literal, without coercion or tolerance. Omission retains historical meaning.
    This validates metadata only; it does not configure the training runtime.
    """
    from ..schema import integer

    require(
        type(stopping) is dict
        and set(stopping)
        in (
            {"patience", "minimum_cycles"},
            {"patience", "minimum_cycles", "min_delta"},
        ),
        "unsupported V7 stopping configuration",
    )
    if "min_delta" in stopping:
        require(
            type(stopping["min_delta"]) is float and stopping["min_delta"] == 1e-12,
            "declared stopping threshold differs from verified V7 semantics",
        )
    integer(stopping["patience"], "patience", 1)
    integer(stopping["minimum_cycles"], "minimum_cycles", 1)


def participant_registry(identity, registry: AgencyRegistry) -> ParticipantRegistry:
    record(registry, AgencyRegistry, "V7 registry")
    return ParticipantRegistry(
        identity,
        registry.registry_version,
        tuple(
            Participant(
                a.agency_id, a.participant_identity, a.display_name, a.partition_id
            )
            for a in registry.agencies
        ),
    )


def _participation_decisions(identity, registry, evidence):
    registrations = {a.agency_id: a for a in registry.agencies}
    updates = {u.agency_id: u.artifact for u in evidence.updates}
    return tuple(
        Participation(
            identity,
            evidence.round_id,
            registry.registry_version,
            p.agency_id,
            registrations[p.agency_id].participant_identity,
            p.identity_evidence_kind,
            p.evidence_reference,
            updates[p.agency_id],
            p.update_accepted,
            p.basic_eligible,
            p.bonus_eligible,
        )
        for p in evidence.participation
    )


def verify_prospective_inputs(payload, frozen, identity):
    """V7 source roles; the generic budget layer owns rate arithmetic."""
    from ..budget import PROJECT
    from ..runner import INPUT_FILES

    require(
        payload["maximum_rounds_path"] == ["resolved_run_config", "comparison-cycles"],
        "unsupported V7 maximum-round source",
    )
    require(
        frozen["seed"]
        == frozen["resolved_run_config"]["params"]["seed"]
        == identity.seed,
        "prospective seed differs from frozen inputs",
    )
    require(
        frozen.get("final_test_features_included") is False
        and type(frozen["files"]) is dict
        and set(frozen["files"]).issubset(INPUT_FILES),
        "prospective bundle contains forbidden input roles",
    )
    root = (PROJECT / payload["training_policy_reference"]["path"]).resolve().parent
    expected = {str(root / name): sha for name, sha in frozen["files"].items()}
    expected[str(root / "manifest.json")] = payload["training_policy_reference"][
        "sha256"
    ]
    require(
        {
            str((PROJECT / ref["path"]).resolve()): ref["sha256"]
            for ref in payload["input_references"]
        }
        == expected,
        "authorization must pin the complete input bundle",
    )
    source_names = {
        str((PROJECT / ref["path"]).resolve()) for ref in payload["source_references"]
    }
    require(
        {
            str(PROJECT / "src" / name)
            for name in (
                "v7_runtime.py",
                "multiclass_fedxgb_bagging.py",
                "task.py",
                "client.py",
                "v7_bundle.py",
            )
        }.issubset(source_names),
        "missing V7 training source pins",
    )


@dataclass(frozen=True, slots=True)
class V7Adapter:
    evidence_root: Path
    bundle_root: Path
    registry: AgencyRegistry
    policy: object = None
    adapter_id: str = field(default="v7_xgboost_v1", init=False)
    completion_version: str = field(default="v7_completion_v1", init=False)

    def verify_completion(self, snapshot, terminal_reference):
        return self._verify_completion(
            snapshot, terminal_reference, training_only=False
        )

    def verify_training_completion(self, snapshot, terminal_reference):
        """Verify training before any budget schedule or reward coverage exists.

        This does not assess reward coverage or settlement readiness. The normal
        completion API retains those checks in the generic completion layer.
        """
        return self._verify_completion(snapshot, terminal_reference, training_only=True)

    def _verify_completion(self, snapshot, terminal_reference, *, training_only):
        """Verify new offline terminal capture and independently replay V7 stopping.

        This imports validation/model helpers lazily, never the live server,
        V7Strategy, blockchain wrappers, or agency training records.
        """
        import math

        from ..completion import CompletedRound, VerifiedTermination
        from ..evaluation import _validation_matrix
        from ..evidence import (
            document,
            read_json,
            read_reference,
            safe_path,
            validate_round_evidence,
        )
        from ..schema import TrainingStatus, integer

        root = self.evidence_root
        require(snapshot.adapter_id == self.adapter_id, "wrong completion adapter")
        require(
            terminal_reference.path == "terminal.json", "unsupported terminal artifact"
        )
        terminal = read_json(read_reference(root, terminal_reference))
        require(
            set(terminal)
            == {
                "schema_version",
                "identity",
                "run_reference",
                "reason",
                "round_manifests",
                "state_reference",
                "result_reference",
                "blockchain_execution",
                "not_a_settlement_approval",
            }
            and terminal["schema_version"] == "reward_terminal_v1"
            and terminal["identity"] == document(snapshot.identity)
            and terminal["run_reference"] == document(snapshot.run_reference)
            and terminal["blockchain_execution"] is False
            and terminal["not_a_settlement_approval"] is True,
            "invalid terminal identity or format",
        )
        require(
            snapshot.run_reference.path == "run_manifest.json",
            "wrong run manifest role",
        )
        header = read_json(read_reference(root, snapshot.run_reference))
        require(
            header["identity"] == document(snapshot.identity)
            and header["schema_version"] == "reward_run_evidence_v1"
            and header["evidence_origin"] == "offline_simulated_replay"
            and header["blockchain_execution"] is False,
            "invalid run header",
        )
        common = {}
        for name in (
            "registry.json",
            "configuration.json",
            "input_references.json",
            "provenance.json",
        ):
            ref = ArtifactReference(**header["references"][name])
            require(ref.path == name, "incorrect common evidence role")
            common[name] = read_json(read_reference(root, ref))
        configuration_ref = ArtifactReference(
            **header["references"]["configuration.json"]
        )
        # Fixed local source roles only: inspect bytes, never import the live
        # runtime to discover or execute its stopping/payment wrappers.
        from ..evidence import digest

        source_root = Path(__file__).resolve().parents[2]
        for name in (
            "v7_runtime.py",
            "multiclass_fedxgb_bagging.py",
            "task.py",
            "client.py",
            "v7_bundle.py",
        ):
            require(
                common["provenance.json"]["source_sha256"].get("src/" + name)
                == digest((source_root / name).read_bytes()),
                "unsupported V7 training source revision",
            )
        configuration = common["configuration.json"]
        require(
            common["registry.json"] == document(self.registry)
            and snapshot.registry
            == participant_registry(snapshot.identity, self.registry),
            "wrong frozen V7 registry",
        )
        require(
            snapshot.policy == FrameworkPolicy(precision=self._policy().precision)
            and configuration["reward_policy"] == document(self._policy()),
            "wrong frozen reward policy",
        )
        matrix, _, input_refs, _ = _validation_matrix(
            self.bundle_root, common["input_references.json"]
        )
        bundle = read_json(
            read_reference(self.bundle_root, input_refs["bundle_manifest"])
        )
        require(
            configuration
            == {
                **bundle["resolved_run_config"],
                "stopping": bundle["stopping"],
                "reward_policy": document(self._policy()),
            }
            and bundle["seed"] == snapshot.identity.seed,
            "frozen training configuration mismatch",
        )
        maximum = configuration["comparison-cycles"]
        integer(maximum, "maximum rounds", 1)
        stopping = configuration["stopping"]
        _validate_stopping_configuration(stopping)
        reason = TrainingStatus(terminal["reason"])
        require(
            reason
            in (
                TrainingStatus.SUCCESS_FULL,
                TrainingStatus.SUCCESS_EARLY_STOP,
                TrainingStatus.FAILED,
                TrainingStatus.INTERRUPTED,
            ),
            "unsupported terminal reason",
        )
        state_ref = ArtifactReference(**terminal["state_reference"])
        require(state_ref.path == "run_status.json", "incorrect terminal state role")
        state = read_json(read_reference(root, state_ref))
        require(
            state["identity"] == document(snapshot.identity)
            and state["status"] == reason.value
            and state["blockchain_execution"] is False
            and state["not_a_settlement_approval"] is True,
            "terminal state mismatch",
        )
        refs = tuple(ArtifactReference(**r) for r in terminal["round_manifests"])
        require(
            len(refs) <= maximum and state["completed_evidence_rounds"] == len(refs),
            "incorrect terminal round count",
        )
        # No hidden committed extra rounds. Staging/diagnostics are not completed rounds.
        actual_paths = tuple(
            sorted(
                p.relative_to(root).as_posix()
                for p in safe_path(root, "rounds").glob("round_*/manifest.json")
            )
        )
        require(
            tuple(r.path for r in refs) == actual_paths,
            "terminal round list omits or duplicates committed evidence",
        )
        completed, metrics, models, histories = [], [], [], []
        for r, ref in enumerate(refs, 1):
            require(
                ref.path == f"rounds/round_{r:06d}/manifest.json",
                "noncontiguous terminal round evidence",
            )
            if not training_only:
                request = RoundRequest(
                    snapshot.identity,
                    r,
                    snapshot.registry,
                    snapshot.policy,
                    self.adapter_id,
                    snapshot.run_reference,
                    ref,
                    schema_version="framework_prospective_v3"
                    if getattr(snapshot.budget_binding, "schema_version", None)
                    == "prospective_budget_binding_v1"
                    else "framework_budget_v2"
                    if snapshot.budget_binding
                    else "framework_v1",
                    budget_binding=snapshot.budget_binding,
                )
                self.verify_round(request)
            evidence = validate_round_evidence(
                root,
                r,
                identity=snapshot.identity,
                expected_run_manifest_sha256=snapshot.run_reference.sha256,
                expected_round_manifest_sha256=ref.sha256,
                validation_matrix=matrix,
            )
            if training_only:
                from ..framework import check_participation

                check_participation(
                    snapshot.registry,
                    r,
                    _participation_decisions(
                        snapshot.identity, self.registry, evidence
                    ),
                )
            manifest = read_json(read_reference(root, ref))
            validation = read_json(
                read_reference(root, ArtifactReference(**manifest["validation"]))
            )
            score = validation["metrics"]["val_f1_macro"]
            require(
                type(score) in (int, float) and math.isfinite(score),
                "invalid stopping metric",
            )
            metrics.append(float(score))
            histories.append(
                {
                    "round": r,
                    "loss_aggregated": validation["loss"],
                    **validation["metrics"],
                }
            )
            models.append(evidence.resulting_model)
            completed.append(
                CompletedRound(r, ref, snapshot.registry.ids, evidence.resulting_model)
            )
        best_score, best_round, no_improve, trigger = float("-inf"), None, 0, None
        for r, score in enumerate(metrics, 1):
            # Exact V7Strategy semantics: strict > best + 1e-12; count bad rounds
            # from Round 1, gate stopping by minimum_cycles, stop at first trigger.
            if score > best_score + 1e-12:
                best_score, best_round, no_improve = score, r, 0
            else:
                no_improve += 1
            if r >= stopping["minimum_cycles"] and no_improve >= stopping["patience"]:
                trigger = r
                break
        require(
            trigger is None or trigger == len(refs),
            "training continued past the first V7 stopping trigger",
        )
        selected = selection_ref = None
        if reason in (TrainingStatus.SUCCESS_FULL, TrainingStatus.SUCCESS_EARLY_STOP):
            require(
                refs and state["active_round"] is None and state["error_type"] is None,
                "successful terminal state is incomplete",
            )
            result_ref = ArtifactReference(**terminal["result_reference"])
            require(result_ref.path == "run_result.json", "incorrect result role")
            result = read_json(read_reference(root, result_ref))
            require(
                result["identity"] == document(snapshot.identity)
                and result["training_status"] == reason.value
                and result["completion_kind"]
                == "offline_training_only_not_blockchain_closure"
                and result["capture_evidence"] is True
                and result["completed_rounds"] == len(refs)
                and result["round_manifests"] == document(refs)
                and result["round_model_sha256"] == [m.sha256 for m in models]
                and result["best_round"] == best_round
                and result["stopped_early"] is (trigger is not None)
                and result["final_test_accessed"] is False
                and result["blockchain_execution"] is False
                and result["not_a_settlement_approval"] is True,
                "training summary does not match verified history",
            )
            require(
                (reason is TrainingStatus.SUCCESS_FULL and len(refs) == maximum)
                or (
                    reason is TrainingStatus.SUCCESS_EARLY_STOP
                    and len(refs) < maximum
                    and trigger == len(refs)
                ),
                "invalid V7 termination decision",
            )
            selected = ArtifactReference(**result["selected_model"])
            final = ArtifactReference(**result["final_model"])
            selection_ref = ArtifactReference(**result["history"])
            require(
                selected.path == "selected_model.json"
                and final.path == "final_model.json"
                and selection_ref.path == "history.json",
                "incorrect checkpoint artifact role",
            )
            require(
                read_reference(root, selected)
                == read_reference(root, models[best_round - 1])
                and read_reference(root, final) == read_reference(root, models[-1]),
                "selected or final checkpoint mismatch",
            )
            require(
                read_json(read_reference(root, selection_ref)) == histories,
                "selection history differs from central validation",
            )
        else:
            require(
                terminal["result_reference"] is None
                and state["error_type"] is not None,
                "failure/interruption lacks terminal failure evidence",
            )
            if state["active_round"] is not None:
                integer(state["active_round"], "active round", 1)
                require(
                    len(refs) <= state["active_round"] <= len(refs) + 1,
                    "failure active round is inconsistent",
                )
        return VerifiedTermination(
            snapshot.identity,
            snapshot.policy_sha256,
            snapshot.registry_sha256,
            snapshot.run_reference,
            configuration_ref,
            self.adapter_id,
            self.completion_version,
            maximum,
            tuple(completed),
            reason,
            terminal_reference,
            configuration_ref if reason is TrainingStatus.SUCCESS_EARLY_STOP else None,
            selected,
            best_round if selected else None,
            selection_ref,
            (
                "all committed rounds and exact aggregation verified",
                "model-chain continuity verified",
                "saved validation predictions and historical V7 metrics verified",
                "V7 strict improvement > best + 1e-12; patience and minimum_cycles replayed",
                "checkpoint selection verified"
                if selected
                else "checkpoint selection unavailable after failure",
            ),
            reason.value if selected else f"{reason.value}: {state['error_type']}",
        )

    def _policy(self):
        from ..policy import load_policy, validate_policy

        policy = self.policy or load_policy(
            Path(__file__).resolve().parents[3] / "reward_configs/adaptive_v1.json"
        )
        validate_policy(policy)
        return policy

    def verify_round(self, request: RoundRequest) -> VerifiedRound:
        from ..evidence import (
            document,
            read_json,
            read_reference,
            validate_round_evidence,
        )

        policy = self._policy()
        require(request.adapter_id == self.adapter_id, "wrong adapter")
        require(
            request.registry == participant_registry(request.identity, self.registry),
            "V7 requires its original three agency slots",
        )
        require(
            request.policy == FrameworkPolicy(precision=policy.precision),
            "V7 policy mapping mismatch",
        )
        evidence = validate_round_evidence(
            self.evidence_root,
            request.round_id,
            identity=request.identity,
            expected_run_manifest_sha256=request.run_reference.sha256,
            expected_round_manifest_sha256=request.evidence_reference.sha256,
        )
        require(
            evidence.completion_reference == request.evidence_reference,
            "wrong round evidence reference",
        )
        header = read_json(read_reference(self.evidence_root, request.run_reference))
        registry_ref = ArtifactReference(**header["references"]["registry.json"])
        require(
            read_json(read_reference(self.evidence_root, registry_ref))
            == document(self.registry),
            "registry differs from pinned V7 evidence",
        )
        policy_ref = ArtifactReference(**header["references"]["configuration.json"])
        require(
            read_json(read_reference(self.evidence_root, policy_ref))["reward_policy"]
            == document(policy),
            "policy differs from pinned V7 evidence",
        )
        decisions = _participation_decisions(request.identity, self.registry, evidence)
        return VerifiedRound(
            request, evidence.completion_reference, policy_ref, decisions
        )

    def reconstruct_round(
        self, request: RoundRequest, limits: ExactLimits
    ) -> tuple[CoalitionArtifact, ...]:
        from ..coalitions import CoalitionStatus, reconstruct_coalitions

        groups = enumerate_coalitions(request.registry.ids, limits)
        require(request.round_id >= 2, "Round 1 attribution is not applicable")
        self.verify_round(request)
        result = reconstruct_coalitions(
            evidence_root=self.evidence_root,
            identity=request.identity,
            registry=self.registry,
            round_id=request.round_id,
            expected_run_manifest_sha256=request.run_reference.sha256,
            expected_round_manifest_sha256=request.evidence_reference.sha256,
            policy=self._policy(),
        )
        require(
            result.status is CoalitionStatus.VERIFIED,
            result.failure_reason or "V7 reconstruction held",
        )
        models = {tuple(sorted(m.agency_ids)): m for m in result.models}
        return tuple(
            CoalitionArtifact(
                group,
                "v7_xgboost_json_3.1.3",
                models[group].model,
                models[group].model_sha256,
            )
            for group in groups
        )

    def evaluate_round(
        self, request: RoundRequest, spec: EvaluationSpec, limits: ExactLimits
    ) -> UtilitySet:
        from ..coalitions import reconstruct_coalitions
        from ..evaluation import EvaluationStatus, evaluate_coalitions

        require(
            spec == EvaluationSpec("macro_f1", (0, 1, 2)),
            "V7 supports only its frozen three-class Macro-F1 spec",
        )
        require(request.round_id >= 2, "Round 1 attribution is not applicable")
        groups = enumerate_coalitions(request.registry.ids, limits)
        verified = self.verify_round(request)
        coalitions = reconstruct_coalitions(
            evidence_root=self.evidence_root,
            identity=request.identity,
            registry=self.registry,
            round_id=request.round_id,
            expected_run_manifest_sha256=request.run_reference.sha256,
            expected_round_manifest_sha256=request.evidence_reference.sha256,
            policy=self._policy(),
        )
        result = evaluate_coalitions(
            coalitions=coalitions,
            evidence_root=self.evidence_root,
            bundle_root=self.bundle_root,
            registry=self.registry,
            policy=self._policy(),
        )
        require(
            result.status is EvaluationStatus.COMPLETE,
            result.hold_reason or "V7 evaluation held",
        )
        by_members = {tuple(sorted(s.agency_ids)): s for s in result.scores}
        scores = tuple(
            UtilityScore(
                group,
                ArtifactReference(
                    "coalition_models/" + by_members[group].model_sha256 + ".json",
                    by_members[group].model_sha256,
                ),
                by_members[group].macro_f1,
                by_members[group].utility,
                by_members[group].confusion_counts,
            )
            for group in groups
        )
        return UtilitySet(
            verified,
            spec,
            result.validation_reference,
            result.preprocessing_reference,
            result.validation_samples_sha256,
            scores,
            limits,
        )

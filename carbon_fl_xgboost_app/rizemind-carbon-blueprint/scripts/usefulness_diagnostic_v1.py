"""Fixed-history update-strength diagnostics, never training or payable rewards.

No-op means omitting the target's trees, not submitting an invalid empty model.
Intermediate strengths scale only new leaf outputs. This is NOT fewer epochs.
"""

import argparse
import csv
import json
import statistics
from fractions import Fraction
from pathlib import Path

import xgboost as xgb

from scripts import reward_workflow_v1 as wf
from src.rewards.allocation import allocate_adaptive, shapley_result_sha256
from src.rewards.budget import canonical_hash
from src.rewards.coalitions import AGENCIES, COALITIONS, build_coalition_model
from src.rewards.evaluation import _validation_matrix, decode_probabilities
from src.rewards.evidence import json_bytes, read_json, read_reference
from src.rewards.framework import (
    FrameworkPolicy,
    Participant,
    ParticipantRegistry,
    Participation,
    RoundRequest,
    UtilityScore,
    UtilitySet,
    VerifiedRound,
)
from src.rewards.metrics import EvaluationSpec, confusion_and_macro_f1
from src.rewards.schema import (
    ArtifactReference,
    CalculationScope,
    IdentityEvidenceKind,
    RunIdentity,
    require,
)
from src.rewards.shapley import calculate_shapley, utility_set_sha256

VERSION = "V7_FIXED_HISTORY_USEFULNESS_V1"
STRENGTHS = (Fraction(1), Fraction(1, 2), Fraction(1, 4), Fraction(0))
SEEDS = (42, 123, 777, 1001)


def scaled_update(raw, strength):
    require(type(strength) is Fraction and 0 < strength <= 1, "invalid strength")
    if strength == 1:
        return raw
    model = read_json(raw)
    trees = model["learner"]["gradient_booster"]["model"]["trees"]
    for tree in trees:
        for i, child in enumerate(tree["left_children"]):
            if child == -1:
                tree["split_conditions"][i] *= float(strength)
                tree["base_weights"][i] *= float(strength)
    return json_bytes(model)


def counterfactual_models(start, updates, target, strength):
    require(target in AGENCIES and strength in STRENGTHS, "invalid intervention")
    supplied = tuple(
        (p, scaled_update(raw, strength) if p == target and strength else raw)
        for p, raw in updates
    )
    return tuple(
        build_coalition_model(
            start,
            supplied,
            tuple(p for p in group if not (p == target and strength == 0)),
        ).model
        for group in COALITIONS
    )


def diagnostic_game(seed, round_id, target, strength, metrics, provenance):
    """Real prediction counts in a distinct hypothetical, non-ledger context."""
    identity = RunIdentity(
        VERSION,
        f"{target}_s{seed}_strength_{strength.numerator}_{strength.denominator}",
        "adaptive_v1",
        CalculationScope.SIMULATION,
        seed,
    )
    ref = ArtifactReference("diagnostic_source.json", canonical_hash(provenance))
    registry = ParticipantRegistry(
        identity,
        VERSION,
        tuple(Participant(p, "diagnostic:" + p, p, i) for i, p in enumerate(AGENCIES)),
    )
    request = RoundRequest(
        identity, round_id, registry, FrameworkPolicy(), VERSION, ref, ref
    )
    decisions = tuple(
        Participation(
            identity,
            round_id,
            VERSION,
            p,
            "diagnostic:" + p,
            IdentityEvidenceKind.SIMULATED,
            ref,
            ref,
            True,
            True,
        )
        for p in registry.ids
    )
    evidence = VerifiedRound(request, ref, ref, decisions)
    by_group = {
        tuple(sorted(group)): metric
        for group, metric in zip(COALITIONS, metrics, strict=True)
    }
    baseline = metrics[0][0]
    scores = tuple(
        UtilityScore(
            g,
            ArtifactReference("models/" + m[2] + ".json", m[2]),
            m[0],
            m[0] - baseline,
            m[1],
        )
        for g, m in sorted(by_group.items(), key=lambda item: (len(item[0]), item[0]))
    )
    game = UtilitySet(
        evidence,
        EvaluationSpec("macro_f1", (0, 1, 2)),
        ref,
        ref,
        canonical_hash(provenance),
        scores,
    )
    shapley = calculate_shapley(
        game, expected_request=request, expected_utility_sha256=utility_set_sha256(game)
    )
    require(shapley.efficiency_verified, "Shapley efficiency failed")
    allocation = allocate_adaptive(
        shapley,
        expected_request=request,
        expected_attribution_sha256=shapley_result_sha256(shapley),
        budget_units=10000,
    )
    require(
        allocation.reconciled and allocation.status == "finalized_unpaid",
        "allocation failed",
    )
    require(
        sum(p.total_units for p in allocation.payments) + allocation.retained_units
        == 10000,
        "hypothetical budget mismatch",
    )
    return game, shapley, allocation


def save_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_observation_json(output, name, value):
    """Observed summary statistics may be finite floats; exact rewards stay ints."""
    from src.rewards.evidence import _write_new

    return _write_new(output, name, json_bytes(value))


def execute(output):
    require(not output.exists(), "output already exists")
    output.mkdir(parents=True)
    original = wf.PROJECT / "reward_validation/v7_100_reward_units_20261117_01"
    rows, coalition_rows, source_refs, game_count = [], [], [], 0
    for seed in SEEDS:
        source = original / f"seed{seed}_verified_units.json"
        summary = read_json(source.read_bytes())
        require(
            summary["status"] == "verified_nonpayable_reward_units", "ineligible source"
        )
        manifest_raw = wf.pinned(summary["result_manifest_reference"])
        seal = read_json(manifest_raw)
        require(
            canonical_hash(seal["payload"]) == seal["canonical_sha256"],
            "invalid result seal",
        )
        reward_root = Path(summary["result_manifest_reference"]["path"]).parent
        # Verify every sealed source reward artifact, without opening SQLite writable.
        before = {}
        for relative, expected in seal["payload"]["files"].items():
            actual = wf.digest(wf.native_path(reward_root / relative).read_bytes())
            require(actual == expected, "stale source result: " + relative)
            before[str(reward_root / relative)] = expected
        utility = read_json((reward_root / "round_000002_utilities.json").read_bytes())
        capture = Path(
            utility["evidence"]["request"]["budget_binding"]["evidence_root"]
        )
        header = read_json(
            read_reference(
                capture,
                ArtifactReference(**utility["evidence"]["request"]["run_reference"]),
            )
        )
        refs = header["references"]
        config = read_json(
            read_reference(capture, ArtifactReference(**refs["configuration.json"]))
        )
        require(
            config["local-boosting-rounds"] == 1,
            "inspect changed local training before use",
        )
        inputs = read_json(
            read_reference(capture, ArtifactReference(**refs["input_references.json"]))
        )
        # Bundle is found from the existing source configuration, never by dataset search.
        candidates = list(original.glob(f"seed{seed}_reward_units_v*.json"))
        configs = [read_json(p.read_bytes()) for p in candidates]
        configs = [c for c in configs if Path(c["output"]) == reward_root]
        require(len(configs) == 1, "ambiguous source configuration")
        matrix, truth, _, sample_hash = _validation_matrix(
            Path(configs[0]["bundle_root"]), inputs
        )
        source_refs.append(
            dict(
                seed=seed,
                summary=wf.reference(source),
                result=summary["result_manifest_reference"],
                local_boosting_rounds=1,
                rounds=summary["rounds"],
            )
        )
        totals = {
            (target, strength, p): [0, 0, Fraction(), 0, 0]
            for target in AGENCIES
            for strength in STRENGTHS
            for p in AGENCIES
        }
        cache = {}
        for round_id in range(2, summary["rounds"] + 1):
            stored = read_json(
                (reward_root / f"round_{round_id:06d}_utilities.json").read_bytes()
            )
            rref = ArtifactReference(
                **stored["evidence"]["request"]["evidence_reference"]
            )
            manifest = read_json(read_reference(capture, rref))
            start = read_reference(
                capture, ArtifactReference(**manifest["starting_model"])
            )
            updates = tuple(
                (
                    u["agency_id"],
                    read_reference(capture, ArtifactReference(**u["update_model"])),
                )
                for u in manifest["updates"]
            )
            reference_scores = {tuple(s["members"]): s for s in stored["scores"]}
            original_allocation = read_json(
                (reward_root / f"round_{round_id:06d}_allocation.json").read_bytes()
            )
            for target in AGENCIES:
                for strength in STRENGTHS:
                    models = counterfactual_models(start, updates, target, strength)
                    if strength == 0:
                        lookup = dict(zip(COALITIONS, models, strict=True))
                        require(
                            all(
                                raw == lookup[tuple(p for p in group if p != target)]
                                for group, raw in lookup.items()
                            ),
                            "no-op model identity failed",
                        )
                    metrics = []
                    for group, raw in zip(COALITIONS, models, strict=True):
                        digest = wf.digest(raw)
                        if digest not in cache:
                            booster = xgb.Booster(params={"nthread": 1})
                            booster.load_model(bytearray(raw))
                            _, predicted = decode_probabilities(
                                booster.predict(matrix), len(truth)
                            )
                            counts, metric = confusion_and_macro_f1(
                                truth, predicted, EvaluationSpec("macro_f1", (0, 1, 2))
                            )
                            cache[digest] = (metric, counts, digest)
                        metrics.append(cache[digest])
                        if strength == 1:
                            expected = reference_scores[tuple(sorted(group))]
                            require(
                                expected["model_reference"]["sha256"] == digest
                                and Fraction(**expected["metric"]) == metrics[-1][0],
                                "control parity failed",
                            )
                    provenance = dict(
                        source=summary["result_manifest_reference"],
                        round_reference=dict(path=rref.path, sha256=rref.sha256),
                        target=target,
                        strength=str(strength),
                        sample_hash=sample_hash,
                        interpretation="fixed-history counterfactual; no real allocation or training",
                    )
                    game, attribution, allocation = diagnostic_game(
                        seed, round_id, target, strength, metrics, provenance
                    )
                    for group, metric in zip(COALITIONS, metrics, strict=True):
                        coalition_rows.append(
                            dict(
                                seed=seed,
                                round=round_id,
                                target=target,
                                strength=str(strength),
                                members="+".join(group) or "empty",
                                model_sha256=metric[2],
                                macro_f1_exact=str(metric[0]),
                                utility_exact=str(metric[0] - metrics[0][0]),
                                confusion_counts=json.dumps(metric[1]),
                                source_run=summary["identity"]["run_id"],
                                round_manifest_sha256=rref.sha256,
                            )
                        )
                    if strength == 1:
                        expected_payments = {
                            p["participant_id"]: p
                            for p in original_allocation["payments"]
                        }
                        require(
                            all(
                                p.basic_units
                                == expected_payments[p.participant_id]["basic_units"]
                                and p.bonus_units
                                == expected_payments[p.participant_id]["bonus_units"]
                                and p.signed_value
                                == Fraction(
                                    **expected_payments[p.participant_id][
                                        "signed_value"
                                    ]
                                )
                                for p in allocation.payments
                            ),
                            "full-strength original reward parity failed",
                        )
                    if strength == 0:
                        require(
                            next(
                                c.signed_value
                                for c in attribution.contributions
                                if c.participant_id == target
                            )
                            == 0,
                            "no-op contribution nonzero",
                        )
                    for payment in allocation.payments:
                        if strength == 0 and payment.participant_id == target:
                            require(payment.bonus_units == 0, "no-op bonus nonzero")
                        value = totals[target, strength, payment.participant_id]
                        value[0] += payment.basic_units
                        value[1] += payment.bonus_units
                        value[2] += payment.signed_value
                        value[3] += payment.signed_value > 0
                        value[4] += payment.signed_value < 0
                        rows.append(
                            dict(
                                seed=seed,
                                round=round_id,
                                target=target,
                                strength=str(strength),
                                agency=payment.participant_id,
                                signed_exact=str(payment.signed_value),
                                basic_units=payment.basic_units,
                                bonus_units=payment.bonus_units,
                                total_units=payment.total_units,
                                retained_units=allocation.retained_units,
                                efficiency=True,
                                utility_hash=utility_set_sha256(game),
                                allocation_hash=allocation.allocation_id,
                            )
                        )
                    game_count += 1
            print(
                json.dumps(
                    dict(
                        seed=seed, completed_round=round_id, diagnostic_games=game_count
                    )
                ),
                flush=True,
            )
        require(
            all(
                wf.digest(wf.native_path(Path(p)).read_bytes()) == h
                for p, h in before.items()
            ),
            "source changed",
        )
    save_csv(output / "ROUND_DIAGNOSTICS.csv", rows)
    save_csv(output / "COALITION_METRICS.csv", coalition_rows)
    means = []
    for target in AGENCIES:
        for strength in STRENGTHS:
            selected = [
                r
                for r in rows
                if r["target"] == target
                and r["strength"] == str(strength)
                and r["agency"] == target
            ]
            per_seed = []
            for seed in SEEDS:
                group = [r for r in selected if r["seed"] == seed]
                per_seed.append(
                    dict(
                        seed=seed,
                        rounds=len(group),
                        signed=float(
                            sum(
                                (Fraction(r["signed_exact"]) for r in group), Fraction()
                            )
                            / len(group)
                        ),
                        basic=sum(r["basic_units"] for r in group) / (100 * len(group)),
                        bonus=sum(r["bonus_units"] for r in group) / (100 * len(group)),
                        total=sum(r["total_units"] for r in group) / (100 * len(group)),
                    )
                )
            means.append(
                dict(
                    target=target,
                    strength=str(strength),
                    n=len(SEEDS),
                    per_seed=per_seed,
                    **{
                        metric: dict(
                            mean=statistics.mean(p[metric] for p in per_seed),
                            sample_sd=statistics.stdev(p[metric] for p in per_seed),
                        )
                        for metric in ("signed", "basic", "bonus", "total")
                    },
                )
            )
    result = dict(
        status="verified_fixed_history_diagnostics_only",
        seeds=SEEDS,
        sources=source_refs,
        diagnostic_games=game_count,
        coalition_slots=game_count * 8,
        participant_lines=len(rows),
        data_retained="100% all agencies; no training dataset was reduced",
        results=means,
        no_op_exact_zero_contribution_and_bonus=True,
        historical_result_bytes_unchanged=True,
        fresh_training_runs=0,
        ledgers_created=0,
        live_permissions_activated=0,
        limitations=[
            "Not full retrained trajectories",
            "Not reduced local boosting rounds: existing setting is one",
            "Intermediate strength does not guarantee monotonically decreasing validation usefulness",
            "Four eligible full-data source seeds; seed2026 excluded",
            "Round1 excluded because no attribution applies",
        ],
    )
    save_observation_json(output, "USEFULNESS_RESULTS.json", result)
    wf.seal(output)
    print(json.dumps(dict(status=result["status"], games=game_count)), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    execute(args.output.resolve())


if __name__ == "__main__":
    main()

"""Allowlisted Step 16 scenarios, no caller-owned mutation paths."""

from dataclasses import replace
from fractions import Fraction as F

from .comparison_policies import POLICY_IDS, project_policy
from .framework import ExactLimits
from .manipulation import (
    ManipulationReport,
    WorkflowObservation,
    calculate_game,
    compare_attack,
    initial_game_allocation,
    probe_ledger_replay,
    probe_participation,
    rounding_sensitivity,
    sybil_experiment,
    validation_overfitting,
    wallet_boundary,
)
from .manipulation_scenarios import additive_game, synthetic_utilities
from .schema import integer, require

ECONOMIC = (
    "sybil",
    "nonproductive",
    "tiny-positive",
    "collusion",
    "validation",
    "rounding",
)
WORKFLOW = ("duplicate", "missing", "accumulation", "wallet-boundary")


def run_scenarios(scenario="all", participants=3, seed=42):
    integer(participants, "participants", 1)
    integer(seed, "seed")
    require(
        scenario in ("all", "economic", "workflow") + ECONOMIC + WORKFLOW,
        "unsupported synthetic scenario",
    )
    limits = ExactLimits()
    require(
        participants <= limits.max_participants
        and participants < limits.max_coalitions.bit_length(),
        "exact resource limit exceeded",
    )
    ids = tuple(f"participant/{i:03d}" for i in range(participants))
    from .framework import enumerate_coalitions

    enumerate_coalitions(ids, limits)
    # Reference ratios for three participants; equally small honest effects for
    # any other count. No agency names or numeric FL partitions are assumed.
    weights = tuple((p, F(8 if i == 0 else 1, 100)) for i, p in enumerate(ids))
    base = additive_game(weights, scenario_id="cli_reference", limits=limits)
    selected = (
        ECONOMIC + WORKFLOW
        if scenario == "all"
        else ECONOMIC
        if scenario == "economic"
        else WORKFLOW
        if scenario == "workflow"
        else (scenario,)
    )
    economic, workflow, sensitivity, stress = [], [], [], []
    for name in selected:
        if name == "sybil":
            result = sybil_experiment(base, ids[0], ("alias/001", "alias/002"))
            (economic if hasattr(result, "effects") else workflow).append(result)
        elif name == "nonproductive":
            for value in (F(), F(-1, 100)):
                modified = additive_game(
                    tuple(
                        (p, value if i == len(ids) - 1 else w)
                        for i, (p, w) in enumerate(weights)
                    ),
                    scenario_id="nonproductive",
                )
                economic.append(
                    compare_attack(
                        "nonproductive", base, modified, (ids[-1],), (ids[-1],)
                    )
                )
        elif name == "tiny-positive":
            tiny = additive_game(
                tuple((p, w / 1000) for p, w in weights), scenario_id="tiny_scaled"
            )
            economic.append(
                compare_attack("scale_invariance", base, tiny, (ids[0],), (ids[0],))
            )
            zero = additive_game(tuple((p, F()) for p in ids), scenario_id="zero")
            one = additive_game(
                tuple((p, F(1, 10**30) if i == 0 else F()) for i, p in enumerate(ids)),
                scenario_id="one_tiny",
            )
            economic.append(
                compare_attack(
                    "zero_to_tiny_discontinuity", zero, one, (ids[0],), (ids[0],)
                )
            )
        elif name == "collusion":
            if participants < 2:
                workflow.append(
                    WorkflowObservation(
                        "collusion",
                        "unsupported_assumption",
                        "participant",
                        "Coordinate with another participant.",
                        "not_applicable",
                        (base.content_sha256,),
                        (
                            "One participant cannot form a multi-participant coordinating group.",
                        ),
                        "This is a scenario applicability limit, not proof of collusion resistance.",
                    )
                )
                continue
            group = ids[:2]
            for interaction in (F(1, 100), F(-1, 100)):
                modified = additive_game(
                    weights,
                    scenario_id="interaction",
                    interactions=((group, interaction),),
                )
                economic.append(
                    compare_attack("interaction", base, modified, group, group)
                )
        elif name == "validation":
            stress.append(validation_overfitting(seed=seed))
        elif name == "rounding":
            allocation = calculate_game(base)
            sensitivity.extend(
                rounding_sensitivity(project_policy(allocation, p)) for p in POLICY_IDS
            )
        elif name in ("duplicate", "missing"):
            utilities = synthetic_utilities(base)
            evidence = utilities.evidence
            entries = evidence.participation
            modified = entries + (entries[0],) if name == "duplicate" else entries[:-1]
            workflow.append(probe_participation(evidence.request.registry, 2, modified))
            if name == "duplicate":
                workflow.append(
                    probe_participation(
                        evidence.request.registry,
                        2,
                        entries + (replace(entries[0], basic_eligible=False),),
                    )
                )
        elif name == "accumulation":
            workflow.append(
                probe_ledger_replay(
                    (initial_game_allocation(base), calculate_game(base)),
                    conflicting=calculate_game(base, budget_units=9999),
                )
            )
        elif name == "wallet-boundary":
            workflow.append(wallet_boundary())
    return ManipulationReport(
        base.content_sha256,
        tuple(economic),
        tuple(workflow),
        tuple(sensitivity),
        tuple(stress),
    )

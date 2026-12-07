"""Describe frozen research seeds without running them."""

from .schema import require


def prepare_seed_plan(execution, *, validated_seeds=()):
    seeds = execution.get("seeds")
    require(
        type(seeds) is list
        and bool(seeds)
        and all(type(seed) is int for seed in seeds)
        and len(set(seeds)) == len(seeds),
        "missing or invalid frozen seed list",
    )
    require(
        type(validated_seeds) is tuple and set(validated_seeds).issubset(seeds),
        "validated seeds must belong to frozen study",
    )
    return {
        "schema_version": "reward_reproducibility_plan_v1",
        "frozen_seeds": tuple(seeds),
        "validated_seeds": validated_seeds,
        "pending_seeds": tuple(seed for seed in seeds if seed not in validated_seeds),
        "execution_enabled": False,
        "requires_explicit_approval": True,
        "nonpayable": True,
        "aggregate_requirements": (
            "valid seed count and missing seeds",
            "mean, standard deviation, minimum, maximum",
            "per-round and per-run budget-normalized results",
            "inequality, alignment, stability",
            "retained budgets and negative contribution prevalence",
        ),
    }

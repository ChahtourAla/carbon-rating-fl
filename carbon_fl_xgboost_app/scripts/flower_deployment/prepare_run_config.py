"""Resolve a Flower parity run from frozen, validation-selected research settings."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import tomli_w


def prepare(seed: int, scenario: str, bundle: Path, policy_path: Path, execution_path: Path,
            output: Path, diagnostic_frozen: Path | None = None, smoke_rounds: int = 0) -> None:
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    execution = json.loads(execution_path.read_text(encoding="utf-8"))
    if policy.get("seed") != seed or policy.get("strategy") != "fedxgb_bagging":
        raise ValueError("Selected policy does not match seed or FedXgbBagging")
    frozen_path = Path(policy["selected_candidate"]["frozen_artifact"])
    raw = frozen_path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != policy["selected_frozen_artifact_sha256"]:
        raise ValueError("Selected policy frozen-artifact hash mismatch")
    frozen = json.loads(raw)
    resolved = frozen["trial_config"]["run_config"]
    if int(resolved["seed"]) != seed:
        raise ValueError("Frozen seed mismatch")
    if scenario == "A":
        params = resolved["params"]
        cycles, local = resolved["comparison-cycles"], resolved["local-boosting-rounds"]
        patience = execution["federated"]["early_stopping_patience"]
        minimum = execution["federated"]["early_stopping_minimum_cycles"]
        weights = resolved.get("training-class-weights")
        order = "0,1,2"
    else:
        if diagnostic_frozen is None:
            raise ValueError("Scenario B equal reliability requires its diagnostic frozen.json")
        diagnostic = json.loads(diagnostic_frozen.read_text(encoding="utf-8"))
        if diagnostic.get("seed") != seed or diagnostic.get("experiment", {}).get("id") != "cadt_equal":
            raise ValueError("Diagnostic is not equal-reliability for the requested seed")
        selected = diagnostic["policy"]
        params = dict(selected["parameters"], seed=seed)
        cycles, local = selected["cycles"], selected["local_rounds"]
        patience, minimum = selected["patience"], selected["minimum_cycles"]
        weights, order = None, "1,0,2"
    if smoke_rounds:
        if smoke_rounds < 1:
            raise ValueError("smoke-rounds must be positive")
        cycles = smoke_rounds
    config = {"scenario": "fully_federated_human_only" if scenario == "A" else "cadt_augmented_federated",
              "scenario-a-artifact-root" if scenario == "A" else "scenario-b-artifact-root": str(bundle.resolve()),
              "emulation-parity": True, "parity-partition-order": order,
              "parity-params-json": json.dumps(params, sort_keys=True, separators=(",", ":")),
              "num-server-rounds": int(cycles), "strategy-comparison-cycles": int(cycles),
              "partition-seed": seed, "local-epochs": int(local),
              "early-stop-enabled": True, "early-stop-metric": "val_f1_macro",
              "early-stop-min-delta": 1e-12, "early-stop-patience": int(patience),
              "early-stop-min-rounds": int(minimum), "class-weight-enabled": weights is not None}
    if weights is not None:
        config.update({f"class-weight-{i}": float(weights[str(i)]) for i in range(3)})
    with output.open("xb") as handle:
        handle.write(tomli_w.dumps(config).encode("utf-8"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--scenario", choices=["A", "B"], required=True)
    for option in ("bundle", "policy", "execution", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    parser.add_argument("--diagnostic-frozen", type=Path)
    parser.add_argument("--smoke-rounds", type=int, default=0)
    args = parser.parse_args()
    prepare(args.seed, args.scenario, args.bundle, args.policy, args.execution, args.output,
            args.diagnostic_frozen, args.smoke_rounds)


if __name__ == "__main__":
    main()

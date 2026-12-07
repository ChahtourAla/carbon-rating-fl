"""CLI for the single selected V7 experiment and its blockchain comparison."""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import time
from pathlib import Path

from src.v7_bundle import (
    AGENCIES,
    METHOD,
    SEEDS,
    Bundle,
    human_only,
    read,
    sha,
    verify,
    write,
)

ROOT = Path(__file__).resolve().parents[1]
APP = ROOT.parent
DATA_ROOT = APP.parent
SOURCE = APP / "artifacts/experiments_v7/complete_v7_20260925_215345"


def versions():
    names = (
        "xgboost",
        "numpy",
        "pandas",
        "scikit-learn",
        "flwr",
        "rizemind",
        "web3",
        "joblib",
    )
    return {
        "python": sys.version,
        "platform": platform.platform(),
        **{name: importlib.metadata.version(name) for name in names},
    }


def source_hashes():
    return {path.name: sha(path) for path in sorted((ROOT / "src").glob("*.py"))}


def check_model_reproduction(bundle_root, model_directory, expected):
    import numpy as np
    import xgboost as xgb

    bundle = Bundle(bundle_root, expected)
    model_directory = Path(model_directory)
    frozen = read(model_directory / "frozen_configuration.json")
    actual = xgb.Booster()
    actual.load_model(model_directory / "candidate_model.json")
    original = xgb.Booster()
    original.load_model(bundle.root / "source_model.json")
    validation = bundle.validation()
    result = {
        "original_v7_probabilities_exact": bool(
            np.array_equal(actual.predict(validation), original.predict(validation))
        ),
        "original_v7_best_round_equal": frozen["best_round"]
        == read(bundle.root / "source_selected.json")["best_round"],
        "original_v7_model_hash_equal": sha(model_directory / "candidate_model.json")
        == sha(bundle.root / "source_model.json"),
    }
    write(model_directory / "reproduction.json", result)
    if (
        not result["original_v7_probabilities_exact"]
        or not result["original_v7_best_round_equal"]
    ):
        raise ValueError(
            "Blockchain training differs from frozen V7; results preserved but excluded as incomplete"
        )


def resume_state(directory, job, skip_incomplete=False):
    """Never replay a partially submitted job, even if the process died pre-receipt."""
    directory = Path(directory)
    if (directory / "completed.json").exists():
        completed = read(directory / "completed.json")
        if any(
            completed.get(key) != job[key]
            for key in ("network", "seed", "repeat", "run_id")
        ):
            raise ValueError("Completed run identity changed")
        frozen = read(directory / "model/frozen_configuration.json")
        if sha(directory / "model/candidate_model.json") != frozen["model_sha256"]:
            raise ValueError("Completed model hash changed")
        return "skip"
    if directory.exists():
        if skip_incomplete and (directory / "reconciled.json").exists():
            return "skip"
        raise ValueError(
            f"Partial run {job['run_id']}: reconcile first; use a fresh attempt rather than replaying training"
        )
    return "new"


def prepare(destination):
    """Pin frozen source artifacts and copy portable development-only bundles."""
    import pandas as pd

    destination = Path(destination)
    if destination.exists():
        raise FileExistsError("Refusing to overwrite prepared inputs")
    execution = read(DATA_ROOT / "configs/experiment_execution_v7.json")
    registry_path = DATA_ROOT / execution["split_registry"]
    registry = pd.read_csv(registry_path)
    destination.mkdir(parents=True)
    for seed in SEEDS:
        bundle = SOURCE / f"bundles/cadt/{METHOD}/seed_{seed}"
        selected = SOURCE / f"selection/cadt/{METHOD}/seed_{seed}"
        resolved = read(selected / "selected_configuration.json")["resolved_run_config"]
        frozen = read(selected / "frozen/frozen_configuration.json")
        if resolved != frozen["trial_config"]["run_config"] or resolved["seed"] != seed:
            raise ValueError("Selected/frozen configuration mismatch")
        if (
            resolved["federated-strategy"] != "fedxgb_bagging"
            or resolved["budget"]["client_count"] != 3
        ):
            raise ValueError("Unexpected selected V7 strategy/client arrangement")
        if sha(selected / "candidate_model.json") != frozen["model_sha256"]:
            raise ValueError("Original frozen model hash mismatch")
        snapshot = read(bundle / "scenario_b_config_snapshot.json")
        preprocessor = (
            DATA_ROOT
            / execution["preprocessing_root"]
            / f"seed_{seed}/preprocessor.joblib"
        )
        if sha(preprocessor) != snapshot["preprocessor_sha256"]:
            raise ValueError("V7 preprocessor differs from bundle provenance")
        split = (
            registry.loc[registry.split_seed.eq(seed)]
            .set_index("project_group_id")["split"]
            .to_dict()
        )
        validation = pd.read_csv(
            bundle / "shared_human_validation.csv", low_memory=False
        )
        human_only(validation)
        if any(
            split.get(group) not in {"val", "validation"}
            for group in validation.project_group_id
        ):
            raise ValueError("Validation differs from frozen split registry")
        target = destination / f"seed_{seed}"
        target.mkdir()
        (target / "clients").mkdir()
        files = {
            "shared_human_validation.csv": bundle / "shared_human_validation.csv",
            "client_manifest.csv": bundle / "client_manifest.csv",
            "preprocessor.joblib": preprocessor,
            "feature_schema.json": DATA_ROOT / execution["feature_schema"],
            "execution.json": DATA_ROOT / "configs/experiment_execution_v7.json",
            "split_registry.csv": registry_path,
            "source_frozen.json": selected / "frozen/frozen_configuration.json",
            "source_selected.json": selected / "selected_configuration.json",
            "source_model.json": selected / "candidate_model.json",
            "source_history.json": selected / "validation_metrics_history.json",
            "cadt_policy.json": SOURCE
            / "frozen_policies/resolved_final_cadt_policy.json",
            "scenario_snapshot.json": bundle / "scenario_b_config_snapshot.json",
            "locked_test_reference.json": bundle / "locked_test_reference.json",
        }
        manifest_frame = pd.read_csv(bundle / "client_manifest.csv")
        cadt_ids = set()
        for partition, agency in enumerate(AGENCIES):
            name = f"clients/{partition}_{agency}_train.csv"
            frame = pd.read_csv(bundle / name, low_memory=False)
            human = frame.has_human_rating.eq(1)
            if not frame.split.eq("train").all() or any(
                split.get(group) != "train"
                for group in frame.loc[human, "project_group_id"]
            ):
                raise ValueError("Client contains held-out/non-training records")
            ids = set(frame.loc[~human, "project_group_id"])
            if ids & cadt_ids:
                raise ValueError("CADT records assigned to multiple clients")
            cadt_ids |= ids
            if len(frame) != int(
                manifest_frame.loc[
                    manifest_frame.partition_id.eq(partition), "sample_count"
                ].iloc[0]
            ):
                raise ValueError("V7 client count mismatch")
            files[name] = bundle / name
        for name, source in files.items():
            shutil.copy2(source, target / name)
        manifest = {
            "schema_version": 1,
            "method": METHOD,
            "seed": seed,
            "resolved_run_config": resolved,
            "source_run": str(SOURCE),
            "stopping": {
                "patience": execution["federated"]["early_stopping_patience"],
                "minimum_cycles": execution["federated"][
                    "early_stopping_minimum_cycles"
                ],
                "min_delta": 1e-12,
            },
            "files": {name: sha(target / name) for name in files},
            "hash_provenance": "Existing preprocessor/model hashes verified; other exported files pinned at preparation, not historical signed hashes",
            "prepared_versions": versions(),
            "final_evaluation_sources": {
                "human_projects_sha256": sha(DATA_ROOT / execution["human_projects"]),
                "dataset_manifest_sha256": sha(
                    DATA_ROOT / execution["dataset_manifest"]
                ),
            },
            "final_test_features_included": False,
        }
        write(target / "manifest.json", manifest)
        verify(target)
    write(
        destination / "input_lock.json",
        {str(seed): sha(destination / f"seed_{seed}/manifest.json") for seed in SEEDS},
    )
    print(f"Prepared five hash-locked V7 bundles: {destination}")


def equivalence(inputs, output, seeds):
    """Run real Flower clients + V7 strategy against the maintained serial runner."""
    import numpy as np
    import xgboost as xgb
    from flwr.common import (
        Code,
        FitRes,
        Status,
        ndarrays_to_parameters,
        parameters_to_ndarrays,
    )

    from src.client import FlowerClient
    from src.v7_runtime import V7Shapley, V7Strategy

    sys.path.insert(0, str(APP))
    from carbon_fl_xgboost.federated_execution_v2 import run_scenario_b_v2

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    summaries = []
    lock = read(Path(inputs) / "input_lock.json")
    for seed in seeds:
        root = Path(inputs).resolve() / f"seed_{seed}"
        bundle = Bundle(root, lock[str(seed)])
        destination = output / f"seed_{seed}"
        destination.mkdir()
        portable = destination / "reference_bundle"
        portable.mkdir()
        shutil.copytree(root / "clients", portable / "clients")
        for name in ("client_manifest.csv", "shared_human_validation.csv"):
            shutil.copy2(root / name, portable / name)
        snapshot = read(root / "scenario_snapshot.json")
        snapshot["preprocessor_path"] = str(root / "preprocessor.joblib")
        write(portable / "scenario_b_config_snapshot.json", snapshot)
        config = read(root / "execution.json")
        config["federated"]["parameters"] = {
            k: v for k, v in bundle.params.items() if k != "seed"
        }
        config["federated"]["comparison_cycles"] = bundle.config["comparison-cycles"]
        config["federated"]["local_boosting_rounds"] = bundle.config[
            "local-boosting-rounds"
        ]
        run_scenario_b_v2(
            DATA_ROOT,
            config,
            seed=seed,
            strategy="fedxgb_bagging",
            scenario_b_bundle=portable,
            output=destination / "reference",
        )
        run_config = {
            "v7-bundle-root": str(root),
            "v7-manifest-sha256": lock[str(seed)],
        }
        clients = [
            FlowerClient(partition_id=i, num_partitions=3, run_config=run_config)
            for i in range(3)
        ]
        stop = bundle.manifest["stopping"]
        strategy = V7Strategy(
            bundle=bundle,
            params=dict(bundle.params),
            dval=bundle.validation(),
            dtest=None,
            num_class=3,
            output_dir=destination / "flower",
            experiment_name="offline",
            run_name=str(seed),
            partition_type="agency",
            active_agencies=",".join(AGENCIES),
            agency_test_scope="all",
            agency_data_mode="v7",
            agency_nodes_per_agency=1,
            num_rounds=bundle.config["comparison-cycles"],
            local_epochs=bundle.config["local-boosting-rounds"],
            early_stop_enabled=True,
            early_stop_metric="val_f1_macro",
            early_stop_patience=stop["patience"],
            early_stop_min_delta=1e-12,
            early_stop_min_rounds=stop["minimum_cycles"],
            fraction_fit=1.0,
            fraction_evaluate=1.0,
            min_fit_clients=3,
            min_evaluate_clients=3,
            min_available_clients=3,
        )
        arrays = [np.array([], dtype=np.uint8)]
        from types import SimpleNamespace

        from rizemind.authentication.authenticated_client_properties import (
            AuthenticatedClientProperties,
        )
        from rizemind.strategies.contribution.sampling.all_sets import AllSets

        wrapper = V7Shapley(
            strategy,
            SimpleNamespace(current_round=lambda: cycle),
            shapley_sampling_strat=AllSets(),
        )
        proxies = []
        for i in range(3):
            proxy = SimpleNamespace(properties={})
            AuthenticatedClientProperties(
                trainer_address="0x" + f"{i + 1:040x}"
            ).tag_client(proxy)
            proxies.append(proxy)
        for cycle in range(1, bundle.config["comparison-cycles"] + 1):
            strategy.round_start = time.perf_counter()
            wrapper.last_round_parameters = ndarrays_to_parameters(arrays)
            results = []
            for client in reversed(
                clients
            ):  # deliberately simulate out-of-order arrival
                values, count, metrics = client.fit(arrays, {})
                results.append(
                    (
                        proxies[client.partition_id],
                        FitRes(
                            status=Status(Code.OK, ""),
                            parameters=ndarrays_to_parameters(values),
                            num_examples=count,
                            metrics=metrics,
                        ),
                    )
                )
            parameters, _ = wrapper.aggregate_fit(cycle, results, [])
            arrays = parameters_to_ndarrays(parameters)
            strategy.evaluate(cycle, parameters)
            if strategy.stopped_early:
                break
        strategy._write_outputs(strategy.global_model)
        reference = xgb.Booster()
        reference.load_model(destination / "reference/candidate_model.json")
        actual = xgb.Booster()
        actual.load_model(destination / "flower/candidate_model.json")
        original = xgb.Booster()
        original.load_model(root / "source_model.json")
        validation = bundle.validation()
        same = np.array_equal(reference.predict(validation), actual.predict(validation))
        reference_selected = read(destination / "reference/selected_configuration.json")
        selected_round_equal = reference_selected["best_round"] == strategy.best_round
        result = {
            "seed": seed,
            "probabilities_exact": same,
            "selected_round_equal": selected_round_equal,
            "model_hash_equal": sha(destination / "reference/candidate_model.json")
            == sha(destination / "flower/candidate_model.json"),
            "original_v7_probabilities_exact": np.array_equal(
                original.predict(validation), actual.predict(validation)
            ),
            "original_v7_model_hash_equal": sha(root / "source_model.json")
            == sha(destination / "flower/candidate_model.json"),
            "shapley_coalition_aggregation_included": True,
            "original_v7_best_round": read(root / "source_selected.json")["best_round"],
            "best_round": strategy.best_round,
            "completed_rounds": cycle,
            "versions": versions(),
            "final_test_accessed": False,
        }
        write(destination / "equivalence.json", result)
        summaries.append(result)
        if (
            not same
            or not selected_round_equal
            or not result["model_hash_equal"]
            or not result["original_v7_probabilities_exact"]
            or result["original_v7_best_round"] != strategy.best_round
        ):
            raise ValueError(f"V7 offline equivalence failed for seed {seed}")
    write(output / "equivalence.json", summaries)
    print(f"Offline equivalence passed for {len(summaries)} seeds: {output}")


def flower_environment():
    """Redirected Windows stdout otherwise defaults to a legacy code page."""
    return dict(
        os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1"
    )


def execution_paths(execution, bundle_root, directory, mount_root, port):
    if execution == "native":
        return {
            "v7-bundle-root": str(Path(bundle_root).resolve()),
            "v7-output-root": str(Path(directory).resolve()),
            "v7-rpc-url": f"http://127.0.0.1:{port}",
        }
    return {
        "v7-bundle-root": f"/app/v7-inputs/{Path(bundle_root).name}",
        "v7-output-root": "/app/comparison-output/"
        + Path(directory).relative_to(mount_root).as_posix(),
        "v7-rpc-url": f"http://host.docker.internal:{port}",
    }


def preflight(network, config_path, deployment=True, rpc_profile=None):
    from web3 import Web3

    from src.networks import connect, profile
    from src.runtime_config import build_server_account_bundle, load_runtime_toml_config

    config = rpc_profile or profile(network, config_path)
    w3 = connect(config)
    toml = load_runtime_toml_config()
    _, aggregator, trainers = build_server_account_bundle(toml, num_supernodes=3)
    accounts = [aggregator.address, *trainers]
    balances = {address: str(w3.eth.get_balance(address)) for address in accounts}
    result = {
        "network": network,
        "chain_id": config["chain_id"],
        "currency": config["currency"],
        "aggregator_address": aggregator.address,
        "trainer_addresses": trainers,
        "decimals": config["decimals"],
        "balances_base_units": balances,
        "allowlist_requirement": config.get("deployer_allowlist"),
    }
    if any(int(value) == 0 for value in balances.values()):
        raise ValueError(
            "Fund aggregator AND all three trainer addresses; use the addresses command"
        )
    if deployment:
        artifact = (
            ROOT
            / f"forge/broadcast/SwarmV1Factory.s.sol/{config['chain_id']}/run-latest.json"
        )
        data = read(artifact)
        addresses = [
            Web3.to_checksum_address(tx["contractAddress"])
            for tx in data["transactions"]
            if tx.get("contractName") == "SwarmV1Factory"
        ]
        if len(addresses) != 1 or not w3.eth.get_code(addresses[0]):
            raise ValueError("Factory deployment missing on selected chain")
        result["factory_address"] = addresses[0]
        result["factory_artifact_sha256"] = sha(artifact)
    if config.get("deployer_allowlist"):
        selector = Web3.keccak(text="readAllowList(address)")[:4]
        encoded = selector + bytes.fromhex(aggregator.address[2:].zfill(64))
        response = w3.eth.call(
            {"to": "0x0200000000000000000000000000000000000000", "data": encoded}
        )
        if len(response) != 32 or int.from_bytes(response, "big") == 0:
            raise ValueError(
                "RizeNet deployer allowlist not confirmed; enroll aggregator through the official portal"
            )
        result["deployer_allowlist_role"] = int.from_bytes(response, "big")
    print(json.dumps(result, indent=2))
    return result


def continuation_jobs(
    parent,
    output,
    inputs_hash,
    networks_hash,
    dependency_hash,
    execution,
    selected_networks=None,
):
    """Start remaining jobs afresh; never modify/replay an earlier run directory."""
    parent = Path(parent).resolve()
    previous = read(parent / "plan.json")
    if (
        previous["inputs_lock_sha256"] != inputs_hash
        or previous["networks_sha256"] != networks_hash
        or previous["dependency_lock_sha256"] != dependency_hash
        or previous.get("execution", "docker") != execution
    ):
        raise ValueError(
            "Continuation requires unchanged inputs, networks, dependencies and execution platform"
        )
    if selected_networks is not None:
        if (
            not selected_networks
            or len(set(selected_networks)) != len(selected_networks)
            or not set(selected_networks).issubset(
                {job["network"] for job in previous["jobs"]}
            )
        ):
            raise ValueError(
                "Continuation network filter must be unique networks in the parent schedule"
            )
    jobs, completed, deferred = [], [], []
    for job in previous["jobs"]:
        if selected_networks is not None and job["network"] not in selected_networks:
            deferred.append(dict(job))
            continue
        directory = parent / job["run_id"]
        if (directory / "completed.json").exists():
            resume_state(directory, job)
            if not previous["smoke_rounds"]:
                proof = read(directory / "model/reproduction.json")
                if not (
                    proof.get("original_v7_probabilities_exact")
                    and proof.get("original_v7_best_round_equal")
                ):
                    raise ValueError(
                        "Parent completed run lacks verified V7 reproduction"
                    )
            completed.append(job["run_id"])
        else:
            if directory.exists() and not (directory / "reconciled.json").exists():
                raise ValueError(
                    "Stop native services and reconcile interrupted jobs before continuing"
                )
            jobs.append(dict(job, batch_id=Path(output).name))
    return jobs, {
        "continued_from": str(parent),
        "parent_plan_sha256": sha(parent / "plan.json"),
        "parent_completed_jobs": completed,
        "smoke_rounds": previous["smoke_rounds"],
        "continuation_network_filter": selected_networks,
        "deferred_parent_jobs": deferred,
    }


def run(args):
    from src.execution_lock import execution_lock

    with execution_lock():
        return _run(args)


def _run(args):
    from src.networks import profile
    from src.rpc_audit import Gateway, serve

    if args.continue_networks and not args.continue_from:
        raise ValueError("--continue-networks requires --continue-from")
    output = Path(args.output).resolve()
    mount_root = ROOT / "artifacts/comparison"
    if not output.is_relative_to(mount_root.resolve()):
        raise ValueError("Run output must be under artifacts/comparison")
    if Path(args.inputs).resolve() != (ROOT / "artifacts/v7_inputs").resolve():
        raise ValueError(
            "Execution requires the explicit artifacts/v7_inputs directory"
        )
    if sha(args.network_config) != sha(ROOT / "networks.json"):
        raise ValueError("Network config must match the workers' project networks.json")
    if (
        args.repeats < 1
        or args.smoke_rounds < 0
        or args.smoke_rounds > 60
        or len(set(args.networks)) != len(args.networks)
        or not (0 < args.round_timeout < float("inf"))
    ):
        raise ValueError("Invalid repeat count, smoke rounds, or duplicate networks")
    if args.resume:
        plan = read(output / "plan.json")
        if plan["inputs_lock_sha256"] != sha(Path(args.inputs) / "input_lock.json"):
            raise ValueError("Input lock changed since scheduling")
    else:
        output.mkdir(parents=True, exist_ok=False)
        jobs = []
        networks = args.networks
        for repeat in range(args.repeats):
            for index, seed in enumerate(args.seeds):
                offset = (repeat + index) % len(networks)
                for network in networks[offset:] + networks[:offset]:
                    jobs.append(
                        {
                            "batch_id": output.name,
                            "run_id": f"r{repeat:03d}_seed{seed}_{network}",
                            "seed": seed,
                            "network": network,
                            "repeat": repeat,
                        }
                    )
        plan = {
            "execution": args.execution,
            "jobs": jobs,
            "versions": versions(),
            "source_hashes": source_hashes(),
            "dependency_lock_sha256": sha(ROOT / "uv.lock"),
            "smoke_rounds": args.smoke_rounds,
            "inputs_lock_sha256": sha(Path(args.inputs) / "input_lock.json"),
            "networks_sha256": sha(args.network_config),
            "gateway_port": args.port,
            "round_timeout_seconds": args.round_timeout,
        }
        if args.continue_from:
            plan["jobs"], provenance = continuation_jobs(
                args.continue_from,
                output,
                plan["inputs_lock_sha256"],
                plan["networks_sha256"],
                plan["dependency_lock_sha256"],
                args.execution,
                args.continue_networks,
            )
            plan.update(provenance)
        if getattr(args, "campaign_job", None):
            plan["jobs"] = [args.campaign_job]
        write(output / "plan.json", plan)
        write(output / "network_policy.json", read(args.network_config))
    if (
        plan["networks_sha256"] != sha(args.network_config)
        or plan["gateway_port"] != args.port
        or plan.get("execution", "docker") != args.execution
        or plan.get("round_timeout_seconds", 300) != args.round_timeout
    ):
        raise ValueError("Network policy/gateway differs from scheduled run")
    if plan["source_hashes"] != source_hashes() or plan[
        "dependency_lock_sha256"
    ] != sha(ROOT / "uv.lock"):
        raise ValueError(
            "Code or dependencies changed since this batch was scheduled; use a fresh batch"
        )
    lock = read(Path(args.inputs) / "input_lock.json")
    for job in plan["jobs"]:
        directory = output / job["run_id"]
        if resume_state(directory, job, args.skip_incomplete and args.resume) == "skip":
            continue
        bundle_root = Path(args.inputs).resolve() / f"seed_{job['seed']}"
        verify(bundle_root, lock[str(job["seed"])])
        directory.mkdir()
        write(
            directory / "started.json",
            dict(job, versions=versions(), started_epoch=time.time()),
        )
        from urllib.parse import urlsplit

        network_profile = getattr(args, "provider_config", None) or profile(
            job["network"], args.network_config
        )
        import hashlib

        write(
            directory / "rpc_provider.json",
            {
                "hostname": "redacted"
                if getattr(args, "provider_config", None)
                else urlsplit(network_profile["rpc_url"]).hostname,
                "endpoint_sha256": hashlib.sha256(
                    network_profile["rpc_url"].encode()
                ).hexdigest(),
                "chain_id": network_profile["chain_id"],
                "confirmation_depth": network_profile["confirmation_depth"],
            },
        )
        gateway = Gateway(
            network_profile,
            directory / "transactions",
            job,
        )
        route = (
            "/v7_"
            + hashlib.sha256(
                json.dumps(getattr(args, "campaign_job", {}), sort_keys=True).encode()
            ).hexdigest()[:24]
            if getattr(args, "campaign_job", None)
            else None
        )
        server = serve(
            gateway,
            args.port,
            host="127.0.0.1" if getattr(args, "campaign_job", None) else "0.0.0.0",
            route=route,
        )
        start_epoch = None
        training_end_epoch = None
        try:
            gateway.context["workflow_phase"] = "preflight"
            if getattr(args, "progress", None):
                args.progress.update("RPC / balance / deployment preflight")
            check = preflight(
                job["network"],
                args.network_config,
                rpc_profile={
                    **network_profile,
                    "rpc_url": f"http://127.0.0.1:{args.port}" + (route or ""),
                    "rpc_headers": {},
                },
            )
            write(directory / "preflight.json", check)
            gateway.context["workflow_phase"] = "training"
            # The compose override mounts the same inputs/output at these exact paths.
            runtime = {
                **execution_paths(
                    args.execution, bundle_root, directory, mount_root, args.port
                ),
                "v7-manifest-sha256": lock[str(job["seed"])],
                "v7-run-id": job["run_id"],
                "num-supernodes": 3,
                "rizemind-network": job["network"],
                "v7-smoke-rounds": plan["smoke_rounds"],
                "v7-round-timeout": plan.get("round_timeout_seconds", 300),
                "v7-observability": bool(getattr(args, "campaign_job", None)),
            }
            if route:
                runtime["v7-rpc-url"] += route
            write(directory / "flower_run_config.json", runtime)
            # JSON quoted string literals are valid TOML basic strings; this is argv, never a shell command.
            overrides = " ".join(
                f"{key}={json.dumps(value)}" for key, value in runtime.items()
            )
            start = time.perf_counter()
            start_epoch = time.time()
            if getattr(args, "progress", None):
                args.progress.update("Flower startup / swarm deployment")
            with (directory / "flower.log").open("w", encoding="utf-8") as log:
                if getattr(args, "campaign_job", None):
                    write(
                        directory / "worker_dispatch.json",
                        {"dispatch_possible": True, "observed_epoch": time.time()},
                    )
                process = subprocess.Popen(
                    [
                        sys.executable,
                        "-m",
                        "flwr.cli.app",
                        "run",
                        ".",
                        "local-deployment",
                        "--stream",
                        "--run-config",
                        overrides,
                    ],
                    cwd=ROOT,
                    env=flower_environment(),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )
                try:
                    for line in process.stdout:
                        log.write(line)
                        log.flush()
                        if getattr(args, "progress", None):
                            args.progress.log_line(line)
                        # Some Windows consoles still use cp1252. Preserve the
                        # UTF-8 journal and escape unsupported console symbols.
                        encoding = sys.stdout.encoding or "utf-8"
                        console_line = line.encode(
                            encoding, errors="backslashreplace"
                        ).decode(encoding)
                        print(console_line, end="", flush=True)
                    result = subprocess.CompletedProcess(process.args, process.wait())
                finally:
                    if process.poll() is None:
                        process.terminate()
                        process.wait()
            training_seconds = time.perf_counter() - start
            training_end_epoch = time.time()
            from src.partial_results import atomic_write

            atomic_write(
                directory / "execution_timing.json",
                {
                    "training_start_epoch": start_epoch,
                    "training_end_epoch": training_end_epoch,
                    "training_wall_seconds_observed": training_seconds,
                    "training_process_exit_code": result.returncode,
                    "definition": "Flower CLI execution wall time; process exit is not proof of worker quiescence or successful training.",
                },
            )
            gateway.context["workflow_phase"] = "post_run_reconciliation"
            if getattr(args, "progress", None):
                args.progress.update("receipt / fee / finality collection")
            if getattr(args, "campaign_job", None):
                print(
                    "Training process ended; collecting receipt, fee and finality evidence.",
                    flush=True,
                )
            gateway.reconcile()
            if (
                result.returncode
                or not (directory / "model/training_complete.json").exists()
            ):
                raise RuntimeError(
                    f"Flower run did not finish: inspect {directory / 'flower.log'}"
                )
            events = [
                read(path) for path in (directory / "transactions").glob("0x*.json")
            ]
            if not events or any(event["status"] != "success" for event in events):
                raise ValueError(
                    "Unresolved/failed transactions prevent benchmark completion"
                )
            training = read(directory / "model/training_complete.json")
            contributions = read(directory / "model/contributions.json")
            if len(contributions) != training["completed_rounds"]:
                raise ValueError("Some training rounds lack contribution closure")
            runtime_versions = read(directory / "model/runtime_versions.json")
            if any(
                runtime_versions[key] != plan["versions"][key]
                for key in plan["versions"]
                if key not in {"platform", "python"}
            ):
                raise ValueError(
                    "Container dependencies differ from the scheduled environment"
                )
            if not plan["smoke_rounds"]:
                if getattr(args, "progress", None):
                    args.progress.update("offline V7 model equivalence verification")
                check_model_reproduction(
                    bundle_root, directory / "model", lock[str(job["seed"])]
                )
            write(
                directory / "completed.json",
                dict(
                    job,
                    total_wall_seconds=time.perf_counter() - start,
                    training_wall_seconds=training_seconds,
                    training_start_epoch=start_epoch,
                    training_end_epoch=training_end_epoch,
                    smoke=bool(plan["smoke_rounds"]),
                    completed_epoch=time.time(),
                ),
            )
        except BaseException as exc:
            from src.partial_results import atomic_write

            if start_epoch is not None and training_end_epoch is None:
                atomic_write(
                    directory / "execution_timing.json",
                    {
                        "training_start_epoch": start_epoch,
                        "training_end_epoch": time.time(),
                        "training_wall_seconds_observed": time.perf_counter() - start,
                        "error_type": type(exc).__name__,
                        "interrupted": True,
                    },
                )
            write(
                directory / "failed.json",
                {"error_type": type(exc).__name__, "time": time.time()},
            )
            raise
        finally:
            server.shutdown()
            server.server_close()
            if getattr(args, "campaign_job", None):
                write(
                    directory / "gateway_closed.json",
                    {"closed": True, "observed_epoch": time.time()},
                )
                write(
                    directory / "telemetry_overhead.json",
                    {
                        "rpc_record_count": gateway.rpc_record_count,
                        "rpc_log_write_seconds": gateway.rpc_logging_seconds,
                        "definition": "Serialized RPC JSONL write wall time only; excludes phase transport, event construction, lock waiting and host sampling. Not total instrumentation overhead.",
                    },
                )
    print(f"Experiment execution finished: {output}")


def main():
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", override=False)
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--output", required=True)
    p = sub.add_parser("equivalence")
    p.add_argument("--inputs", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    for name in ("preflight", "deploy", "reconcile"):
        p = sub.add_parser(name)
        p.add_argument("--network", required=True)
        p.add_argument("--network-config", default=str(ROOT / "networks.json"))
        if name == "preflight":
            p.add_argument(
                "--no-deployment",
                action="store_true",
                help="Check funded wallets before deploying contracts",
            )
        if name != "preflight":
            p.add_argument("--output", required=True)
        if name == "deploy":
            p.add_argument("--port", type=int, default=8765)
    p = sub.add_parser("run")
    p.add_argument("--inputs", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--network-config", default=str(ROOT / "networks.json"))
    p.add_argument(
        "--networks",
        nargs="+",
        default=None,
        help="Defaults to comparison_networks in the selected network config",
    )
    p.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--smoke-rounds", type=int, default=0)
    p.add_argument(
        "--execution",
        choices=("native", "docker"),
        default="native" if os.name == "nt" else "docker",
    )
    p.add_argument("--port", type=int, default=8765)
    p.add_argument(
        "--round-timeout",
        type=float,
        default=300.0,
        help="Client message timeout in seconds; stalled rounds fail rather than wait indefinitely",
    )
    recovery = p.add_mutually_exclusive_group()
    recovery.add_argument("--resume", action="store_true")
    recovery.add_argument(
        "--continue-from",
        help="Fresh batch inheriting an old schedule, excluding verified completed jobs; interrupted jobs must be reconciled",
    )
    p.add_argument(
        "--continue-networks",
        nargs="+",
        help="With --continue-from, select only these parent networks; preserve other jobs as deferred without touching them",
    )
    p.add_argument(
        "--skip-incomplete",
        action="store_true",
        help="With --resume, skip reconciled incomplete jobs; never replay their transactions",
    )
    p = sub.add_parser("report")
    p.add_argument("--runs", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--network-config", default=str(ROOT / "networks.json"))
    sub.add_parser("addresses")
    p = sub.add_parser("evaluate")
    p.add_argument("--inputs", required=True)
    p.add_argument("--run", required=True)
    p.add_argument("--authorization", required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.output)
    elif args.command == "equivalence":
        equivalence(args.inputs, args.output, args.seeds)
    elif args.command == "run":
        if args.networks is None:
            args.networks = read(args.network_config).get(
                "comparison_networks", ["base-sepolia", "arc-testnet", "hedera-testnet"]
            )
        run(args)
    elif args.command == "preflight":
        preflight(args.network, args.network_config, deployment=not args.no_deployment)
    elif args.command == "addresses":
        from src.runtime_config import (
            build_server_account_bundle,
            load_runtime_toml_config,
        )

        _, account, trainers = build_server_account_bundle(
            load_runtime_toml_config(), num_supernodes=3
        )
        print(
            json.dumps({"aggregator": account.address, "trainers": trainers}, indent=2)
        )
    elif args.command == "report":
        from src.comparison_report import report

        report(Path(args.runs), Path(args.output), Path(args.network_config))
    elif args.command == "reconcile":
        from src.networks import profile
        from src.rpc_audit import Gateway

        directory = Path(args.output)
        started = read(directory / "started.json")
        if started["network"] != args.network:
            raise ValueError("Reconciliation network differs from run")
        Gateway(
            profile(args.network, args.network_config), directory / "transactions", {}
        ).reconcile()
        events = [read(path) for path in (directory / "transactions").glob("0x*.json")]
        if any(
            event["status"] in {"intent", "accepted", "uncertain"} for event in events
        ):
            raise ValueError(
                "Unresolved submissions remain. Do not replay; inspect their hashes on the explorer"
            )
        write(
            directory / "reconciled.json",
            {
                "network": args.network,
                "timestamp": time.time(),
                "transactions": len(events),
            },
        )
    elif args.command == "deploy":
        deploy(args)
    elif args.command == "evaluate":
        evaluate(args)


def deploy(args):
    from src.execution_lock import execution_lock

    with execution_lock():
        return _deploy(args)


def _deploy(args):
    from src.networks import profile
    from src.rpc_audit import Gateway, serve

    checked = preflight(args.network, args.network_config, deployment=False)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    write(
        output / "started.json",
        {
            "network": args.network,
            "run_id": output.name,
            "phase": "deployment",
            "seed": None,
            "started_epoch": time.time(),
            "versions": versions(),
        },
    )
    from src.runtime_config import build_server_account_bundle, load_runtime_toml_config

    _, configured_account, _ = build_server_account_bundle(
        load_runtime_toml_config(), num_supernodes=3
    )
    private_key = os.getenv("PRIVATE_KEY")
    if private_key is None:
        private_key = "0x" + bytes(configured_account.key).hex()
    from eth_account import Account

    if Account.from_key(private_key).address != checked["aggregator_address"]:
        raise ValueError(
            "PRIVATE_KEY must belong to aggregator account 0 for this deployment workflow"
        )
    artifact_root = ROOT / "forge/broadcast"

    def snapshot_broadcast(target):
        for script in artifact_root.glob("*.s.sol"):
            chain = script / str(profile(args.network, args.network_config)["chain_id"])
            if chain.is_dir():
                shutil.copytree(chain, target / script.name / chain.name)

    snapshot_broadcast(output / "broadcast_before")
    gateway = Gateway(
        profile(args.network, args.network_config),
        output / "transactions",
        {
            "network": args.network,
            "run_id": output.name,
            "phase": "deployment",
            "seed": None,
            "round": None,
        },
    )
    server = serve(gateway, args.port)
    try:
        # Solidity scripts load PRIVATE_KEY with vm.envUint; it never enters argv.
        environment = dict(
            os.environ,
            PRIVATE_KEY=private_key,
            SELECTOR_FACTORY_OWNER=checked["aggregator_address"],
        )
        for script in (
            "selectors/SelectorFactory",
            "selectors/AlwaysSampled",
            "selectors/RandomSampling",
            "SwarmV1Factory",
        ):
            subprocess.run(
                [
                    "forge",
                    "script",
                    f"script/deployments/{script}.s.sol",
                    "--rpc-url",
                    f"http://127.0.0.1:{args.port}",
                    "--broadcast",
                    "--slow",
                ],
                cwd=ROOT / "forge",
                env=environment,
                check=True,
            )
        gateway.reconcile()
        snapshot_broadcast(output / "broadcast_after")
        write(
            output / "completed.json", {"network": args.network, "phase": "deployment"}
        )
    finally:
        server.shutdown()
        server.server_close()


def evaluate(args):
    """Explicit final-test command reusing the maintained one-time V7 gate."""
    if args.authorization != "I_AUTHORIZE_ONE_TIME_FINAL_TEST_EVALUATION":
        raise PermissionError("Exact final-test authorization token is required")
    sys.path.insert(0, str(APP))
    from carbon_fl_xgboost.final_evaluation_v2 import evaluate_frozen_v2

    directory = Path(args.run).resolve()
    completed = read(directory / "completed.json")
    if completed.get("smoke"):
        raise ValueError("Smoke models must not access final-test records")
    seed = completed["seed"]
    lock = read(Path(args.inputs) / "input_lock.json")
    bundle = Bundle(Path(args.inputs) / f"seed_{seed}", lock[str(seed)])
    frozen = read(directory / "model/frozen_configuration.json")
    if frozen["input_manifest_sha256"] != lock[str(seed)]:
        raise ValueError("Frozen input manifest differs")
    config = read(bundle.root / "execution.json")
    if (
        sha(DATA_ROOT / config["human_projects"])
        != bundle.manifest["final_evaluation_sources"]["human_projects_sha256"]
    ):
        raise ValueError("Human source dataset changed since preparation")
    if (
        sha(DATA_ROOT / config["dataset_manifest"])
        != bundle.manifest["final_evaluation_sources"]["dataset_manifest_sha256"]
    ):
        raise ValueError("Source dataset manifest changed since preparation")
    if (
        sha(DATA_ROOT / config["split_registry"])
        != bundle.manifest["files"]["split_registry.csv"]
    ):
        raise ValueError("Final-evaluation split registry changed")
    if (
        sha(
            DATA_ROOT
            / config["preprocessing_root"]
            / f"seed_{seed}/preprocessor.joblib"
        )
        != bundle.manifest["files"]["preprocessor.joblib"]
    ):
        raise ValueError("Final-evaluation preprocessor changed")
    # Container paths are translated into a separate host authorization artifact;
    # neither the training artifact nor the original V7 evidence is modified.
    frozen["model_path"] = str(directory / "model/candidate_model.json")
    authorization = directory / "host_final_test_authorization.json"
    if authorization.exists():
        raise FileExistsError(
            "Final-test authorization already exists; inspect prior access before retrying"
        )
    write(authorization, frozen)
    paths = evaluate_frozen_v2(
        DATA_ROOT,
        config,
        frozen_artifact=authorization,
        output_directory=directory / "final_evaluation",
        authorization_token=args.authorization,
        experiment_id=completed["run_id"],
    )
    write(
        directory / "final_evaluation/metrics.json",
        read(paths["result"])["metrics"]["metrics"],
    )


if __name__ == "__main__":
    main()

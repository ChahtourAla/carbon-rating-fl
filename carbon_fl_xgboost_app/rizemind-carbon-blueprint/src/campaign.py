"""Manual, immutable multi-RPC V7 campaigns. No transactions in plan/check/report."""

import argparse
import hashlib
import json
import math
import os
import platform
import random
import time
import uuid
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace

from src import comparison
from src.execution_lock import execution_lock
from src.observability import HostSampler
from src.providers import (
    DEFAULT,
    catalog,
    endpoint_fingerprint,
    public_identity,
    resolve,
)
from src.rpc_audit import Gateway
from src.v7_bundle import SEEDS, read, sha

ROOT = Path(__file__).resolve().parents[1]


def write(path, value):
    """Durable atomic controller metadata; never truncate an existing state file."""
    path = Path(path)
    temporary = path.with_name(".c_" + uuid.uuid4().hex + ".tmp")
    ready = False
    for attempt in range(6):
        try:
            if not ready:
                with temporary.open("w", encoding="utf-8") as handle:
                    json.dump(value, handle, indent=2, sort_keys=True, allow_nan=False)
                    handle.flush()
                    os.fsync(handle.fileno())
                ready = True
            temporary.replace(path)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(min(0.1 * 2**attempt, 1))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def schedule(
    profiles,
    seeds=SEEDS,
    repeats=10,
    random_seed=2026,
    start_repeat=0,
    session_repeats=2,
):
    if (
        repeats < 1
        or start_repeat < 0
        or repeats <= start_repeat
        or session_repeats < 1
    ):
        raise ValueError("Invalid repetition/session range")
    if not profiles or not seeds or len(set(seeds)) != len(seeds):
        raise ValueError("Profiles and unique seeds are required")
    grouped = defaultdict(list)
    for name, identity in sorted(profiles.items()):
        grouped[identity["network"]].append(name)
    jobs = []
    for repeat in range(start_repeat, repeats):
        for seed in seeds:
            rng = random.Random(f"{random_seed}:{seed}:{repeat}")
            networks = sorted(grouped)
            rng.shuffle(networks)
            for network in networks:
                providers = list(grouped[network])
                random.Random(f"{random_seed}:{seed}:{network}").shuffle(providers)
                shift = repeat % len(providers)
                for position, provider in enumerate(
                    providers[shift:] + providers[:shift]
                ):
                    identity = profiles[provider]
                    jobs.append(
                        {
                            "attempt_id": f"a{repeat:03d}{seed:04d}{len(jobs):05d}",
                            "seed": seed,
                            "repeat": repeat,
                            "network": network,
                            "rpc_profile": provider,
                            "provider": identity["provider"],
                            "endpoint_id": identity["endpoint_id"],
                            "access_tier": identity["tier"],
                            "endpoint_version": identity["version"],
                            "block_id": f"r{repeat}_s{seed}_{network}",
                            "provider_position": position,
                            "session": repeat // session_repeats,
                        }
                    )
    return jobs


def freeze(profiles_path):
    return {
        "source_hashes": comparison.source_hashes(),
        "dependency_lock": sha(ROOT / "uv.lock"),
        "app_config": sha(ROOT / "pyproject.toml"),
        "networks": sha(ROOT / "networks.json"),
        "profiles": sha(profiles_path),
        "inputs": sha(ROOT / "artifacts/v7_inputs/input_lock.json"),
        "versions": comparison.versions(),
        "host_processor": platform.processor() or None,
        "host_logical_cpus": os.cpu_count(),
        "thread_settings": {
            k: os.environ.get(k)
            for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        },
        "proxy_configuration_fingerprint": digest(
            {k: os.environ.get(k) for k in ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY")}
        ),
        "reference_source_hashes": {
            str(p.relative_to(comparison.APP)): sha(p)
            for p in (comparison.APP / "carbon_fl_xgboost").rglob("*.py")
        },
    }


def campaign_path(path):
    path = Path(path).resolve()
    if (
        not path.is_relative_to((ROOT / "artifacts/comparison").resolve())
        or len(path.name) > 20
    ):
        raise ValueError(
            "Use artifacts/comparison/<campaign-name> with a name of at most 20 characters"
        )
    return path


def estimate(jobs, profiles=None):
    # Historical observations are only an estimate, never repetition data.
    from statistics import median

    history = defaultdict(list)
    expected_rounds = defaultdict(list)
    for path in (ROOT / "artifacts/comparison").glob("*/*/completed.json"):
        item = read(path)
        if item.get("smoke") or item.get("phase", "training") != "training":
            continue
        seconds = item.get("total_wall_seconds")
        events = [read(p) for p in (path.parent / "transactions").glob("0x*.json")]
        fees = [
            int(e["total_fee_base_units"])
            for e in events
            if e.get("total_fee_base_units") is not None
        ]
        if seconds and events:
            training = path.parent / "model/training_complete.json"
            if training.exists():
                expected_rounds[(item["network"], item["seed"])].append(
                    read(training)["completed_rounds"]
                )
            history[item["network"]].append(
                (seconds, len(events), sum(fees) if len(fees) == len(events) else None)
            )
    result = {}
    for network in sorted({j["network"] for j in jobs}):
        rows = history[network]
        count = sum(j["network"] == network for j in jobs)
        result[network] = {
            "attempts": count,
            "historical_samples": len(rows),
            "estimated_wall_seconds": float(median(r[0] for r in rows) * count)
            if rows
            else None,
            "estimated_transactions": float(median(r[1] for r in rows) * count)
            if rows
            else None,
            "estimated_fee_base_units": str(
                int(median(Decimal(r[2]) for r in rows) * count)
            )
            if rows and all(r[2] is not None for r in rows)
            else None,
            "rpc_requests": None,
            "provider_credits": None,
            "subscription_cost": None,
            "assumptions": "Historical completed-run median only; excludes failures/recovery/deployment; RPC method credit multipliers and current fees unknown. Budget additional headroom; not a funding guarantee.",
        }
    calibration = defaultdict(list)
    for marker in (ROOT / "artifacts/comparison").glob("*/campaign.json"):
        pilot = read(marker)
        if pilot.get("stage") != "pilot":
            continue
        if pilot.get("frozen", {}).get("source_hashes") != comparison.source_hashes():
            continue
        for job in pilot["jobs"]:
            name = job["rpc_profile"]
            if not profiles or profiles.get(name) != pilot["profiles"].get(name):
                continue
            directory = marker.parent / job["attempt_id"] / "j"
            request_file = directory / "transactions/rpc_requests.jsonl"
            training_file = directory / "model/training_complete.json"
            if (
                not (directory / "completed.json").exists()
                or not request_file.exists()
                or not training_file.exists()
            ):
                continue
            methods = defaultdict(int)
            complete = True
            with request_file.open(encoding="utf-8") as handle:
                for line in handle:
                    try:
                        methods[json.loads(line)["method"]] += 1
                    except (ValueError, KeyError):
                        complete = False
                        break
            rounds = read(training_file)["completed_rounds"]
            if complete and methods and rounds > 0:
                calibration[name].append(
                    {method: count / rounds for method, count in methods.items()}
                )
    for network, row in result.items():
        row["rpc_by_profile"] = {}
        for name in sorted({j["rpc_profile"] for j in jobs if j["network"] == network}):
            samples = calibration[name]
            target_rounds = sum(
                int(median(expected_rounds[(network, j["seed"])]))
                if expected_rounds[(network, j["seed"])]
                else int(
                    read(ROOT / f"artifacts/v7_inputs/seed_{j['seed']}/manifest.json")[
                        "resolved_run_config"
                    ]["comparison-cycles"]
                )
                for j in jobs
                if j["rpc_profile"] == name
            )
            methods = {
                method: math.ceil(
                    median(sample.get(method, 0) for sample in samples) * target_rounds
                )
                for method in sorted(
                    {method for sample in samples for method in sample}
                )
            }
            costs = (profiles or {}).get(name, {}).get("credits_per_method", {})
            credits = (
                sum(Decimal(str(costs[m])) * count for m, count in methods.items())
                if methods and all(m in costs for m in methods)
                else None
            )
            row["rpc_by_profile"][name] = {
                "completed_pilot_samples": len(samples),
                "estimated_rounds": target_rounds,
                "estimated_requests": sum(methods.values()) if samples else None,
                "estimated_requests_by_method": methods or None,
                "estimated_credits": str(credits) if credits is not None else None,
                "assumptions": "Round-scaled completed-pilot median, including setup/polling/retries; assumes same tier/endpoint/protocol and may miss future delays/retries. Use headroom. Not an upper bound or billing guarantee.",
            }
        request_counts = [
            p["estimated_requests"] for p in row["rpc_by_profile"].values()
        ]
        row["rpc_requests"] = (
            sum(request_counts)
            if request_counts and all(v is not None for v in request_counts)
            else None
        )
    return result


def plan(args):
    target = campaign_path(args.output)
    names = args.profiles or [
        k
        for k, v in catalog(args.profile_config).items()
        if not v.get("excluded_from_default")
    ]
    if len(set(names)) != len(names):
        raise ValueError("Duplicate provider profiles")
    profiles = {name: public_identity(name, args.profile_config) for name in names}
    frozen = freeze(args.profile_config)
    policy = read(args.analysis_policy)
    if (
        policy["minimum_n"] < 2
        or policy.get("maximum_pair_start_gap_seconds", 21600) <= 0
        or not (0 < policy["maximum_cv"] < 10)
        or not (0 < policy["maximum_relative_ci_halfwidth"] < 10)
        or not (0 < policy["minimum_success_lower_bound"] < 1)
    ):
        raise ValueError("Invalid analysis policy")
    start, study_id = 0, target.name
    parent = None
    if args.extend_from:
        parent = campaign_path(args.extend_from)
        parent, old = load_plan(parent)
        if (
            old["frozen"] != frozen
            or old["profiles"] != profiles
            or old["seeds"] != args.seeds
            or old["stage"] != args.stage
            or old["random_seed"] != args.random_seed
            or old["analysis_policy"] != policy
            or old["session_repeats"] != args.session_repeats
        ):
            raise ValueError(
                "Extension requires unchanged scientific/provider/software protocol"
            )
        for job in old["jobs"]:
            if attempt_status(parent, job) not in {"completed", "failed_reconciled"}:
                raise ValueError(
                    "Finish or reconcile every parent attempt before extending"
                )
        start, study_id = old["repetitions"], old["study_id"]
    jobs = schedule(
        profiles,
        args.seeds,
        args.repetitions,
        args.random_seed,
        start,
        args.session_repeats,
    )
    continuation = None
    if getattr(args, "remaining_from", None):
        old_root, old_plan = load_plan(args.remaining_from)
        if args.extend_from or old_plan["seeds"] != args.seeds or old_plan["repetitions"] != args.repetitions:
            raise ValueError("Remaining continuation requires identical seeds/repetitions and no extension")
        for key in ("inputs", "dependency_lock", "app_config", "networks"):
            if old_plan["frozen"][key] != frozen[key]:
                raise ValueError("Continuation scientific/configuration identities differ")
        old_by_key = {(j["rpc_profile"],j["seed"],j["repeat"]):j for j in old_plan["jobs"]}
        retained, excluded = [], []
        for job in jobs:
            key = (job["rpc_profile"],job["seed"],job["repeat"])
            if key not in old_by_key or profiles[job["rpc_profile"]] != old_plan["profiles"][job["rpc_profile"]]:
                raise ValueError("Continuation provider/condition mismatch")
            previous = old_by_key[key]
            status = attempt_status(old_root, previous)
            if status in {"completed", "failed_reconciled"}:
                excluded.append({"attempt_id":previous["attempt_id"],"status":status,"condition":list(key)})
            elif status == "scheduled":
                job["original_attempt_id"] = previous["attempt_id"]
                retained.append(job)
            else:
                raise ValueError("Selected continuation network has unresolved attempts")
        jobs = retained
        continuation = {"campaign":str(old_root),"plan_sha256":sha(old_root / "campaign.json"),"excluded_terminal_observations":excluded,"software_version_separate":True,"note":"Remaining conditions only; original observations retained separately. Network quarantine changes time/order; do not silently pool software versions."}
    result = {
        "remaining_continuation": continuation,
        "schema_version": 1,
        "campaign_id": target.name,
        "measurement_protocol": {
            "version": "partial-rounds-finality-reasons-v2",
            "finality": "Post-run observation upper bounds, with explicit unsupported/error/window-expired reasons; not exact consensus latency.",
            "partial_results": "Atomic checkpoints after aggregation, human validation and round closure; incomplete phases remain incomplete.",
            "failure_evidence": "Sanitized RPC/phase/receipt and fixed worker-log signals; initial diagnosis retained, reconciliation findings appended.",
        },
        "study_id": study_id,
        "stage": args.stage,
        "pilot_included_in_main": False,
        "profiles": profiles,
        "seeds": args.seeds,
        "repetitions": args.repetitions,
        "start_repeat": start,
        "random_seed": args.random_seed,
        "session_repeats": args.session_repeats,
        "jobs": jobs,
        "frozen": frozen,
        "protocol_hash": digest(
            {
                "frozen": frozen,
                "profiles": profiles,
                "stage": args.stage,
                "analysis_policy": policy,
            }
        ),
        "parent": str(parent) if parent else None,
        "parent_sha256": sha(parent / "campaign.json") if parent else None,
        "estimates": estimate(jobs, profiles),
        "smoke_rounds": 2 if args.stage == "smoke" else 0,
        "round_timeout_seconds": 300,
        "warmup": "No discarded training warm-up; fresh ClientApp/model/swarm. Persistent services and OS/provider caches are not forcibly flushed.",
        "analysis_policy": policy,
    }
    target.mkdir(parents=True, exist_ok=False)
    write(target / "campaign.json", result)
    write(target / "plan.sha256", {"sha256": sha(target / "campaign.json")})
    print(
        json.dumps(
            {
                "campaign": str(target),
                "scheduled_attempts": len(jobs),
                "stage": args.stage,
                "estimates": result["estimates"],
            },
            indent=2,
        )
    )


def load_plan(root):
    root = campaign_path(root)
    if sha(root / "campaign.json") != read(root / "plan.sha256")["sha256"]:
        raise ValueError("Campaign plan hash mismatch")
    return root, read(root / "campaign.json")


def attempt_status(root, job):
    path = root / job["attempt_id"] / "j"
    state = root / "states" / (job["attempt_id"] + ".json")
    if state.exists() and read(state).get("status") in {"failed", "interrupted"}:
        return (
            "failed_reconciled" if (path / "reconciled.json").exists() else "unresolved"
        )
    if (path / "completed.json").exists():
        completed = read(path / "completed.json")
        if (
            any(
                completed.get(key) != job[key]
                for key in ("rpc_profile", "attempt_id", "endpoint_id")
            )
            or completed.get("campaign_id") != root.name
        ):
            raise ValueError("Completed RPC/campaign identity mismatch")
        if (
            completed.get("protocol_hash")
            != read(root / "campaign.json")["protocol_hash"]
        ):
            raise ValueError("Completed protocol identity mismatch")
        comparison.resume_state(
            path, {**job, "run_id": "j", "batch_id": job["attempt_id"]}
        )
        return "completed"
    if (path / "reconciled.json").exists():
        return "failed_reconciled"
    if path.exists() or (root / "states" / (job["attempt_id"] + ".json")).exists():
        return "unresolved"
    return "scheduled"


def safely_finish_failure(directory, state):
    """Auto-close only a proven pre-dispatch operational failure. No RPC or replay."""
    directory = Path(directory)
    if state.get("status") != "failed":
        return False
    if state.get("failure_category") not in {
        "access_rejected",
        "rate_limited",
        "rpc_service_error",
        "rpc_timeout",
        "rpc_error",
        "rpc_transport_or_response_error",
        "workflow_timeout",
    }:
        return False
    # Closing the gateway prevents late sends. A dispatch intent means remote
    # Flower workers could still be alive even when the streaming CLI has exited.
    closed = directory / "gateway_closed.json"
    if not closed.exists() or read(closed).get("closed") is not True:
        return False
    if (directory / "worker_dispatch.json").exists() or (
        directory / "flower.log"
    ).exists():
        return False
    txdir = directory / "transactions"
    # No transaction should exist in preflight. Even a terminal one here violates
    # the expected read-only phase; require manual inspection instead of guessing.
    if any(txdir.glob("0x*")):
        return False
    write(
        directory / "reconciled.json",
        {
            "failed_attempt": True,
            "transaction_count": 0,
            "observed_epoch": time.time(),
            "no_automatic_replay": True,
            "automatic": True,
            "basis": "Gateway closed; no worker dispatch or transaction journals; operational preflight failure.",
        },
    )
    return True


def quarantine_allowed(prior_job, state, closed_marker, selected_networks, quarantined):
    return bool(
        prior_job
        and state.get("status") in {"failed", "interrupted"}
        and prior_job["network"] == "hedera-testnet"
        and prior_job["network"] in quarantined
        and prior_job["network"] not in selected_networks
        and closed_marker.exists()
        and read(closed_marker).get("closed") is True
    )


def execute(args):
    if args.max_attempts < 1:
        raise ValueError("max-attempts must be positive")
    root, p = load_plan(args.campaign)
    if p["frozen"] != freeze(args.profile_config):
        raise ValueError(
            "Frozen software, configuration or input identities changed; do not execute this plan"
        )
    with execution_lock():
        for marker in (ROOT / "artifacts/comparison").glob("*/campaign.json"):
            if marker.parent == root:
                continue
            for state_path in (marker.parent / "states").glob("*.json"):
                state = read(state_path)
                directory = marker.parent / state_path.stem / "j"
                if (
                    state.get("status") in {"started", "failed", "interrupted"}
                    and not (directory / "reconciled.json").exists()
                ):
                    if (
                        state.get("status") != "started"
                        or not (directory / "completed.json").exists()
                    ):
                        prior_plan = read(marker)
                        prior_job = next((j for j in prior_plan["jobs"] if j["attempt_id"] == state_path.stem), None)
                        quarantined = set(getattr(args, "quarantine_networks", None) or [])
                        selected_networks = {j["network"] for j in p["jobs"]}
                        closed = directory / "gateway_closed.json"
                        if quarantine_allowed(prior_job, state, closed, selected_networks, quarantined):
                            write(root / ("quarantine_" + marker.parent.name + "_" + state_path.stem + ".json"), {
                                "source_campaign":str(marker.parent),"attempt":state_path.stem,
                                "network":prior_job["network"],"observed_epoch":time.time(),
                                "original_unresolved_preserved":True,"gateway_closed":True,
                                "selected_networks":sorted(selected_networks)})
                            continue
                        raise ValueError(
                            "Other campaign has unresolved attempts; stop services and reconcile first"
                        )
        executed = 0
        from src.progress import CampaignProgress

        progress = CampaignProgress(
            p["jobs"],
            {j["attempt_id"]: attempt_status(root, j) for j in p["jobs"]},
            p["stage"],
        )
        progress.display()
        for job in p["jobs"]:
            if p["frozen"] != freeze(args.profile_config):
                raise ValueError(
                    "Frozen software, configuration or input identities changed during execution"
                )
            status = attempt_status(root, job)
            if status in {"completed", "failed_reconciled"}:
                continue
            if status == "unresolved":
                raise ValueError(
                    f"Stop services and reconcile {job['attempt_id']}; never replay an interrupted attempt"
                )
            if args.session is not None and job["session"] != args.session:
                continue
            if executed >= args.max_attempts:
                break
            config = resolve(job["rpc_profile"], args.profile_config)
            bound = root / ("bound_" + job["rpc_profile"] + ".json")
            binding = {
                "identity": config["provider_identity"],
                "endpoint_fingerprint": endpoint_fingerprint(config),
            }
            if bound.exists() and read(bound) != binding:
                raise ValueError(
                    "Endpoint/credentials changed; use a newly versioned profile and campaign"
                )
            if not bound.exists():
                write(bound, binding)
            (root / "states").mkdir(exist_ok=True)
            state = root / "states" / (job["attempt_id"] + ".json")
            write(
                state,
                {
                    "started_epoch": time.time(),
                    "status": "started",
                    "host": platform.platform(),
                    "thread_settings": {
                        k: os.environ.get(k)
                        for k in (
                            "OMP_NUM_THREADS",
                            "MKL_NUM_THREADS",
                            "OPENBLAS_NUM_THREADS",
                        )
                    },
                },
            )
            context = {
                **job,
                "batch_id": job["attempt_id"],
                "run_id": "j",
                "campaign_id": p["campaign_id"],
                "study_id": p["study_id"],
                "stage": p["stage"],
                "protocol_hash": p["protocol_hash"],
            }
            options = SimpleNamespace(
                inputs=str(ROOT / "artifacts/v7_inputs"),
                output=str(root / job["attempt_id"]),
                network_config=str(ROOT / "networks.json"),
                resume=False,
                continue_from=None,
                continue_networks=None,
                networks=[job["network"]],
                seeds=[job["seed"]],
                repeats=1,
                smoke_rounds=p["smoke_rounds"],
                execution="native",
                port=args.port,
                round_timeout=p["round_timeout_seconds"],
                skip_incomplete=False,
                campaign_job=context,
                provider_config=config,
                progress=progress,
            )
            progress.start(job)
            try:
                print(
                    f"Starting {job['attempt_id']}: {job['rpc_profile']}, seed {job['seed']}, repeat {job['repeat']}, session {job['session']}",
                    flush=True,
                )
                with (
                    progress.monitor(),
                    HostSampler(root / (job["attempt_id"] + "_host.jsonl")),
                ):
                    comparison.run(options)
                if p["frozen"] != freeze(args.profile_config):
                    raise RuntimeError(
                        "Protocol changed during an attempt; preserve artifacts and start a reviewed campaign"
                    )
                write(
                    state,
                    {**read(state), "status": "completed", "end_epoch": time.time()},
                )
                executed += 1
                progress.finish("completed", "attempt completed")
            except BaseException as exc:
                from src.failures import explain

                failure_state = {
                    "status": "interrupted"
                    if isinstance(exc, KeyboardInterrupt)
                    else "failed",
                    "error_type": type(exc).__name__,
                }
                try:
                    explanation = explain(root / job["attempt_id"] / "j", failure_state)
                except Exception:
                    explanation = {
                        "failure_category": "unknown",
                        "failure_explanation": "Attempt stopped; diagnostic evidence could not be read. Preserve artifacts for inspection.",
                        "failure_evidence_level": "unknown or unmeasured",
                    }
                write(
                    state,
                    {
                        **read(state),
                        **explanation,
                        "status": "interrupted"
                        if isinstance(exc, KeyboardInterrupt)
                        else "failed",
                        "error_type": type(exc).__name__,
                        "end_epoch": time.time(),
                    },
                )
                print(explanation["failure_explanation"], flush=True)
                executed += 1
                if (
                    getattr(args, "failure_policy", "continue-safe") == "continue-safe"
                    and p["frozen"] == freeze(args.profile_config)
                    and safely_finish_failure(
                        root / job["attempt_id"] / "j", read(state)
                    )
                ):
                    progress.finish(
                        "failed_reconciled", "safe failure recorded; continuing"
                    )
                    print(
                        "Recorded safe preflight failure; continuing to the next scheduled attempt without replay.",
                        flush=True,
                    )
                    continue
                progress.finish(
                    "failed_unresolved", "paused; inspection/reconciliation required"
                )
                raise RuntimeError(
                    f"Attempt {job['attempt_id']} stopped ({type(exc).__name__}); inspect saved diagnostics and reconcile before continuing"
                ) from None


def check(name, profiles_path, funded=False, output=None):
    config = resolve(name, profiles_path)
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        gateway = Gateway(
            config, tmp, {"rpc_profile": name, "phase": "capability_check"}
        )
        gateway.checked_chain()
        from src.runtime_config import (
            build_server_account_bundle,
            load_runtime_toml_config,
        )

        _, probe_account, _ = build_server_account_bundle(
            load_runtime_toml_config(), num_supernodes=3
        )
        sender = probe_account.address
        # Hedera rejects eth_call to a nonexistent zero-address contract. Probe
        # the deployed factory's actual read-only getter when a record exists.
        artifact = (
            ROOT
            / f"forge/broadcast/SwarmV1Factory.s.sol/{config['chain_id']}/run-latest.json"
        )
        call_probe = {
            "to": "0x0000000000000000000000000000000000000004",
            "data": "0x1234",
        }
        if artifact.exists():
            factories = [
                tx["contractAddress"]
                for tx in read(artifact)["transactions"]
                if tx.get("contractName") == "SwarmV1Factory"
                and tx.get("contractAddress")
            ]
            if len(factories) == 1:
                from web3 import Web3

                call_probe = {
                    "to": factories[0],
                    "data": "0x" + Web3.keccak(text="getImplementation()")[:4].hex(),
                }
        probes = {
            "eth_blockNumber": [],
            "eth_gasPrice": [],
            "eth_getBlockByNumber": ["latest", False],
            "eth_getCode": ["0x0000000000000000000000000000000000000000", "latest"],
            "eth_getTransactionReceipt": ["0x" + "00" * 32],
            "eth_getTransactionCount": [
                "0x0000000000000000000000000000000000000000",
                "pending",
            ],
            "eth_call": [
                call_probe,
                "latest",
            ],
            "eth_estimateGas": [
                {
                    "from": sender,
                    "to": sender,
                    "value": "0x0",
                }
            ],
        }
        results = {
            method: "result" in gateway.upstream(method, params)
            for method, params in probes.items()
        }
        result = {
            "profile": config["provider_identity"],
            "chain_id": config["chain_id"],
            "capabilities": results,
            "sendRawTransaction": "not tested: requires an explicitly authorized smoke transaction",
            "endpoint_fingerprint": endpoint_fingerprint(config),
            "read_only_rpc_observations": [
                json.loads(line)
                for line in (Path(tmp) / "rpc_requests.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ],
        }
        if funded:
            result["preflight"] = comparison.preflight(
                config["name"], ROOT / "networks.json", rpc_profile=config
            )
        if output:
            write(output, result)
        print(json.dumps(result, indent=2))
        if not all(results.values()):
            raise ValueError("One or more required read-only capability probes failed")


def reconcile(args):
    if not args.services_stopped:
        raise ValueError(
            "Stop native services first, then attest with --services-stopped"
        )
    root, p = load_plan(args.campaign)
    job = next(j for j in p["jobs"] if j["attempt_id"] == args.attempt)
    directory = root / job["attempt_id"] / "j"
    with execution_lock():
        config = resolve(job["rpc_profile"], args.profile_config)
        bound = read(root / ("bound_" + job["rpc_profile"] + ".json"))
        if bound["endpoint_fingerprint"] != endpoint_fingerprint(config):
            raise ValueError("Reconciliation must use the pinned endpoint")
        if attempt_status(root, job) == "completed":
            raise ValueError("Completed attempt needs no failure reconciliation")
        if not (root / "states" / (job["attempt_id"] + ".json")).exists():
            raise ValueError("Attempt never started")
        txdir = directory / "transactions"
        events = list(txdir.glob("0x*.json"))
        if events:
            gateway = Gateway(config, txdir, job)
            gateway.reconcile()
            if any(
                read(f)["status"] in {"intent", "accepted", "uncertain"} for f in events
            ):
                raise ValueError(
                    "Unresolved submissions remain; use audited nonce recovery, never delete evidence"
                )
        directory.mkdir(parents=True, exist_ok=True)
        write(
            directory / "reconciled.json",
            {
                "failed_attempt": True,
                "transaction_count": len(events),
                "observed_epoch": time.time(),
                "no_automatic_replay": True,
            },
        )
        from src.failures import explain

        state = read(root / "states" / (job["attempt_id"] + ".json"))
        finding = {
            "observed_epoch": time.time(),
            "stage": "reconciliation",
            **explain(directory, state),
            "transaction_outcomes": {
                read(f)["transaction_hash"]: read(f)["status"] for f in events
            },
            "training_failure_preserved": True,
        }
        with (directory / "failure_followups.jsonl").open(
            "a", encoding="utf-8"
        ) as handle:
            handle.write(json.dumps(finding, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())


def main():
    from src.runtime_config import load_runtime_env

    load_runtime_env()
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env.rpc", override=False)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile-config", default=str(DEFAULT))
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("profiles")
    c = sub.add_parser("check")
    c.add_argument("--profile", required=True)
    c.add_argument("--funded", action="store_true")
    c.add_argument("--output")
    c = sub.add_parser("plan")
    c.add_argument("--output", required=True)
    c.add_argument("--profiles", nargs="+")
    c.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    c.add_argument("--repetitions", type=int, default=10)
    c.add_argument("--stage", choices=["smoke", "pilot", "main"], default="main")
    c.add_argument("--random-seed", type=int, default=2026)
    c.add_argument("--session-repeats", type=int, default=2)
    c.add_argument("--extend-from")
    c.add_argument("--remaining-from", help="New software-version campaign of only unstarted matching conditions")
    c.add_argument("--analysis-policy", default=str(ROOT / "campaign_policy.json"))
    c = sub.add_parser("run")
    c.add_argument("--campaign", required=True)
    c.add_argument("--max-attempts", type=int, default=1)
    c.add_argument(
        "--failure-policy", choices=["continue-safe", "stop"], default="continue-safe"
    )
    c.add_argument("--session", type=int)
    c.add_argument("--quarantine-networks", nargs="+", choices=["hedera-testnet"], help="Explicitly isolate closed-gateway unresolved Hedera attempts; never select Hedera jobs")
    c.add_argument("--port", type=int, default=8765)
    c = sub.add_parser("status")
    c.add_argument("--campaign", required=True)
    c = sub.add_parser("reconcile")
    c.add_argument("--campaign", required=True)
    c.add_argument("--attempt", required=True)
    c.add_argument("--services-stopped", action="store_true")
    c = sub.add_parser("report")
    c.add_argument("--campaign", required=True)
    c.add_argument("--output", required=True)
    c = sub.add_parser("report-multi")
    c.add_argument("--campaigns", nargs="+", required=True)
    c.add_argument("--output", required=True)
    args = parser.parse_args()
    try:
        if args.command == "profiles":
            print(
                json.dumps(
                    [
                        public_identity(n, args.profile_config)
                        for n in catalog(args.profile_config)
                    ],
                    indent=2,
                )
            )
        elif args.command == "plan":
            plan(args)
        elif args.command == "run":
            execute(args)
        elif args.command == "check":
            check(args.profile, args.profile_config, args.funded, args.output)
        elif args.command == "reconcile":
            reconcile(args)
        elif args.command == "status":
            root, p = load_plan(args.campaign)
            print(
                json.dumps(
                    [{**j, "status": attempt_status(root, j)} for j in p["jobs"]],
                    indent=2,
                )
            )
        elif args.command in {"report", "report-multi"}:
            from src.stability import report

            report(
                args.campaigns if args.command == "report-multi" else args.campaign,
                args.output,
            )
    except Exception as exc:
        # Provider/library exceptions can embed credential-bearing URLs. Never print them.
        print(
            f"Campaign command failed: {type(exc).__name__}. Inspect sanitized artifacts, profile configuration, and runbook. No automatic replay."
        )
        if isinstance(exc, ValueError) and str(exc).startswith(
            (
                "Missing credential environment variable:",
                "Frozen software, configuration",
                "Endpoint/credentials changed",
                "Campaign plan hash mismatch",
                "Use artifacts/comparison",
                "Stop services and reconcile",
                "Unresolved submissions remain",
                "Finish or reconcile",
                "Extension requires",
            )
        ):
            print(str(exc))
        raise SystemExit(1) from None


if __name__ == "__main__":
    main()

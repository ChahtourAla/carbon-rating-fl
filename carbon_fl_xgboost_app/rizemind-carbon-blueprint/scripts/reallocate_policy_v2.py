"""Reuse sealed experiment contributions under the inverse-Gini policy.

Offline policy counterfactuals only. No fit, predict, coalition reconstruction,
Shapley computation, production ledger writes or settlement operations.
"""

import argparse
import csv
import json
import statistics
from fractions import Fraction as F
from pathlib import Path

from scripts import reward_workflow_v1 as wf
from src.rewards.budget import canonical_hash
from src.rewards.evidence import json_bytes
from src.rewards.inverse_gini_v2 import POLICY, VERSION, allocate_v2, load_policy_v2
from src.rewards.rounding import tie_break_order
from src.rewards.storage import canonical_record

ROOT = Path(__file__).resolve().parents[1]
VALIDATION = ROOT / "reward_validation"
AGENCIES = ("calyx", "bezero", "sylvera")
SEEDS = (42, 123, 777, 1001)
INPUTS = {}


def raw(path):
    path = Path(path)
    value = wf.native_path(path).read_bytes()
    sha = wf.digest(value)
    assert INPUTS.setdefault(str(path), sha) == sha, "source changed while reading"
    return value


def read(path):
    return json.loads(raw(path))


def seal(root, filename="result_manifest.json"):
    doc = read(root / filename)
    assert canonical_hash(doc["payload"]) == doc["canonical_sha256"]
    return doc["payload"]["files"]


def sealed(root, relative, files):
    data = raw(root / relative)
    assert wf.digest(data) == files[relative], relative
    return json.loads(data)


def fraction(value):
    return (
        F(value["numerator"], value["denominator"])
        if isinstance(value, dict)
        else F(value)
    )


def independent_split(budget, weights, order):
    """Independent floor/remainder audit, not the production rounding helper."""
    total = sum(weights.values(), F())
    if not total:
        assert budget == 0
        return dict.fromkeys(weights, 0)
    ideals = {p: F(budget) * q / total for p, q in weights.items()}
    amounts = {p: v.numerator // v.denominator for p, v in ideals.items()}
    residual = budget - sum(amounts.values())
    ranked = sorted(weights, key=lambda p: (-(ideals[p] - amounts[p]), order.index(p)))
    for p in ranked[:residual]:
        amounts[p] += 1
    assert sum(amounts.values()) == budget
    return amounts


def audit_plan(round_id, budget, ids, signed, basic_ids, bonus_ids, order, inverse):
    eligible = tuple(p for p in order if p in basic_ids)
    scores = (
        {p: max(signed[p], F()) if p in bonus_ids else F() for p in eligible}
        if round_id > 1
        else dict.fromkeys(eligible, F())
    )
    total = sum(scores.values(), F())
    normalized = None
    if not eligible:
        weights = {"retained": F(1)}
    elif round_id == 1:
        weights = {"basic": F(1)}
    elif not total:
        weights = {"basic": F(1, 5), "retained": F(4, 5)}
    else:
        n = len(eligible)
        normalized = (
            sum((abs(a - b) for a in scores.values() for b in scores.values()), F())
            / (2 * (n - 1) * total)
            if n > 1
            else F()
        )
        alpha = F(2, 5) - normalized / 5 if inverse else F(1, 5) + normalized / 5
        weights = {"basic": alpha, "bonus": 1 - alpha}
    pools = independent_split(budget, weights, tuple(weights))
    basic_pool, bonus_pool = pools.get("basic", 0), pools.get("bonus", 0)
    basic = (
        independent_split(basic_pool, dict.fromkeys(eligible, F(1)), eligible)
        if eligible
        else {}
    )
    offset = basic_pool % len(eligible) if eligible else 0
    bonus_order = eligible[offset:] + eligible[:offset]
    bonus = independent_split(bonus_pool, scores, bonus_order) if total else {}
    return (
        {
            p: (basic.get(p, 0), bonus.get(p, 0), basic.get(p, 0) + bonus.get(p, 0))
            for p in ids
        },
        pools.get("retained", 0),
        normalized,
    )


def catalog():
    full = VALIDATION / "v7_100_reward_units_20261117_01"
    cases = [
        dict(
            category="data",
            target="none",
            condition="100%",
            seed=s,
            summary=full / f"seed{s}_verified_units.json",
        )
        for s in SEEDS
    ]
    for seed in SEEDS:
        for label, percent in (
            ("moderate", "50%"),
            ("strong", "25%"),
            ("ten_percent", "10%"),
            ("five_percent", "5%"),
        ):
            folder = (
                "sylvera_restriction_results_20261123_01"
                if label in ("moderate", "strong")
                else "sylvera_low_data_results_20261128_01"
            )
            if seed == 42 and label == "five_percent":
                folder = "s42_5pct_replacement_20261128_01"
            cases.append(
                dict(
                    category="data",
                    target="sylvera",
                    condition=percent,
                    seed=seed,
                    summary=VALIDATION
                    / folder
                    / f"seed{seed}_{label}_verified_units.json",
                )
            )
    agency_root = VALIDATION / "agency_v2_20261129_01"
    outcomes = read(agency_root / "REWARD_OUTCOMES.json") + [
        read(agency_root / "RECOVERY_REWARD_OUTCOME.json")
    ]
    for entry in outcomes:
        if entry["status"] != "verified_nonpayable_reward_units":
            continue
        case = entry["case"]
        percent = dict(
            moderate="50%", strong="25%", ten_percent="10%", five_percent="5%"
        )[case["condition"]]
        cases.append(
            dict(
                category="data",
                target=case["agency"],
                condition=percent,
                seed=case["seed"],
                summary=Path(entry["root"])
                / f"seed{case['seed']}_{case['condition']}_verified_units.json",
            )
        )
    assert len(cases) == 52
    assert len({(c["target"], c["condition"], c["seed"]) for c in cases}) == 52
    return cases


def ledger_games(case):
    summary_file = case["summary"]
    # Parent study delivery seal pins the summary, including recovery identities.
    for parent in (summary_file.parent, *summary_file.parents):
        if parent == ROOT:
            raise AssertionError("no sealed study summary")
        names = [
            n
            for n in ("DELIVERY_FILE_MANIFEST.json", "result_manifest.json")
            if (parent / n).exists()
        ]
        found = False
        for name in names:
            files = seal(parent, name)
            relative = summary_file.relative_to(parent).as_posix()
            if relative in files:
                summary = sealed(parent, relative, files)
                found = True
                break
        if found:
            break
    assert summary["status"] == "verified_nonpayable_reward_units"
    identity = summary["identity"]
    assert (
        identity["seed"] == case["seed"] and identity["policy_version"] == "adaptive_v1"
    )
    for field in (
        "ledger_reference",
        "result_manifest_reference",
        "resolved_reference",
    ):
        ref = summary[field]
        assert wf.digest(raw(ref["path"])) == ref["sha256"]
    root = Path(summary["result_manifest_reference"]["path"]).parent
    files = seal(root)
    ledger_path = Path(summary["ledger_reference"]["path"])
    games, totals = [], {p: [0, 0, 0] for p in AGENCIES}
    with wf.readonly_ledger(ledger_path) as copied_ledger:
        db = copied_ledger._connection
        db.execute("PRAGMA query_only=ON")
        assert db.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        bindings = db.execute(
            "SELECT experiment_id,attempt_id,scope FROM runs"
        ).fetchall()
        assert bindings == [
            (identity["experiment_id"], identity["run_id"], "simulation")
        ]
        rows = db.execute(
            "SELECT round_id,content_hash,payload,state,payable,calculation_id,budget_units,allocated_units,retained_units FROM allocations ORDER BY round_id"
        ).fetchall()
        assert [r[0] for r in rows] == list(range(1, summary["rounds"] + 1))
        for (
            round_id,
            content_hash,
            payload,
            state,
            payable,
            calculation_id,
            budget,
            allocated,
            retained,
        ) in rows:
            assert wf.digest(payload.encode()) == content_hash
            assert state == "finalized_unpaid" and payable == 0 and budget == 10000
            allocation = sealed(root, f"round_{round_id:06d}_allocation.json", files)
            assert allocation["allocation_id"] == calculation_id
            assert allocation["request"]["identity"] == identity
            assert allocation["request"]["round_id"] == round_id
            assert (
                allocation["budget_units"] == budget
                and allocation["retained_units"] == retained
            )
            lines = db.execute(
                "SELECT participant_id,basic_eligible,bonus_eligible,basic_units,bonus_units,total_units,signed_json FROM allocation_lines WHERE content_hash=? ORDER BY participant_id",
                (content_hash,),
            ).fetchall()
            assert {r[0] for r in lines} == set(AGENCIES)
            basic_ids, bonus_ids = (
                tuple(r[0] for r in lines if r[1]),
                tuple(r[0] for r in lines if r[2]),
            )
            if round_id > 1:
                shapley = sealed(root, f"round_{round_id:06d}_shapley.json", files)
                assert canonical_hash(shapley) == allocation["attribution_sha256"]
                assert shapley == allocation["source_attribution"]
                assert (
                    shapley["status"] == "complete" and shapley["efficiency_verified"]
                )
                signed = {
                    p["participant_id"]: fraction(p["signed_value"])
                    for p in shapley["contributions"]
                }
                assert sum(signed.values()) == fraction(shapley["sum_signed"])
                for p in shapley["contributions"]:
                    assert p["basic_eligible"] == (p["participant_id"] in basic_ids)
                    assert p["bonus_eligible"] == (p["participant_id"] in bonus_ids)
                for p, _, _, b, q, t, saved_signed in lines:
                    assert saved_signed == canonical_record(signed[p])
                    payment = next(
                        x for x in allocation["payments"] if x["participant_id"] == p
                    )
                    assert (b, q) == (payment["basic_units"], payment["bonus_units"])
            else:
                signed = None
                assert dict(allocation["payments"]) == {
                    p: t for p, _, _, _, _, t, _ in lines
                }
            assert sum(r[5] for r in lines) == allocated
            expected = {p: (b, q, t) for p, _, _, b, q, t, _ in lines}
            for p, values in expected.items():
                totals[p] = [a + b for a, b in zip(totals[p], values, strict=True)]
            games.append(
                dict(
                    round=round_id,
                    signed=signed,
                    basic=basic_ids,
                    bonus=bonus_ids,
                    order=tuple(allocation["tie_order"]),
                    expected=expected,
                    retained=retained,
                    source_sha256=files[f"round_{round_id:06d}_allocation.json"],
                )
            )
    assert totals == {
        p: [
            summary["participants"][p][k]
            for k in ("basic_units", "bonus_units", "total_units")
        ]
        for p in AGENCIES
    }
    assert sum(g["retained"] for g in games) == summary["retained_units"]
    return {
        **case,
        "summary": str(summary_file),
        "source_run": identity["run_id"],
    }, games


def csv_games(root, filename, group_fields):
    files = seal(root)
    data = raw(root / filename)
    assert wf.digest(data) == files[filename]
    grouped = {}
    for row in csv.DictReader(data.decode("utf-8").splitlines()):
        key = tuple(row[k] for k in group_fields)
        group = grouped.setdefault(key, {})
        assert row["agency"] not in group
        group[row["agency"]] = row
    for key, rows in grouped.items():
        assert set(rows) == set(AGENCIES)
        one = next(iter(rows.values()))
        r = int(one["round"])
        assert len({x["retained_units"] for x in rows.values()}) == 1
        yield (
            key,
            dict(
                round=r,
                signed={p: F(row["signed_exact"]) for p, row in rows.items()}
                if r > 1
                else None,
                basic=AGENCIES,
                bonus=tuple(
                    p for p, row in rows.items() if r > 1 and F(row["signed_exact"]) > 0
                ),
                order=tie_break_order(tuple(sorted(AGENCIES)), r),
                expected={
                    p: tuple(
                        int(row[k])
                        for k in ("basic_units", "bonus_units", "total_units")
                    )
                    for p, row in rows.items()
                },
                retained=int(one["retained_units"]),
                source_sha256=wf.digest(
                    json_bytes(
                        dict(
                            source_root=str(root.resolve()),
                            source_manifest_sha256=INPUTS[
                                str(root / "result_manifest.json")
                            ],
                            source_file_sha256=files[filename],
                            key=key,
                            rows=rows,
                        )
                    )
                ),
            ),
        )


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def validate_output(output):
    output = output.resolve()
    assert output.is_relative_to(VALIDATION.resolve()), (
        "output outside research workspace"
    )
    assert not output.exists(), "output already exists; never overwrite"
    for parent in output.parents:
        assert not any(
            (parent / name).exists()
            for name in ("result_manifest.json", "DELIVERY_FILE_MANIFEST.json")
        ), "output inside sealed historical evidence"
        if parent == VALIDATION.resolve():
            break


def run(output):
    validate_output(output)
    for path in (
        Path(__file__),
        ROOT / "src/rewards/inverse_gini_v2.py",
        ROOT / "reward_configs/adaptive_inverse_gini_v2.json",
    ):
        raw(path)
    load_policy_v2(ROOT / "reward_configs/adaptive_inverse_gini_v2.json")
    cases = catalog()
    output.mkdir(parents=True)
    per_seed, allocations, sources, comparisons = [], [], [], []
    full = VALIDATION / "usefulness_checkpoint_20261129_01"

    def consume(meta, games):
        games = list(games)
        assert games and len({g["round"] for g in games}) == len(games)
        sums = {p: [0, 0, 0] for p in AGENCIES}
        old_sums = {p: [0, 0, 0] for p in AGENCIES}
        signed_values = {p: [] for p in AGENCIES}
        retained = old_retained = 0
        for game in games:
            r, signed, order = game["round"], game["signed"], game["order"]
            old, old_keep, _ = audit_plan(
                r, 10000, AGENCIES, signed, game["basic"], game["bonus"], order, False
            )
            assert old == game["expected"] and old_keep == game["retained"], (
                meta,
                r,
                "old-policy mismatch",
            )
            record = allocate_v2(
                round_id=r,
                budget_units=10000,
                participant_ids=AGENCIES,
                signed=tuple(sorted(signed.items())) if signed is not None else None,
                basic_eligible=game["basic"],
                bonus_eligible=game["bonus"],
                source_sha256=game["source_sha256"],
                reference_tie_order=order,
            )
            value = record["payload"]
            expected, keep, normalized = audit_plan(
                r, 10000, AGENCIES, signed, game["basic"], game["bonus"], order, True
            )
            assert canonical_hash(value) == record["canonical_sha256"]
            assert value["retained_units"] == keep == old_keep
            if normalized is not None:
                assert F(value["normalized_contribution_gini_exact"]) == normalized
                assert F(value["basic_fraction_exact"]) == F(2, 5) - normalized / 5
            for payment in value["payments"]:
                p = payment["participant_id"]
                amounts = tuple(
                    payment[k] for k in ("basic_units", "bonus_units", "total_units")
                )
                assert amounts == expected[p]
                if r == 1:
                    assert amounts == old[p]
                if r > 1:
                    signed_values[p].append(signed[p])
                    if signed[p] <= 0:
                        assert payment["bonus_units"] == 0
                sums[p] = [a + b for a, b in zip(sums[p], amounts, strict=True)]
                old_sums[p] = [a + b for a, b in zip(old_sums[p], old[p], strict=True)]
                allocations.append(
                    dict(
                        **meta,
                        round=r,
                        agency=p,
                        signed_exact=str(signed[p]) if r > 1 else "not_applicable",
                        basic_units=amounts[0],
                        bonus_units=amounts[1],
                        total_units=amounts[2],
                        retained_units=keep,
                        basic_fraction_exact=value["basic_fraction_exact"],
                        normalized_gini_exact=value[
                            "normalized_contribution_gini_exact"
                        ],
                        old_basic_units=old[p][0],
                        old_bonus_units=old[p][1],
                        old_total_units=old[p][2],
                        source_sha256=game["source_sha256"],
                        allocation_sha256=record["canonical_sha256"],
                    )
                )
            retained += keep
            old_retained += old_keep
            with (output / "allocation_records.jsonl").open(
                "a", encoding="utf-8"
            ) as stream:
                stream.write(
                    json.dumps(dict(context=meta, **record), sort_keys=True) + "\n"
                )
        for p in AGENCIES:
            phi = signed_values[p]
            per_seed.append(
                dict(
                    **meta,
                    agency=p,
                    accounted_rounds=len(games),
                    basic_units=sums[p][0],
                    bonus_units=sums[p][1],
                    total_units=sums[p][2],
                    basic_virtual=sums[p][0] / 100,
                    bonus_virtual=sums[p][1] / 100,
                    total_virtual=sums[p][2] / 100,
                    basic_per_round=sums[p][0] / (100 * len(games)),
                    bonus_per_round=sums[p][1] / (100 * len(games)),
                    total_per_round=sums[p][2] / (100 * len(games)),
                    signed_mean_exact=str(sum(phi) / len(phi)),
                    positive=sum(v > 0 for v in phi),
                    zero=sum(v == 0 for v in phi),
                    negative=sum(v < 0 for v in phi),
                    old_basic_units=old_sums[p][0],
                    old_bonus_units=old_sums[p][1],
                    old_total_units=old_sums[p][2],
                    reward_change_per_round=(sums[p][2] - old_sums[p][2])
                    / (100 * len(games)),
                )
            )
        assert sum(x[2] for x in sums.values()) + retained == len(games) * 10000
        comparisons.append(
            dict(
                **meta,
                rounds=len(games),
                approved_units=len(games) * 10000,
                allocated_units=sum(x[2] for x in sums.values()),
                retained_units=retained,
                old_retained_units=old_retained,
            )
        )
        print(json.dumps(dict(completed=meta, rounds=len(games))), flush=True)

    for case in cases:
        meta, games = ledger_games(case)
        sources.append(meta)
        consume(
            {
                k: meta[k]
                for k in ("category", "target", "condition", "seed", "source_run")
            },
            games,
        )
    plan = read(full / "LOCAL_EFFORT_PLAN.json")
    for case in plan["cases"]:
        root = Path(case["output"])
        groups = [
            g
            for _, g in csv_games(
                root, "REWARD_DIAGNOSTICS.csv", ("seed", "condition", "round")
            )
        ]
        assert len(groups) == read(root / "VERIFIED_RESULT.json")["rounds"]
        consume(
            dict(
                category="local_training",
                target=case["condition"].rsplit("_", 1)[0]
                if case["condition"] != "reference"
                else "none",
                condition=case["condition"].rsplit("_", 1)[-1]
                if case["condition"] != "reference"
                else "4",
                seed=case["seed"],
                source_run=case["run_id"],
            ),
            groups,
        )
    for kind in ("update_strength", "fixed_local_rounds"):
        roots = (
            [full / "results_cached_v2"]
            if kind == "update_strength"
            else [full / "fixed_local_rounds" / f"s{s}" for s in SEEDS]
        )
        for root in roots:
            filename, level = (
                ("ROUND_DIAGNOSTICS.csv", "strength")
                if kind == "update_strength"
                else ("REWARD_DIAGNOSTICS.csv", "local_rounds")
            )
            groups = {}
            for key, game in csv_games(
                root, filename, ("seed", "target", level, "round")
            ):
                groups.setdefault(key[:3], []).append(game)
            for (seed, target, condition), games in groups.items():
                consume(
                    dict(
                        category=kind,
                        target=target,
                        condition=condition,
                        seed=int(seed),
                        source_run="saved_fixed_context:" + str(root),
                    ),
                    games,
                )
    means = []
    for key in sorted(
        {(r["category"], r["target"], r["condition"], r["agency"]) for r in per_seed}
    ):
        selected = [
            r
            for r in per_seed
            if (r["category"], r["target"], r["condition"], r["agency"]) == key
        ]
        assert {r["seed"] for r in selected} == set(SEEDS) and len(selected) == 4
        means.append(
            dict(
                zip(("category", "target", "condition", "agency"), key, strict=True),
                n=4,
                **{
                    metric + suffix: operation(r[metric] for r in selected)
                    for metric in (
                        "basic_virtual",
                        "bonus_virtual",
                        "total_virtual",
                        "basic_per_round",
                        "bonus_per_round",
                        "total_per_round",
                        "reward_change_per_round",
                    )
                    for suffix, operation in (
                        ("_mean", statistics.mean),
                        ("_sample_sd", statistics.stdev),
                    )
                },
            )
        )
    write_csv(output / "PER_SEED_AGENCY_RESULTS_V2.csv", per_seed)
    write_csv(output / "MEAN_SAMPLE_SD_V2.csv", means)
    write_csv(output / "ROUND_ALLOCATIONS_V2.csv", allocations)
    write_csv(output / "BUDGET_RECONCILIATION_V2.csv", comparisons)
    for path, sha in INPUTS.items():
        assert wf.digest(wf.native_path(Path(path)).read_bytes()) == sha, path
    result = dict(
        status="verified_offline_policy_v2_reallocation",
        policy=POLICY,
        policy_sha256=canonical_hash(POLICY),
        seeds=SEEDS,
        unavailable_seeds={
            "2026": "no eligible completed source in these saved experiments"
        },
        saved_training_histories_reallocated=len(cases) + len(plan["cases"]),
        all_game_count=len(allocations) // 3,
        training_launched=0,
        shapley_recomputed=False,
        old_ledgers_modified=False,
        new_production_ledgers_created=0,
        original_authorizations_reused_as_v2_authority=False,
        settlement_authority=False,
        nonpayable=True,
        summaries=means,
        per_seed=per_seed,
        reconciliation=comparisons,
        source_hashes=INPUTS,
    )
    (output / "POLICY_V2_RESULTS.json").open("xb").write(json_bytes(result))
    files = {
        str(p.relative_to(output)).replace("\\", "/"): wf.digest(p.read_bytes())
        for p in output.iterdir()
        if p.is_file()
    }
    payload = dict(schema_version="policy_reallocation_delivery_v2", files=files)
    (output / "result_manifest.json").open("xb").write(
        json_bytes(dict(payload=payload, canonical_sha256=canonical_hash(payload)))
    )
    print(
        json.dumps(
            dict(
                status=result["status"],
                games=result["all_game_count"],
                histories=result["saved_training_histories_reallocated"],
            )
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--execute-approved-reallocation", action="store_true")
    args = parser.parse_args()
    if not args.execute_approved_reallocation:
        print(
            json.dumps(
                dict(
                    status="execution_disabled", policy_version=VERSION, training=False
                )
            )
        )
        return
    run(args.output.resolve())


if __name__ == "__main__":
    main()

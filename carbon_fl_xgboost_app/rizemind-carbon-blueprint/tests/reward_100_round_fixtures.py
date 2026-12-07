"""Generated-only capacity and unchanged-stopping demonstrations; no research data."""

from pathlib import Path
from unittest.mock import patch

from scripts import reward_workflow_v1 as wf
from src.rewards.comparison import compare_policies
from src.rewards.evidence import document, json_bytes, read_json
from src.rewards.fairness import analyze_fairness
from src.rewards.settlement import prepare_settlement, validate_settlement_draft
from tests import reward_workflow_fixtures as fixtures
from tests.test_reward_completion import CompletionTests, write


def v7_early_case(root):
    original = fixtures.make_bundle

    def generated(bundle, **kwargs):
        original(bundle, rounds=100, early_stop=True)
        manifest = read_json((bundle / "manifest.json").read_bytes())
        manifest["stopping"] = dict(patience=15, minimum_cycles=15, min_delta=1e-12)
        (bundle / "manifest.json").write_bytes(json_bytes(manifest))

    with patch.object(fixtures, "make_bundle", side_effect=generated):
        return fixtures.fixture(Path(root), prospective=True)


def capacity_case(root):
    """100 complete exact games/ledger workflow via the declared synthetic adapter.

    This does not claim that fake model JSON is a V7 model or establish V7 parity.
    Genuine generated V7 capture/prediction parity is tested in v7_early_case.
    """
    helper = CompletionTests()
    helper.setUp()
    try:
        completion = helper.case(maximum=100)
        completion = helper.config_edit(
            patience=15, minimum_cycles=15, min_delta="1e-12"
        )
        # A completed maximum-round fixture may select an earlier checkpoint.
        # Ten terminal non-improvements are below the unchanged patience of 15.
        for round_id in range(91, 101):
            name = f"round_{round_id}.json"
            observed = read_json((helper.root / name).read_bytes())
            observed["score"] = 90
            ref = write(helper.root, name, observed)
            helper.data["rounds"][round_id - 1]["record"] = document(ref)
        selected = dict(
            path="model_90.json",
            sha256=wf.digest((helper.root / "model_90.json").read_bytes()),
        )
        completion = helper.edit(best_round=90, selected=selected)
        assert completion.status == "verified_offline", completion.messages
        settlement = prepare_settlement(
            helper.ledger,
            helper.identity,
            helper.adapter,
            terminal_reference=helper.pin,
            prior_assessment=completion,
        )
        draft = settlement.draft
        revalidated = validate_settlement_draft(
            draft,
            helper.ledger,
            helper.identity,
            helper.adapter,
            terminal_reference=helper.pin,
        )
        fairness = analyze_fairness(
            helper.ledger,
            helper.identity,
            helper.adapter,
            terminal_reference=helper.pin,
        )
        comparison = compare_policies(
            helper.ledger,
            helper.identity,
            helper.adapter,
            terminal_reference=helper.pin,
        )
        assert revalidated.status == "draft_nonpayable"
        assert fairness.status == "verified_descriptive", fairness.reasons
        assert comparison.status == "verified_nonpayable_comparison", comparison.reasons
        snapshot = helper.ledger.read_run_snapshot(helper.identity)
        assert len(snapshot.allocations) == 100
        # Same record is idempotent; it must not add another payment line.
        first = snapshot.allocations[0].allocation
        helper.ledger.save_allocation(first)
        accumulated = completion.accumulation
        output = wf.new_output(root)
        output.mkdir()
        for name, value in (
            ("completion", completion),
            ("settlement", settlement),
            ("fairness", fairness),
            ("comparison", comparison),
        ):
            wf.save(output, name + ".json", value)
        summary = dict(
            schema_version="synthetic_100_round_capacity_v1",
            evidence_kind="exact_game_fixture_not_real_V7",
            rounds=100,
            selected_round=90,
            adaptive_games=99,
            coalition_scores=sum(
                len(a.allocation.source_attribution.source_utilities.scores)
                for a in snapshot.allocations[1:]
            ),
            participant_lines=sum(
                len(a.allocation.payments) for a in snapshot.allocations
            ),
            budget_units=accumulated.total_budget_units,
            allocated_units=accumulated.total_allocated_units,
            retained_units=accumulated.total_retained_units,
            completion_status=completion.status,
            settlement_status=settlement.status,
            payable=draft.payable,
            nonpayable=True,
        )
        wf.save(output, "capacity.json", summary)
        wf.seal(output)
        return summary
    finally:
        helper.doCleanups()

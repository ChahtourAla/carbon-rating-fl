import contextlib
import gzip
import io
import json
import os
import tempfile
import threading
import unittest
import urllib.error
from collections import Counter, defaultdict
from decimal import Decimal
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from eth_account import Account
from web3 import Web3

from src import campaign
from src.dashboard import build
from src.observability import phase
from src.providers import catalog, public_identity, resolve
from src.rpc_audit import Gateway, serve
from src.stability import describe, paired, report, summarize, wilson
from src.v7_bundle import read, sha, write


class ProviderTests(unittest.TestCase):
    def test_gateway_decodes_actual_gzip_http_response(self):
        import brotli

        codec = ["gzip"]

        class Compressed(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                payload = b'{"jsonrpc":"2.0","id":1,"result":"0x4cef52"}'
                body = (gzip.compress if codec[0] == "gzip" else brotli.compress)(
                    payload
                )
                self.send_response(200)
                self.send_header("Content-Encoding", codec[0])
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        server = ThreadingHTTPServer(("127.0.0.1", 0), Compressed)
        worker = threading.Thread(target=server.serve_forever, daemon=True)
        worker.start()
        try:
            with tempfile.TemporaryDirectory() as root:
                config = resolve("local")
                config["rpc_url"] = f"http://127.0.0.1:{server.server_address[1]}"
                gateway = Gateway(config, root, {})
                for encoding in ("gzip", "br"):
                    codec[0] = encoding
                    result = gateway.upstream("eth_chainId", [])
                    self.assertEqual(result["result"], "0x4cef52")
                records = (Path(root) / "rpc_requests.jsonl").read_text().splitlines()
                self.assertEqual(len(records), 2)
        finally:
            server.shutdown()
            server.server_close()

    def test_all_public_candidates_resolve_without_credentials(self):
        root = Path(__file__).resolve().parents[1]
        path = root / "rpc_profiles.public.json"
        candidates = read(root / "public_rpc_candidates.json")["candidates"]
        self.assertEqual(len(catalog(path)), 17)
        with patch.dict(os.environ, {}, clear=True):
            for candidate in candidates:
                config = resolve(candidate["id"], path)
                self.assertEqual(config["rpc_url"], candidate["url"])
                self.assertEqual(config["chain_id"], candidate["chain_id"])
                self.assertEqual(config["rpc_headers"], {})
                self.assertEqual(
                    config["provider_identity"]["credential_variables"], []
                )
        preconf = public_identity("base-sepolia-preconf", path)
        self.assertEqual(preconf["provider"], "Base")
        self.assertEqual(preconf["endpoint_variant"], "preconfirmation")

    def test_public_campaign_has_850_unique_attempts_and_balanced_positions(self):
        path = Path(__file__).resolve().parents[1] / "rpc_profiles.public.json"
        profiles = {name: public_identity(name, path) for name in catalog(path)}
        jobs = campaign.schedule(profiles)
        self.assertEqual(len(jobs), 850)
        self.assertEqual(len({j["attempt_id"] for j in jobs}), 850)
        self.assertEqual(jobs, campaign.schedule(profiles))
        counts = Counter((j["rpc_profile"], j["seed"]) for j in jobs)
        self.assertEqual(set(counts.values()), {10})
        positions = defaultdict(Counter)
        for job in jobs:
            positions[(job["rpc_profile"], job["seed"])][job["provider_position"]] += 1
        for (name, _), values in positions.items():
            n = sum(
                p["network"] == profiles[name]["network"] for p in profiles.values()
            )
            observed = [values[i] for i in range(n)]
            self.assertLessEqual(max(observed) - min(observed), 1)

    def test_stale_attempt_route_cannot_reach_another_attempt_gateway(self):
        import urllib.request

        with tempfile.TemporaryDirectory() as root:
            gateway = Gateway(resolve("local"), root, {})
            gateway.request = MagicMock(return_value={"result": "ok"})
            server = serve(gateway, 0, host="127.0.0.1", route="/current-attempt")
            try:
                url = f"http://127.0.0.1:{server.server_address[1]}"
                payload = b'{"jsonrpc":"2.0","id":1,"method":"eth_sendRawTransaction","params":["never-forward"]}'
                req = urllib.request.Request(
                    url + "/old-attempt", payload, {"Content-Type": "application/json"}
                )
                with urllib.request.urlopen(req, timeout=2) as response:
                    self.assertIn("error", json.load(response))
                gateway.request.assert_not_called()
            finally:
                server.shutdown()
                server.server_close()

    def test_flower_bundle_excludes_actual_secrets(self):
        from flwr.cli.build import get_fab_exclude_pathspec

        root = Path(__file__).resolve().parents[1]
        excluded = get_fab_exclude_pathspec((root / ".gitignore").read_bytes())
        self.assertTrue(excluded.match_file(".env"))
        self.assertTrue(excluded.match_file(".env.rpc"))

    def test_observability_preserves_return_and_never_records_input_parameters(self):
        from types import SimpleNamespace

        instance = SimpleNamespace(
            run_config={"v7-observability": True, "v7-rpc-url": "http://127.0.0.1:1/r"}
        )

        @phase("client_fit")
        def compute(self, value):
            return value + 1

        response = MagicMock()
        response.__enter__.return_value.read.return_value = b'{"result":true}'
        with patch(
            "src.observability.urllib.request.urlopen", return_value=response
        ) as opened:
            self.assertEqual(compute(instance, 12983), 12984)
        payload = json.loads(opened.call_args.args[0].data)
        self.assertEqual(payload["params"][0]["kind"], "client_fit")
        self.assertNotIn("12983", json.dumps(payload))
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("src.observability.urllib.request.urlopen") as opened,
        ):
            self.assertEqual(compute(MagicMock(), 1), 2)
            opened.assert_not_called()

    def test_pinned_transport_refuses_redirect_and_does_not_forward_credentials(self):
        calls = []

        class Redirect(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                calls.append(self.path)
                self.send_response(302)
                self.send_header("Location", "/different-endpoint")
                self.end_headers()

            def do_GET(self):
                calls.append(self.path)
                self.send_response(200)
                self.end_headers()

        server = ThreadingHTTPServer(("127.0.0.1", 0), Redirect)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            with tempfile.TemporaryDirectory() as root:
                config = resolve("base-public")
                config["rpc_url"] = f"http://127.0.0.1:{server.server_address[1]}/start"
                config["rpc_headers"] = {"X-API-KEY": "secret"}
                gateway = Gateway(config, root, {})
                with self.assertRaises(urllib.error.HTTPError):
                    gateway.checked_chain()
                self.assertEqual(calls, ["/start"])
                self.assertNotIn(
                    "secret", (Path(root) / "rpc_requests.jsonl").read_text()
                )
        finally:
            server.shutdown()
            server.server_close()

    def test_nine_selected_profiles_and_no_secret_exports(self):
        profiles = catalog()
        self.assertEqual(
            sum(not p.get("excluded_from_default") for p in profiles.values()), 9
        )
        with patch.dict(
            os.environ,
            {
                "RPC_BASE_ALCHEMY_URL": "https://key-as-host.example/private-secret?token=query-secret",
                "RPC_HGRAPH_API_KEY": "header-secret",
            },
        ):
            p = resolve("base-alchemy")
            self.assertIn("private-secret", p["rpc_url"])
            public = json.dumps(public_identity("base-alchemy"))
            for secret in (
                "private-secret",
                "query-secret",
                "key-as-host",
                "header-secret",
            ):
                self.assertNotIn(secret, public)
            self.assertEqual(
                resolve("hedera-hgraph")["rpc_headers"]["X-API-KEY"], "header-secret"
            )

    def test_missing_credentials_and_no_provider_fallback(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(ValueError, "RPC_BASE_ALCHEMY_URL"):
                resolve("base-alchemy")
            self.assertEqual(
                resolve("base-public")["rpc_url"], "https://sepolia.base.org"
            )

    def test_secret_headers_reach_transport_but_not_request_telemetry(self):
        with tempfile.TemporaryDirectory() as root:
            config = resolve("base-public")
            config["rpc_headers"] = {"X-API-KEY": "header-secret"}
            gateway = Gateway(config, root, {"rpc_profile": "test"})
            response = MagicMock()
            response.__enter__.return_value.read.return_value = b'{"result":"0x14a34"}'
            with patch("src.rpc_audit.rpc_urlopen", return_value=response) as urlopen:
                gateway.checked_chain()
            self.assertEqual(
                urlopen.call_args.args[0].get_header("X-api-key"), "header-secret"
            )
            saved = (Path(root) / "rpc_requests.jsonl").read_text()
            self.assertNotIn("header-secret", saved)
            self.assertNotIn("sepolia.base.org", saved)
            self.assertTrue(json.loads(saved)["success"])

    def test_wrong_chain_blocks_before_signing_and_jsonrpc_text_is_redacted(self):
        with tempfile.TemporaryDirectory() as root:
            gateway = Gateway(resolve("base-public"), root, {})
            response = MagicMock()
            response.__enter__.return_value.read.return_value = b'{"result":"0x128"}'
            with patch("src.rpc_audit.rpc_urlopen", return_value=response):
                with self.assertRaisesRegex(ValueError, "chain ID"):
                    gateway.checked_chain()
            response.__enter__.return_value.read.return_value = (
                b'{"error":{"code":-1,"message":"secret/url?key=private"}}'
            )
            with patch("src.rpc_audit.rpc_urlopen", return_value=response):
                value = gateway.upstream("eth_call", ["private-params"])
            self.assertNotIn("private", json.dumps(value))
            for path in Path(root).glob("*"):
                self.assertNotIn("private", path.read_text())

    def test_actual_signed_hexbytes_transport_is_json_serializable_with_headers(self):
        config = resolve("local")
        config["rpc_headers"] = {"Authorization": "Bearer secret"}
        account = Account.from_key("11" * 32)
        signed = account.sign_transaction(
            {
                "chainId": 31337,
                "nonce": 0,
                "to": account.address,
                "gas": 21000,
                "gasPrice": 10,
                "value": 0,
            }
        )
        txhash = "0x" + Web3.keccak(signed.raw_transaction).hex()
        with tempfile.TemporaryDirectory() as root:
            gateway = Gateway(config, root, {})
            response = MagicMock()

            def request(req, **kwargs):
                body = json.loads(req.data)
                if body["method"] == "eth_chainId":
                    result = "0x7a69"
                else:
                    self.assertIsInstance(body["params"][0], str)
                    result = txhash
                response.__enter__.return_value.read.return_value = json.dumps(
                    {"result": result}
                ).encode()
                return response

            with patch("src.rpc_audit.rpc_urlopen", side_effect=request):
                self.assertEqual(gateway.send(signed.raw_transaction)["result"], txhash)


class SchedulingTests(unittest.TestCase):
    def identities(self):
        return {
            name: public_identity(name)
            for name, p in catalog().items()
            if not p.get("excluded_from_default")
        }

    def test_450_unique_deterministic_and_balanced_orders(self):
        profiles = self.identities()
        jobs = campaign.schedule(profiles)
        self.assertEqual(len(jobs), 450)
        self.assertEqual(len({j["attempt_id"] for j in jobs}), 450)
        self.assertEqual(jobs, campaign.schedule(profiles))
        self.assertNotEqual(jobs, campaign.schedule(profiles, random_seed=9))
        groups = defaultdict(Counter)
        for j in jobs:
            groups[(j["seed"], j["rpc_profile"])][j["provider_position"]] += 1
        for counts in groups.values():
            self.assertLessEqual(max(counts.values()) - min(counts.values()), 1)
        self.assertTrue(
            all(
                n == 10
                for n in Counter(
                    (j["network"], j["rpc_profile"], j["seed"]) for j in jobs
                ).values()
            )
        )

    def test_extension_has_no_overlapping_conditions_or_attempt_ids(self):
        profiles = self.identities()
        first = campaign.schedule(profiles)
        extension = campaign.schedule(profiles, repeats=20, start_repeat=10)
        self.assertFalse(
            {j["attempt_id"] for j in first} & {j["attempt_id"] for j in extension}
        )
        self.assertEqual(len(extension), 450)
        for j in extension:
            self.assertGreaterEqual(j["repeat"], 10)


class StatisticalTests(unittest.TestCase):
    def test_known_sample_statistics_and_missing_values(self):
        result = describe([1, None, 2, 3])
        self.assertEqual(result["n"], 3)
        self.assertEqual(Decimal(result["mean"]), 2)
        self.assertEqual(Decimal(result["sample_variance"]), 1)
        self.assertEqual(Decimal(result["sample_sd"]), 1)
        self.assertEqual(Decimal(result["cv"]), Decimal(".5"))
        self.assertIsNone(describe([])["mean"])
        self.assertIsNone(describe([1])["sample_variance"])
        self.assertIsNone(describe([0, 0])["cv"])

    def test_integer_fees_keep_precision_above_float_and_decimal_defaults(self):
        large = 10**60
        result = describe([str(large), str(large + 1), str(large + 2)])
        self.assertEqual(Decimal(result["mean"]), Decimal(large + 1))
        self.assertEqual(Decimal(result["sample_variance"]), 1)

    def test_wilson_zero_failures_does_not_establish_99_percent_reliability(self):
        lo, hi = wilson(10, 10)
        self.assertAlmostEqual(lo, 0.7224672, places=6)
        self.assertAlmostEqual(hi, 1, places=12)
        self.assertEqual(wilson(0, 0), (None, None))

    def rows(self):
        return [
            {
                "study_id": "s",
                "network": "n",
                "rpc_profile": p,
                "seed": seed,
                "protocol_hash": "h",
                "stage": "main",
                "block_id": f"b{r}",
                "started_epoch": 100 + r * 1000,
                "status": "completed",
                "total_runtime_seconds": value,
                "receipt_wait_union_seconds": 1,
                "fee_base_units": "10",
            }
            for p, seed, value in (
                ("a", 42, 10),
                ("b", 42, 15),
                ("a", 123, 1000),
                ("b", 123, 1100),
            )
            for r in range(2)
        ]

    def test_grouping_never_pools_seeds_and_failed_attempts_stay_in_denominator(self):
        rows = self.rows()
        rows.append(
            {**rows[0], "status": "failed_reconciled", "total_runtime_seconds": None}
        )
        policy = {
            "minimum_n": 10,
            "maximum_cv": 0.2,
            "maximum_relative_ci_halfwidth": 0.1,
            "minimum_success_lower_bound": 0.9,
        }
        result = summarize(rows, policy)
        chosen = next(
            r
            for r in result
            if r["rpc_profile"] == "a"
            and r["seed"] == 42
            and r["metric"] == "total_runtime_seconds"
        )
        self.assertEqual(chosen["n"], 2)
        self.assertEqual(chosen["started"], 3)
        self.assertEqual(chosen["failed"], 1)
        self.assertAlmostEqual(chosen["success_rate"], 2 / 3)
        self.assertEqual(Decimal(chosen["mean"]), 10)
        self.assertNotEqual(
            chosen["variation_assessment"], "within_configured_thresholds"
        )

    def test_paired_provider_effects_are_within_seed_and_block(self):
        result = paired(self.rows())
        chosen = [r for r in result if r["metric"] == "total_runtime_seconds"]
        self.assertEqual(
            {r["seed"]: Decimal(r["mean"]) for r in chosen},
            {42: Decimal(-5), 123: Decimal(-100)},
        )
        self.assertTrue(all(r["n"] == 2 for r in chosen))

    def test_pairs_require_completed_outcomes_and_actual_time_proximity(self):
        rows = self.rows()
        rows[0]["status"] = "unresolved"
        rows[1]["started_epoch"] = 9999999
        result = [
            r
            for r in paired(rows)
            if r["seed"] == 42 and r["metric"] == "total_runtime_seconds"
        ][0]
        self.assertEqual(result["n"], 0)
        self.assertEqual(result["excluded_blocks_due_to_incomplete_outcomes"], 1)
        self.assertEqual(
            result["excluded_complete_blocks_due_to_time_or_missing_timestamp"], 1
        )

    def test_constant_and_skewed_samples_have_explicit_ci_methods(self):
        self.assertEqual(Decimal(describe([2] * 10)["sample_sd"]), 0)
        self.assertIn("bootstrap", describe([1] * 9 + [100])["ci_method"])


class CampaignLifecycleTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.patch = patch.object(campaign, "ROOT", self.root)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.freeze = patch.object(campaign, "freeze", return_value={"test": "frozen"})
        self.freeze.start()
        self.addCleanup(self.freeze.stop)
        self.estimates = patch.object(campaign, "estimate", return_value={})
        self.estimates.start()
        self.addCleanup(self.estimates.stop)
        self.policy = self.root / "policy.json"
        write(
            self.policy,
            {
                "minimum_n": 10,
                "maximum_cv": 0.2,
                "maximum_relative_ci_halfwidth": 0.1,
                "minimum_success_lower_bound": 0.9,
            },
        )

    def make_plan(self, name="c", reps=2, extend=None):
        output = self.root / "artifacts/comparison" / name
        args = SimpleNamespace(
            output=str(output),
            profiles=["local"],
            profile_config=campaign.DEFAULT,
            seeds=[42],
            repetitions=reps,
            stage="main",
            random_seed=2026,
            session_repeats=2,
            analysis_policy=self.policy,
            extend_from=extend,
        )
        with contextlib.redirect_stdout(io.StringIO()):
            campaign.plan(args)
        return output

    def test_immutable_plan_tampering_rejected(self):
        folder = self.make_plan()
        p = read(folder / "campaign.json")
        p["jobs"][0]["seed"] = 123
        write(folder / "campaign.json", p)
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            campaign.load_plan(folder)

    def complete(self, options):
        d = Path(options.output) / "j"
        (d / "model").mkdir(parents=True)
        write(d / "completed.json", options.campaign_job)
        model = d / "model/candidate_model.json"
        model.write_text("model")
        write(d / "model/frozen_configuration.json", {"model_sha256": sha(model)})
        write(
            d / "model/reproduction.json",
            {
                "original_v7_probabilities_exact": True,
                "original_v7_best_round_equal": True,
            },
        )

    def test_resume_skips_completed_and_does_not_repeat_failed_attempts(self):
        folder = self.make_plan()
        args = SimpleNamespace(
            campaign=folder,
            profile_config=campaign.DEFAULT,
            max_attempts=1,
            session=None,
            port=18765,
        )
        with patch.object(campaign.comparison, "run", side_effect=self.complete) as run:
            campaign.execute(args)
            campaign.execute(args)
        self.assertEqual(run.call_count, 2)
        self.assertNotEqual(
            run.call_args_list[0].args[0].campaign_job["attempt_id"],
            run.call_args_list[1].args[0].campaign_job["attempt_id"],
        )

    def test_safe_failure_continues_once_and_counts_towards_limit(self):
        folder = self.make_plan(reps=3)
        args = SimpleNamespace(
            campaign=folder,
            profile_config=campaign.DEFAULT,
            max_attempts=2,
            session=None,
            port=18765,
        )
        seen = []

        def run(options):
            seen.append(options.campaign_job["attempt_id"])
            if len(seen) == 1:
                directory = Path(options.output) / "j"
                (directory / "transactions").mkdir(parents=True)
                write(directory / "gateway_closed.json", {"closed": True})
                (directory / "transactions/rpc_requests.jsonl").write_text(
                    '{"success":false,"http_status":401}\n', encoding="utf-8"
                )
                raise RuntimeError("do not copy secret exception text")
            self.complete(options)

        with patch.object(campaign.comparison, "run", side_effect=run):
            campaign.execute(args)
        self.assertEqual(len(seen), 2)
        self.assertEqual(len(set(seen)), 2)
        jobs = read(folder / "campaign.json")["jobs"]
        self.assertEqual(campaign.attempt_status(folder, jobs[0]), "failed_reconciled")
        self.assertEqual(campaign.attempt_status(folder, jobs[1]), "completed")
        self.assertEqual(campaign.attempt_status(folder, jobs[2]), "scheduled")
        self.assertNotIn(
            "secret", (folder / "states" / (seen[0] + ".json")).read_text()
        )

    def test_auto_failure_requires_closed_gateway_no_dispatch_no_transactions(self):
        state = {"status": "failed", "failure_category": "access_rejected"}
        directory = self.root / "isolated"
        directory.mkdir()
        self.assertFalse(campaign.safely_finish_failure(directory, state))
        write(directory / "gateway_closed.json", {"closed": True})
        write(directory / "worker_dispatch.json", {})
        self.assertFalse(campaign.safely_finish_failure(directory, state))
        (directory / "worker_dispatch.json").unlink()
        (directory / "transactions").mkdir()
        write(directory / "transactions/0xabc.json", {"status": "uncertain"})
        self.assertFalse(campaign.safely_finish_failure(directory, state))
        (directory / "transactions/0xabc.json").unlink()
        self.assertFalse(
            campaign.safely_finish_failure(
                directory, {**state, "status": "interrupted"}
            )
        )
        self.assertFalse(
            campaign.safely_finish_failure(
                directory, {**state, "failure_category": "unknown"}
            )
        )
        self.assertTrue(campaign.safely_finish_failure(directory, state))

    def test_partial_attempt_blocks_every_new_submission_until_reconciled(self):
        folder = self.make_plan()
        job = read(folder / "campaign.json")["jobs"][0]
        (folder / job["attempt_id"] / "j").mkdir(parents=True)
        args = SimpleNamespace(
            campaign=folder,
            profile_config=campaign.DEFAULT,
            max_attempts=1,
            session=None,
            port=18765,
        )
        with patch.object(campaign.comparison, "run") as run:
            with self.assertRaisesRegex(ValueError, "reconcile"):
                campaign.execute(args)
        run.assert_not_called()

    def test_explicit_hedera_quarantine_preserves_failure_and_runs_other_network(self):
        folder = self.make_plan("selected")
        other = self.make_plan("held")
        previous = read(other / "campaign.json")
        job = previous["jobs"][0]
        job["network"] = "hedera-testnet"
        write(other / "campaign.json", previous)
        write(other / "plan.sha256", {"sha256": sha(other / "campaign.json")})
        state = other / "states" / (job["attempt_id"] + ".json")
        state.parent.mkdir(parents=True, exist_ok=True)
        write(state, {"status": "failed"})
        closed = other / job["attempt_id"] / "j/gateway_closed.json"
        closed.parent.mkdir(parents=True, exist_ok=True)
        write(closed, {"closed": True})
        args = SimpleNamespace(campaign=folder, profile_config=campaign.DEFAULT,
                               max_attempts=1, session=None, port=18765,
                               quarantine_networks=["hedera-testnet"])
        with patch.object(campaign.comparison, "run", side_effect=self.complete) as run:
            campaign.execute(args)
        self.assertEqual(run.call_count, 1)
        self.assertEqual(read(state)["status"], "failed")
        self.assertFalse((closed.parent / "reconciled.json").exists())
        self.assertEqual(len(list(folder.glob("quarantine_*.json"))), 1)

    def test_other_campaign_unresolved_attempt_also_blocks_execution(self):
        old = self.make_plan("old")
        job = read(old / "campaign.json")["jobs"][0]
        (old / "states").mkdir()
        write(old / "states" / (job["attempt_id"] + ".json"), {"status": "interrupted"})
        folder = self.make_plan("new")
        args = SimpleNamespace(
            campaign=folder,
            profile_config=campaign.DEFAULT,
            max_attempts=1,
            session=None,
            port=18765,
        )
        with patch.object(campaign.comparison, "run") as run:
            with self.assertRaisesRegex(ValueError, "Other campaign"):
                campaign.execute(args)
            run.assert_not_called()

    def test_extension_requires_terminal_parent_and_preserves_study(self):
        folder = self.make_plan()
        with self.assertRaisesRegex(ValueError, "Finish or reconcile"):
            self.make_plan("extension", 4, str(folder))
        for job in read(folder / "campaign.json")["jobs"]:
            d = folder / job["attempt_id"] / "j"
            d.mkdir(parents=True)
            write(d / "reconciled.json", {})
        extension = self.make_plan("extension", 4, str(folder))
        p = read(extension / "campaign.json")
        self.assertEqual(p["study_id"], "c")
        self.assertEqual({j["repeat"] for j in p["jobs"]}, {2, 3})

    def test_report_for_unstarted_plan_is_artifact_only_and_marks_missing(self):
        folder = self.make_plan()
        output = self.root / "report"
        with contextlib.redirect_stdout(io.StringIO()):
            report(folder, output)
        self.assertTrue((output / "same_seed.csv").exists())
        self.assertTrue((output / "requests.csv").exists())
        data = read(output / "dashboard_data.json")
        self.assertTrue(all(r["status"] == "scheduled" for r in data["attempts"]))
        self.assertTrue(all(r["fee_base_units"] is None for r in data["attempts"]))
        page = (output / "dashboard.html").read_text(encoding="utf-8")
        self.assertIn("connect-src 'none'", page)
        self.assertNotIn("fetch(", page)

    def test_combined_report_deduplicates_campaigns_and_keeps_same_attempt_ids_separate(
        self,
    ):
        first = self.make_plan("first")
        second = self.make_plan("second")
        output = self.root / "combined"
        with contextlib.redirect_stdout(io.StringIO()):
            report([first, second, first], output)
        data = read(output / "dashboard_data.json")
        self.assertEqual(len(data["attempts"]), 4)
        self.assertEqual(len({r["attempt_id"] for r in data["attempts"]}), 2)
        self.assertEqual(
            len({(r["campaign_id"], r["attempt_id"]) for r in data["attempts"]}), 4
        )
        self.assertEqual(set(data["campaigns"]), {"first", "second"})
        self.assertEqual(
            {r["study_id"] for r in data["summaries"]}, {"first", "second"}
        )
        self.assertEqual(
            {r["campaign_id"] for r in data["diagnostics"]}, {"first", "second"}
        )
        page = (output / "dashboard.html").read_text(encoding="utf-8")
        self.assertIn("JSON.stringify([r.campaign_id,r.attempt_id])", page)
        self.assertIn("attemptKey(r)===id", page)

    def test_dashboard_escapes_script_content(self):
        write(
            self.root / "dashboard_data.json",
            {"attempts": [{"provider": "</script><script>alert(1)</script>"}]},
        )
        build(self.root)
        html = (self.root / "dashboard.html").read_text(encoding="utf-8")
        self.assertNotIn("</script><script>alert", html)

    def test_report_exports_censored_partial_rounds_without_completed_model(self):
        from src.partial_results import atomic_write

        folder = self.make_plan()
        job = read(folder / "campaign.json")["jobs"][0]
        directory = folder / job["attempt_id"] / "j"
        atomic_write(
            folder / "states" / (job["attempt_id"] + ".json"),
            {
                "status": "failed",
                "error_type": "RuntimeError",
                "started_epoch": 10,
                "end_epoch": 20,
            },
        )
        atomic_write(directory / "reconciled.json", {"failed_attempt": True})
        atomic_write(
            directory / "execution_timing.json",
            {
                "training_start_epoch": 11,
                "training_end_epoch": 19,
                "training_wall_seconds_observed": 8,
            },
        )
        atomic_write(
            directory / "model/partial_progress.json",
            {
                "round": 2,
                "phase": "missing_agency_updates",
                "status": "failed",
                "fully_closed_rounds": 1,
            },
        )
        atomic_write(
            directory / "model/partial_rounds.json",
            [{"round": 1, "status": "complete"}, {"round": 2, "status": "failed"}],
        )
        output = self.root / "partial_report"
        with contextlib.redirect_stdout(io.StringIO()):
            report(folder, output)
        data = read(output / "dashboard_data.json")
        row = data["attempts"][0]
        self.assertTrue(row["runtime_censored"])
        self.assertIsNone(row["total_runtime_seconds"])
        self.assertEqual(row["partial_training_wall_seconds"], 8)
        self.assertEqual(row["fully_closed_rounds_before_failure"], 1)
        self.assertEqual(len(data["partial_rounds"]), 2)
        self.assertTrue((output / "partial_rounds.csv").exists())


if __name__ == "__main__":
    unittest.main()

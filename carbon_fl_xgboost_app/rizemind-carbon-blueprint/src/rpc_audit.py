"""Audited JSON-RPC gateway: captures library-hook and Foundry transactions too.

Signed payloads are forwarded but never persisted. Intent is fsynced BEFORE send.
An uncertain send is never automatically rebroadcast. Runs must use this gateway
for ALL RPC traffic; host and Docker use the same gateway instance.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import logging
import threading
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from eth_account import Account
from hexbytes import HexBytes
from web3 import Web3

from src.networks import integer, receipt_fees
from src.v7_bundle import read, write


def decode_rpc_body(body, encoding=None):
    """Decode provider HTTP content encodings before parsing JSON."""
    encoding = encoding.lower() if isinstance(encoding, str) else ""
    if encoding == "br":
        import brotli

        return brotli.decompress(body)
    if encoding == "gzip" or body.startswith(b"\x1f\x8b"):
        return gzip.decompress(body)
    if encoding == "deflate":
        import zlib

        return zlib.decompress(body)
    return body


def utc():
    return datetime.now(timezone.utc).isoformat()


class NoRPCRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def rpc_urlopen(request, timeout):
    # No cross-endpoint redirects or credential forwarding in a pinned campaign.
    return urllib.request.build_opener(NoRPCRedirect()).open(request, timeout=timeout)


def has_block_hash(receipt):
    value = receipt.get("blockHash") if receipt else None
    return bool(value and integer(value) != 0)


def http_rpc_error(exc):
    """Extract bounded, non-sensitive diagnostics; never persist provider text/data."""
    if not isinstance(exc, urllib.error.HTTPError):
        return {}
    try:
        body = exc.read(65537)
    except (OSError, TimeoutError):
        return {"response_body_unavailable": True}
    diagnostics = {"response_sha256": hashlib.sha256(body).hexdigest()}
    try:
        error = json.loads(body).get("error", {})
        if not isinstance(error, dict) or not isinstance(error.get("code"), int):
            return diagnostics
        diagnostics["rpc_error_code"] = error["code"]
        message = str(error.get("message", "")).lower()
        diagnostics["rpc_error_category"] = next(
            (
                category
                for category, terms in (
                    (
                        "insufficient_funds",
                        ("insufficient funds", "insufficient balance"),
                    ),
                    ("rate_limit", ("rate limit", "too many requests")),
                    ("relay_budget", ("hbar limit", "budget", "spending limit")),
                    ("nonce", ("nonce",)),
                    ("gas_price", ("gas price", "fee cap", "underpriced")),
                    ("gas_limit", ("gas limit", "intrinsic gas")),
                    ("contract_revert", ("revert",)),
                    (
                        "invalid_transaction",
                        ("invalid transaction", "invalid signature"),
                    ),
                )
                if any(term in message for term in terms)
            ),
            "unclassified",
        )
    except (ValueError, AttributeError, UnicodeError):
        pass
    return diagnostics


def transaction_details(raw):
    from eth_account._utils.legacy_transactions import Transaction
    from eth_account.typed_transactions import TypedTransaction

    data = HexBytes(raw)
    tx = (
        TypedTransaction.from_bytes(data).as_dict()
        if data[0] <= 0x7F
        else Transaction.from_bytes(data).as_dict()
    )
    if "chainId" in tx:
        chain_id = int(tx["chainId"])
    else:
        chain_id = (int(tx["v"]) - 35) // 2
    destination = HexBytes(tx.get("to", b""))
    payload = HexBytes(tx.get("data", b""))
    return {
        "sender": Account.recover_transaction(data),
        "nonce": int(tx["nonce"]),
        "gas_limit": int(tx["gas"]),
        "value_base_units": str(int(tx.get("value", 0))),
        "signed_fee_parameters": {
            key: str(int(tx[key]))
            for key in ("gasPrice", "maxFeePerGas", "maxPriorityFeePerGas")
            if key in tx
        },
        "chain_id": chain_id,
        "contract": Web3.to_checksum_address(destination) if destination else None,
        "selector": "0x" + payload[:4].hex() if destination else None,
        "calldata_bytes": len(payload),
        "operation": "contract_deployment" if not destination else "contract_call",
    }


class Gateway:
    def __init__(self, config, directory, context):
        self.config, self.directory, self.context = config, Path(directory), context
        self.directory.mkdir(parents=True, exist_ok=True)
        self.lock = threading.RLock()
        self.current_round = None
        self.rpc_logging_seconds = 0.0
        self.rpc_record_count = 0
        # Expand operation names from our checked-in contract ABIs when available.
        self.selectors = {}
        root = Path(__file__).resolve().parents[1] / "forge" / "out"
        for artifact in root.glob("*/*.json"):
            try:
                for signature, selector in (
                    read(artifact).get("methodIdentifiers", {}).items()
                ):
                    self.selectors["0x" + selector] = signature.split("(")[0]
            except (ValueError, OSError):
                continue

    def upstream(self, method, params):
        payload = json.dumps(
            {"jsonrpc": "2.0", "id": 1, "method": method, "params": params}
        ).encode()
        request = urllib.request.Request(
            self.config["rpc_url"],
            payload,
            {
                "Content-Type": "application/json",
                "User-Agent": "carbon-v7-comparison/1.0",
                **self.config.get("rpc_headers", {}),
            },
        )
        from src.rpc_transport import READ_METHODS

        attempts = 3 if method in READ_METHODS else 1
        request_id = uuid.uuid4().hex
        for attempt in range(attempts):
            started = time.perf_counter()
            try:
                open_rpc = (
                    rpc_urlopen
                    if self.config.get("rpc_telemetry")
                    else urllib.request.urlopen
                )
                with open_rpc(request, timeout=10 if attempts > 1 else 30) as response:
                    body = response.read()
                    body = decode_rpc_body(
                        body, response.headers.get("Content-Encoding")
                    )
                    decoded = json.loads(body)
                    chain_context = {}
                    if method == "eth_chainId" and decoded.get("result") is not None:
                        chain_context["observed_chain_id"] = str(
                            integer(decoded["result"])
                        )
                    if method == "eth_gasPrice" and decoded.get("result") is not None:
                        chain_context["gas_quote_base_units"] = str(
                            integer(decoded["result"])
                        )
                    if method == "eth_getBlockByNumber" and isinstance(
                        decoded.get("result"), dict
                    ):
                        block = decoded["result"]
                        chain_context = {
                            "block_" + k: str(integer(block[k]))
                            for k in (
                                "number",
                                "timestamp",
                                "gasUsed",
                                "gasLimit",
                                "baseFeePerGas",
                            )
                            if block.get(k) is not None
                        }
                    self.record_rpc(
                        method,
                        attempt,
                        started,
                        len(payload),
                        len(json.dumps(decoded).encode()),
                        200,
                        decoded.get("error", {}).get("code"),
                        False,
                        "JSONRPCError" if decoded.get("error") else None,
                        chain_context=chain_context,
                        request_id=request_id,
                    )
                    if decoded.get("error"):
                        self.save(
                            self.directory
                            / ("rpc_error_" + uuid.uuid4().hex + ".json"),
                            dict(
                                self.context,
                                round=self.current_round,
                                observed_utc=utc(),
                                method=str(method),
                                request_id=request_id,
                                http_status=200,
                                rpc_error_code=decoded["error"].get("code"),
                                error_type="JSONRPCError",
                                retried=False,
                                rpc_attempt_seconds=time.perf_counter() - started,
                            ),
                        )
                    if decoded.get("error") and self.config.get("rpc_telemetry"):
                        return {
                            "error": {
                                "code": decoded["error"].get("code"),
                                "message": "Upstream JSON-RPC error; inspect sanitized telemetry",
                            }
                        }
                    return decoded
            except (urllib.error.URLError, TimeoutError, ConnectionError) as exc:
                status = exc.code if isinstance(exc, urllib.error.HTTPError) else None
                diagnostics = http_rpc_error(exc)
                transient = status is None or status in {429, 500, 502, 503, 504}
                retry = transient and attempt + 1 < attempts
                delay = float(2**attempt)
                if isinstance(exc, urllib.error.HTTPError):
                    value = exc.headers.get("Retry-After", "") if exc.headers else ""
                    if value.isdigit() and len(value) <= 8:
                        delay = min(4.0, max(delay, float(value)))
                self.record_rpc(
                    method,
                    attempt,
                    started,
                    len(payload),
                    None,
                    status,
                    diagnostics.get("rpc_error_code"),
                    retry,
                    type(exc).__name__,
                    delay if retry else None,
                    request_id=request_id,
                )
                self.save(
                    self.directory / ("rpc_error_" + uuid.uuid4().hex + ".json"),
                    dict(
                        self.context,
                        round=self.current_round,
                        observed_utc=utc(),
                        method=str(method),
                        request_id=request_id,
                        attempt=attempt + 1,
                        error_type=type(exc).__name__,
                        http_status=status,
                        retried=retry,
                        retry_delay_seconds=delay if retry else None,
                        rpc_attempt_seconds=time.perf_counter() - started,
                        **diagnostics,
                    ),
                )
                if not retry:
                    if "rpc_error_code" in diagnostics:
                        # Hashio returns JSON-RPC errors with HTTP 400. Preserve the
                        # code and safe classification instead of hiding it as HTTPError.
                        return {
                            "error": {
                                "code": diagnostics["rpc_error_code"],
                                "message": "Upstream RPC failure: "
                                + diagnostics["rpc_error_category"],
                                "data": {"http_status": status, **diagnostics},
                            }
                        }
                    raise
                time.sleep(delay)
            except (ValueError, UnicodeError) as exc:
                self.record_rpc(
                    method,
                    attempt,
                    started,
                    len(payload),
                    None,
                    200,
                    None,
                    False,
                    type(exc).__name__,
                    request_id=request_id,
                )
                self.save(
                    self.directory / ("rpc_error_" + uuid.uuid4().hex + ".json"),
                    dict(
                        self.context,
                        method=str(method),
                        request_id=request_id,
                        http_status=200,
                        error_type=type(exc).__name__,
                        retried=False,
                        observed_utc=utc(),
                    ),
                )
                raise

    def record_rpc(
        self,
        method,
        attempt,
        started,
        request_bytes,
        response_bytes,
        status,
        code,
        retry,
        error_type,
        delay=None,
        chain_context=None,
        request_id=None,
    ):
        if not self.config.get("rpc_telemetry"):
            return
        event = dict(
            self.context,
            kind="rpc",
            request_id=request_id,
            method=str(method)[:64],
            round=self.current_round,
            observed_utc=utc(),
            end_epoch=time.time(),
            elapsed_seconds=time.perf_counter() - started,
            attempt=attempt + 1,
            request_bytes=request_bytes,
            response_bytes=response_bytes,
            http_status=status,
            rpc_error_code=code,
            success=status == 200 and code is None and error_type is None,
            retried=retry,
            error_type=error_type,
            retry_delay_seconds=delay,
            response_size_definition="reencoded_json_bytes_not_wire_bytes",
            chain_context=chain_context or {},
        )
        with self.lock:
            write_started = time.perf_counter()
            with (self.directory / "rpc_requests.jsonl").open(
                "a", encoding="utf-8"
            ) as handle:
                handle.write(json.dumps(event, sort_keys=True) + "\n")
            self.rpc_logging_seconds += time.perf_counter() - write_started
            self.rpc_record_count += 1

    def checked_chain(self):
        response = self.upstream("eth_chainId", [])
        if (
            "result" not in response
            or integer(response["result"]) != self.config["chain_id"]
        ):
            raise ValueError("RPC chain ID mismatch")

    def request(self, method, params):
        if method == "audit_setRound":
            self.current_round = int(params[0])
            return {"result": True}
        if method == "audit_span":
            import uuid

            value = params[0]
            if value.get("kind") not in {
                "authentication",
                "receipt_wait",
                "input_loading",
                "client_fit",
                "client_evaluate",
                "aggregation",
                "transaction_preparation",
                "transaction_submission",
                "contribution_close",
                "contribution_scoring",
            }:
                raise ValueError("Unsupported span")
            write(
                self.directory / ("span_" + uuid.uuid4().hex + ".json"),
                dict(
                    self.context,
                    kind=value["kind"],
                    duration_clock="monotonic_anchored"
                    if value.get("duration_clock") == "monotonic_anchored"
                    else "wall",
                    pid=value.get("pid"),
                    round=self.current_round,
                    start_epoch=float(value["start_epoch"]),
                    end_epoch=float(value["end_epoch"]),
                    outcome=value.get("outcome"),
                    error_type=value.get("error_type")
                    if isinstance(value.get("error_type"), str)
                    and value["error_type"].isidentifier()
                    else None,
                    transaction_hash=value.get("transaction_hash")
                    if isinstance(value.get("transaction_hash"), str)
                    and len(value["transaction_hash"]) == 66
                    else None,
                    timeout_seconds=value.get("timeout_seconds"),
                ),
            )
            return {"result": True}
        if method in {"eth_sendTransaction", "personal_sendTransaction"}:
            raise ValueError("Only locally signed raw transactions are supported")
        if method == "eth_sendRawTransaction":
            return self.send(params[0])
        start = time.perf_counter()
        result = self.upstream(method, params)
        if method == "eth_getTransactionReceipt" and result.get("result"):
            receipt = result["result"]
            txhash = receipt["transactionHash"].lower()
            path = self.directory / f"{txhash}.json"
            with self.lock:
                if path.exists():
                    event = read(path)
                    if not has_block_hash(receipt):
                        evidence = event.setdefault("provisional_receipts", [])
                        if not evidence or evidence[-1]["receipt"] != receipt:
                            evidence.append({"observed_utc": utc(), "receipt": receipt})
                        self.save(path, event)
                        # A pending/preconfirmed response is not a mined receipt.
                        # Returning null makes Web3/Foundry keep polling, not resend.
                        return dict(result, result=None)
                    if event.get("receipt") and not has_block_hash(event["receipt"]):
                        event.setdefault("provisional_receipts", []).append(
                            {
                                "observed_utc": event.get("receipt_observed_utc"),
                                "receipt": event.pop("receipt"),
                            }
                        )
                    if not event.get("receipt"):
                        event.update(
                            receipt=receipt,
                            receipt_observed_utc=utc(),
                            receipt_observed_epoch=time.time(),
                            receipt_rpc_seconds=time.perf_counter() - start,
                            status="success"
                            if integer(receipt["status"]) == 1
                            else "reverted",
                            **receipt_fees(receipt, self.config),
                        )
                        event["submission_to_receipt_seconds"] = (
                            event["receipt_observed_epoch"] - event["submit_epoch"]
                        )
                        self.save(path, event)
                    self.confirm(event, path)
        return result

    def save(self, path, event):
        # One writer owns all journal files; replace atomically for interruption safety.
        import os

        path = Path(path)
        with self.lock:
            # Independent temporary names avoid collisions with abandoned writes.
            # Windows readers/scanners can briefly deny open/replace. Retry only
            # local persistence of this exact event, never the blockchain request.
            # Do not append to the 66-character transaction hash: the destination
            # can already approach Windows MAX_PATH in a normal run directory.
            temporary = path.with_name(".audit_" + uuid.uuid4().hex + ".tmp")
            stage = "open"
            for attempt in range(6):
                try:
                    if stage != "replace":
                        with temporary.open("w", encoding="utf-8") as handle:
                            json.dump(event, handle, indent=2, sort_keys=True)
                            handle.flush()
                            os.fsync(handle.fileno())
                        stage = "replace"
                    temporary.replace(path)
                    return
                except PermissionError as exc:
                    logging.getLogger(__name__).warning(
                        "Audit journal access denied: stage=%s file=%s attempt=%s/6 winerror=%s errno=%s",
                        stage,
                        path.name,
                        attempt + 1,
                        getattr(exc, "winerror", None),
                        exc.errno,
                    )
                    if attempt == 5:
                        # Leave any durable temporary evidence intact; fail closed.
                        raise
                    time.sleep(min(0.1 * 2**attempt, 1.0))

    def known_transaction(self, txhash):
        """Resolve a lost acknowledgement using a read, never a retransmission."""
        try:
            known = self.upstream("eth_getTransactionByHash", [txhash]).get("result")
            return bool(known and known.get("hash", "").lower() == txhash.lower())
        except Exception:
            return False

    def send(self, raw, *, retry_local_serialization=False):
        # Direct callers can supply HexBytes; HTTP callers already supply strings.
        # Normalize before journaling so JSON transport cannot fail on this type.
        raw = "0x" + HexBytes(raw).hex()
        txhash = "0x" + Web3.keccak(HexBytes(raw)).hex()
        details = transaction_details(raw)
        if details["chain_id"] != self.config["chain_id"]:
            raise ValueError("Signed transaction has wrong chain ID")
        path = self.directory / f"{txhash}.json"
        with self.lock:
            self.checked_chain()
            prior_local_failure = None
            if path.exists():
                previous = read(path)
                if previous["status"] in {"accepted", "success", "reverted"}:
                    previous["duplicate_send_requests"] = (
                        previous.get("duplicate_send_requests", 0) + 1
                    )
                    self.save(path, previous)
                    return {"result": txhash}
                if (
                    retry_local_serialization
                    and self.context.get("phase") == "recovery"
                    and previous.get("status") == "uncertain"
                    and previous.get("submission_error_type") == "TypeError"
                    and not previous.get("prior_local_serialization_failure")
                    and details["contract"] == details["sender"]
                    and details["value_base_units"] == "0"
                    and details["calldata_bytes"] == 0
                ):
                    # Explicit operator retry of the EXACT hash, not a fee bump or
                    # new payload. Preserve the original failed intent as evidence.
                    prior_local_failure = previous
                else:
                    raise ValueError(
                        "Previous submission is uncertain/rejected; reconcile before a fresh attempt"
                    )
            replacements = [
                p.stem
                for p in self.directory.glob("0x*.json")
                if p != path
                if (old := read(p)).get("sender") == details["sender"]
                and old.get("nonce") == details["nonce"]
            ]
            # Refuse automatic fee replacements; they can duplicate a logical operation.
            if replacements:
                raise ValueError(
                    "Nonce already journaled; automatic replacement disabled"
                )
            event = dict(
                self.context,
                **details,
                transaction_hash=txhash,
                submit_utc=utc(),
                submit_epoch=time.time(),
                status="intent",
                replaces=None,
                confirmation_depth=self.config["confirmation_depth"],
            )
            event["round"] = self.current_round
            if prior_local_failure:
                event["prior_local_serialization_failure"] = prior_local_failure
                event["retry_basis"] = (
                    "explicit_operator_retry_identical_self_transfer_after_local_TypeError"
                )
            event["operation"] = self.selectors.get(
                details["selector"], details["operation"]
            )
            event["cost_category"] = (
                "recovery"
                if self.context.get("phase") == "recovery"
                else "deployment"
                if self.context.get("phase") == "deployment"
                else "swarm_setup"
                if event["operation"] == "createSwarm"
                else "recurring"
            )
            self.save(path, event)
            start = time.perf_counter()
            try:
                result = self.upstream("eth_sendRawTransaction", [raw])
                submission_error = result.get("error", {})
                if not result.get("result"):
                    # An error response does not prove non-acceptance. Read back the
                    # exact hash once, without signing or broadcasting anything again.
                    if self.known_transaction(txhash):
                        event["submission_error_recovered_by_hash_lookup"] = True
                        result = {"result": txhash}
                event.update(
                    status="accepted" if result.get("result") else "uncertain",
                    rpc_error_code=submission_error.get("code"),
                    rpc_error_diagnostics=submission_error.get("data", {}),
                    submission_seconds=time.perf_counter() - start,
                )
                if result.get("result") and result["result"].lower() != txhash.lower():
                    raise ValueError("RPC returned an unexpected transaction hash")
                self.save(path, event)
                return result
            except Exception as exc:
                event["submission_error_type"] = type(exc).__name__
                if isinstance(
                    exc, (urllib.error.URLError, TimeoutError, ConnectionError)
                ) and self.known_transaction(txhash):
                    event.update(
                        status="accepted",
                        submission_error_recovered_by_hash_lookup=True,
                        submission_seconds=time.perf_counter() - start,
                    )
                    self.save(path, event)
                    return {"result": txhash}
                event.update(
                    status="uncertain", submission_seconds=time.perf_counter() - start
                )
                self.save(path, event)
                raise

    def confirm(self, event, path):
        if event.get("confirmation_observed_epoch"):
            return
        deadline = time.monotonic() + self.config["receipt_timeout_seconds"]
        block = integer(event["receipt"]["blockNumber"])
        while time.monotonic() < deadline:
            head = self.upstream("eth_blockNumber", [])
            if integer(head["result"]) >= block + self.config["confirmation_depth"] - 1:
                canonical = self.upstream(
                    "eth_getBlockByNumber", [hex(block), False]
                ).get("result")
                if canonical and canonical["hash"] == event["receipt"]["blockHash"]:
                    event.update(
                        confirmation_observed_epoch=time.time(),
                        confirmation_observed_utc=utc(),
                    )
                    event["submission_to_confirmation_seconds"] = (
                        time.time() - event["submit_epoch"]
                    )
                    self.save(path, event)
                    return
                raise ValueError("Receipt block is no longer canonical")
            time.sleep(0.5)
        raise TimeoutError("Confirmation depth timeout")

    def reconcile(self):
        self.checked_chain()
        for path in self.directory.glob("0x*.json"):
            event = read(path)
            self.request("eth_getTransactionReceipt", [event["transaction_hash"]])
        if self.config["fee_adapter"] == "hedera":
            from src.hedera import collect

            for path in self.directory.glob("0x*.json"):
                event = read(path)
                if not event.get("receipt") or event.get("fee_complete"):
                    continue
                try:
                    measurements, evidence = collect(
                        self.config, event["transaction_hash"]
                    )
                    write(self.directory / ("hedera_" + path.name), evidence)
                    event.update(measurements)
                    event["finality_observed_utc"] = utc()
                    event["submission_to_finality_upper_bound_seconds"] = (
                        event["finality_observed_epoch"] - event["submit_epoch"]
                    )
                    event.pop("hedera_measurement_error_type", None)
                    self.save(path, event)
                except Exception as exc:
                    # Preserve inclusion and gas records; never invent missing fees.
                    event["hedera_measurement_error_type"] = type(exc).__name__
                    self.save(path, event)
                    # Avoid multiplying a provider outage by every transaction.
                    break
            for path in self.directory.glob("0x*.json"):
                event = read(path)
                event["finality_policy"] = "hedera_mirror_consensus_upper_bound"
                event["finality_status"] = (
                    "observed_upper_bound"
                    if event.get("finality_observed_epoch")
                    else "unavailable"
                )
                if not event.get("finality_observed_epoch"):
                    event["finality_unavailable_reason"] = (
                        "mirror_consensus_evidence_unavailable"
                        if event.get("receipt")
                        else "receipt_unavailable"
                    )
                event["finality_check_ended_epoch"] = time.time()
                self.save(path, event)
            return
        from src.finality import observe

        observe(self)


def serve(gateway, port=8765, host="0.0.0.0", route=None):
    class AuditHTTPServer(ThreadingHTTPServer):
        # Several concurrent Flower clients and Web3 hooks can burst requests.
        request_queue_size = 128

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_POST(self):
            request_id = None
            try:
                if route is not None and self.path != route:
                    raise ValueError("Gateway route belongs to a different attempt")
                length = int(self.headers.get("Content-Length", "0"))
                if length > 16 * 1024 * 1024:
                    raise ValueError("RPC request too large")
                request = json.loads(self.rfile.read(length))
                if isinstance(request, list):
                    raise ValueError(
                        "RPC batches are disabled for auditable submission"
                    )
                request_id = request.get("id")
                result = gateway.request(request["method"], request.get("params", []))
                result.update(jsonrpc="2.0", id=request.get("id"))
            except Exception as exc:
                result = {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {
                        "code": -32090,
                        "data": {
                            "error_type": type(exc).__name__,
                            "winerror": getattr(exc, "winerror", None),
                            "errno": getattr(exc, "errno", None),
                        },
                        "message": "Audit gateway rejected or could not complete request: "
                        + type(exc).__name__
                        + (
                            f" (HTTP {exc.code})"
                            if isinstance(exc, urllib.error.HTTPError)
                            else ""
                        ),
                    },
                }
            body = json.dumps(result).encode()
            try:
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except ConnectionError:
                # The caller can disconnect after its deadline. Journaled sends
                # remain authoritative; never resubmit to deliver a response.
                return

    server = AuditHTTPServer((host, port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server

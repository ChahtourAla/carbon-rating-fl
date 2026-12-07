# Networks and measurement protocol

Official documentation reviewed 2026-10-19. This verifies documented parameters,
not endpoint availability. The runtime checks the connected chain before sending.

| Profile | Chain ID | RPC | Gas currency | RPC decimals |
|---|---:|---|---|---:|
| base-sepolia | 84532 | https://sepolia.base.org | test ETH | 18 |
| arc-testnet | 5042002 | https://rpc.testnet.arc.io | test USDC | 18 |
| hedera-testnet | 296 | https://testnet.hashio.io/api | test HBAR (JSON-RPC weibars) | 18 |
| rizenet-testnet (archived) | 79123 | https://testnet.rizenet.io | test RIZE | 18 |
| localnet | 31337 | http://127.0.0.1:8545 | local ETH | 18 |

The active study uses Base Sepolia, Arc Testnet and Hedera Testnet. RizeNet
is retained as an explicitly selected legacy profile for historical records.
Its availability is not inferred from this change.

Sources:

- [Base parameters](https://docs.base.org/get-started/connect-to-base) and
  [fees](https://docs.base.org/specifications/transactions/network-fees).
  Execution fees plus L1 data/security fees must be counted.
- [Arc parameters](https://docs.arc.io/arc/references/connect-to-arc) and
  [gas accounting](https://docs.arc.io/arc/references/gas-and-fees).
  Native USDC gas uses 18 decimals; its ERC-20 interface uses 6 decimals.
  Current docs specify `rpc.testnet.arc.io`, replacing the older blueprint URL.
- [Hedera RPC and chain IDs](https://docs.hedera.com/evm/development/json-rpc),
  [fees](https://docs.hedera.com/evm/development/gas-fees),
  [faucet/accounts](https://docs.hedera.com/evm/quickstart/get-test-hbar), and
  [Foundry](https://docs.hedera.com/evm/quickstart/deploy-with-foundry).
  Native HBAR has 8 decimals (tinybars); RPC uses 18 (weibars).
  Fund the same four ECDSA EVM addresses through the faucet. No deployer allowlist applies.
- Legacy [RizeNet parameters](https://docs.t-rize.io/docs/rizenet/Developer%20Resources/network_parameters)
  and [deployer allowlist](https://docs.t-rize.io/docs/rizenet/Getting%20Started/deployer-allowlist).
  Enroll aggregator account 0 through the official testnet portal.
- [Avalanche deployer precompile](https://build.avax.network/docs/avalanche-l1s/precompiles/deployer-allowlist)
  and [allowlist interface](https://build.avax.network/docs/avalanche-l1s/precompiles/allowlist-interface).
  Preflight probes this interface and fails closed on an unavailable/disabled role.
  If RizeNet changes its permission mechanism, update this adapter.
- [Foundry environment signing](https://getfoundry.sh/reference/cheatcodes/start-broadcast).

All workflow RPC traffic uses the audited gateway, including library hooks and
Foundry. It fsyncs transaction intent before sending and does not store credentials
or signed payloads. Identical accepted submissions return their known hash.
Uncertain sends and automatic replacements fail closed. Reconciliation never sends.

Receipt responses with missing/zero block hashes are provisional: the gateway
preserves them as `provisional_receipts` and returns null so clients keep polling
without resubmitting. Only a receipt with a real block hash enters mined fee and
confirmation accounting. Reconciliation can replace legacy saved zero-hash
receipts while retaining the original evidence. Nonzero canonical hash mismatches
still fail closed. This handles the zero-hash response observed on Base Sepolia
without treating preconfirmation as inclusion or L1 finality.

The common default is receipt inclusion at depth 1. This does NOT mean equal
consensus security or economic finality. Higher common depths are configurable.
Canonical receipt hashes are checked. Separately, a bounded post-run `finalized`
poll records upper bounds, not precise finality latency. Missing/unsupported
finality remains unavailable. A fast Base L2 receipt does not establish L1 finality.
No undocumented finality guarantee is assigned to Arc or RizeNet.

Fees use integer base units and Decimal summaries. Reverted mined transactions
still cost gas. Base adds `l1Fee`; explicit operator fees are included. Unsupported
nonzero fee parameters or missing receipt components make totals unavailable.
Observed subtotals are labeled. Factory deployment, per-run swarm setup and
recurring operations have separate categories. Test USDC is not actual dollar
expenditure. No production or fiat estimate is invented.

Actual receipt waits are instrumented in server and client processes. Reports
union concurrent intervals. Remaining wall time includes compute, communication,
ordinary RPC calls and orchestration; it is not pure training compute. Client
compute sums overlap and must not be added to wall time. Per-round timing includes
coalition evaluation and blockchain closure separately.

Every independent run gets a fresh swarm. Order rotates by seed/repeat. Use a
dedicated wallet, one batch at a time, the same machine, dependencies, RPC provider
class, confirmation policy and logical workload. Inspect matched seeds and
per-round costs because V7 stopping can differ between seeds. Repeat each network
and seed to measure network variation. Repeated executions of one seed do not
increase the number of independent model samples. Smoke/incomplete runs are
excluded from full-run averages; coverage and failed attempts remain visible.

Reports save configurable recommendation criteria without asserting a universal
winner. Consider reliability, latency, runtime, comparable fees with dated currency
conversion inputs, access restrictions and operational requirements together.

## Add another EVM network

The audited gateway retries HTTP 429/500/502/503/504 and connection failures only
for explicitly read-only RPC methods, at most three attempts with 10-second
upstream timeouts. Delays are 1/2 seconds (numeric Retry-After can increase each
delay up to 4 seconds). HTTP 403 and other permanent responses fail immediately.
Submission and unknown methods always make one attempt. Each failed HTTP attempt
is saved as rpc_error_*.json with method, status, duration and retry decision;
parameters, credentials, endpoint URLs and raw request bodies are excluded.
Reports export these records in rpc_failures.csv. RPC errors returned inside
HTTP 200 responses are not automatically retried by this policy. Provider
outages/rate limits can still stop a run when the bounded budget is exhausted.

V7 server/client providers allow up to four attempts for connection failures on an
explicit list of read-only RPC methods, with 2/4/8-second recovery delays. RPC error
responses are not retried. Transaction submission and unknown methods are never
replayed by this transport. Recovery warnings remain in Flower logs and elapsed
recovery time remains part of the measured workload. The gateway accepts a backlog
of 128 connections to accommodate concurrent client/hook requests.

Add a `networks.json` entry with `chain_id`, `rpc_env`, `rpc_url`, `currency`,
`decimals`, `fee_adapter`, `explorer` and `faucet`. Put secret endpoints in the
environment variable named by `rpc_env`. Use `evm` for standard receipt fees or
`op_stack` for execution plus L1 fees, or `hedera` for consensus Mirror Node fees. No extra TOML profile is required.
Deploy/validate contracts and pass its name to `--networks`. Nonstandard fees or
permission mechanisms need a small adapter and tests. Rebuild the image after
source/dependency changes; configuration and broadcasts are mounted read-only.

## Hedera fees and consensus observations

The hedera adapter retains RPC execution gas fees but requires a matched Mirror
Node record for total node/network/service charges. The contract result at
/contracts/results/{ethereumHash} binds the Ethereum hash to a consensus timestamp.
/transactions?timestamp=... must return exactly one ETHEREUMTRANSACTION parent
(nonce zero). Its charged_tx_fee in tinybars is multiplied by 10^10 for RPC
weibars. Raw responses, transfers and Hedera transaction ID are preserved beside
the receipts. Relay-provider fees outside consensus records remain unavailable.
The transaction-ID account is not assumed to be the end-user fee payer; inspect
the saved transfers. Missing or ambiguous mirror records leave total fees
unavailable; reconcile may enrich them later without submitting transactions.

Hedera keeps the same receipt/depth inclusion check. Its separate finality
evidence uses Mirror Node consensus records, not the finalized EVM block tag.
Post-run observations include indexer delay and are explicitly upper bounds.
Hedera synthetic EVM blocks are not claims about Hashgraph consensus latency.

Unit tests mock Hedera transactions. Live read-only probes verified chain 296
and a public contract-result/charged-fee schema, not our workflow deployment.
Our Hedera deployment and two-round seed-42 public smoke subsequently passed;
see validation/hedera_integration_20261019.md. Full five-seed public runs remain
unverified.
Hashio is a testing endpoint; its latency/limits affect measured performance.
HEDERA_TESTNET_RPC_URL and HEDERA_TESTNET_MIRROR_URL override the endpoints.
Never change frozen V7 training or relax its reproduction gate for Hedera.

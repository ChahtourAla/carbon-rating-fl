# RPC accounts and credentials

Documentation checked October 31, 2026. No accounts, purchases or subscriptions
were created by the implementation. Dashboard details can change; the linked
provider documentation is authoritative. Never paste keys, mnemonic phrases or
authenticated endpoint URLs into chat or commit them.

## Prepare local configuration — PowerShell

```powershell
Set-Location "C:\Users\AV11150\Desktop\RESEARCH\DATA\carbon_fl_xgboost_app\rizemind-carbon-blueprint"
if (-not (Test-Path .env.rpc)) { Copy-Item .env.rpc.example .env.rpc }
notepad .env.rpc
```

The existing `.env` continues to hold the wallet configuration. `.env.rpc` holds
provider credentials and is ignored by Git. The campaign CLI loads both, without
overriding existing process environment variables. Replace every REPLACE_WITH
placeholder for services you intend to use. Public-only smoke plans do not need
the other services' keys. Do not overwrite your wallet `.env` with an example.

## Base Sepolia: Alchemy

1. Open [Alchemy Dashboard](https://dashboard.alchemy.com/) and create/sign into
   your account. Follow [Create an Alchemy API Key](https://www.alchemy.com/docs/alchemy-quickstart-guide).
2. Create an app/API key and enable **Base Sepolia**, not Ethereum Sepolia or Base
   Mainnet. Copy the Base Sepolia HTTPS RPC URL displayed for the app.
3. Set `RPC_BASE_ALCHEMY_URL` in `.env.rpc`. The documented form is
   `https://base-sepolia.g.alchemy.com/v2/<your-key>`.
4. Check app restrictions: this laptop/backend must be permitted. Do not use a
   browser-only domain restriction that excludes Python requests.
5. Inspect your account's plan, remaining compute units, method credit multipliers,
   throughput, billing/overage controls, and renewal date. A free account's
   existence is not evidence that 50 full runs fit its allowance.

References: [Base Sepolia endpoint](https://www.alchemy.com/rpc/base-sepolia),
[compute-unit costs](https://www.alchemy.com/docs/reference/compute-unit-costs).

## Base Sepolia and Hedera Testnet: QuickNode

1. Sign in at [QuickNode Dashboard](https://dashboard.quicknode.com/).
2. The current official QuickStart describes **Endpoints → Create Endpoint**.
   Create a **Base / Sepolia** endpoint and copy its HTTPS URL into
   `RPC_BASE_QUICKNODE_URL`.
3. Create a separate **Hedera / Testnet** endpoint and copy its HTTPS URL into
   `RPC_HEDERA_QUICKNODE_URL`. Generic URL shape:
   `https://<endpoint-name>.quiknode.pro/<authentication-token>/`.
4. Verify chain IDs using the commands below: 84532 and 296. A valid API token
   alone does not prove the selected network is correct.
5. Confirm the account can keep **both endpoints** active simultaneously. Check
   network availability for the actual account, request throughput, credit balance,
   per-method multipliers, trial expiry and overage/subscription settings.
6. [Current pricing](https://www.quicknode.com/pricing) advertises a time-limited
   trial and paid tiers. Do not assume a permanent free service or make a purchase
   automatically. Use your account dashboard's actual eligibility and limits.

References: [Base QuickStart](https://www.quicknode.com/docs/base/quickstart),
[Hedera QuickStart](https://www.quicknode.com/docs/hedera/quickstart),
[Hedera endpoint authentication](https://www.quicknode.com/docs/hedera/endpoints).

## Hedera Testnet: Hgraph

1. Create/sign into an account at [Hgraph App](https://app.hgraph.com/).
2. Create an API key using its key-management interface. The documented shortcut
   is `https://app.hgraph.com/keys/new?name=v7-rpc-study&network=testnet`.
3. Put the key in `.env.rpc` as `RPC_HGRAPH_API_KEY`. The integration supplies it
   in the **X-API-KEY** header to `https://hedera-testnet.hgraph.com/rpc`.
   Do not put it in `rpc_profiles.json` or the saved results.
4. Check the selected plan before running. Hgraph currently documents a shared
   per-key rate allowance across APIs/networks. A low-throughput free plan can
   throttle the concurrent agency workload even if simple read probes succeed.
5. Compare the pilot's request counts with monthly quota, peak request rate and
   timeout behaviour. Either document that low-limit service as the intended
   experimental condition or select an adequate plan yourself. Do not describe a
   free-versus-paid comparison as an intrinsic ranking of provider infrastructure.

References: [endpoints and auth](https://docs.hgraph.com/overview/endpoints),
[limits and quotas](https://docs.hgraph.com/overview/rate-limits),
[pricing](https://hgraph.com/pricing).

## Public services

| Profile | Network | Endpoint |
|---|---|---|
| base-public | Base Sepolia | https://sepolia.base.org |
| arc-circle | Arc Testnet | https://rpc.testnet.arc.io |
| arc-drpc | Arc Testnet | https://rpc.drpc.testnet.arc.io |
| arc-quicknode | Arc Testnet | https://rpc.quicknode.testnet.arc.io |
| hedera-hashio | Hedera Testnet | https://testnet.hashio.io/api |

The profile defaults contain no API keys for these endpoints. This does not promise
unlimited or permanent anonymous access. Verify the current terms and capability
checks. Do not invent numeric public quotas where the provider does not publish
them. Arc documents dRPC as an aggregator, not a single independent backend.
Hashio is a public test/development baseline; its operational limits remain part
of the observed condition.

Sources: [Base](https://docs.base.org/get-started/connect-to-base),
[Arc endpoints](https://docs.arc.io/arc/references/rpc-endpoints),
[Hedera relays](https://docs.hedera.com/evm/development/json-rpc).

## Record the service conditions BEFORE creating the campaign

Edit only the new `rpc_profiles.json`, never historical `networks.json` snapshots.
For private profiles, replace `tier: user-plan-unspecified` with the actual access
tier. Optional non-secret metadata fields are `requests_per_second`,
`monthly_request_quota`, `trial_expires_utc`, `pricing_checked_utc`,
`credits_per_method`, `subscription_monthly_cost`, and `subscription_currency`.
Record unknown limits as absent/unavailable, not zero. Do not include URLs with
credentials in metadata fields.

Some providers charge credits rather than requests. Multiply the pilot's counts
**per method** by the actual per-method multipliers; include receipt polling,
failures, backoff-triggering calls and preflight requests. Recovery/deployment and
other applications sharing the account also consume quota. The planner does not
invent a subscription allocation or guarantee funding. Its historical median fee
and time estimates exclude failed/recovery attempts and need headroom.

## Check without printing credentials

```powershell
$Python = (Resolve-Path .venv\Scripts\python.exe).Path
& $Python -m src.campaign profiles
& $Python -m src.campaign check --profile base-alchemy
& $Python -m src.campaign check --profile base-quicknode
& $Python -m src.campaign check --profile hedera-hgraph
& $Python -m src.campaign check --profile hedera-quicknode
```

These are read-only checks, not transaction tests. Output uses public profile IDs,
chain IDs and fingerprints; no endpoint secrets are printed. Missing credentials
or unsupported probes must be resolved before a smoke experiment. Do not use
`echo $env:...`, `Get-Content .env*`, or command arguments containing real keys when
sharing logs.

## Rotation

Stop services and all launchers. Rotate/revoke keys in the provider dashboard,
edit `.env.rpc` locally, and remove stale process overrides, for example:

```powershell
Remove-Item Env:RPC_HGRAPH_API_KEY -ErrorAction SilentlyContinue
```

Repeat the read-only check. An already bound campaign refuses changed endpoint or
credential fingerprints. Preserve it and create a newly versioned profile/campaign;
do not edit binding files to force a resume. Record any tier/region/plan change as a
new condition. Unresolved old submissions must still be reconciled; do not destroy
the only working access to the old endpoint before investigating pending hashes.

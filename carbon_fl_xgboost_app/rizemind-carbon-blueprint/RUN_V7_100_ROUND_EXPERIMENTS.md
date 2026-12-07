# Run the V7 100-round experiment

Preparation status: **ENGINEERING_READY_EXECUTION_DISABLED**. No real-data run is approved by this guide. Use only `plans_v2`; earlier `plans` are superseded, disabled preparation drafts.

The original 60-round study remains immutable. The new maximum is 100, with patience 15, minimum cycles 15 and strict improvement greater than the current best plus 1e-12. Training can stop earlier. Actual terminal rounds determine rewards, never the selected checkpoint or configured ceiling.

Run from the rizemind-carbon-blueprint project directory. Commands in the first blocks only verify; they do not train.

## Seed 42

Experiment plan SHA-256: `153ecd099b02dac6dd7bd753891af9b9bac9bee4cf9db875734991a8e3443972`.

```powershell
.\.venv\Scripts\python.exe -m scripts.v7_experiment_v2 verify --config reward_validation/v7_100_round_upgrade_20261117_01/plans_v2/seed_42/experiment.disabled.json --config-sha256 153ecd099b02dac6dd7bd753891af9b9bac9bee4cf9db875734991a8e3443972
.\.venv\Scripts\python.exe -m scripts.matched_baseline_v1 --config reward_validation/v7_100_round_upgrade_20261117_01/plans_v2/seed_42/baseline.disabled.json --config-sha256 fad01416e9cee6554dd88d9bc5e759cfe33be055209746305c4ee27af291a4c3
```

Future baseline command â€” **NOT EXECUTED**; requires separate explicit approval and exact workflow-catalog activation:

```powershell
.\.venv\Scripts\python.exe -m scripts.matched_baseline_v1 --config reward_validation/v7_100_round_upgrade_20261117_01/plans_v2/seed_42/baseline.disabled.json --config-sha256 fad01416e9cee6554dd88d9bc5e759cfe33be055209746305c4ee27af291a4c3 --execute-approved-baseline
```

## Seed 123

Experiment plan SHA-256: `9e583f3645108965847dd128bf8ed1c5007260c6b9ebb88b7cbf8cb63c3a1714`.

```powershell
.\.venv\Scripts\python.exe -m scripts.v7_experiment_v2 verify --config reward_validation/v7_100_round_upgrade_20261117_01/plans_v2/seed_123/experiment.disabled.json --config-sha256 9e583f3645108965847dd128bf8ed1c5007260c6b9ebb88b7cbf8cb63c3a1714
.\.venv\Scripts\python.exe -m scripts.matched_baseline_v1 --config reward_validation/v7_100_round_upgrade_20261117_01/plans_v2/seed_123/baseline.disabled.json --config-sha256 c1fdfe3bb915987aaafd5445395cac163197d6a81545894e6474bda52658a085
```

Future baseline command â€” **NOT EXECUTED**; requires separate explicit approval and exact workflow-catalog activation:

```powershell
.\.venv\Scripts\python.exe -m scripts.matched_baseline_v1 --config reward_validation/v7_100_round_upgrade_20261117_01/plans_v2/seed_123/baseline.disabled.json --config-sha256 c1fdfe3bb915987aaafd5445395cac163197d6a81545894e6474bda52658a085 --execute-approved-baseline
```

## Seed 2026

Experiment plan SHA-256: `abaf0370a37cdfecf52001958490582ee91be7662e9ee7057988bd2f3b06a1a1`.

```powershell
.\.venv\Scripts\python.exe -m scripts.v7_experiment_v2 verify --config reward_validation/v7_100_round_upgrade_20261117_01/plans_v2/seed_2026/experiment.disabled.json --config-sha256 abaf0370a37cdfecf52001958490582ee91be7662e9ee7057988bd2f3b06a1a1
.\.venv\Scripts\python.exe -m scripts.matched_baseline_v1 --config reward_validation/v7_100_round_upgrade_20261117_01/plans_v2/seed_2026/baseline.disabled.json --config-sha256 084a5afdef2b1f27c77950bc3cc6413f8e66ae5e6a2cb6d4a2241b4cc69dae48
```

Future baseline command â€” **NOT EXECUTED**; requires separate explicit approval and exact workflow-catalog activation:

```powershell
.\.venv\Scripts\python.exe -m scripts.matched_baseline_v1 --config reward_validation/v7_100_round_upgrade_20261117_01/plans_v2/seed_2026/baseline.disabled.json --config-sha256 084a5afdef2b1f27c77950bc3cc6413f8e66ae5e6a2cb6d4a2241b4cc69dae48 --execute-approved-baseline
```

## Seed 777

Experiment plan SHA-256: `e46a6068f273d570d61403f339a330078ebab6c01feaac3233d4a4d968835753`.

```powershell
.\.venv\Scripts\python.exe -m scripts.v7_experiment_v2 verify --config reward_validation/v7_100_round_upgrade_20261117_01/plans_v2/seed_777/experiment.disabled.json --config-sha256 e46a6068f273d570d61403f339a330078ebab6c01feaac3233d4a4d968835753
.\.venv\Scripts\python.exe -m scripts.matched_baseline_v1 --config reward_validation/v7_100_round_upgrade_20261117_01/plans_v2/seed_777/baseline.disabled.json --config-sha256 01fb26454aae84686e0501179f259adc9971a24dd8a7653ebf6c26a958ce1a1e
```

Future baseline command â€” **NOT EXECUTED**; requires separate explicit approval and exact workflow-catalog activation:

```powershell
.\.venv\Scripts\python.exe -m scripts.matched_baseline_v1 --config reward_validation/v7_100_round_upgrade_20261117_01/plans_v2/seed_777/baseline.disabled.json --config-sha256 01fb26454aae84686e0501179f259adc9971a24dd8a7653ebf6c26a958ce1a1e --execute-approved-baseline
```

## Seed 1001

Experiment plan SHA-256: `4a5b3a414cdcc12a39809659a46bd42e6ce48b1c2fa319b208861a29871727cf`.

```powershell
.\.venv\Scripts\python.exe -m scripts.v7_experiment_v2 verify --config reward_validation/v7_100_round_upgrade_20261117_01/plans_v2/seed_1001/experiment.disabled.json --config-sha256 4a5b3a414cdcc12a39809659a46bd42e6ce48b1c2fa319b208861a29871727cf
.\.venv\Scripts\python.exe -m scripts.matched_baseline_v1 --config reward_validation/v7_100_round_upgrade_20261117_01/plans_v2/seed_1001/baseline.disabled.json --config-sha256 9a0134d976a305975cea811212fe5713a54a0af1fc59ee4932a00812516b1416
```

Future baseline command â€” **NOT EXECUTED**; requires separate explicit approval and exact workflow-catalog activation:

```powershell
.\.venv\Scripts\python.exe -m scripts.matched_baseline_v1 --config reward_validation/v7_100_round_upgrade_20261117_01/plans_v2/seed_1001/baseline.disabled.json --config-sha256 9a0134d976a305975cea811212fe5713a54a0af1fc59ee4932a00812516b1416 --execute-approved-baseline
```

## Checkpoints after each separately approved baseline

1. Independently verify the new baseline using matched_baseline_v1 with its actual saved inventory reference. Old60-round models are supporting evidence only.
2. Obtain approval for the exact new capture identity and prospective budget; use the existing ProspectiveAuthorization contract, register its trusted canonical pin and valid run-specific registry representation proof. The prepared inputs are not an authorization envelope and are not registered.
3. Use research_tools_v1 prepare-capture with the new verified baseline/inventory and approved prospective/proof references to publish a guarded_v5 configuration. The present experiment.disabled.json is a nonoperational intent, not a guarded-runner config.
4. Obtain exact one-attempt capture permission and reverify all pins. Use guarded_reward_capture_v5 only after its separate approval. No runnable capture command can be populated before these future hashes exist.
5. Independently verify capture parity; separately approve reward_analysis_v1. Its existing actual-terminal-round workflow resolves the prospective budget, then performs exact V7 attribution and nonpayable evaluation.
6. Aggregate only new-version bundles. Never insert new results into the historical aggregate. For paired reporting, create a pinned JSON spec with original_sources and new_sources raw-file references, original_experiment_id and a fresh output, then use scripts.v7_experiment_v2 compare --config <actual-spec> --config-sha256 <actual-sha>. This is a schema template, not an executable prepared command; no new real results exist.

All stages remain offline, unpaid and nonpayable. No wallet, review acceptance or payment operation is included. No retries or overwrites are added. The locked final-test features remain excluded; a copied locked_test_reference.json is metadata only.

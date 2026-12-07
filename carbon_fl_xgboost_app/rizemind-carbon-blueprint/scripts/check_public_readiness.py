"""Read-only public RPC readiness checks. No signing or transaction submission."""

import argparse
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.check_public_candidates import probe
from src.providers import catalog, public_identity


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", nargs="+", required=True)
    parser.add_argument("--samples", type=int, choices=range(1, 4), default=2)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    config = root / "rpc_profiles.public.json"
    profiles = catalog(config)
    if len(set(args.profiles)) != len(args.profiles) or any(
        n not in profiles for n in args.profiles
    ):
        parser.error("Use unique IDs from rpc_profiles.public.json")
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)

    def check(name):
        p = profiles[name]
        if p.get("url_env") or p.get("headers_env"):
            raise ValueError("Only anonymous public profiles supported")
        chain = (
            84532
            if p["network"] == "base-sepolia"
            else 5042002
            if p["network"] == "arc-testnet"
            else 296
        )
        basic = probe({"id": name, "url": p["url"], "chain_id": chain})
        (output / (name + "_basic.json")).write_text(
            json.dumps(basic, indent=2), encoding="utf-8"
        )
        samples = []
        if basic["chain_id_matches"]:
            for i in range(args.samples):
                result = output / f"{name}_{i}.json"
                with (output / f"{name}_{i}.log").open("w", encoding="utf-8") as log:
                    proc = subprocess.run(
                        [
                            sys.executable,
                            "-m",
                            "src.campaign",
                            "--profile-config",
                            str(config),
                            "check",
                            "--profile",
                            name,
                            "--output",
                            str(result),
                        ],
                        cwd=root,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        timeout=240,
                        check=False,
                    )
                samples.append(
                    {
                        "sample": i,
                        "passed": proc.returncode == 0,
                        "artifact": result.name if result.exists() else None,
                    }
                )
        return {
            "profile": public_identity(name, config),
            "basic_reads_pass": basic["basic_reads_pass"],
            "chain_id_matches": basic["chain_id_matches"],
            "basic_errors": [r for r in basic["checks"] if r["status"] != "ok"],
            "capability_samples": samples,
            "read_checks_pass": basic["basic_reads_pass"]
            and bool(samples)
            and all(s["passed"] for s in samples),
        }

    with ThreadPoolExecutor(max_workers=3) as pool:
        rows = list(pool.map(check, args.profiles))
    summary = {
        "checked_utc": datetime.now(timezone.utc).isoformat(),
        "limitations": "Small read-only samples, not load testing or proof of transaction submission support. No raw transactions sent, valid or invalid.",
        "results": rows,
    }
    (output / "summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    for row in rows:
        print(
            row["profile"]["profile_id"],
            "READ CHECKS PASSED"
            if row["read_checks_pass"]
            else "NOT READY / INCOMPLETE",
        )
    print("Evidence:", output)


if __name__ == "__main__":
    main()

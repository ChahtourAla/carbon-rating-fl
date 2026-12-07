"""Real V7 equivalence with phase recording enabled; loopback only, no ledger calls."""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.comparison import equivalence
from src.providers import resolve
from src.rpc_audit import Gateway, serve


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", default="artifacts/v7_inputs")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    args = parser.parse_args()
    output = Path(args.output)
    traces = output.with_name(output.name + "_spans")
    traces.mkdir(parents=True, exist_ok=False)
    config = resolve("local")
    # Any attempt to use upstream fails locally; this test only accepts audit spans.
    gateway = Gateway(config, traces, {"phase": "offline_instrumented_validation"})

    def refuse(*_):
        raise RuntimeError("Offline validation must not access a ledger")

    gateway.upstream = refuse
    server = serve(gateway, 0, host="127.0.0.1")
    old = os.environ.get("V7_PHASE_GATEWAY")
    os.environ["V7_PHASE_GATEWAY"] = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        equivalence(args.inputs, output, args.seeds)
        assert list(traces.glob("span_*.json")), "No phase records generated"
    finally:
        if old is None:
            os.environ.pop("V7_PHASE_GATEWAY", None)
        else:
            os.environ["V7_PHASE_GATEWAY"] = old
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()

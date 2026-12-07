"""Version-scoped Flower 1.25 transport fix for unavailable object placeholders.

pull_object correctly returns object_available=False for b'', but first calls
store_traffic(0, 0), which 1.25 rejects. A zero-byte accounting update is a no-op;
the caller must still receive the unavailable response and retry the object.
No message payloads, training results or nonzero counters are changed.
"""

from functools import wraps
from importlib.metadata import version


def install_zero_traffic_fix():
    if version("flwr") != "1.25.0":
        raise RuntimeError(
            "Revalidate the zero-traffic compatibility fix for this Flower version"
        )
    from flwr.server.superlink.linkstate.in_memory_linkstate import InMemoryLinkState
    from flwr.server.superlink.linkstate.sqlite_linkstate import SqliteLinkState

    for cls in (InMemoryLinkState, SqliteLinkState):
        original = cls.store_traffic
        if getattr(original, "_v7_zero_traffic_fix", False):
            continue

        def wrap(method):
            @wraps(method)
            def store_traffic(self, run_id, *, bytes_sent, bytes_recv):
                if bytes_sent == 0 and bytes_recv == 0:
                    if self.get_run(run_id) is None:
                        raise ValueError(f"Run {run_id} not found")
                    return None
                return method(
                    self, run_id, bytes_sent=bytes_sent, bytes_recv=bytes_recv
                )

            store_traffic._v7_zero_traffic_fix = True
            return store_traffic

        cls.store_traffic = wrap(original)


def main():
    install_zero_traffic_fix()
    from flwr.server.app import run_superlink

    run_superlink()


if __name__ == "__main__":
    main()

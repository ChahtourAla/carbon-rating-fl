"""Terminal-only campaign progress; never changes training or experiment records."""

import re
import threading
from contextlib import contextmanager


class CampaignProgress:
    def __init__(self, jobs, statuses, stage, interval=15, emit=None):
        self.jobs = {j["attempt_id"]: (i + 1, j) for i, j in enumerate(jobs)}
        self.statuses = dict(statuses)
        self.stage = stage.upper()
        self.interval = interval
        self.emit = emit or (lambda value: print(value, flush=True))
        self.lock = threading.RLock()
        self.current = None
        self.phase = "waiting"
        self.round = None

    def counts(self):
        values = list(self.statuses.values())
        completed = values.count("completed")
        failed = values.count("failed_reconciled") + values.count("failed_unresolved")
        unresolved = values.count("unresolved") + values.count("failed_unresolved")
        return {
            "completed": completed,
            "failed": failed,
            "unresolved": unresolved,
            "not_started": values.count("scheduled"),
            "remaining": len(values) - completed - values.count("failed_reconciled"),
        }

    def display(self):
        with self.lock:
            counts = self.counts()
            if self.current:
                ordinal, job = self.jobs[self.current]
                identity = f"Attempt {ordinal}/{len(self.jobs)} | {job['rpc_profile']} | seed {job['seed']} | repetition {job['repeat'] + 1}"
            else:
                identity = f"{len(self.jobs)} scheduled attempts"
            round_text = f" | Round {self.round}" if self.round is not None else ""
            self.emit(
                f"[{self.stage}] {identity} | Stage: {self.phase}{round_text} | "
                f"Completed {counts['completed']} | Failed {counts['failed']} | "
                f"Unresolved {counts['unresolved']} | Not started {counts['not_started']} | "
                f"Remaining {counts['remaining']}"
            )

    def start(self, job):
        with self.lock:
            self.current = job["attempt_id"]
            self.statuses[self.current] = "running"
            self.phase, self.round = "input verification/loading", None
            self.display()

    def update(self, phase):
        with self.lock:
            if self.phase != phase:
                self.phase = phase
                self.display()

    def log_line(self, line):
        # Never copy log content, parameters or exception text to the progress UI.
        with self.lock:
            match = re.search(r"\[ROUND (\d+)\]", line)
            if match:
                self.round = int(match[1])
                self.update("round starting")
                return
            for text, phase in (
                ("authenticating fit clients", "client authentication"),
                ("configure_fit:", "client training / notarization"),
                ("aggregate_fit:", "aggregation / central validation"),
                ("authenticating evaluation clients", "evaluation authentication"),
                ("configure_evaluate:", "coalition evaluation"),
                ("compute_contributions:", "contribution scoring"),
                ("distribute:", "reward / round closure"),
            ):
                if text in line:
                    self.update(phase)
                    return

    def finish(self, status, phase):
        with self.lock:
            self.statuses[self.current] = status
            self.phase = phase
            self.display()

    @contextmanager
    def monitor(self):
        stop = threading.Event()

        def heartbeat():
            while not stop.wait(self.interval):
                try:
                    self.display()
                except OSError:
                    return

        thread = threading.Thread(
            target=heartbeat, name="campaign-progress", daemon=True
        )
        thread.start()
        try:
            yield
        finally:
            stop.set()
            thread.join(timeout=2)

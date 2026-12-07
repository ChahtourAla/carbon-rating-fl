import threading
import unittest

from src.progress import CampaignProgress


class ProgressTests(unittest.TestCase):
    def progress(self):
        self.messages = []
        self.jobs = [
            {"attempt_id": f"j{i}", "rpc_profile": "public", "seed": 42, "repeat": 0}
            for i in range(10)
        ]
        statuses = {j["attempt_id"]: "scheduled" for j in self.jobs}
        statuses.update(j0="completed", j1="failed_reconciled")
        return CampaignProgress(self.jobs, statuses, "pilot", emit=self.messages.append)

    def test_resumed_ordinal_and_global_counts(self):
        p = self.progress()
        p.start(self.jobs[2])
        self.assertIn("Attempt 3/10", self.messages[-1])
        self.assertIn("repetition 1", self.messages[-1])
        self.assertEqual(
            p.counts(),
            {
                "completed": 1,
                "failed": 1,
                "unresolved": 0,
                "not_started": 7,
                "remaining": 8,
            },
        )

    def test_terminal_and_unresolved_failures_have_different_remaining_counts(self):
        p = self.progress()
        p.start(self.jobs[2])
        p.finish("failed_unresolved", "paused")
        self.assertEqual(p.counts()["remaining"], 8)
        self.assertEqual(p.counts()["unresolved"], 1)
        p.finish("failed_reconciled", "closed")
        self.assertEqual(p.counts()["remaining"], 7)
        self.assertEqual(p.counts()["failed"], 2)

    def test_round_stage_parsing_does_not_echo_sensitive_log_text(self):
        p = self.progress()
        p.start(self.jobs[2])
        p.log_line("INFO: [ROUND 12] secret=NEVER_COPY")
        p.log_line("INFO: authenticating fit clients secret=NEVER_COPY")
        self.assertEqual(p.round, 12)
        self.assertEqual(p.phase, "client authentication")
        self.assertNotIn("NEVER_COPY", " ".join(self.messages))
        p.log_line("INFO: configure_fit: strategy sampled 3 clients")
        self.assertEqual(p.phase, "client training / notarization")

    def test_heartbeat_during_quiet_phase_and_cleanup_on_error(self):
        p = self.progress()
        p.start(self.jobs[2])
        observed = threading.Event()
        p.interval = 0.01
        p.emit = lambda _: observed.set()
        with self.assertRaisesRegex(RuntimeError, "example"):
            with p.monitor():
                self.assertTrue(observed.wait(2))
                raise RuntimeError("example")
        self.assertFalse(
            any(t.name == "campaign-progress" for t in threading.enumerate())
        )

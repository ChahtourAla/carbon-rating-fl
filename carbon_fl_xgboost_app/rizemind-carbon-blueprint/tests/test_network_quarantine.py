import json
import tempfile
import unittest
from pathlib import Path

from src.campaign import quarantine_allowed


class QuarantineTests(unittest.TestCase):
    def test_only_explicit_closed_failed_disjoint_hedera_is_allowed(self):
        with tempfile.TemporaryDirectory() as t:
            marker = Path(t)/"closed.json"
            job = {"network":"hedera-testnet"}
            state = {"status":"failed"}
            selected = {"base-sepolia","arc-testnet"}
            explicit = {"hedera-testnet"}
            self.assertFalse(quarantine_allowed(job,state,marker,selected,explicit))
            marker.write_text(json.dumps({"closed":True}))
            self.assertTrue(quarantine_allowed(job,state,marker,selected,explicit))
            self.assertFalse(quarantine_allowed(job,state,marker,selected,set()))
            self.assertFalse(quarantine_allowed(job,state,marker,selected|explicit,explicit))
            self.assertFalse(quarantine_allowed(job,{"status":"started"},marker,selected,explicit))
            self.assertFalse(quarantine_allowed({"network":"base-sepolia"},state,marker,selected,explicit))
            marker.write_text(json.dumps({"closed":False}))
            self.assertFalse(quarantine_allowed(job,state,marker,selected,explicit))

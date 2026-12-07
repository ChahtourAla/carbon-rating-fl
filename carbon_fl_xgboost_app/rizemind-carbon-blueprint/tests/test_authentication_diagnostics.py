import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from eth_account import Account
from rizemind.authentication.signatures.auth import sign_auth_message
from rizemind.authentication.train_auth import (
    parse_train_auth_ins,
    prepare_train_auth_res,
)
from rizemind.contracts.erc.erc5267.typings import EIP712DomainMinimal

from src.authentication import AuditedCanTrainCriterion
from src.v7_runtime import V7Shapley


class AuthenticationDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.account = Account.from_key("0x" + "11" * 32)
        self.domain = EIP712DomainMinimal(
            name="test", version="1", chainId=296, verifyingContract="0x" + "22" * 20
        )
        self.swarm = Mock()
        self.swarm.get_eip712_domain.return_value = self.domain

        def respond(ins, **kwargs):
            challenge = parse_train_auth_ins(ins)
            return prepare_train_auth_res(
                sign_auth_message(
                    account=self.account,
                    round=challenge.round_id,
                    nonce=challenge.nonce,
                    domain=challenge.domain,
                )
            )

        self.client = SimpleNamespace(cid="agency", get_properties=respond)

    def test_permission_read_recovers_after_verified_signature(self):
        self.swarm.can_train.side_effect = [TimeoutError(), True]
        criterion = AuditedCanTrainCriterion(51, self.swarm)
        with patch("src.authentication.time.sleep"):
            self.assertTrue(criterion.select(self.client))
        observation = criterion.observations["agency"]
        self.assertEqual(observation["signer"], self.account.address)
        self.assertEqual(len(observation["permission_reads"]), 2)
        self.assertTrue(observation["allowed"])
        self.assertNotIn("nonce", observation)

    def test_explicit_denial_is_not_retried(self):
        self.swarm.can_train.return_value = False
        criterion = AuditedCanTrainCriterion(51, self.swarm)
        with patch("src.authentication.time.sleep") as sleep:
            self.assertFalse(criterion.select(self.client))
            sleep.assert_not_called()
        self.swarm.can_train.assert_called_once_with(self.account.address, 51)

    def test_invalid_response_cannot_reach_permission_check(self):
        self.client.get_properties = Mock(return_value=SimpleNamespace(properties={}))
        criterion = AuditedCanTrainCriterion(51, self.swarm)
        self.assertFalse(criterion.select(self.client))
        self.swarm.can_train.assert_not_called()
        self.assertEqual(criterion.observations["agency"]["stage"], "signature_parse")

    def test_repeated_permission_errors_remain_fail_closed(self):
        self.swarm.can_train.side_effect = TimeoutError
        criterion = AuditedCanTrainCriterion(51, self.swarm)
        with patch("src.authentication.time.sleep"):
            self.assertFalse(criterion.select(self.client))
        self.assertEqual(self.swarm.can_train.call_count, 3)
        self.assertEqual(criterion.observations["agency"]["error_type"], "TimeoutError")

    def test_zero_clients_produce_actionable_error_before_coalition_division(self):
        strategy = object.__new__(V7Shapley)
        manager = Mock()
        manager.num_available.return_value = 0
        with self.assertRaisesRegex(
            RuntimeError, "requires three authenticated agencies"
        ):
            strategy.configure_evaluate(51, None, manager)

"""Signed Rizemind challenges with observable, fail-closed permission checks."""

import os
import threading
import time

from rizemind.authentication.can_train_criterion import CanTrainCriterion
from rizemind.authentication.signatures.auth import recover_auth_signer
from rizemind.authentication.train_auth import (
    parse_train_auth_res,
    prepare_train_auth_ins,
)
from rizemind.exception.parse_exception import ParseException


class AuditedCanTrainCriterion(CanTrainCriterion):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.observations = {}
        self._audit_lock = threading.Lock()

    def select(self, client):
        observation = {
            "client_id": client.cid,
            "round": self.round_id,
            "stage": "signed_challenge",
            "allowed": False,
        }
        try:
            nonce = os.urandom(32)
            ins = prepare_train_auth_ins(
                round_id=self.round_id, nonce=nonce, domain=self.domain
            )
            response = client.get_properties(ins, timeout=60, group_id=self.round_id)
            observation["stage"] = "signature_parse"
            auth = parse_train_auth_res(response)
            observation["stage"] = "signature_recovery"
            signer = recover_auth_signer(
                round=self.round_id,
                nonce=nonce,
                domain=self.domain,
                signature=auth.signature,
            )
            observation.update(
                stage="contract_permission", signer=signer, permission_reads=[]
            )
            # Only repeat read-only permission queries after verifying the signature.
            # An explicit False is a denial and is never retried or bypassed.
            for attempt in range(3):
                try:
                    allowed = bool(self.swarm.can_train(signer, self.round_id))
                    observation["permission_reads"].append(
                        {"attempt": attempt + 1, "allowed": allowed}
                    )
                    observation["allowed"] = allowed
                    return allowed
                except Exception as exc:
                    observation["permission_reads"].append(
                        {"attempt": attempt + 1, "error_type": type(exc).__name__}
                    )
                    if attempt == 2:
                        observation["error_type"] = type(exc).__name__
                        return False
                    time.sleep(attempt + 1)
        except (ParseException, ValueError) as exc:
            observation["error_type"] = type(exc).__name__
            return False
        except Exception as exc:
            observation["error_type"] = type(exc).__name__
            return False
        finally:
            with self._audit_lock:
                self.observations[client.cid] = observation

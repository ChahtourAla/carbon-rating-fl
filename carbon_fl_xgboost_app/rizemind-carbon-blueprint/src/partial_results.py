"""Durable partial scientific measurements; never a completed model checkpoint."""

import json
import os
import time
import uuid
from pathlib import Path


def atomic_write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(".p_" + uuid.uuid4().hex[:12] + ".tmp")
    payload = json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n"
    for attempt in range(6):
        try:
            with temporary.open("w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(temporary, path)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(min(0.05 * 2**attempt, 0.5))


def checkpoint(strategy, server_round, phase, status="incomplete", error_type=None):
    output = getattr(strategy, "output_dir", None)
    if not isinstance(output, (Path, str)):
        return
    records = getattr(strategy, "partial_rounds", None)
    if records is None:
        records = strategy.partial_rounds = {}
    entry = records.setdefault(
        int(server_round), {"round": int(server_round), "started_epoch": time.time()}
    )
    entry.update(phase=phase, status=status, observed_epoch=time.time())
    if error_type:
        entry["error_type"] = error_type
    if status == "complete":
        entry["end_epoch"] = time.time()
    times = getattr(strategy, "round_times", [])
    for item in times:
        if item["round"] == server_round:
            entry.update(item)
    output = Path(output)
    atomic_write(output / "partial_rounds.json", list(records.values()))
    atomic_write(
        output / "partial_progress.json",
        {
            "round": server_round,
            "phase": phase,
            "status": status,
            "error_type": error_type,
            "observed_epoch": time.time(),
            "fully_closed_rounds": sum(
                r["status"] == "complete" for r in records.values()
            ),
            "best_round_so_far": getattr(strategy, "best_round", None),
            "not_a_completed_model": True,
        },
    )
    atomic_write(
        output / "round_times.json",
        [
            {
                **item,
                "round_status": records.get(item["round"], {}).get(
                    "status", "incomplete"
                ),
            }
            for item in times
        ],
    )
    atomic_write(output / "partial_history.json", getattr(strategy, "history", []))

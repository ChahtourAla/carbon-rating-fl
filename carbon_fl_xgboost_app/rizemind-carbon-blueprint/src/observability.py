"""Optional inclusive phase spans and bounded-frequency host context; no model changes."""

import functools
import json
import os
import threading
import time
import urllib.request
from collections.abc import Mapping
from pathlib import Path


def phase(kind):
    def decorate(function):
        @functools.wraps(function)
        def measured(*args, **kwargs):
            config = getattr(args[0], "run_config", {}) if args else {}
            if not isinstance(config, Mapping):
                config = {}
            gateway = (
                config.get("v7-rpc-url")
                if config.get("v7-observability") is True
                else None
            ) or os.environ.get("V7_PHASE_GATEWAY")
            if not gateway:
                return function(*args, **kwargs)
            start = time.time()
            mono_start = time.perf_counter()
            error_type = None
            try:
                return function(*args, **kwargs)
            except BaseException as exc:
                error_type = type(exc).__name__
                raise
            finally:
                value = {
                    "kind": kind,
                    "start_epoch": start,
                    "end_epoch": start + time.perf_counter() - mono_start,
                    "duration_clock": "monotonic_anchored",
                    "pid": os.getpid(),
                    "outcome": "failed" if error_type else "success",
                    "error_type": error_type,
                }
                payload = json.dumps(
                    {
                        "jsonrpc": "2.0",
                        "id": 1,
                        "method": "audit_span",
                        "params": [value],
                    }
                ).encode()
                request = urllib.request.Request(
                    gateway, payload, {"Content-Type": "application/json"}
                )
                with urllib.request.urlopen(request, timeout=30) as response:
                    if json.load(response).get("error"):
                        raise RuntimeError(
                            "Phase telemetry failed; benchmark incomplete"
                        )

        return measured

    return decorate


class HostSampler:
    """Global host context, not per-client attribution. Wall/monotonic gaps flag suspension."""

    def __init__(self, path, interval=5):
        self.path, self.interval = Path(path), interval
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self.sample, daemon=True)
        self.error = None

    def sample(self):
        try:
            self._sample()
        except Exception as exc:
            self.error = type(exc).__name__

    def _sample(self):
        try:
            import psutil
        except ImportError:
            psutil = None
        previous = None
        while not self.stop_event.is_set():
            wall, mono = time.time(), time.monotonic()
            row = {
                "epoch": wall,
                "monotonic": mono,
                "cpu_percent": None,
                "memory_percent": None,
                "available_memory_bytes": None,
                "power_plugged": None,
                "suspension_or_clock_gap": None,
            }
            if previous:
                row["suspension_or_clock_gap"] = (
                    wall - previous[0] > self.interval * 3
                    or abs((wall - previous[0]) - (mono - previous[1])) > 2
                )
            if psutil:
                memory = psutil.virtual_memory()
                row.update(
                    cpu_percent=psutil.cpu_percent(),
                    memory_percent=memory.percent,
                    available_memory_bytes=memory.available,
                )
                battery = psutil.sensors_battery()
                row["power_plugged"] = battery.power_plugged if battery else None
            elif os.name == "nt":
                row.update(windows_context())
            with self.path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(row) + "\n")
            previous = wall, mono
            self.stop_event.wait(self.interval)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.stop_event.set()
        self.thread.join(timeout=self.interval + 1)
        if self.error:
            raise RuntimeError("Host telemetry failed: " + self.error)


_last_cpu = None


def windows_context():
    """Native Windows measurements without adding a training dependency."""
    import ctypes
    from ctypes import wintypes

    global _last_cpu

    class Memory(ctypes.Structure):
        _fields_ = [("length", wintypes.DWORD), ("load", wintypes.DWORD)] + [
            (name, ctypes.c_ulonglong)
            for name in (
                "total",
                "available",
                "page_total",
                "page_available",
                "virtual_total",
                "virtual_available",
                "extended",
            )
        ]

    memory = Memory()
    memory.length = ctypes.sizeof(memory)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(memory)):
        raise OSError("Windows memory sampling unavailable")
    times = [wintypes.FILETIME() for _ in range(3)]
    if not ctypes.windll.kernel32.GetSystemTimes(*(ctypes.byref(x) for x in times)):
        raise OSError("Windows CPU sampling unavailable")
    idle, kernel, user = [(x.dwHighDateTime << 32) | x.dwLowDateTime for x in times]
    current = (idle, kernel + user)
    cpu = None
    if _last_cpu and current[1] > _last_cpu[1]:
        cpu = 100 * (1 - (current[0] - _last_cpu[0]) / (current[1] - _last_cpu[1]))
    _last_cpu = current

    class Power(ctypes.Structure):
        _fields_ = [
            ("ac", ctypes.c_ubyte),
            ("flags", ctypes.c_ubyte),
            ("percent", ctypes.c_ubyte),
            ("reserved", ctypes.c_ubyte),
            ("life", wintypes.DWORD),
            ("full", wintypes.DWORD),
        ]

    power = Power()
    available = ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(power))
    return {
        "cpu_percent": cpu,
        "memory_percent": memory.load,
        "available_memory_bytes": memory.available,
        "power_plugged": bool(power.ac) if available and power.ac in (0, 1) else None,
    }

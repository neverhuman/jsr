"""Measure only this trainer PID and terminate it on a CUDA memory admission failure."""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time


class CudaBudgetError(RuntimeError):
    pass


def own_cuda_memory_mib(pid: int) -> int:
    result = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
        check=True, capture_output=True, text=True, timeout=5,
    )
    total = 0
    for line in result.stdout.splitlines():
        if not line.strip():
            continue
        process, memory = (item.strip() for item in line.split(",", 1))
        if int(process) == pid:
            try:
                total += int(memory)
            except ValueError as error:
                raise CudaBudgetError("nvidia-smi cannot measure this process") from error
    return total


class CudaBudget:
    """Fail closed and preserve measurements; never signal any other process.

    The CUDA allocator limit reserves headroom before allocations. This watcher
    additionally measures the whole PID, including context allocations, at 4 Hz.
    A breach sends SIGTERM only to the PID that constructed the watcher.
    """

    def __init__(self, receipt: str, limit_gib: float = 20.0, *, interval: float = 0.25,
                 measure=None, terminate=None):
        if not 1.0 < limit_gib <= 20.0:
            raise ValueError("CUDA memory limit must be in (1,20] GiB")
        self.pid = os.getpid()
        self.receipt = Path(receipt)
        self.limit_mib = int(limit_gib * 1024)
        self.interval = interval
        self.measure = measure or own_cuda_memory_mib
        self.terminate = terminate or (lambda pid: os.kill(pid, signal.SIGTERM))
        self.stop = threading.Event()
        self.failure: str | None = None
        self._failure_cause: BaseException | None = None
        self.started = time.monotonic()
        self.measurements: list[dict] = []
        self.thread: threading.Thread | None = None

    def summary(self) -> dict:
        return {"schema": "isosyll.personal-cuda-budget.v1", "pid": self.pid,
                "limit_mib": self.limit_mib, "interval_sec": self.interval,
                "peak_process_mib": max((row["process_mib"] for row in self.measurements), default=0),
                "failure": self.failure,
                "failure_type": type(self._failure_cause).__name__ if self._failure_cause is not None else None,
                "measurements": list(self.measurements)}

    def _fail(self, message: str, cause: BaseException | None = None) -> None:
        if self._failure_cause is None:
            self._failure_cause = cause
        if self.failure is None:
            self.failure = message

    def _write_receipt(self) -> None:
        fd, temporary = tempfile.mkstemp(prefix=".cuda-budget-", dir=self.receipt.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(self.summary(), stream, indent=2)
                stream.write("\n")
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.receipt)
            directory = os.open(self.receipt.parent, os.O_RDONLY)
            try:
                os.fsync(directory)
            finally:
                os.close(directory)
        finally:
            if os.path.exists(temporary):
                os.unlink(temporary)

    def _sample(self) -> None:
        completed = False
        try:
            try:
                memory = self.measure(self.pid)
                if memory < 0:
                    raise CudaBudgetError("invalid process CUDA memory measurement")
                self.measurements.append({"elapsed_sec": round(time.monotonic() - self.started, 3),
                                          "process_mib": memory})
                if memory > self.limit_mib:
                    self._fail("process CUDA memory exceeded limit")
            except (OSError, ValueError, subprocess.CalledProcessError,
                    subprocess.TimeoutExpired, CudaBudgetError) as error:
                # Receipts contain error types, never driver output or commands.
                self._fail(f"CUDA memory measurement failed: {type(error).__name__}", error)
            try:
                self._write_receipt()
            except OSError as error:
                self._fail(f"CUDA measurement receipt failed: {type(error).__name__}", error)
            completed = True
        finally:
            if not completed:
                cause = sys.exc_info()[1]
                self._fail(f"CUDA measurement operation failed unexpectedly: {type(cause).__name__}", cause)

    def _watch(self) -> None:
        completed = False
        try:
            while not self.stop.wait(self.interval):
                self._sample()
                if self.failure:
                    completed = True
                    return
            completed = True  # The caller explicitly stopped the watcher.
        finally:
            try:
                if not completed:
                    cause = sys.exc_info()[1]
                    self._fail(f"CUDA budget watcher failed unexpectedly: {type(cause).__name__}", cause)
                    try:
                        self._write_receipt()
                    except OSError as error:
                        self._fail(f"CUDA measurement receipt failed: {type(error).__name__}", error)
            finally:
                # Even an unexpected measurement/receipt bug cannot bypass abort.
                if self.failure:
                    self.terminate(self.pid)

    def check(self) -> None:
        if self.thread is not None and not self.thread.is_alive() and not self.stop.is_set():
            self._fail("CUDA budget watcher stopped without an explicit stop")
        if self.failure:
            raise CudaBudgetError(self.failure) from self._failure_cause

    def __enter__(self):
        self._sample()
        self.check()  # No trainer is running yet, so a startup refusal needs no signal.
        self.thread = threading.Thread(target=self._watch, name="personal-cuda-budget", daemon=True)
        self.thread.start()
        return self

    def __exit__(self, exc_type, *_):
        self.stop.set()
        if self.thread is not None:
            self.thread.join(timeout=6)
            if self.thread.is_alive():
                self._fail("CUDA measurement worker did not stop")
        self._sample()
        if exc_type is None:
            self.check()

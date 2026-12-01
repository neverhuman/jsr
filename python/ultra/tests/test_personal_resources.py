"""CUDA process accounting and owned-PID termination without a real GPU."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import threading
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from personal.resources import CudaBudget, CudaBudgetError, own_cuda_memory_mib  # noqa: E402


def test_nvidia_accounting_sums_only_owned_pid_across_gpus(monkeypatch):
    seen = []

    def run(command, **kwargs):
        seen.append(command)
        return SimpleNamespace(stdout="123, 200\n999, 22000\n123, 300\n")

    monkeypatch.setattr("subprocess.run", run)
    assert own_cuda_memory_mib(123) == 500
    assert "--query-compute-apps=pid,used_memory" in seen[0]


def test_budget_records_private_measurements_and_never_signals_foreign_jobs(tmp_path):
    receipt = tmp_path / "CUDA_BUDGET.json"
    with CudaBudget(str(receipt), measure=lambda _: 1200,
                    terminate=lambda _: pytest.fail("in-budget trainer was terminated")) as monitor:
        monitor.check()
    record = json.loads(receipt.read_text())
    assert record["pid"] == os.getpid() and record["peak_process_mib"] == 1200
    assert record["failure"] is None
    assert receipt.stat().st_mode & 0o777 == 0o600
    assert not monitor.thread.is_alive()
    monitor.check()  # An explicit normal stop must not look like watcher failure.


def test_over_budget_watcher_terminates_only_own_pid_and_preserves_receipt(tmp_path):
    samples = iter((100, 21000, 21000))
    signalled = []
    terminated = threading.Event()

    def terminate(pid):
        signalled.append(pid)
        terminated.set()

    receipt = tmp_path / "CUDA_BUDGET.json"
    with pytest.raises(CudaBudgetError, match="exceeded"):
        with CudaBudget(str(receipt), interval=0.001, measure=lambda _: next(samples),
                        terminate=terminate) as monitor:
            assert terminated.wait(1)
            monitor.check()
    record = json.loads(receipt.read_text())
    assert signalled == [os.getpid()]
    assert record["peak_process_mib"] == 21000
    assert record["failure"] == "process CUDA memory exceeded limit"


def test_unmeasurable_memory_fails_before_starting_a_worker(tmp_path):
    def unavailable(_):
        raise OSError("driver unavailable")

    receipt = tmp_path / "CUDA_BUDGET.json"
    with pytest.raises(CudaBudgetError, match="measurement failed"):
        with CudaBudget(str(receipt), measure=unavailable):
            pytest.fail("unmeasurable CUDA usage was admitted")
    assert json.loads(receipt.read_text())["measurements"] == []


@pytest.mark.parametrize("cause", [ValueError("invalid driver row"),
                                  subprocess.CalledProcessError(1, ["synthetic-driver"]),
                                  subprocess.TimeoutExpired(["synthetic-driver"], 5),
                                  CudaBudgetError("driver cannot measure this process")])
def test_declared_measurement_errors_preserve_cause_and_refuse_startup(tmp_path, cause):
    def unavailable(_):
        raise cause

    monitor = CudaBudget(str(tmp_path / "CUDA_BUDGET.json"), measure=unavailable)
    with pytest.raises(CudaBudgetError, match="measurement failed") as failure:
        with monitor:
            pytest.fail("measurement failure reached optimizer work")
    assert failure.value.__cause__ is cause
    assert monitor.thread is None
    record = json.loads(monitor.receipt.read_text())
    assert record["failure_type"] == type(cause).__name__


@pytest.mark.parametrize("operation", ["measure", "receipt"])
def test_unexpected_watcher_exception_latches_aborts_and_blocks_work(tmp_path, monkeypatch, operation):
    class UnexpectedMonitorBug(RuntimeError):
        pass

    cause = UnexpectedMonitorBug("synthetic unexpected failure")
    main_thread = threading.current_thread()
    terminated = threading.Event()
    signals, unhandled, optimizer_work = [], [], []
    monkeypatch.setattr(threading, "excepthook", lambda args: unhandled.append(args.exc_value))

    def measure(_):
        if operation == "measure" and threading.current_thread() is not main_thread:
            raise cause
        return 100

    def terminate(pid):
        signals.append(pid)
        terminated.set()

    monitor = CudaBudget(str(tmp_path / "CUDA_BUDGET.json"), interval=0.001,
                         measure=measure, terminate=terminate)
    write_receipt = monitor._write_receipt

    def receipt():
        if operation == "receipt" and threading.current_thread() is not main_thread:
            raise cause
        write_receipt()

    monkeypatch.setattr(monitor, "_write_receipt", receipt)
    with pytest.raises(CudaBudgetError, match="failed unexpectedly") as failure:
        with monitor:
            assert terminated.wait(1)
            monitor.check()
            optimizer_work.append("unreachable")
    assert failure.value.__cause__ is cause
    assert signals == [os.getpid()]
    assert optimizer_work == []
    assert unhandled == [cause], "the unexpected bug still reaches Python's thread exception boundary"
    assert not monitor.thread.is_alive()
    with pytest.raises(CudaBudgetError) as later:
        monitor.check()
    assert later.value.__cause__ is cause
    record = json.loads(monitor.receipt.read_text())
    assert record["failure_type"] == "UnexpectedMonitorBug"


def test_known_receipt_io_failure_aborts_and_remains_latched(tmp_path, monkeypatch):
    main_thread = threading.current_thread()
    cause = OSError("synthetic receipt I/O failure")
    terminated = threading.Event()
    signals = []

    def terminate(pid):
        signals.append(pid)
        terminated.set()

    monitor = CudaBudget(str(tmp_path / "CUDA_BUDGET.json"), interval=0.001,
                         measure=lambda _: 100, terminate=terminate)
    write_receipt = monitor._write_receipt

    def receipt():
        if threading.current_thread() is not main_thread:
            raise cause
        write_receipt()

    monkeypatch.setattr(monitor, "_write_receipt", receipt)
    with pytest.raises(CudaBudgetError, match="receipt failed") as failure:
        with monitor:
            assert terminated.wait(1)
            monitor.check()
    assert failure.value.__cause__ is cause
    assert signals == [os.getpid()]
    assert json.loads(monitor.receipt.read_text())["failure_type"] == "OSError"

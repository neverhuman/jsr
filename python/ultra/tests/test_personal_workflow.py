"""Synthetic transport witnesses: no SSH, real data, microphone or CUDA access."""
from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

REPO = Path(__file__).resolve().parents[3]
HELPER = REPO / "python/ultra/personal/workflow.py"
FIXTURES = REPO / "python/ultra/fixtures/personal_workflow"
spec = importlib.util.spec_from_file_location("personal_workflow_fixture", HELPER)
workflow = importlib.util.module_from_spec(spec)
spec.loader.exec_module(workflow)


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        (REPO / ".agent").mkdir(exist_ok=True)
        self.temporary = tempfile.TemporaryDirectory(prefix="workflow-fixture-", dir=REPO / ".agent")
        self.base = Path(self.temporary.name)
        self.root = self.base / "private"
        self.root.mkdir(mode=0o700)
        self.tools = self.base / "tools"
        self.tools.mkdir(mode=0o700)
        self.log = self.base / "calls.jsonl"
        self.native = self.tools / "native"
        self.native.write_bytes((FIXTURES / "native_cli.py").read_bytes())
        self.native.chmod(0o700)
        self.remote = self.base / "remote"
        self.remote.mkdir(mode=0o700)
        self.environment = {**os.environ, "MOCK_CALLS": str(self.log),
                            "MOCK_REMOTE": str(self.remote), "MOCK_NATIVE": str(self.native),
                            "ISOSYLL_BIN": str(self.native), "ISOSYLL_PERSONAL_DIR": str(self.root),
                            "PATH": str(self.tools) + os.pathsep + os.environ["PATH"]}
        (self.tools / "ssh").write_bytes((FIXTURES / "ssh_transport.py").read_bytes())
        (self.tools / "rsync").write_bytes((FIXTURES / "rsync_transport.py").read_bytes())
        for name in ("ssh", "rsync"):
            (self.tools / name).chmod(0o700)

    def tearDown(self):
        self.temporary.cleanup()

    def run_script(self, name, *args):
        return subprocess.run(["bash", str(REPO / "ops/personal" / name), *args],
                              env=self.environment, capture_output=True, text=True, timeout=30)

    def snapshot(self, name="fixture"):
        snapshot = self.root / name
        snapshot.mkdir(mode=0o700)
        (snapshot / "ledger.jsonl").write_text("synthetic fixture only\n")
        (snapshot / "MANIFEST.json").write_text(json.dumps({"version": 1, "snapshot_id": name,
            "profile_id": "mic", "ledger_sha256": "a" * 64, "files": []}))
        return snapshot

    def calls(self):
        return [json.loads(line) for line in self.log.read_text().splitlines()] if self.log.exists() else []

    def test_unknown_native_invocation_fails_and_logs_the_attempt(self):
        result = subprocess.run([str(self.native), "unknown-command", "--synthetic"],
                                env=self.environment, capture_output=True, text=True, timeout=5)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(result.stdout, "")
        self.assertIn("unexpected native invocation", result.stderr)
        self.assertEqual(self.calls(), [["native", "unknown-command", "--synthetic"]])

    def test_workflow_cli_declared_failure_is_json_and_nonzero(self):
        result = subprocess.run(["python3", str(HELPER), "path", "s3://bucket/private"],
                                env=self.environment, capture_output=True, text=True, timeout=5)
        self.assertEqual(result.returncode, 1)
        self.assertEqual(result.stdout, "")
        error = json.loads(result.stderr)
        self.assertEqual(error["schema"], "isosyll.personal-workflow-error/v1")
        self.assertEqual(error["error"], "ValueError")
        self.assertIn("cloud/object storage", error["message"])
        self.assertEqual(self.calls(), [])

    def test_workflow_cli_unexpected_bug_retains_traceback_and_nonzero_status(self):
        program = """import importlib.util,sys
spec=importlib.util.spec_from_file_location('workflow_fault',sys.argv[1])
module=importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
class UnexpectedWorkflowBug(RuntimeError): pass
def broken(_): raise UnexpectedWorkflowBug('synthetic unexpected workflow failure')
module.main=broken
module.cli(['path','/'])
"""
        result = subprocess.run(["python3", "-c", program, str(HELPER)], env=self.environment,
                                capture_output=True, text=True, timeout=5)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(result.stdout, "")
        self.assertIn("Traceback (most recent call last)", result.stderr)
        self.assertIn("UnexpectedWorkflowBug: synthetic unexpected workflow failure", result.stderr)
        self.assertNotIn("isosyll.personal-workflow-error/v1", result.stderr)
        self.assertEqual(self.calls(), [])

    def test_export_receipt_collision_refuses_before_native_and_preserves_source(self):
        fake_repo = self.base / "source"
        fake_repo.mkdir()
        receipt = self.root / "receipts/mic/dataset.json"
        workflow.write_json(receipt, {"existing": True})
        with patch.dict(os.environ, self.environment), patch.object(workflow.subprocess, "run") as native:
            with self.assertRaises(FileExistsError):
                workflow.export(str(fake_repo), str(self.native), str(self.root), "mic", "dataset")
            native.assert_not_called()
        self.assertEqual(json.loads(receipt.read_text()), {"existing": True})
        self.assertFalse((self.root / "datasets/mic/dataset").exists())

    def test_export_publishes_private_adjacent_receipt_and_refuses_repeat(self):
        fake_repo = self.base / "source"
        fake_repo.mkdir()
        with patch.dict(os.environ, self.environment):
            result = workflow.export(str(fake_repo), str(self.native), str(self.root), "mic", "dataset")
        self.assertEqual(result["manifest_sha256"], workflow.sha256(Path(result["snapshot_dir"]) / "MANIFEST.json"))
        receipt = self.root / "receipts/mic/dataset.json"
        self.assertEqual(receipt.stat().st_mode & 0o777, 0o600)
        self.assertFalse((Path(result["snapshot_dir"]) / "dataset.json").exists())
        with patch.dict(os.environ, self.environment):
            with self.assertRaises(FileExistsError):
                workflow.export(str(fake_repo), str(self.native), str(self.root), "mic", "dataset")

    def test_mock_push_provenance_collision_and_no_deletion(self):
        snapshot = self.snapshot()
        before = {p.name: p.read_bytes() for p in snapshot.iterdir()}
        result = self.run_script("remote.sh", "push", str(snapshot), "fixture")
        self.assertEqual(result.returncode, 0, result.stderr)
        identity = workflow.identity(snapshot)
        incoming = self.remote / (".incoming-" + identity["manifest_sha256"])
        destination = self.remote / "datasets/mic/fixture"
        self.assertTrue(incoming.is_dir())
        self.assertEqual(workflow.identity(destination)["manifest_sha256"], identity["manifest_sha256"])
        self.assertEqual(before, {p.name: p.read_bytes() for p in snapshot.iterdir()})
        repeat = self.run_script("remote.sh", "push", str(snapshot), "fixture")
        self.assertNotEqual(repeat.returncode, 0)
        self.assertEqual(len([row for row in self.calls() if row[0] == "rsync"]), 1)
        self.assertTrue(incoming.exists() and destination.exists())
        receipt = json.loads((self.remote / "receipts/mic/fixture.json").read_text())
        self.assertTrue(receipt["native_import_verified"])
        self.assertFalse(any("--delete" in arg for row in self.calls() for arg in row))

    def test_cloud_destinations_refuse_before_native_transport_or_file_creation(self):
        destinations = ("s3://bucket/private", "s3a://bucket/private", "gs://bucket/private",
                        "gcs://bucket/private", "az://bucket/private", "abfs://container/private",
                        "abfss://container/private", "r2://bucket/private", "b2://bucket/private",
                        "swift://container/private", "oss://bucket/private", "cos://bucket/private",
                        "https://storage.example/private", "cloud:bucket/private")
        for destination in destinations:
            with self.subTest(destination=destination):
                with self.assertRaisesRegex(ValueError, "cloud/object storage"):
                    workflow.absolute(destination)
                with self.assertRaisesRegex(ValueError, "cloud/object-storage"):
                    workflow.ssh_host(destination)
                result = self.run_script("remote.sh", "push", destination, "fixture")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("cloud/object storage", result.stderr)
                result = self.run_script("remote.sh", "pull", "fixture", destination)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("cloud/object storage", result.stderr)
        self.assertEqual(self.calls(), [])
        self.assertEqual(list(self.remote.iterdir()), [])

    def test_cloud_host_and_export_root_are_refused_before_native_or_transport(self):
        for key in ("ISOSYLL_TRAIN_HOST", "ISOSYLL_PERSONAL_DIR", "ISOSYLL_REMOTE_BIN"):
            with self.subTest(key=key):
                with patch.dict(self.environment, {key: "s3://bucket/private"}):
                    result = self.run_script("remote.sh", "export", "mic", "fixture")
                self.assertNotEqual(result.returncode, 0)
                self.assertIn("cloud/object", result.stderr)
        self.assertEqual(self.calls(), [])

    def test_rsync_cannot_inherit_an_alternate_transport(self):
        snapshot = self.snapshot()
        self.environment.update({"RSYNC_RSH": "cloud-uploader", "RSYNC_CONNECT_PROG": "cloud-uploader",
                                 "RSYNC_PROXY": "cloud.invalid:443"})
        result = self.run_script("remote.sh", "push", str(snapshot), "fixture")
        self.assertEqual(result.returncode, 0, result.stderr)
        transfer, = [row for row in self.calls() if row[0] == "rsync"]
        self.assertEqual(transfer[transfer.index("-e") + 1], "ssh -o BatchMode=yes")
        self.assertTrue(transfer[-1].startswith("xbabe3:/home/ubuntu/"))

    def test_training_helpers_refuse_cloud_paths_before_host_or_device_checks(self):
        args = ("dataset", "run", "--steps", "1", "--runtime-sec", "30",
                "--baseline", "s3://bucket/private", "--binary", str(self.native),
                "--prepare-bin", str(self.native))
        result = self.run_script("train.sh", *args)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("cloud/object storage", result.stderr)
        result = self.run_script("cuda-smoke.sh", str(self.root), str(self.root),
                                 "gs://bucket/private", str(self.native))
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("cloud/object storage", result.stderr)
        self.assertEqual(self.calls(), [])

    def test_export_cannot_put_personal_data_in_release_staging(self):
        with patch.object(workflow.subprocess, "run") as native:
            with self.assertRaisesRegex(ValueError, "outside the source checkout"):
                workflow.export(str(REPO), str(self.native), str(REPO / "dist/private-audio"),
                                "mic", "fixture")
            native.assert_not_called()
        self.assertFalse((REPO / "dist/private-audio").exists())

    def test_mismatched_id_fails_before_ssh_and_tampered_manifest_fails_identity(self):
        snapshot = self.snapshot()
        facts = workflow.identity(snapshot)
        result = self.run_script("remote.sh", "push", str(snapshot), "wrong")
        self.assertNotEqual(result.returncode, 0)
        self.assertFalse(any(row[0] == "ssh" for row in self.calls()))
        (snapshot / "MANIFEST.json").write_text((snapshot / "MANIFEST.json").read_text() + "\n")
        with self.assertRaises(ValueError):
            workflow.identity(snapshot, "fixture", facts["manifest_sha256"])

    def test_roots_symlinks_and_global_reservations_fail_closed(self):
        with self.assertRaises(ValueError):
            workflow.data_root(str(REPO / "target/accidental-dataset"), str(REPO))
        with self.assertRaises(ValueError):
            workflow.data_root("relative")
        link = self.base / "link"
        link.symlink_to(self.root, target_is_directory=True)
        with self.assertRaises(ValueError):
            workflow.absolute(link / "dataset")
        with patch.object(workflow, "MAX_BYTES", 3000), patch.object(workflow, "MIN_FREE", 0):
            workflow.reserve_dataset(self.remote, "mic", "first", "a" * 64, 900)
            with self.assertRaises(ValueError):
                workflow.reserve_dataset(self.remote, "mic", "second", "b" * 64, 900)

    def test_help_and_missing_budgets_never_reach_transport_or_training(self):
        result = self.run_script("train.sh", "--help")
        self.assertEqual(result.returncode, 0)
        self.assertIn("--runtime-sec", result.stdout)
        result = self.run_script("train.sh", "dataset", "run")
        self.assertNotEqual(result.returncode, 0)
        result = self.run_script("launch-mic.sh", "--help")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(self.calls(), [["native", "tui", "--help"]])

    def test_returned_generation_keeps_receipt_outside_manifest_and_refuses_collision(self):
        out = self.root / "generations/candidate"
        fake_repo = self.base / "source"
        fake_repo.mkdir()
        workflow.fresh_model_dir(str(out), str(fake_repo))
        (out / "MANIFEST").write_text("synthetic model inventory only\n")
        digest = workflow.sha256(out / "MANIFEST")
        with patch.dict(os.environ, self.environment):
            with self.assertRaises(ValueError):
                workflow.returned_model(str(out), "0" * 64, str(self.native))
            receipt = workflow.returned_model(str(out), digest, str(self.native))
        self.assertFalse(receipt["activated"])
        self.assertEqual(json.loads(out.with_name("candidate.return.json").read_text()), receipt)
        self.assertEqual([p.name for p in out.iterdir()], ["MANIFEST"])
        with self.assertRaises(FileExistsError):
            workflow.fresh_model_dir(str(out), str(fake_repo))

    def test_launcher_default_invocation_pins_root_without_creating_it(self):
        import pty

        # This external path stays nonexistent; all actual fixture files stay in .agent.
        root = REPO.parent / (".workflow-uncreated-" + self.base.name)
        self.assertFalse(root.exists())
        master, slave = pty.openpty()
        try:
            result = subprocess.run(["bash", str(REPO / "ops/personal/launch-mic.sh"),
                                     "--model", str(self.base / "model")],
                                    env={**self.environment, "ISOSYLL_PERSONAL_DIR": str(root)},
                                    stdin=slave, stdout=slave, stderr=subprocess.PIPE,
                                    text=True, timeout=10)
        finally:
            os.close(slave)
            os.close(master)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertFalse(root.exists())
        self.assertEqual(self.calls()[-1], ["native", "tui", "--model", str(self.base / "model"),
                                          "--personal-dir", str(root)])


if __name__ == "__main__":
    unittest.main()

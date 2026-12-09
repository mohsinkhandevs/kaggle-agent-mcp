import json
import re
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import Mock, patch

from mcp import Client
from mcp.client.stdio import StdioServerParameters

from kaggle_train.runner import KaggleCLI, TrainingError, TrainingRuns


class RunWorkflowTests(unittest.TestCase):
    def setUp(self):
        temp = self.enterContext(TemporaryDirectory())
        self.workspace = Path(temp) / "training project with spaces"
        self.workspace.mkdir()
        self.workspace = self.workspace.resolve()
        self.script = self.workspace / "train.py"
        self.script.write_text("print('train a model')\n", encoding="utf-8")
        self.kaggle = Mock(spec=KaggleCLI)
        self.runs = TrainingRuns(self.workspace, self.kaggle)

    def test_pins_the_version_and_downloads_after_a_restart(self):
        def accept_push(*args, timeout, cwd):
            self.assertEqual(cwd, self.workspace)
            upload = Path(args[3])
            metadata = json.loads((upload / "kernel-metadata.json").read_text(encoding="utf-8"))
            saved = self.runs.list_runs()
            self.assertEqual(saved[0]["submission"], "submitting")
            self.assertEqual(metadata["id"] + "/1", saved[0]["kaggle_ref"])
            self.assertTrue(metadata["is_private"])
            self.assertFalse(metadata["enable_internet"])
            self.assertEqual(metadata["dataset_sources"], ["student/course-data"])
            self.assertEqual(args[4:], ("--accelerator", "NvidiaTeslaT4", "--timeout", "300"))
            self.assertEqual({path.name for path in upload.iterdir()}, {"kernel-metadata.json", "train.py"})
            self.assertEqual((upload / "train.py").read_bytes(), self.script.read_bytes())
            return "Kernel version 7 successfully pushed."

        self.kaggle.run.side_effect = accept_push
        run = self.runs.submit(
            "train.py", "student", datasets=["student/course-data"], max_runtime_seconds=300,
            artifacts=["checkpoints/model.safetensors", "metrics.json"],
        )

        def get_completed_run(*args, **kwargs):
            self.assertEqual(args[2], run["kaggle_ref"])
            self.assertTrue(args[2].endswith("/7"))
            if args[1] == "status":
                return f'{args[2]} has status "KernelWorkerStatus.COMPLETE"'
            self.assertEqual(args[1], "output")
            directory = Path(args[args.index("-p") + 1])
            pattern = args[args.index("--file-pattern") + 1]
            self.assertIsNone(re.search(pattern, "other/metrics.json"))
            for name, content in (
                ("checkpoints/model.safetensors", b"weights"),
                ("metrics.json", b'{"loss": 0.1}'),
            ):
                self.assertIsNotNone(re.search(pattern, name))
                artifact = directory / name
                artifact.parent.mkdir(parents=True, exist_ok=True)
                artifact.write_bytes(content)
            return ""

        self.kaggle.run.side_effect = get_completed_run
        restarted = TrainingRuns(self.workspace, self.kaggle)
        self.assertEqual(restarted.list_runs()[0]["run_id"], run["run_id"])
        self.assertEqual(restarted.status(run["run_id"])["status"], "complete")
        result = restarted.download(run["run_id"])
        self.assertEqual([file["name"] for file in result["files"]], run["artifacts"])
        self.assertEqual(json.loads(Path(result["files"][1]["path"]).read_text()), {"loss": 0.1})
        receipt = json.loads(Path(result["receipt"]).read_text(encoding="utf-8"))
        self.assertEqual(receipt["kaggle_ref"], run["kaggle_ref"])
        self.assertEqual(receipt["files"][0]["sha256"], result["files"][0]["sha256"])

        self.kaggle.reset_mock()
        self.assertEqual(restarted.download(run["run_id"]), result)
        self.kaggle.run.assert_not_called()

    def test_ambiguous_push_stays_recoverable(self):
        self.kaggle.run.side_effect = TrainingError("Kaggle CLI timed out.")
        run = self.runs.submit("train.py", "student", accelerator="cpu")
        self.assertEqual(run["submission"], "unconfirmed")
        self.assertEqual(self.kaggle.run.call_count, 1)
        self.assertNotIn("--accelerator", self.kaggle.run.call_args.args)
        self.assertEqual(self.runs.status(run["run_id"])["status"], "submission_unknown")

        duplicate = TrainingRuns(self.workspace, self.kaggle).submit("train.py", "student", accelerator="cpu")
        self.assertEqual(duplicate["run_id"], run["run_id"])
        self.assertTrue(duplicate["reused"])
        self.assertEqual(duplicate["status"], "submission_unknown")
        self.assertEqual(sum(call.args[1] == "push" for call in self.kaggle.run.call_args_list), 1)

        self.kaggle.run.side_effect = None
        self.kaggle.run.return_value = f'{run["kaggle_ref"]} has status "KernelWorkerStatus.RUNNING"'
        restarted = TrainingRuns(self.workspace, self.kaggle)
        self.assertEqual(restarted.list_runs(), [run])
        status = restarted.status(run["run_id"])
        self.assertEqual(status["status"], "running")
        self.assertFalse(status["version_provisional"])
        self.assertEqual(restarted.list_runs()[0]["submission"], "submitted")
        self.kaggle.reset_mock()
        self.assertEqual(restarted.submit("train.py", "student", accelerator="cpu")["run_id"], run["run_id"])
        self.kaggle.run.assert_not_called()

    def test_concurrent_requests_can_claim_identical_code_once(self):
        push_started = Event()
        allow_push_to_finish = Event()

        def kaggle(*args, **kwargs):
            if args[1] == "push":
                push_started.set()
                if not allow_push_to_finish.wait(5):
                    self.fail("Concurrent submit never returned its saved run")
                return "Kernel version 1 successfully pushed."
            raise TrainingError("404 version unavailable while upload is pending")

        self.kaggle.run.side_effect = kaggle
        self.addCleanup(allow_push_to_finish.set)
        with ThreadPoolExecutor() as executor:
            first = executor.submit(self.runs.submit, "train.py", "student")
            self.assertTrue(push_started.wait(5))
            second = TrainingRuns(self.workspace, self.kaggle).submit("train.py", "student")
            allow_push_to_finish.set()
            self.assertEqual(first.result(timeout=5)["run_id"], second["run_id"])
        self.assertTrue(second["reused"])
        self.assertEqual(second["status"], "submission_unknown")
        self.assertEqual(sum(call.args[1] == "push" for call in self.kaggle.run.call_args_list), 1)

    def test_rollback_can_read_new_run_history(self):
        self.kaggle.run.return_value = "Kernel version 1 successfully pushed."
        run = self.runs.submit("train.py", "student", request_id="first-training")
        directory = self.workspace / ".kaggle-train" / run["run_id"]
        legacy = json.loads((directory / "run.json").read_text(encoding="utf-8"))
        identity = json.loads((directory / "request.json").read_text(encoding="utf-8"))
        self.assertNotIn("fingerprint", legacy)
        self.assertNotIn("request_id", legacy)
        self.assertEqual(identity, {"fingerprint": run["fingerprint"], "request_id": "first-training"})
        self.assertEqual(TrainingRuns(self.workspace, self.kaggle).list_runs(), [run])

    def test_retry_key_reuses_the_run_and_allows_an_intentional_repeat(self):
        self.kaggle.run.return_value = "Kernel version 1 successfully pushed."
        first = self.runs.submit("train.py", "student", request_id="initial")
        restarted = TrainingRuns(self.workspace, self.kaggle)
        second = restarted.submit("train.py", "student", request_id="initial", artifacts=["only-metrics.json"])
        self.assertTrue(second["reused"])
        self.assertEqual(second["run_id"], first["run_id"])
        third = restarted.submit("train.py", "student", request_id="repeat")
        self.assertNotEqual(third["run_id"], first["run_id"])
        self.script.write_text("print('changed')\n", encoding="utf-8")
        with self.assertRaisesRegex(TrainingError, "Request ID 'initial' already belongs"):
            restarted.submit("train.py", "student", request_id="initial")
        self.assertEqual(self.kaggle.run.call_count, 2)

    def test_legacy_unknown_is_reconciled_before_repeating_submission(self):
        self.kaggle.run.side_effect = TrainingError("Kaggle CLI timed out.")
        original = self.runs.submit("train.py", "student")
        record = self.workspace / ".kaggle-train" / original["run_id"] / "run.json"
        record.with_name("request.json").unlink()
        self.script.write_text("print('edited before retry')\n", encoding="utf-8")
        retry = self.runs.submit("train.py", "student", request_id="different")
        self.assertEqual(retry["run_id"], original["run_id"])
        self.assertEqual(retry["status"], "submission_unknown")
        self.assertEqual(self.kaggle.run.call_args.args[1], "status")

    def test_missing_push_version_requires_status_confirmation(self):
        self.kaggle.run.return_value = "Kernel version successfully pushed."
        run = self.runs.submit("train.py", "student")
        self.assertTrue(run["version_provisional"])
        self.assertEqual(run["submission"], "unconfirmed")
        self.kaggle.run.return_value = 'student/different-notebook/1 has status "KernelWorkerStatus.COMPLETE"'
        self.assertEqual(self.runs.status(run["run_id"])["status"], "submission_unknown")

    def test_reports_mismatched_remote_slug_without_creating_a_second_run(self):
        self.kaggle.run.return_value = (
            "Kernel version 1 successfully pushed. Please check progress at "
            "https://www.kaggle.com/code/student/different-notebook"
        )
        run = self.runs.submit("train.py", "student")
        self.assertEqual(run["submission"], "unconfirmed")
        self.assertIn("Kaggle confirmed student/different-notebook", run["submission_detail"])
        self.kaggle.run.side_effect = TrainingError("404 version not found")
        self.assertEqual(self.runs.submit("train.py", "student")["run_id"], run["run_id"])
        self.assertEqual(sum(call.args[1] == "push" for call in self.kaggle.run.call_args_list), 1)

    def test_provider_may_accept_the_run_while_declining_an_input(self):
        warning = (
            "The following are not valid dataset sources and could not be added to the kernel: "
            "['student/missing-dataset']"
        )
        self.kaggle.run.return_value = warning + "\nKernel version 1 successfully pushed."
        run = self.runs.submit("train.py", "student", datasets=["student/missing-dataset"])
        self.assertEqual(run["submission"], "submitted")
        self.assertEqual(run["input_warnings"], [warning])
        self.assertEqual(TrainingRuns(self.workspace, self.kaggle).list_runs()[0]["input_warnings"], [warning])

    def test_submits_a_notebook_with_inputs_and_machine_shape(self):
        notebook = self.workspace / "assignment.ipynb"
        notebook.write_text(json.dumps({
            "nbformat": 4, "nbformat_minor": 5, "metadata": {},
            "cells": [{
                "id": "exercise", "cell_type": "code", "metadata": {},
                "source": "print(1)", "outputs": [], "execution_count": None,
            }],
        }), encoding="utf-8")

        def accept_push(*args, timeout, cwd):
            self.assertEqual(cwd, self.workspace)
            stage = Path(args[3])
            metadata = json.loads((stage / "kernel-metadata.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["kernel_type"], "notebook")
            staged = json.loads((stage / metadata["code_file"]).read_text(encoding="utf-8"))
            self.assertEqual(staged["cells"][0]["source"], "print(1)")
            self.assertTrue(metadata["enable_tpu"])
            self.assertFalse(metadata["enable_gpu"])
            self.assertTrue(metadata["enable_internet"])
            self.assertEqual(metadata["competition_sources"], ["course-classification"])
            self.assertEqual(metadata["kernel_sources"], ["student/prepare-features/2"])
            self.assertEqual(metadata["model_sources"], ["student/classifier/PyTorch/base/3"])
            self.assertEqual(args[4:], ("--accelerator", "TpuV6E8"))
            return "Kernel version 1 successfully pushed."

        self.kaggle.run.side_effect = accept_push
        run = self.runs.submit(
            "assignment.ipynb", "student", accelerator="tpu", machine_shape="TpuV6E8",
            competitions=["course-classification"], kernel_sources=["student/prepare-features/2"],
            model_sources=["student/classifier/PyTorch/base/3"], internet=True,
        )
        self.assertEqual(run["submission"], "submitted")
        self.assertEqual(run["machine_shape"], "TpuV6E8")

    def test_tracks_an_existing_pinned_video_output(self):
        ref = "student/render-demo/12"
        run = self.runs.track(ref, ["video.mp4"])
        self.assertEqual(run["submission"], "tracked")
        self.assertEqual(run["kaggle_ref"], ref)
        self.kaggle.run.assert_not_called()

        def output(*args, **kwargs):
            self.assertEqual(args[2], ref)
            if args[1] == "status":
                return f'{ref} has status "KernelWorkerStatus.COMPLETE"'
            Path(args[4], "video.mp4").write_bytes(b"fixture video output")
            return ""

        self.kaggle.run.side_effect = output
        restarted = TrainingRuns(self.workspace, self.kaggle)
        self.assertEqual(restarted.list_runs()[0]["artifacts"], ["video.mp4"])
        artifacts = restarted.download(run["run_id"])
        self.assertEqual(Path(artifacts["files"][0]["path"]).read_bytes(), b"fixture video output")
        with self.assertRaisesRegex(TrainingError, "exact Kaggle run reference"):
            restarted.track("student/render-demo")

    def test_reads_saved_run_records_from_the_previous_release(self):
        self.kaggle.run.return_value = "Kernel version 2 successfully pushed."
        run = self.runs.submit("train.py", "student")
        path = self.workspace / ".kaggle-train" / run["run_id"] / "run.json"
        record = json.loads(path.read_text(encoding="utf-8"))
        for field in ("kernel_slug", "competitions", "kernel_sources", "model_sources", "machine_shape"):
            del record[field]
        path.write_text(json.dumps(record), encoding="utf-8")
        restored = TrainingRuns(self.workspace, self.kaggle).list_runs()[0]
        self.assertEqual(restored["kaggle_ref"], run["kaggle_ref"])
        self.assertEqual(restored["artifacts"], run["artifacts"])

    def test_provider_push_rejection_is_actionable_even_with_success_exit_code(self):
        self.kaggle.run.return_value = "Kernel push error: Accelerator unavailable."
        run = self.runs.submit("train.py", "student")
        self.assertEqual(run["submission"], "rejected")
        self.assertEqual(run["limit"], "accelerator_availability")
        self.assertIn("Accelerator unavailable", run["submission_detail"])
        self.assertEqual(self.runs.status(run["run_id"])["status"], "rejected")
        self.kaggle.run.assert_called_once()

    def test_incomplete_download_can_be_retried(self):
        self.kaggle.run.return_value = "Kernel version 1 successfully pushed."
        run = self.runs.submit("train.py", "student")

        def download(*args, **kwargs):
            if args[1] == "status":
                return f'{args[2]} has status "KernelWorkerStatus.COMPLETE"'
            Path(args[4], "model.pt").write_bytes(b"weights")
            return ""

        self.kaggle.run.side_effect = download
        with self.assertRaisesRegex(TrainingError, r"missing or empty: metrics\.json"):
            self.runs.download(run["run_id"])
        directory = self.workspace / ".kaggle-train" / run["run_id"]
        self.assertFalse(any(directory.glob("artifacts-*")))
        self.assertFalse(any(directory.glob("download-*")))

        def retry(*args, **kwargs):
            result = download(*args, **kwargs)
            if args[1] == "output":
                Path(args[4], "metrics.json").write_bytes(b"{}")
            return result

        self.kaggle.run.side_effect = retry
        self.assertEqual(len(self.runs.download(run["run_id"])["files"]), 2)

    def test_artifact_receipt_prevents_using_corrupt_or_legacy_local_cache(self):
        ref = "student/remote-weights/6"
        run = self.runs.track(ref, ["weights.bin"])
        directory = self.workspace / ".kaggle-train" / run["run_id"]
        legacy = directory / "artifacts"
        legacy.mkdir()
        (legacy / "weights.bin").write_bytes(b"older!")

        def download(*args, **kwargs):
            self.assertEqual(args[2], ref)
            if args[1] == "status":
                return f'{ref} has status "KernelWorkerStatus.COMPLETE"'
            Path(args[4], "weights.bin").write_bytes(b"fresh!")
            return ""

        self.kaggle.run.side_effect = download
        fetched = self.runs.download(run["run_id"])
        saved = Path(fetched["files"][0]["path"])
        self.assertEqual(saved.read_bytes(), b"fresh!")
        self.assertEqual((legacy / "weights.bin").read_bytes(), b"older!")
        saved.write_bytes(b"wrong!")
        self.kaggle.reset_mock()
        fetched_again = self.runs.download(run["run_id"])
        self.assertEqual(saved.read_bytes(), b"fresh!")
        self.assertEqual(fetched_again, fetched)
        self.assertEqual([call.args[1] for call in self.kaggle.run.call_args_list], ["status", "output"])

    def test_downloads_selected_files_from_later_output_pages(self):
        ref = "student/render-demo/3"
        run = self.runs.track(ref, ["default.mp4"])

        def download(*args, **kwargs):
            self.assertEqual(args[2], ref)
            if args[1] == "status":
                return f'{ref} has status "KernelWorkerStatus.COMPLETE"'
            if "--page-token=" in args:
                return "Next page token: snapshot-page-2"
            self.assertIn("--page-token=snapshot-page-2", args)
            path = Path(args[4], "nested folder", "clip.mp4")
            path.parent.mkdir()
            path.write_bytes(b"video bytes")
            return ""

        self.kaggle.run.side_effect = download
        downloaded = self.runs.download(run["run_id"], ["nested folder/clip.mp4"], timeout_seconds=20)
        self.assertEqual([file["name"] for file in downloaded["files"]], ["nested folder/clip.mp4"])
        self.assertEqual(self.kaggle.run.call_count, 3)

    def test_failed_transfer_with_bytes_on_disk_is_never_published(self):
        ref = "student/render-demo/7"
        run = self.runs.track(ref, ["nested/video.mp4"])

        def broken_download(*args, **kwargs):
            if args[1] == "status":
                return f'{ref} has status "KernelWorkerStatus.COMPLETE"'
            path = Path(args[4], "nested", "video.mp4")
            path.parent.mkdir()
            path.write_bytes(b"part of a file")
            raise TrainingError("403 while downloading: signed URL expired")

        self.kaggle.run.side_effect = broken_download
        with self.assertRaisesRegex(TrainingError, "signed URL expired"):
            self.runs.download(run["run_id"])
        directory = self.workspace / ".kaggle-train" / run["run_id"]
        self.assertFalse(any(directory.glob("artifacts-*")))
        self.assertFalse(any(directory.glob("download-*")))

    def test_download_waits_for_remote_completion(self):
        self.kaggle.run.return_value = "Kernel version 1 successfully pushed."
        run = self.runs.submit("train.py", "student")
        self.kaggle.reset_mock()
        self.kaggle.run.return_value = f'{run["kaggle_ref"]} has status "KernelWorkerStatus.RUNNING"'
        with self.assertRaisesRegex(TrainingError, "Kaggle reports running"):
            self.runs.download(run["run_id"])
        self.kaggle.run.assert_called_once_with("kernels", "status", run["kaggle_ref"], timeout=45, cwd=self.workspace)

    def test_polling_returns_terminal_failure_and_provider_diagnosis(self):
        ref = "student/short-training/2"
        run = self.runs.track(ref)
        self.kaggle.run.side_effect = [
            f'{ref} has status "KernelWorkerStatus.QUEUED"',
            f'{ref} has status "KernelWorkerStatus.ERROR"\nFailure message: "CUDA out of memory."',
        ]
        clock = [0]

        def sleep(seconds):
            clock[0] += seconds

        with patch("kaggle_train.runner.monotonic", lambda: clock[0]), patch("kaggle_train.runner.sleep", sleep):
            result = self.runs.status(run["run_id"], wait_seconds=10)
        self.assertEqual(result["status"], "failed")
        self.assertEqual(result["provider_status"], "ERROR")
        self.assertEqual(result["limit"], "accelerator_vram")
        self.assertEqual(clock[0], 4)

    def test_cancellation_request_and_confirmation_are_distinct(self):
        ref = "student/short-training/4"
        run = self.runs.track(ref)
        for provider_status, status in (
            ("CANCEL_REQUESTED", "cancel_requested"), ("CANCEL_ACKNOWLEDGED", "cancelled"),
        ):
            self.kaggle.run.return_value = f'{ref} has status "KernelWorkerStatus.{provider_status}"'
            self.assertEqual(self.runs.status(run["run_id"])["status"], status)

    def test_rejects_paths_that_escape_the_workspace_or_artifact_directory(self):
        outside = self.workspace.parent / "train.py"
        outside.write_text("print('outside')\n", encoding="utf-8")
        with self.assertRaises(TrainingError):
            self.runs.submit("../train.py", "student")
        with self.assertRaises(TrainingError):
            self.runs.submit("train.py", "student", artifacts=["../model.pt"])
        with self.assertRaises(TrainingError):
            self.runs.submit("train.py", "student", artifacts=["NUL.pt"])
        with self.assertRaises(TrainingError):
            self.runs.submit("train.py", "student", artifacts=["weights", "weights/data.bin"])
        with self.assertRaises(TrainingError):
            self.runs.submit("train.py", "student", artifacts=["Checkpoints/a.bin", "checkpoints/b.bin"])
        with self.assertRaisesRegex(TrainingError, "conflicts with the Kaggle CLI"):
            self.runs.submit("train.py", "student", artifacts=["weights.bin", "weights.bin.kaggle-partial"])
        self.kaggle.run.assert_not_called()

    def test_cli_redacts_signatures_and_tokens_from_errors(self):
        with patch(
            "kaggle_train.runner.subprocess.run",
            return_value=Mock(
                returncode=1, stdout="",
                stderr="HTTP 403 at https://example.org/output?signature=example-secret KGATtest123",
            ),
        ) as subprocess_run, patch.dict("os.environ", {"KAGGLE_JUPYTER_URL": "credential"}):
            with self.assertRaises(TrainingError) as failure:
                KaggleCLI().run("kernels", "status", "student/training-example/1")
        self.assertIn("HTTP 403", str(failure.exception))
        self.assertNotIn("example-secret", str(failure.exception))
        self.assertNotIn("KGATtest123", str(failure.exception))
        self.assertNotIn("KAGGLE_JUPYTER_URL", subprocess_run.call_args.kwargs["env"])


class MCPStdioTests(unittest.IsolatedAsyncioTestCase):
    async def test_production_entry_point_has_the_expected_tools(self):
        workspace = str(Path(self.enterContext(TemporaryDirectory())).resolve())
        parameters = StdioServerParameters(
            command=sys.executable,
            args=["-m", "kaggle_train.server", "--workspace", workspace],
            env={"KAGGLE_CONFIG_DIR": str(Path(workspace, "fixture-kaggle-config"))},
        )
        async with Client(parameters, read_timeout_seconds=10) as client:
            tool_list = await client.list_tools()
            self.assertTrue(
                {
                    "kaggle_submit_training", "kaggle_list_runs", "kaggle_run_status",
                    "kaggle_run_logs", "kaggle_download_artifacts", "kaggle_submit_job",
                    "kaggle_track_run", "kaggle_cli_help", "kaggle_cli_read", "kaggle_cli_run",
                    "kaggle_live_kernels", "kaggle_live_execute", "kaggle_live_interrupt",
                    "kaggle_live_list_files", "kaggle_live_download_file", "kaggle_live_upload_file",
                }.issubset({tool.name for tool in tool_list.tools}),
            )
            result = await client.call_tool("kaggle_list_runs", {})
            self.assertFalse(result.is_error)
            self.assertEqual(result.structured_content, {"result": []})
            result = await client.call_tool("kaggle_cli_help", {"command": ["kernels", "output"]})
            self.assertFalse(result.is_error)
            self.assertIn("--file-pattern", result.structured_content["output"])


if __name__ == "__main__":
    unittest.main()

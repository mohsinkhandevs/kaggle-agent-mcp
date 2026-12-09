import json
import os
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from kaggle_train.cli_access import execute_cli
from kaggle_train.runner import KaggleCLI, TrainingError


class KaggleCLIAccessTests(unittest.TestCase):
    def setUp(self):
        temporary = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.workspace = temporary / "project with spaces"
        self.workspace.mkdir()
        self.sibling = temporary / "outside"
        self.sibling.mkdir()
        self.kaggle = Mock(spec=KaggleCLI)
        self.kaggle.run.return_value = "Kaggle result"

    def execute(self, *arguments, **kwargs):
        return execute_cli(self.workspace, self.kaggle, list(arguments), **kwargs)

    def test_read_discovery_and_alias_preserve_arguments(self):
        output = self.execute("c", "list", "-p2", "--search", "some text; just a search", read_only=True)
        self.assertEqual(output, {
            "command": ["competitions", "list"], "output": "Kaggle result", "truncated": False,
        })
        self.kaggle.run.assert_called_once_with(
            "competitions", "list", "-p2", "--search", "some text; just a search",
            timeout=120, cwd=self.workspace,
        )

    def test_help_has_no_auth_preamble_and_never_invokes_the_requested_operation(self):
        self.kaggle.run.return_value = (
            "Authentication required to call the Kaggle API.\nUse Kaggle auth login.\n\n"
            "usage: kaggle models instances versions download"
        )
        output = self.execute("m", "v", "v", "download", "--help")
        self.assertEqual(output["output"], "usage: kaggle models instances versions download")
        self.kaggle.run.assert_called_once_with(
            "models", "instances", "versions", "download", "--help", timeout=15, cwd=self.workspace,
        )

    def test_version_help_does_not_include_logged_out_text(self):
        self.kaggle.run.return_value = "Authentication required to call the Kaggle API.\n\nKaggle CLI 2.2.5"
        self.assertEqual(self.execute("--version")["output"], "Kaggle CLI 2.2.5")
        self.kaggle.run.assert_called_once_with("--version", timeout=15, cwd=self.workspace)

    def test_read_rejects_write_commands_and_write_options(self):
        for arguments in (
            ("k", "update", "-p", "."),
            ("m", "v", "get", "owner/model/framework/variation", "-p", "."),
            ("c", "leaderboard", "-sd", "pandas-challenge"),
            ("b", "leaderboard", "--download", "owner/challenge"),
            ("k", "output", "owner/notebook/2"),
        ):
            with self.subTest(arguments=arguments), self.assertRaisesRegex(TrainingError, "kaggle_cli_run"):
                self.execute(*arguments, read_only=True)
        self.kaggle.run.assert_not_called()
        self.execute("c", "leaderboard", "-sv", "pandas-challenge", read_only=True)
        self.kaggle.run.assert_called_once_with(
            "competitions", "leaderboard", "-s", "-v", "pandas-challenge", timeout=120, cwd=self.workspace,
        )

    def test_group_default_forwards_only_to_a_list_command(self):
        self.execute(
            "c", "pages", "my-competition", "create", "--file", "a.md", read_only=True,
        )
        # The native list leaf rejects unsupported extra arguments and has no mutating subcommands.
        self.kaggle.run.assert_called_once_with(
            "competitions", "pages", "list", "my-competition", "create", "--file", "a.md",
            timeout=120, cwd=self.workspace,
        )

    def test_download_defaults_to_workspace_and_supports_short_path_clusters(self):
        self.execute("k", "output", "owner/notebook/4", "--file-pattern", r"^video\.mp4$")
        self.kaggle.run.assert_called_once_with(
            "kernels", "output", "owner/notebook/4", "--file-pattern", r"^video\.mp4$",
            "--path", str(self.workspace / ".kaggle-train" / "downloads"), timeout=120, cwd=self.workspace,
        )
        self.kaggle.reset_mock()
        self.execute("competitions", "download", "challenge", "-qopmy files")
        self.kaggle.run.assert_called_once_with(
            "competitions", "download", "challenge", "-q", "-o", "--path", str(self.workspace / "my files"),
            timeout=120, cwd=self.workspace,
        )
        self.kaggle.reset_mock()
        self.execute("datasets", "download", "owner/training-data", "--wp")
        self.kaggle.run.assert_called_once_with(
            "datasets", "download", "owner/training-data", "--wp", timeout=120, cwd=self.workspace,
        )

    def test_rejects_escaping_arguments_and_abbreviations_in_disk_operations(self):
        for arguments in (
            ("k", "output", "owner/notebook", "--pa=../outside"),
            ("k", "output", "owner/notebook", "--w"),
            ("k", "output", "owner/notebook", "-qp../outside"),
            ("d", "download", "-d", r"owner/..\outside"),
            ("m", "i", "v", "download", "../share/framework/variation/1"),
            ("c", "submit", "contest", "-m", "test entry", "-f", "../outside/predictions.csv"),
            ("files", "u", "--inbox-path", "team", "../outside"),
            ("c", "init", "../outside"),
        ):
            with self.subTest(arguments=arguments), self.assertRaises(TrainingError):
                self.execute(*arguments)
        self.kaggle.run.assert_not_called()

    def test_kernel_push_and_pull_reject_paths_in_existing_metadata(self):
        (self.workspace / "kernel-metadata.json").write_text(
            json.dumps({"id": "owner/notebook", "code_file": "../outside/model.py"}), encoding="utf-8",
        )
        for command in ("push", "pull"):
            with self.subTest(command=command), self.assertRaisesRegex(TrainingError, "Path leaves"):
                self.execute("kernels", command, "--path", ".")
        self.kaggle.run.assert_not_called()

    def test_dataset_rejects_escaping_resource_metadata(self):
        dataset = self.workspace / "dataset"
        dataset.mkdir()
        (dataset / "dataset-metadata.json").write_text(
            json.dumps({"resources": [{"path": "../../outside/data.csv"}]}), encoding="utf-8",
        )
        with self.assertRaisesRegex(TrainingError, "Path leaves"):
            self.execute("datasets", "create", "-p", "dataset")
        self.kaggle.run.assert_not_called()

    def test_explicit_credentials_are_never_uploaded_or_used_as_output(self):
        folder = self.workspace / "sessions"
        folder.mkdir()
        credential = folder / "local-ticket"
        credential.write_text("fixture", encoding="utf-8")
        for arguments in (
            ("files", "upload", "sessions"),
            ("benchmarks", "tasks", "push", "test-task", "-f", "sessions/local-ticket"),
            ("kernels", "pull", "user/notebook", "--path", "sessions/local-ticket"),
            ("kernels", "output", "user/notebook", "--path", "sessions"),
        ):
            with self.subTest(arguments=arguments), self.assertRaisesRegex(TrainingError, "local-only"):
                self.execute(*arguments, credential_file=Path("sessions/local-ticket"))
        self.kaggle.run.assert_not_called()

    def test_upload_and_download_reject_symlink_escapes(self):
        upload = self.workspace / "files"
        upload.mkdir()
        (self.sibling / "example").touch()
        try:
            (upload / "example").symlink_to(self.sibling / "example")
        except OSError as error:
            self.skipTest(f"Filesystem does not allow creating file symlinks: {error}")
        for arguments in (
            ("datasets", "create", "-p", "files"),
            ("datasets", "download", "user/data", "-p", "files"),
        ):
            with self.subTest(arguments=arguments), self.assertRaisesRegex(TrainingError, "Path leaves"):
                self.execute(*arguments)
        self.kaggle.run.assert_not_called()

    def test_native_only_commands_and_unbounded_timeouts_are_rejected(self):
        for arguments in (
            ("auth", "print-access-token"),
            ("config", "view"),
            ("benchmarks", "init"),
            ("--debug", "kernels", "list"),
        ):
            with self.subTest(arguments=arguments), self.assertRaises(TrainingError):
                self.execute(*arguments)
        with self.assertRaisesRegex(TrainingError, "between 1 and 600"):
            self.execute("quota", timeout_seconds=601)
        self.kaggle.run.assert_not_called()

    def test_upload_rejects_a_directory_that_would_send_dotenv(self):
        dataset = self.workspace / "dataset"
        dataset.mkdir()
        (dataset / ".env.production").write_text("fixture", encoding="utf-8")
        with self.assertRaisesRegex(TrainingError, "dedicated upload folder"):
            self.execute("datasets", "create", "-p", "dataset")
        self.kaggle.run.assert_not_called()

    def test_upload_rejects_hard_link_to_kaggle_credentials(self):
        config = self.workspace / "native-settings"
        config.mkdir()
        secret = config / "kaggle.json"
        secret.write_text("example", encoding="utf-8")
        alias = self.workspace / "metrics.json"
        try:
            alias.hardlink_to(secret)
        except OSError as error:
            self.skipTest(f"Filesystem does not support hard links: {error}")
        with patch.dict(os.environ, KAGGLE_CONFIG_DIR=config.name):
            with self.assertRaisesRegex(TrainingError, "local-only"):
                self.execute("files", "upload", alias.name)
        self.kaggle.run.assert_not_called()

    def test_bounds_output_and_surfaces_known_zero_exit_errors(self):
        self.kaggle.run.return_value = "x" * 24_001
        output = self.execute("search", "topic")
        self.assertTrue(output["truncated"])
        self.assertEqual(len(output["output"]), 24_000)

        self.kaggle.run.return_value = "Kernel push error: Accelerator unavailable"
        with self.assertRaisesRegex(TrainingError, "Accelerator unavailable"):
            self.execute("kernels", "push")

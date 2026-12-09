import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from kaggle_train.preflight import check_resources
from kaggle_train.project import ProjectError, prepare_source
from kaggle_train.runner import KaggleCLI, TrainingError


class ProjectTests(unittest.TestCase):
    def setUp(self):
        self.workspace = Path(self.enterContext(TemporaryDirectory())).resolve()

    def write(self, name, content):
        filename = self.workspace / name
        filename.parent.mkdir(parents=True, exist_ok=True)
        filename.write_text(content, encoding="utf-8")
        return filename

    def run_payload(self, code):
        filename = self.workspace / "payload.py"
        filename.write_bytes(code)
        return subprocess.run(
            [sys.executable, "-I", str(filename)], capture_output=True, text=True, timeout=15, check=True,
        ).stdout.strip()

    def test_executes_explicit_bundle_with_original_entry_and_paths(self):
        self.write("job/run.py", (
            "from shared.helper import value\n"
            "from pathlib import Path\n"
            "assert Path(__file__).name == 'run.py'\n"
            "assert not Path('unselected.txt').exists()\n"
            "print(value + int(Path('data.txt').read_text()))\n"
        ))
        self.write("job/data.txt", "2")
        self.write("job/unselected.txt", "unrelated")
        self.write("shared/helper.py", "value = 40")
        files = ["shared/helper.py", r"job\data.txt"]
        result = prepare_source(self.workspace, r"job\run.py", project_files=files, dependencies=["pathlib"])
        self.assertEqual(self.run_payload(result.code), "42")
        second = prepare_source(self.workspace, "job/run.py", project_files=files[::-1], dependencies=["pathlib"])
        self.assertEqual(result.code, second.code)

    def test_notebook_bundle_creates_the_entry_dir_and_drops_old_outputs(self):
        notebook = {
            "nbformat": 4, "nbformat_minor": 5, "metadata": {},
            "cells": [{
                "id": "kaggle-agent-0", "cell_type": "code", "metadata": {},
                "outputs": [{"data": {"text/plain": "unrelated old result"}}], "execution_count": 8,
                "source": ["from shared.helper import value\n", "print(value)\n"],
            }],
        }
        self.write("job/run.ipynb", json.dumps(notebook))
        self.write("shared/helper.py", "value = 42")
        result = prepare_source(self.workspace, "job/run.ipynb", project_files=["shared/helper.py"])
        bootstrap, job = json.loads(result.code)["cells"]
        self.assertNotEqual(bootstrap["id"], job["id"])
        self.assertEqual(job["outputs"], [])
        self.assertIsNone(job["execution_count"])
        self.assertEqual(self.run_payload((bootstrap["source"] + "\n" + "".join(job["source"])).encode()), "42")

    def test_rejects_private_local_files_and_recognized_credentials(self):
        self.write("job.py", "print(1)")
        self.write("nested/.env.production", "local settings")
        self.write("renamed.txt", "https://prefix.jupyter-proxy.kaggle.net/k/session/placeholder")
        local_ticket = self.write("local-ticket.txt", "placeholder")
        for file in ("nested/.env.production", "renamed.txt", "local-ticket.txt", "../x", r"C:\x"):
            with self.subTest(file=file), self.assertRaises(ProjectError):
                prepare_source(self.workspace, "job.py", project_files=[file], credential_file=local_ticket)

    def test_validates_syntax_and_import_names_before_upload(self):
        self.write("job.py", "def broken:")
        with self.assertRaisesRegex(ProjectError, "Invalid Python entry point"):
            prepare_source(self.workspace, "job.py")
        self.write("job.py", "print(1)")
        with self.assertRaisesRegex(ProjectError, "Python import names"):
            prepare_source(self.workspace, "job.py", dependencies=["torch>=2"])

    def test_rejects_a_token_file_under_an_ordinary_name(self):
        self.write("job.py", "print(1)")
        self.write("custom-id.dat", "example")
        for env_var in ("KAGGLE_API_TOKEN", "KAGGLE_API_V1_TOKEN"):
            with (
                self.subTest(env_var=env_var), patch.dict(os.environ, {env_var: "custom-id.dat"}),
                self.assertRaisesRegex(ProjectError, "local-only"),
            ):
                prepare_source(self.workspace, "job.py", project_files=["custom-id.dat"])

    def test_preflight_reports_quota_and_competition_access(self):
        kaggle = Mock(spec=KaggleCLI)

        def respond(*arguments, **kwargs):
            if arguments[0] == "quota":
                return '[{"resource":"GPU","remaining":"0.00h","refreshAt":"2026-12-12"}]'
            if arguments[:2] == ("competitions", "list"):
                return "No competitions found"
            if arguments[:2] == ("datasets", "files"):
                raise TrainingError("HTTP 403")
            return 'Next Page Token = next\n[{"name":"input.csv"}]'

        kaggle.run.side_effect = respond
        plan = {
            "accelerator": "gpu", "max_runtime_seconds": 600, "datasets": ["user/private"],
            "competitions": ["titanic"], "kernel_sources": [], "model_sources": ["user/model/keras/base/1"],
        }
        result = check_resources(kaggle, self.workspace, plan)
        self.assertEqual(result["status"], "blocked")
        self.assertEqual(
            [item["status"] for item in result["remote_checks"]], ["blocked", "blocked", "review", "available"],
        )

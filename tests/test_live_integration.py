"""Opt-in smoke test with an actual loopback Jupyter Server and IPython kernel."""

import json
import os
import secrets
import socket
import subprocess
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from unittest.mock import patch

from kaggle_train.live import LiveNotebook, _Endpoint, _request_json
from kaggle_train.runner import TrainingError


class LoopbackEndpoint(_Endpoint):
    def url(self, path, *, session=None, **params):
        url = super().url(path, session=session, **params)
        if session is None:
            return url.replace("https://", "http://", 1)
        return url.replace("wss://", "ws://", 1)


@unittest.skipUnless(
    os.environ.get("KAGGLE_TEST_JUPYTER_PYTHON"),
    "set KAGGLE_TEST_JUPYTER_PYTHON to a Python executable with jupyter_server and ipykernel",
)
class LiveNotebookIntegrationTest(unittest.TestCase):
    def test_state_reconnection_and_binary_transfer(self):
        root = Path(self.enterContext(TemporaryDirectory(prefix="kaggle-jupyter-")))
        local, remote = root / "workspace", root / "notebook"
        local.mkdir()
        (remote / "files").mkdir(parents=True)
        python = str(Path(os.environ["KAGGLE_TEST_JUPYTER_PYTHON"]).resolve(strict=True))
        specs = root / "jupyter" / "kernels" / "smoke"
        specs.mkdir(parents=True)
        (specs / "kernel.json").write_text(
            json.dumps({
                "argv": [python, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
                "display_name": "Smoke test Python",
                "language": "python",
            }),
            encoding="utf-8",
        )
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
        token = secrets.token_urlsafe(32)
        endpoint = LoopbackEndpoint(f"127.0.0.1:{port}", "", (("token", token),), (token,))
        environment = {
            name: value for name, value in os.environ.items()
            if name.upper() in {
                "APPDATA", "HOME", "LOCALAPPDATA", "PATH", "SYSTEMROOT",
                "TEMP", "TMP", "USERPROFILE", "WINDIR",
            }
        }
        environment.update(
            JUPYTER_TOKEN=token,
            JUPYTER_NO_CONFIG="1",
            JUPYTER_CONFIG_DIR=str(root / "config"),
            JUPYTER_RUNTIME_DIR=str(root / "runtime"),
            JUPYTER_PATH=str(root / "jupyter"),
            IPYTHONDIR=str(root / "ipython"),
            PYTHONDONTWRITEBYTECODE="1",
        )
        server = subprocess.Popen(
            [
                python, "-m", "jupyter_server", "--no-browser",
                "--ServerApp.ip=127.0.0.1", f"--ServerApp.port={port}",
                "--ServerApp.port_retries=0", f"--ServerApp.root_dir={remote}",
            ],
            cwd=remote, env=environment, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        self.addCleanup(self.stop_server, server)
        self.wait_until_ready(server, endpoint)
        kernel = _request_json(endpoint, "/api/kernels", method="POST", payload={"name": "smoke"})
        kernel_id = kernel["id"]
        self.addCleanup(_request_json, endpoint, f"/api/kernels/{kernel_id}", method="DELETE")

        data = bytes(range(256)) * 32
        (local / "source.bin").write_bytes(data)
        first, reconnected = LiveNotebook(local), LiveNotebook(local)
        # Override endpoint lookup only. Both API requests and WebSockets use real transports.
        with patch.object(LiveNotebook, "_endpoint", return_value=endpoint):
            self.assertEqual([item["id"] for item in first.kernels()["kernels"]], [kernel_id])
            initial = first.execute("answer = 41", timeout_seconds=15)
            self.assertEqual(initial["status"], "ok", initial)
            again = reconnected.execute("print(answer + 1)", kernel_id, timeout_seconds=15)
            self.assertEqual(again["status"], "ok", again)
            self.assertEqual([output["text"] for output in again["outputs"]], ["42\n"])

            uploaded = first.upload_file("source.bin", "files/transfer bytes.bin")
            entries = reconnected.list_files("files")["entries"]
            self.assertEqual([item["path"] for item in entries], ["files/transfer bytes.bin"])
            downloaded = reconnected.download_file("files/transfer bytes.bin", "out/copy.bin")
            self.assertEqual(uploaded["bytes"], len(data))
            self.assertEqual(downloaded["bytes"], len(data))
            self.assertEqual((local / "out" / "copy.bin").read_bytes(), data)

    @staticmethod
    def wait_until_ready(server, endpoint):
        deadline = monotonic() + 30
        while monotonic() < deadline:
            if server.poll() is not None:
                raise RuntimeError(f"Local Jupyter Server exited with code {server.returncode}.")
            try:
                _request_json(endpoint, "/api/status")
            except TrainingError:
                sleep(0.2)
            else:
                return
        raise TimeoutError("Local Jupyter Server did not become ready in 30 seconds.")

    @staticmethod
    def stop_server(server):
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=5)

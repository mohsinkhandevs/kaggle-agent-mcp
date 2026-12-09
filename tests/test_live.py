import base64
import json
import struct
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.parse import parse_qs, urlsplit

from kaggle_train.live import LiveNotebook, _Endpoint, _request_json
from kaggle_train.runner import TrainingError

URL = "https://kkb-production.jupyter-proxy.kaggle.net/k/12345/session.signature.example/proxy"
KERNEL = {"id": "first-kernel", "name": "python3", "execution_state": "idle"}


def frame(parent, kind, content, *, binary=False, channel="iopub"):
    text = json.dumps(
        {
            "header": {"msg_type": kind},
            "parent_header": {"msg_id": parent},
            "channel": channel,
            "content": content,
        }
    )
    if binary:
        data = text.encode("utf-8")
        return struct.pack("!III", 2, 12, 12 + len(data)) + data + b"ignored binary data"
    return text


class RemoteConnection:
    def __init__(self, incoming):
        self.incoming = incoming

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False

    def send(self, value):
        self.outgoing = json.loads(value)
        self.frames = iter(self.incoming(self.outgoing["header"]["msg_id"]))

    def recv(self, timeout):
        message = next(self.frames)
        if isinstance(message, Exception):
            raise message
        return message


class LiveNotebookTests(unittest.TestCase):
    def setUp(self):
        self.temp = self.enterContext(TemporaryDirectory())
        self.workspace = Path(self.temp)
        self.path = self.workspace / "session.txt"
        self.path.write_text(URL + "\n", encoding="utf-8")
        self.client = LiveNotebook(self.workspace, self.path)

    def test_endpoint_accepts_the_editor_url_with_credentials_in_path_and_query(self):
        endpoint = _Endpoint.parse(URL + "/lab?token=jupyter-token&session_id=old")
        result = urlsplit(endpoint.url("/api/kernels", session="new"))
        self.assertEqual(result.scheme, "wss")
        self.assertTrue(result.path.endswith("/proxy/api/kernels"))
        self.assertEqual(parse_qs(result.query), {"token": ["jupyter-token"], "session_id": ["new"]})
        self.assertNotIn("session.signature.example", endpoint.redact(URL))
        query_endpoint = _Endpoint.parse(URL.replace("session.signature.example/", "") + "?token=token-example")
        self.assertIn("token=token-example", query_endpoint.url("/api/kernels"))

    def test_endpoint_rejects_untrusted_hosts_and_paths_without_echoing_the_url(self):
        invalid = (
            URL.replace("https", "http"),
            URL.replace("kaggle.net", "kaggle.net.imitation.org"),
            URL.replace("kaggle.net", "kaggle.net@imitation.org"),
            URL.replace("kaggle.net", "kaggle.net:8443"),
            URL.replace("session.signature.example", ".."),
            URL.replace("session.signature.example", "%2e%2e"),
            URL + "/api/kernels",
        )
        for url in invalid:
            with self.subTest(url=url), self.assertRaises(TrainingError) as error:
                _Endpoint.parse(url)
            self.assertNotIn(url, str(error.exception))

    def test_credential_file_is_reloaded_and_hidden_from_http_errors(self):
        initial = self.client._endpoint()
        self.path.write_text(URL.replace("session.signature.example", "new-signature.example"), encoding="utf-8")
        current = self.client._endpoint()
        self.assertNotEqual(initial.path, current.path)
        response_error = HTTPError(current.url("/api/kernels"), 302, "Redirect", None, None)
        with patch("kaggle_train.live._http.open", side_effect=response_error):
            with self.assertRaisesRegex(TrainingError, "HTTP 302") as error:
                _request_json(current, "/api/kernels")
        self.assertNotIn("new-signature.example", str(error.exception))

    def test_executes_using_selected_kernel_and_collects_its_output(self):
        def responses(parent):
            yield frame("other-client", "stream", {"name": "stdout", "text": "unrelated output"})
            yield frame(parent, "stream", {"name": "stdout", "text": "hello\n"})
            yield frame(parent, "display_data", {"data": {"text/plain": "value", "image/png": "not copied"}}, binary=True)
            yield frame(parent, "status", {"execution_state": "idle"})
            yield frame(parent, "execute_reply", {"status": "ok", "execution_count": 3}, channel="shell")

        connection = RemoteConnection(responses)
        with patch("kaggle_train.live._request_json", return_value=[KERNEL]):
            with patch("kaggle_train.live._KaggleWebSocket", return_value=connection) as websocket:
                result = self.client.execute("print('hello')")

        self.assertEqual(result["status"], "ok")
        self.assertEqual(result["kernel_id"], KERNEL["id"])
        self.assertEqual(result["execution_count"], 3)
        self.assertEqual(
            result["outputs"],
            [
                {"kind": "stream", "name": "stdout", "text": "hello\n"},
                {"kind": "display_data", "text": "value", "mime_types": ["text/plain", "image/png"]},
            ],
        )
        request = connection.outgoing
        self.assertEqual(request["header"]["msg_type"], "execute_request")
        self.assertEqual(request["content"]["code"], "print('hello')")
        self.assertFalse(request["content"]["allow_stdin"])
        query = parse_qs(urlsplit(websocket.call_args.args[0]).query)
        self.assertEqual(query["session_id"], [request["header"]["session"]])
        self.assertIn("/api/kernels/first-kernel/channels?", websocket.call_args.args[0])

    def test_reports_python_errors_after_the_output_limit(self):
        error = {"ename": "ValueError", "evalue": "session.signature.example", "traceback": ["bad value"]}

        def responses(parent):
            yield frame(parent, "stream", {"name": "stderr", "text": "more output than limits" * 4_000})
            yield frame(parent, "error", error)
            yield frame(parent, "execute_reply", {"status": "error"}, channel="shell")
            yield frame(parent, "status", {"execution_state": "idle"})

        with patch("kaggle_train.live._request_json", return_value=[KERNEL]):
            with patch("kaggle_train.live._KaggleWebSocket", return_value=RemoteConnection(responses)):
                result = self.client.execute("raise ValueError()")
        self.assertEqual(result["status"], "error")
        self.assertTrue(result["truncated"])
        self.assertEqual(len(result["outputs"][0]["text"]), 24_000)
        self.assertEqual(result["error"], {"name": "ValueError", "value": "[redacted]", "traceback": "bad value"})

    def test_timeout_keeps_partial_output_without_interrupting_the_kernel(self):
        def responses(parent):
            yield frame(parent, "stream", {"text": "still working"})
            yield TimeoutError()

        with patch("kaggle_train.live._request_json", return_value=[KERNEL]) as rest:
            with patch("kaggle_train.live._KaggleWebSocket", return_value=RemoteConnection(responses)):
                result = self.client.execute("long_running_task()", timeout_seconds=1)
        self.assertEqual(result["status"], "timed_out")
        self.assertIn("may still be running", result["message"])
        self.assertEqual(result["outputs"][0]["text"], "still working")
        rest.assert_called_once()

    def test_parallel_execution_is_rejected_but_interrupt_remains_available(self):
        started, finished = Event(), Event()

        def blocked(*args):
            started.set()
            self.assertTrue(finished.wait(5))
            return {"status": "ok"}

        with (
            patch("kaggle_train.live._request_json", return_value=[KERNEL]) as rest,
            patch.object(LiveNotebook, "_execute_cell", side_effect=blocked),
            ThreadPoolExecutor() as executor,
        ):
            task = executor.submit(self.client.execute, "first()")
            try:
                self.assertTrue(started.wait(5))
                with self.assertRaisesRegex(TrainingError, "not ready"):
                    self.client.execute("second()")
                self.assertEqual(self.client.interrupt()["status"], "interrupt_sent")
                self.assertEqual(rest.call_args.args[1], "/api/kernels/first-kernel/interrupt")
                self.assertEqual(rest.call_args.kwargs, {"method": "POST"})
            finally:
                finished.set()
            self.assertEqual(task.result(timeout=5), {"status": "ok"})

    def test_multiple_kernels_require_an_explicit_selection(self):
        other = {**KERNEL, "id": "another-kernel"}
        with patch("kaggle_train.live._request_json", return_value=[KERNEL, other]):
            with self.assertRaisesRegex(TrainingError, "Multiple kernels"):
                self.client.execute("print(1)")
            execute = Mock(return_value={"status": "ok"})
            with patch.object(LiveNotebook, "_execute_cell", execute):
                self.assertEqual(self.client.execute("print(1)", kernel_id="another-kernel"), {"status": "ok"})
                self.assertEqual(execute.call_args.args[1], "another-kernel")

    def test_allows_connecting_to_a_kernel_that_has_not_received_its_first_request(self):
        with patch("kaggle_train.live._request_json", return_value=[{**KERNEL, "execution_state": "starting"}]):
            with patch.object(LiveNotebook, "_execute_cell", return_value={"status": "ok"}) as execute:
                self.assertEqual(self.client.execute("print(1)"), {"status": "ok"})
                self.assertEqual(execute.call_args.args[1], KERNEL["id"])

    def test_directory_list_does_not_return_file_contents(self):
        contents = {"content": [{"path": "my results/x.csv", "name": "x.csv", "type": "file", "content": "private"}]}
        with patch("kaggle_train.live._request_json", return_value=contents) as rest:
            result = self.client.list_files("my results/")
        self.assertEqual(rest.call_args.args[1], "/api/contents/my%20results")
        self.assertEqual(result["entries"], [{"path": "my results/x.csv", "name": "x.csv", "type": "file"}])
        with self.assertRaisesRegex(TrainingError, "relative"):
            self.client.list_files("../data")

    def test_downloads_binary_content_once_to_the_explicit_local_path(self):
        data = b"\x00\xffmodel"
        model = {"type": "file", "format": "base64", "content": base64.encodebytes(data).decode("ascii")}
        with patch("kaggle_train.live._request_json", return_value=model) as rest:
            result = self.client.download_file("remote files/model.bin", "downloads/model.bin")
            self.assertEqual((self.workspace / "downloads" / "model.bin").read_bytes(), data)
            self.assertEqual(result["bytes"], len(data))
            self.assertEqual(rest.call_args.args[1], "/api/contents/remote%20files/model.bin")
            self.assertEqual(rest.call_args.kwargs, {"type": "file", "format": "base64", "content": "1"})
            with self.assertRaisesRegex(TrainingError, "already exists"):
                self.client.download_file("remote files/model.bin", "downloads/model.bin")
            rest.assert_called_once()

    def test_uploads_only_the_selected_file_and_blocks_credential_storage(self):
        file = self.workspace / "code.py"
        file.write_bytes(b"print(1)\n")
        with patch("kaggle_train.live._request_json", return_value={}) as rest:
            self.client.upload_file("code.py", "samples/my model.py")
            self.assertEqual(rest.call_args.args[1], "/api/contents/samples/my%20model.py")
            self.assertEqual(rest.call_args.kwargs["method"], "PUT")
            self.assertEqual(
                rest.call_args.kwargs["payload"],
                {"type": "file", "format": "base64", "content": "cHJpbnQoMSkK"},
            )
            with self.assertRaisesRegex(TrainingError, "credential storage"):
                self.client.upload_file(self.path.name, "url.txt")
            with self.assertRaisesRegex(TrainingError, "credential storage"):
                self.client.download_file("example", ".kaggle-train/jupyter-url.txt")
            rest.assert_called_once()

    def test_transfer_size_limit_applies_in_both_directions(self):
        data = b"1" * (2 * 1024 * 1024 + 1)
        (self.workspace / "huge.dat").write_bytes(data)
        model = {"type": "file", "format": "base64", "content": base64.b64encode(data).decode("ascii")}
        with patch("kaggle_train.live._request_json", return_value=model) as rest:
            with self.assertRaisesRegex(TrainingError, "2 MiB"):
                self.client.upload_file("huge.dat", "remote/data.bin")
            rest.assert_not_called()
            with self.assertRaisesRegex(TrainingError, "2 MiB"):
                self.client.download_file("remote/data.bin", "too-large.bin")
            self.assertFalse((self.workspace / "too-large.bin").exists())

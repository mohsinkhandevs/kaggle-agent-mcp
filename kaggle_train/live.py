import base64
import json
import logging
import os
import re
import struct
from dataclasses import dataclass
from datetime import UTC, datetime
from http.client import HTTPException
from pathlib import Path, PureWindowsPath
from threading import Lock
from time import monotonic
from typing import Any
from urllib.error import HTTPError
from urllib.parse import parse_qsl, quote, urlencode, urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener
from uuid import uuid4

from mcp.server import MCPServer
from mcp.types import ToolAnnotations
from websockets.exceptions import InvalidStatus, WebSocketException
from websockets.sync.client import reconnect

from .mcp_support import call_tool
from .project import ProjectError, check_upload_content, is_local_credential, local_credentials, local_only_path
from .runner import TrainingError

_CONFIG_NAME = "KAGGLE_JUPYTER_URL"
_PROXY_HOST = re.compile(r"(?:[a-z0-9-]+\.)*jupyter-proxy\.kaggle\.net")
_PROXY_PATH = re.compile(
    r"(?P<base>/k/[a-zA-Z0-9_-]+(?:/(?P<token>[a-zA-Z0-9._~=-]+))?/proxy)"
    r"(?:/lab|/tree)?/?"
)
_KERNEL_ID = re.compile(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,127}")
_MAX_CONFIG_CHARS = 16_384
_MAX_HTTP_BODY = 4 * 1024 * 1024
_MAX_TRANSFER_BYTES = 2 * 1024 * 1024
_MAX_CELL_CHARS = 65_536
_MAX_OUTPUT_CHARS = 24_000
_MAX_OUTPUT_EVENTS = 200
_HTTP_TIMEOUT = 12
_URL_INSTRUCTIONS = (
    "Start a Kaggle Jupyter Server session and copy the VS Code Compatible URL "
    "from Run > Kaggle Jupyter Server > Manually Connect."
)

_socket_logger = logging.Logger("kaggle_live_websocket")
_socket_logger.disabled = True  # The request path contains the session credential.


class _KaggleWebSocket(reconnect):
    """Use the exact HTTPS/WSS host and path supplied by the Kaggle editor."""

    def process_redirect(self, exc: Exception) -> Exception:
        return exc


class _NoHTTPRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_http = build_opener(_NoHTTPRedirect())


@dataclass(frozen=True, repr=False)
class _Endpoint:
    host: str
    path: str
    query: tuple[tuple[str, str], ...]
    secrets: tuple[str, ...]

    @classmethod
    def parse(cls, raw_url: str) -> "_Endpoint":
        message = f"Invalid Kaggle Jupyter Server URL. {_URL_INSTRUCTIONS}"
        if len(raw_url) > _MAX_CONFIG_CHARS or any(char.isspace() for char in raw_url):
            raise TrainingError(message)
        try:
            parsed = urlsplit(raw_url)
            token_params = tuple(parse_qsl(parsed.query, keep_blank_values=True, max_num_fields=16))
        except ValueError:
            raise TrainingError(message) from None
        host = parsed.hostname or ""
        match = _PROXY_PATH.fullmatch(parsed.path)
        if (
            parsed.scheme != "https"
            or not _PROXY_HOST.fullmatch(host)
            or parsed.netloc.lower() not in (host, f"{host}:443")
            or parsed.fragment
            or not match
        ):
            raise TrainingError(message)
        path_token = match["token"]
        query_tokens = tuple(value for key, value in token_params if key == "token" and value)
        if path_token in (".", "..") or not (path_token or query_tokens):
            raise TrainingError(message)
        secrets = ((path_token,) if path_token else ()) + query_tokens
        return cls(host, match["base"], token_params, secrets)

    def url(self, path: str, *, session: str | None = None, **params: str) -> str:
        if session is not None:
            params["session_id"] = session
        query = tuple((key, value) for key, value in self.query if key not in params)
        encoded = urlencode((*query, *params.items()))
        scheme = "https" if session is None else "wss"
        url = f"{scheme}://{self.host}{self.path}{path}"
        return f"{url}?{encoded}" if encoded else url

    def redact(self, value: str) -> str:
        for secret in self.secrets:
            value = value.replace(secret, "[redacted]")
        return value


def _status_error(status: int) -> TrainingError:
    message = f"Kaggle Jupyter Server returned HTTP {status}."
    if 300 <= status < 400 or status in (401, 403, 404, 410):
        message += f" Check that the session and requested resource are available. {_URL_INSTRUCTIONS}"
    return TrainingError(message)


def _request_json(
    endpoint: _Endpoint, path: str, *, method: str = "GET",
    payload: dict[str, Any] | None = None, **query: str,
) -> Any:
    deadline = monotonic() + _HTTP_TIMEOUT
    try:
        headers = {"Accept": "application/json"}
        request_body = None
        if payload is not None:
            headers["Content-Type"] = "application/json"
            request_body = json.dumps(payload).encode("utf-8")
        request = Request(endpoint.url(path, **query), data=request_body, headers=headers, method=method)
        with _http.open(request, timeout=_HTTP_TIMEOUT) as response:
            if response.status == 204:
                return None
            if response.status not in (200, 201):
                raise _status_error(response.status)
            body = bytearray()
            while chunk := response.read1(65_536):
                if monotonic() > deadline:
                    raise TrainingError("Kaggle Jupyter Server request timed out.")
                body.extend(chunk)
                if len(body) > _MAX_HTTP_BODY:
                    raise TrainingError("The Kaggle Jupyter Server response is too large.")
            return json.loads(body)
    except HTTPError as exc:
        exc.close()
        raise _status_error(exc.code) from None
    except (OSError, HTTPException):
        raise TrainingError(
            "Could not reach Kaggle Jupyter Server. Check your connection and session."
        ) from None
    except ValueError:
        raise TrainingError(
            f"Kaggle Jupyter Server did not return JSON. {_URL_INSTRUCTIONS}"
        ) from None


def _decode_message(frame: str | bytes) -> dict[str, Any]:
    if isinstance(frame, bytes):
        # The default Jupyter protocol prefixes binary buffers with 32-bit network-order offsets.
        count = struct.unpack_from("!I", frame)[0]
        start = 4 * (count + 1)
        if not count or start > len(frame) or struct.unpack_from("!I", frame, 4)[0] != start:
            raise ValueError("Invalid Jupyter buffer offsets.")
        end = struct.unpack_from("!I", frame, 8)[0] if count > 1 else len(frame)
        if not start < end <= len(frame):
            raise ValueError("Invalid Jupyter message length.")
        frame = frame[start:end]
    message = json.loads(frame)
    if not isinstance(message, dict):
        raise ValueError("Invalid Jupyter message.")
    return message


def _error_details(content: dict[str, Any], endpoint: _Endpoint) -> dict[str, Any]:
    trace = content.get("traceback") or []
    return {
        "name": endpoint.redact(str(content.get("ename", "")))[:200],
        "value": endpoint.redact(str(content.get("evalue", "")))[:2_000],
        "traceback": endpoint.redact("\n".join(str(line) for line in trace))[:6_000],
    }


def _remote_path(path: str, *, directory: bool = False) -> str:
    relative = path.rstrip("/") if directory else path
    if (
        path.startswith("/")
        or "\\" in path
        or any(ord(char) < 32 for char in path)
        or (relative and any(segment in ("", ".", "..") for segment in relative.split("/")))
        or (not relative and not directory)
    ):
        raise TrainingError("Use a path relative to the Kaggle Jupyter file browser root.")
    return relative


class LiveNotebook:
    """Connect to the documented Jupyter interface for an active Kaggle session."""

    def __init__(self, workspace: Path, url_file: Path | None = None) -> None:
        self._workspace = workspace.resolve()
        self._url_file = url_file.expanduser() if url_file is not None else None
        if self._url_file is not None and not self._url_file.is_absolute():
            self._url_file = self._workspace / self._url_file
        self._state_dir = self._workspace / ".kaggle-train"
        self._default_file = self._state_dir / "jupyter-url.txt"
        self._lock = Lock()
        self._executing: set[str] = set()

    def _endpoint(self) -> _Endpoint:
        raw_url = os.environ.get(_CONFIG_NAME) if self._url_file is None else None
        if not raw_url:
            path = self._url_file or self._default_file
            try:
                with path.open(encoding="utf-8-sig") as source:
                    raw_url = source.read(_MAX_CONFIG_CHARS + 1)
            except FileNotFoundError:
                raise TrainingError(
                    f"Live notebook access is not configured. {_URL_INSTRUCTIONS} "
                    "Set KAGGLE_JUPYTER_URL or use the local Jupyter URL file."
                ) from None
            except (OSError, UnicodeError):
                raise TrainingError("Could not read the local Kaggle Jupyter URL file.") from None
        if len(raw_url) > _MAX_CONFIG_CHARS:
            raise TrainingError("The local Kaggle Jupyter URL value is too long.")
        return _Endpoint.parse(raw_url.strip())

    def kernels(self) -> dict[str, Any]:
        models = self._kernel_models(self._endpoint())
        return {"kernels": models[:200], "truncated": len(models) > 200}

    @staticmethod
    def _kernel_models(endpoint: _Endpoint) -> list[dict[str, Any]]:
        data = _request_json(endpoint, "/api/kernels")
        if not isinstance(data, list):
            raise TrainingError("Kaggle Jupyter Server did not return a kernel list.")
        fields = ("id", "name", "execution_state", "last_activity", "connections")
        return [
            {
                field: endpoint.redact(value) if isinstance(value, str) and field != "id" else value
                for field in fields
                if isinstance(value := model.get(field), (str, int))
            }
            for model in data
            if isinstance(model, dict)
            and isinstance(identifier := model.get("id"), str)
            and _KERNEL_ID.fullmatch(identifier)
        ]

    def _kernel(self, endpoint: _Endpoint, kernel_id: str | None) -> dict[str, Any]:
        if kernel_id is not None and not _KERNEL_ID.fullmatch(kernel_id):
            raise TrainingError("Use a kernel ID from kaggle_live_kernels.")
        kernels = self._kernel_models(endpoint)
        if not kernels:
            raise TrainingError("No running kernel. Run a cell in the Kaggle notebook and try again.")
        if kernel_id is None and len(kernels) == 1:
            return kernels[0]
        if kernel_id is not None:
            for kernel in kernels:
                if kernel["id"] == kernel_id:
                    return kernel
            raise TrainingError("That kernel is no longer available. List the running kernels again.")
        raise TrainingError("Multiple kernels are running. Pass a kernel ID from kaggle_live_kernels.")

    def execute(
        self, code: str, kernel_id: str | None = None, timeout_seconds: int = 45,
    ) -> dict[str, Any]:
        if not code.strip() or len(code) > _MAX_CELL_CHARS:
            raise TrainingError(f"Use 1 to {_MAX_CELL_CHARS} characters of code.")
        if not 1 <= timeout_seconds <= 600:
            raise TrainingError("Cell timeout must be between 1 and 600 seconds.")
        endpoint = self._endpoint()
        kernel = self._kernel(endpoint, kernel_id)
        selected = kernel["id"]
        with self._lock:
            if selected in self._executing or kernel.get("execution_state") in (
                "busy", "restarting", "terminating", "dead",
            ):
                raise TrainingError("The selected Kaggle kernel is not ready for another cell.")
            self._executing.add(selected)
        try:
            return self._execute_cell(endpoint, selected, code, timeout_seconds)
        finally:
            with self._lock:
                self._executing.remove(selected)

    @staticmethod
    def _execute_cell(
        endpoint: _Endpoint, kernel_id: str, code: str, timeout_seconds: int,
    ) -> dict[str, Any]:
        client_session, message_id = uuid4().hex, uuid4().hex
        message = {
            "header": {
                "msg_id": message_id, "session": client_session, "username": "kaggle-mcp",
                "date": datetime.now(UTC).isoformat(), "msg_type": "execute_request",
                "version": "5.3",
            },
            "parent_header": {},
            "metadata": {},
            "channel": "shell",
            "content": {
                "code": code, "silent": False, "store_history": True,
                "user_expressions": {}, "allow_stdin": False, "stop_on_error": True,
            },
        }
        events: list[dict[str, Any]] = []
        result: dict[str, Any] = {"kernel_id": kernel_id, "outputs": events, "truncated": False}
        deadline = monotonic() + timeout_seconds
        remaining_chars = _MAX_OUTPUT_CHARS
        reply_received = idle_received = send_started = False
        try:
            with _KaggleWebSocket(
                endpoint.url(f"/api/kernels/{kernel_id}/channels", session=client_session),
                open_timeout=min(_HTTP_TIMEOUT, timeout_seconds), close_timeout=1,
                max_size=8 * 1024 * 1024, max_queue=4, logger=_socket_logger,
            ) as channel:
                send_started = True
                channel.send(json.dumps(message))
                while not (reply_received and idle_received):
                    remaining_time = deadline - monotonic()
                    if remaining_time <= 0:
                        raise TimeoutError
                    received = _decode_message(channel.recv(timeout=remaining_time))
                    if received.get("parent_header", {}).get("msg_id") != message_id:
                        continue
                    kind = received.get("header", {}).get("msg_type")
                    content = received.get("content", {})
                    if kind == "execute_reply" and received.get("channel") == "shell":
                        reply_received = True
                        status = content.get("status")
                        result["status"] = status if status in ("ok", "error", "aborted") else "unknown"
                        result["execution_count"] = content.get("execution_count")
                        if status == "error" and "error" not in result:
                            result["error"] = _error_details(content, endpoint)
                    elif kind == "status" and received.get("channel") == "iopub":
                        idle_received |= content.get("execution_state") == "idle"
                    elif kind == "error":
                        result["error"] = _error_details(content, endpoint)
                    elif kind in ("stream", "display_data", "update_display_data", "execute_result"):
                        if kind == "stream":
                            text = content.get("text", "")
                            event = {"kind": kind, "name": "stderr" if content.get("name") == "stderr" else "stdout"}
                        else:
                            data = content.get("data", {})
                            text = data.get("text/plain", "")
                            event = {"kind": kind, "mime_types": [str(key)[:100] for key in list(data)[:8]]}
                        text = endpoint.redact(str(text))
                        if len(events) >= _MAX_OUTPUT_EVENTS or not remaining_chars:
                            result["truncated"] = True
                            continue
                        result["truncated"] |= len(text) > remaining_chars
                        event["text"] = text[:remaining_chars]
                        remaining_chars -= len(event["text"])
                        events.append(event)
        except InvalidStatus as exc:
            if not send_started:
                raise _status_error(exc.response.status_code) from None
            result["status"] = "disconnected"
        except TimeoutError:
            result["status"] = "timed_out"
        except (WebSocketException, OSError, ValueError, struct.error, AttributeError):
            if not send_started:
                raise TrainingError(
                    "Could not open the Kaggle kernel channel. Check the session and connection."
                ) from None
            result["status"] = "disconnected"
        if result["status"] in ("timed_out", "disconnected"):
            result["message"] = (
                "The cell may still be running on Kaggle. Check the kernel state before trying again."
                if send_started
                else "The Kaggle kernel channel did not open in time."
            )
        return result

    def interrupt(self, kernel_id: str | None = None) -> dict[str, Any]:
        endpoint = self._endpoint()
        selected = self._kernel(endpoint, kernel_id)["id"]
        _request_json(endpoint, f"/api/kernels/{selected}/interrupt", method="POST")
        return {"kernel_id": selected, "status": "interrupt_sent"}

    def list_files(self, path: str = "") -> dict[str, Any]:
        relative = _remote_path(path, directory=True)
        endpoint = self._endpoint()
        contents = _request_json(
            endpoint, f"/api/contents/{quote(relative)}",
            type="directory", content="1",
        )
        if not isinstance(contents, dict) or not isinstance(items := contents.get("content"), list):
            raise TrainingError("Kaggle Jupyter Server did not return a directory listing.")
        return {
            "path": endpoint.redact(relative),
            "entries": [
                {
                    field: endpoint.redact(value) if isinstance(value, str) else value
                    for field in ("name", "path", "type", "size")
                    if isinstance(value := item.get(field), (str, int))
                }
                for item in items[:200]
                if isinstance(item, dict)
            ],
            "truncated": len(items) > 200,
        }

    def _local_file(self, path: str) -> Path:
        relative = Path(path)
        if relative.anchor or PureWindowsPath(path).anchor or ":" in path:
            raise TrainingError("Use a relative file path inside the local workspace.")
        try:
            candidate = (self._workspace / relative).resolve()
            state_dir = self._state_dir.resolve()
            credentials = local_credentials(self._workspace, self._url_file)
            protected = is_local_credential(candidate, credentials)
        except (OSError, ValueError, RuntimeError):
            raise TrainingError("Could not resolve the local workspace file path.") from None
        if (
            candidate == self._workspace
            or not candidate.is_relative_to(self._workspace)
            or candidate.is_relative_to(state_dir)
            or protected
            or local_only_path(relative)
            or local_only_path(candidate.relative_to(self._workspace))
        ):
            raise TrainingError("Use a workspace file outside the Kaggle run and credential storage.")
        return candidate

    def download_file(self, remote_path: str, local_path: str) -> dict[str, Any]:
        remote = _remote_path(remote_path)
        local = self._local_file(local_path)
        if local.exists():
            raise TrainingError("The local destination already exists.")
        endpoint = self._endpoint()
        model = _request_json(
            endpoint, f"/api/contents/{quote(remote)}", type="file", format="base64", content="1",
        )
        if (
            not isinstance(model, dict)
            or model.get("type") != "file"
            or model.get("format") != "base64"
            or not isinstance(content := model.get("content"), str)
        ):
            raise TrainingError("Kaggle Jupyter Server did not return a downloadable file.")
        try:
            data = base64.b64decode("".join(content.split()), validate=True)
        except ValueError:
            raise TrainingError("Kaggle Jupyter Server returned invalid file data.") from None
        if len(data) > _MAX_TRANSFER_BYTES:
            raise TrainingError("Live file downloads are limited to 2 MiB per file.")
        opened = False
        try:
            local.parent.mkdir(parents=True, exist_ok=True)
            with local.open("xb") as target:
                opened = True
                target.write(data)
        except FileExistsError:
            raise TrainingError("The local destination already exists.") from None
        except OSError:
            if opened:
                local.unlink(missing_ok=True)
            raise TrainingError("Could not save the local workspace file.") from None
        return {"remote_path": endpoint.redact(remote), "local_path": str(local), "bytes": len(data)}

    def upload_file(self, local_path: str, remote_path: str) -> dict[str, Any]:
        remote = _remote_path(remote_path)
        local = self._local_file(local_path)
        if not local.is_file():
            raise TrainingError("The local workspace file does not exist.")
        try:
            with local.open("rb") as source:
                data = source.read(_MAX_TRANSFER_BYTES + 1)
        except OSError:
            raise TrainingError("Could not read the local workspace file.") from None
        if len(data) > _MAX_TRANSFER_BYTES:
            raise TrainingError("Live file uploads are limited to 2 MiB per file.")
        try:
            check_upload_content(data, local.name)
        except ProjectError as error:
            raise TrainingError(str(error)) from None
        endpoint = self._endpoint()
        _request_json(
            endpoint, f"/api/contents/{quote(remote)}", method="PUT",
            payload={"type": "file", "format": "base64", "content": base64.b64encode(data).decode("ascii")},
        )
        return {"remote_path": endpoint.redact(remote), "local_path": str(local), "bytes": len(data)}


def register_live_tools(mcp: MCPServer, workspace: Path, *, url_file: Path | None = None) -> None:
    live = LiveNotebook(workspace, url_file)
    read_only = ToolAnnotations(read_only_hint=True, open_world_hint=True)

    @mcp.tool(annotations=read_only)
    async def kaggle_live_kernels() -> dict[str, Any]:
        """List existing kernels and their activity in your connected Kaggle notebook."""
        return await call_tool(live.kernels)

    @mcp.tool(annotations=ToolAnnotations(destructive_hint=True, open_world_hint=True))
    async def kaggle_live_execute(
        code: str, kernel_id: str | None = None, timeout_seconds: int = 45,
    ) -> dict[str, Any]:
        """Run a cell in an existing Kaggle kernel and return text output and errors.

        Omit kernel_id when exactly one kernel is running. Variables persist for
        the life of that kernel. A timeout stops waiting for the result.
        """
        return await call_tool(live.execute, code, kernel_id, timeout_seconds)

    @mcp.tool(annotations=ToolAnnotations(destructive_hint=True, open_world_hint=True))
    async def kaggle_live_interrupt(kernel_id: str | None = None) -> dict[str, Any]:
        """Interrupt the selected live Kaggle kernel, including work running from other clients."""
        return await call_tool(live.interrupt, kernel_id)

    @mcp.tool(annotations=read_only)
    async def kaggle_live_list_files(path: str = "") -> dict[str, Any]:
        """List up to 200 entries in a directory relative to the live Jupyter file browser root."""
        return await call_tool(live.list_files, path)

    @mcp.tool(annotations=ToolAnnotations(destructive_hint=False, open_world_hint=True))
    async def kaggle_live_download_file(remote_path: str, local_path: str) -> dict[str, Any]:
        """Download up to 2 MiB from live Jupyter to a new file inside the local workspace."""
        return await call_tool(live.download_file, remote_path, local_path)

    @mcp.tool(annotations=ToolAnnotations(destructive_hint=True, open_world_hint=True))
    async def kaggle_live_upload_file(local_path: str, remote_path: str) -> dict[str, Any]:
        """Upload up to 2 MiB from the workspace and replace the explicit remote file if it exists."""
        return await call_tool(live.upload_file, local_path, remote_path)

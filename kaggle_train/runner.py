import errno
import hashlib
import json
import math
import os
import re
import subprocess
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep
from typing import Any, Literal
from uuid import uuid4

from .project import PreparedSource, ProjectError, prepare_source

if os.name == "nt":
    import msvcrt
else:
    import fcntl

Accelerator = Literal["cpu", "gpu", "tpu"]
DEFAULT_ARTIFACTS = ("model.pt", "metrics.json")
DOWNLOAD_TIMEOUT = 600
DEFAULT_MACHINE_SHAPES = {"gpu": "NvidiaTeslaT4", "tpu": "TpuV5E8"}

_SLUG = r"[a-z0-9][a-z0-9_-]*"
_RUN_ID = re.compile(r"training-[0-9a-f]{16}")
_KERNEL_REF = re.compile(rf"({_SLUG})/({_SLUG})/([1-9][0-9]*)")
_KERNEL_SOURCE = re.compile(rf"{_SLUG}/{_SLUG}(?:/[1-9][0-9]*)?")
_MODEL_SOURCE = re.compile(rf"{_SLUG}/{_SLUG}/[A-Za-z0-9_-]+/{_SLUG}/[1-9][0-9]*")
_MACHINE_SHAPE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
_REQUEST_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}")
_PUSH_SUCCESS = re.compile(
    r"^Kernel version(?: ([1-9]\d*))? successfully pushed\.", re.MULTILINE
)
_PUSH_ERROR = re.compile(r"^Kernel push error: (?!see previous output)(.+)$", re.MULTILINE)
_PUSH_URL = re.compile(rf"https://www\.kaggle\.com/code/({_SLUG}/{_SLUG})(?:[/\s?#]|$)")
_STATUS = re.compile(r'^([^\r\n]+) has status "(?:KernelWorkerStatus\.)?(\w+)"$', re.MULTILINE)
_OUTPUT_PAGE = re.compile(r"^Next page token: (\S+)$", re.MULTILINE)
_UNCONFIRMED = {"submitting", "unconfirmed"}
_STATUS_NAMES = {
    "QUEUED": "queued",
    "RUNNING": "running",
    "COMPLETE": "complete",
    "ERROR": "failed",
    "CANCEL_REQUESTED": "cancel_requested",
    "CANCEL_ACKNOWLEDGED": "cancelled",
    "NEW_SCRIPT": "not_started",
}
_TERMINAL_STATES = {"complete", "failed", "cancelled", "not_started", "unknown", "rejected"}
_UNSAFE_FILENAME_CHARS = re.compile(r'[<>:"\\|?*\x00-\x1f]')
_WINDOWS_DEVICE_NAME = re.compile(r"(?:con|prn|aux|nul|conin\$|conout\$|(?:com|lpt)[1-9¹²³])", re.I)
_DOWNLOAD_MARKER = ".kaggle-partial"


class TrainingError(Exception):
    """An error that a CLI or MCP client can present to the student."""


class _CLIStartError(TrainingError):
    """The local CLI did not send a request."""


def _direct_path(path: Path) -> Path:
    if path.resolve() != path:
        raise TrainingError(f"Use a direct path inside the run workspace: {path}")
    return path


def _write_record(record: Path, data: dict[str, Any]) -> None:
    _direct_path(record)
    pending = record.with_name(f"{record.stem}-{uuid4().hex}.tmp")
    try:
        with pending.open("x", encoding="utf-8") as output:
            json.dump(data, output, indent=2)
            output.write("\n")
            output.flush()
            os.fsync(output.fileno())
        pending.replace(record)
    finally:
        pending.unlink(missing_ok=True)


@contextmanager
def _exclusive_file(path: Path, timeout: float, busy_message: str) -> Iterator[None]:
    """Coordinate separate MCP and CLI processes without depending on their lifetime."""
    deadline = monotonic() + timeout
    with _direct_path(path).open("a+b") as handle:
        while True:
            try:
                if os.name == "nt":
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError as error:
                if error.errno not in (errno.EAGAIN, errno.EACCES, errno.EDEADLK):
                    raise
                if monotonic() >= deadline:
                    raise TrainingError(busy_message) from error
                sleep(0.05)
            else:
                break
        yield
        # The file descriptor releases the lock on close, including process exit.


_LIMIT_DIAGNOSTICS = (
    (r"cuda (?:error: )?out of memory|torch(?:\.cuda)?\.outofmemoryerror|cuda_error_out_of_memory",
     "accelerator_vram", "Reduce batch size, resolution, or model size, or use gradient accumulation "
     "and a compatible lower-precision model. Check accelerator quota before choosing a larger GPU."),
    (r"no space left on device|disk quota exceeded|insufficient disk space|output size limit",
     "storage", "Reduce intermediate files and checkpoint size. Keep fixed inputs in a Kaggle dataset "
     "and write the outputs you need to /kaggle/working."),
    (r"maximum (?:run|session) time|session (?:time(?:d)? out|timeout)|"
     r"execution time(?:d)? out|exceeded (?:the )?(?:allotted|maximum) (?:run )?time|deadline exceeded",
     "runtime", "Split the workload into shorter successful stages. Save a checkpoint from each completed "
     "version and attach the previous notebook version's output to the next job."),
    (r"(?:gpu|tpu|accelerator) (?:usage )?(?:quota|limit)|out of (?:gpu|tpu) (?:quota|hours)",
     "accelerator_quota", "Check Kaggle quota and its reset time. Wait for the reset or explicitly choose "
     "an available accelerator, CPU for a smaller workload, or another configured provider."),
    (r"accelerator (?:is )?unavailable|(?:gpu|tpu) (?:is )?unavailable|machine shape.+(?:invalid|unavailable)",
     "accelerator_availability", "Choose a Kaggle accelerator available to the account or try smaller "
     "work on Kaggle CPU if it fits. The same run can be checked again before a new submission."),
    (r"must accept.+rules|accept.+competition rules|competition rules.+accept",
     "competition_rules", "Accept the competition rules with the Kaggle account, then submit the corrected job."),
)


def _limit_details(text: str) -> dict[str, str]:
    for pattern, limit, action in _LIMIT_DIAGNOSTICS:
        if re.search(pattern, text, re.IGNORECASE):
            return {"limit": limit, "next_step": action}
    return {}


def _redact(text: str) -> str:
    for key in ("KAGGLE_API_TOKEN", "KAGGLE_KEY"):
        if (value := os.environ.get(key)) and len(value) >= 8:
            text = text.replace(value, "[redacted]")
    text = re.sub(r"\bKGAT[A-Za-z0-9_-]+\b", "[redacted]", text)
    return re.sub(r"""(https?://[^\s?"'<>]+)\?[^\s"'<>]+""", r"\1?[redacted]", text)


class KaggleCLI:
    def __init__(self, command: tuple[str, ...] | None = None) -> None:
        # Use the official CLI from this Python environment, even if Kaggle is off PATH.
        self.command = command or (sys.executable, "-I", "-X", "utf8", "-m", "kaggle.cli")

    def run(self, *args: str, timeout: int = 45, cwd: Path | None = None) -> str:
        action = " ".join(args[:2])
        environment = os.environ.copy()
        environment.pop("KAGGLE_JUPYTER_URL", None)
        try:
            result = subprocess.run(
                [*self.command, *args],
                stdin=subprocess.DEVNULL,
                capture_output=True,
                encoding="utf-8",
                errors="replace",
                timeout=timeout,
                cwd=cwd,
                env=environment,
                check=False,
            )
        except subprocess.TimeoutExpired as error:
            raise TrainingError(f"Kaggle {action} exceeded the {timeout}s local timeout.") from error
        except OSError as error:
            raise _CLIStartError(f"Could not start the Kaggle CLI. {error}") from error
        if result.returncode:
            details = _redact(f"{result.stderr}\n{result.stdout}".strip())[-3000:]
            raise TrainingError(f"Kaggle {action} failed (exit {result.returncode}). {details}")
        return _redact(result.stdout.strip())


def _artifact_names(names: list[str]) -> list[str]:
    if not names:
        raise TrainingError("Specify at least one expected output file.")
    seen: dict[str, str] = {}
    directories: dict[str, str] = {}
    for name in names:
        parts = name.split("/")
        if any(
            not part
            or part in (".", "..")
            or part.endswith((".", " "))
            or _UNSAFE_FILENAME_CHARS.search(part)
            or _WINDOWS_DEVICE_NAME.fullmatch(part.partition(".")[0].rstrip())
            for part in parts
        ):
            raise TrainingError(
                f"Invalid artifact path {name!r}. Use a portable filename relative to /kaggle/working."
            )
        folded = name.casefold()
        if folded in seen:
            raise TrainingError(f"Duplicate artifact path {name!r}.")
        if folded in directories:
            raise TrainingError(f"Artifact is both a file and a directory: {name!r}.")
        seen[folded] = name
        for index in range(1, len(parts)):
            parent = "/".join(parts[:index])
            prefix = parent.casefold()
            if prefix in seen:
                raise TrainingError(f"Artifact is both a file and a directory: {parent!r}.")
            if directories.setdefault(prefix, parent) != parent:
                raise TrainingError(f"Use consistent letter case for artifact directory {parent!r}.")
    for folded, name in seen.items():
        marker = folded + _DOWNLOAD_MARKER
        if marker in seen or marker in directories:
            raise TrainingError(f"Another artifact conflicts with the Kaggle CLI's download marker for {name!r}.")
    return names


@dataclass
class Run:
    run_id: str
    owner: str
    script: str | None
    created_at: str
    accelerator: Accelerator | None
    artifacts: list[str]
    datasets: list[str]
    internet: bool | None
    max_runtime_seconds: int | None
    version: int = 1
    submission: str = "submitting"
    submission_detail: str | None = None
    kernel_slug: str | None = None
    competitions: list[str] | None = None
    kernel_sources: list[str] | None = None
    model_sources: list[str] | None = None
    machine_shape: str | None = None
    fingerprint: str | None = None
    request_id: str | None = None

    @property
    def kernel(self) -> str:
        return f"{self.owner}/{self.kernel_slug or self.run_id}"

    @property
    def reference(self) -> str:
        return f"{self.kernel}/{self.version}"

    @property
    def url(self) -> str:
        return f"https://www.kaggle.com/code/{self.kernel}"

    def describe(self) -> dict[str, Any]:
        details = {
            **asdict(self),
            "kaggle_ref": self.reference,
            "kaggle_url": self.url,
            "version_provisional": self.submission in _UNCONFIRMED or self.submission == "rejected",
        }
        if self.submission_detail:
            warnings = [
                line for line in self.submission_detail.splitlines()
                if line.startswith("The following are not valid") and "sources" in line
            ]
            if warnings:
                details["input_warnings"] = warnings
        return details


class TrainingRuns:
    def __init__(
        self, workspace: Path, kaggle: KaggleCLI | None = None, *, jupyter_url_file: Path | None = None,
    ) -> None:
        self.workspace = workspace.expanduser().resolve()
        if not self.workspace.is_dir():
            raise TrainingError(f"Workspace directory does not exist: {self.workspace}")
        self.state_dir = self.workspace / ".kaggle-train"
        if self.state_dir.resolve() != self.state_dir:
            raise TrainingError(f"Run storage must stay inside the workspace: {self.state_dir}")
        self.kaggle = kaggle or KaggleCLI()
        self.jupyter_url_file = (
            (self.workspace / jupyter_url_file.expanduser()).resolve()
            if jupyter_url_file is not None else None
        )

    def _run_dir(self, run_id: str) -> Path:
        if not _RUN_ID.fullmatch(run_id):
            raise TrainingError("Pass the local run ID returned by submit or list.")
        return _direct_path(self.state_dir / run_id)

    def _load(self, run_id: str) -> Run:
        record = _direct_path(self._run_dir(run_id) / "run.json")
        try:
            run = Run(**json.loads(record.read_text(encoding="utf-8")))
        except FileNotFoundError as error:
            raise TrainingError(f"No run {run_id} in {self.workspace}. Check the workspace and run ID.") from error
        except (TypeError, ValueError) as error:
            raise TrainingError(f"Invalid local run record: {record}") from error
        if (
            run.run_id != run_id
            or not isinstance(run.owner, str)
            or not re.fullmatch(_SLUG, run.owner)
            or type(run.version) is not int
            or run.version < 1
            or run.submission not in ("submitting", "unconfirmed", "submitted", "rejected", "tracked")
            or (run.script is not None and not isinstance(run.script, str))
            or (run.submission_detail is not None and not isinstance(run.submission_detail, str))
            or not isinstance(run.artifacts, list)
            or not all(isinstance(name, str) for name in run.artifacts)
            or (
                run.kernel_slug is not None
                and (not isinstance(run.kernel_slug, str) or not re.fullmatch(_SLUG, run.kernel_slug))
            )
        ):
            raise TrainingError(f"Invalid local run reference: {record}")
        request = _direct_path(record.with_name("request.json"))
        try:
            identity = json.loads(request.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return run
        except ValueError as error:
            raise TrainingError(f"Invalid saved submission identity: {request}") from error
        if (
            not isinstance(identity, dict)
            or not isinstance(fingerprint := identity.get("fingerprint"), str)
            or not re.fullmatch("[0-9a-f]{64}", fingerprint)
            or (
                (request_id := identity.get("request_id")) is not None
                and (not isinstance(request_id, str) or not _REQUEST_ID.fullmatch(request_id))
            )
        ):
            raise TrainingError(f"Invalid saved submission identity: {request}")
        run.fingerprint, run.request_id = fingerprint, request_id
        return run

    def _save(self, run: Run) -> None:
        directory = self._run_dir(run.run_id)
        record = asdict(run)
        identity = {key: record.pop(key) for key in ("fingerprint", "request_id")}
        request = _direct_path(directory / "request.json")
        if run.fingerprint is not None and not request.exists():
            _write_record(request, identity)
        # Publish the old-format record last so earlier releases can still read the history.
        _write_record(directory / "run.json", record)

    def _journal_lock(self):
        _direct_path(self.state_dir).mkdir(exist_ok=True)
        return _exclusive_file(
            self.state_dir / "runs.lock", 5,
            "Another operation is updating the local run journal. Retry with the same request ID.",
        )

    def _prepare(
        self,
        script: str,
        owner: str,
        *,
        accelerator: Accelerator = "gpu",
        artifacts: list[str] | None = None,
        datasets: list[str] | None = None,
        competitions: list[str] | None = None,
        kernel_sources: list[str] | None = None,
        model_sources: list[str] | None = None,
        machine_shape: str | None = None,
        internet: bool = False,
        max_runtime_seconds: int | None = None,
        project_files: list[str] | None = None,
        dependencies: list[str] | None = None,
    ) -> tuple[Run, PreparedSource]:
        owner = owner.strip().lower()
        if not re.fullmatch(_SLUG, owner):
            raise TrainingError("Pass your Kaggle username slug, for example 'myusername'.")
        if accelerator not in ("cpu", "gpu", "tpu"):
            raise TrainingError("Accelerator must be cpu, gpu, or tpu.")
        if machine_shape is not None and (
            accelerator == "cpu" or not _MACHINE_SHAPE.fullmatch(machine_shape)
        ):
            raise TrainingError("Set a Kaggle accelerator ID only for GPU or TPU jobs.")
        if machine_shape and (
            (accelerator == "gpu" and machine_shape.lower().startswith("tpu"))
            or (accelerator == "tpu" and machine_shape.lower().startswith(("gpu", "nvidia")))
        ):
            raise TrainingError(f"Machine shape {machine_shape!r} does not match accelerator {accelerator!r}.")
        if max_runtime_seconds is not None and (
            type(max_runtime_seconds) is not int or max_runtime_seconds <= 0
        ):
            raise TrainingError("The Kaggle runtime limit must be positive.")
        dataset_sources = list(datasets or [])
        if any(not re.fullmatch(f"{_SLUG}/{_SLUG}", dataset) for dataset in dataset_sources):
            raise TrainingError("Dataset sources must use the owner/dataset-slug format.")
        if any(not re.fullmatch(_SLUG, item) for item in competitions or []):
            raise TrainingError("Competition sources must be competition slugs.")
        if any(not _KERNEL_SOURCE.fullmatch(item) for item in kernel_sources or []):
            raise TrainingError("Notebook sources must use owner/notebook-slug with an optional /version.")
        if any(not _MODEL_SOURCE.fullmatch(item) for item in model_sources or []):
            raise TrainingError("Model sources must use owner/model/framework/variation/version.")
        expected = _artifact_names(list(DEFAULT_ARTIFACTS if artifacts is None else artifacts))
        try:
            source = prepare_source(
                self.workspace, script, credential_file=self.jupyter_url_file,
                project_files=project_files, dependencies=dependencies,
            )
        except ProjectError as error:
            raise TrainingError(str(error)) from error

        run = Run(
            run_id=f"training-{uuid4().hex[:16]}",
            owner=owner,
            script=Path(script.replace("\\", "/")).as_posix(),
            created_at=datetime.now(UTC).isoformat(),
            accelerator=accelerator,
            artifacts=expected,
            datasets=dataset_sources,
            internet=internet,
            max_runtime_seconds=max_runtime_seconds,
            competitions=list(competitions or []),
            kernel_sources=list(kernel_sources or []),
            model_sources=list(model_sources or []),
            machine_shape=machine_shape or DEFAULT_MACHINE_SHAPES.get(accelerator),
        )
        config = self._job_options(run)
        del config["artifacts"]
        config["script"] = os.path.normcase(source.entry)
        config["notebook"] = source.is_notebook
        config["code_sha256"] = hashlib.sha256(source.code).hexdigest()
        run.fingerprint = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        return run, source

    @staticmethod
    def _job_options(run: Run) -> dict[str, Any]:
        return {
            "owner": run.owner, "artifacts": run.artifacts, "accelerator": run.accelerator,
            "datasets": run.datasets, "competitions": run.competitions,
            "kernel_sources": run.kernel_sources, "model_sources": run.model_sources,
            "machine_shape": run.machine_shape, "internet": run.internet,
            "max_runtime_seconds": run.max_runtime_seconds,
        }

    def preflight(self, script: str, owner: str, **options: Any) -> dict[str, Any]:
        """Validate and describe the exact payload and options without creating a local or remote run."""
        run, source = self._prepare(script, owner, **options)
        return {**self._job_options(run), "fingerprint": run.fingerprint, "source": source.describe()}

    def _existing_submission(self, run: Run) -> Run | None:
        prior_runs = [prior for prior in self._saved_runs() if prior.owner == run.owner and prior.script is not None]
        for prior in prior_runs:
            if run.request_id is not None and prior.request_id == run.request_id:
                if prior.fingerprint != run.fingerprint:
                    raise TrainingError(
                        f"Request ID {run.request_id!r} already belongs to {prior.run_id}. "
                        "Recover that run or use a new request ID for changed code or settings."
                    )
                return prior
        for prior in prior_runs:
            if prior.fingerprint == run.fingerprint and (
                prior.request_id == run.request_id or prior.submission in _UNCONFIRMED
            ):
                return prior
            # Older clients had no content fingerprint. Treat the same entry point
            # conservatively until the exact version can be reconciled.
            if (
                prior.fingerprint is None
                and prior.submission in _UNCONFIRMED
                and os.path.normcase(prior.script) == os.path.normcase(run.script or "")
            ):
                return prior
        return None

    def submit(
        self, script: str, owner: str, *, request_id: str | None = None, **options: Any,
    ) -> dict[str, Any]:
        if request_id is not None and not _REQUEST_ID.fullmatch(request_id):
            raise TrainingError("Use a request ID of 1–80 letters, digits, dots, underscores or hyphens.")
        run, source = self._prepare(script, owner, **options)
        run.request_id = request_id
        with self._journal_lock():
            prior = self._existing_submission(run)
            if prior is None:
                directory = self._run_dir(run.run_id)
                directory.mkdir()
                # A new random slug avoids version collisions with other workspaces.
                # Persist the claim before anything can make a remote submission.
                self._save(run)
        if prior is not None:
            previous = self.status(prior.run_id) if prior.submission in _UNCONFIRMED else prior.describe()
            return {**previous, **_limit_details(prior.submission_detail or ""), "reused": True}

        code_file = "notebook.ipynb" if source.is_notebook else "train.py"
        metadata = {
            "id": run.kernel,
            "title": run.run_id,
            "code_file": code_file,
            "language": "python",
            "kernel_type": "notebook" if source.is_notebook else "script",
            "is_private": True,
            "enable_gpu": run.accelerator == "gpu",
            "enable_tpu": run.accelerator == "tpu",
            "enable_internet": run.internet,
            "dataset_sources": run.datasets,
            "competition_sources": run.competitions,
            "kernel_sources": run.kernel_sources,
            "model_sources": run.model_sources,
        }
        dispatched = False
        try:
            with TemporaryDirectory(prefix="submit-", dir=directory) as staging:
                stage = Path(staging)
                (stage / code_file).write_bytes(source.code)
                (stage / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
                args = ["kernels", "push", "-p", staging]
                if run.machine_shape:
                    args.extend(["--accelerator", run.machine_shape])
                if run.max_runtime_seconds is not None:
                    args.extend(["--timeout", str(run.max_runtime_seconds)])

                dispatched = True
                output = self.kaggle.run(*args, timeout=90, cwd=self.workspace)
                accepted = _PUSH_SUCCESS.search(output)
                progress = _PUSH_URL.search(output[accepted.start():].splitlines()[0]) if accepted else None
                if accepted and accepted[1]:
                    if progress and progress[1] != run.kernel:
                        raise TrainingError(f"Kaggle confirmed {progress[1]}, but this submission expects {run.kernel}.")
                    run.version, run.submission = int(accepted[1]), "submitted"
                elif _PUSH_ERROR.search(output):
                    run.submission = "rejected"
                else:
                    run.submission = "unconfirmed"
                run.submission_detail = output[-3000:] or "Kaggle returned no push confirmation."
        except (TrainingError, OSError) as error:
            if run.submission == "submitting":
                if not dispatched or isinstance(error, _CLIStartError):
                    run.submission = "rejected"
                else:
                    run.submission = "unconfirmed"
                run.submission_detail = str(error)
        if run.submission == "unconfirmed":
            run.submission_detail = (
                f"{run.submission_detail}\nCheck the saved run status. Repeating this submission will reuse its run ID."
            )
        with self._journal_lock():
            current = self._load(run.run_id)
            # A concurrent status call may already have verified the exact version.
            if current.submission == "submitted" and run.submission != "submitted":
                run = current
            else:
                self._save(run)
        return {**run.describe(), **_limit_details(run.submission_detail or "")}

    def track(self, kaggle_ref: str, artifacts: list[str] | None = None) -> dict[str, Any]:
        """Record an existing Kaggle run without submitting code or starting compute."""
        reference = _KERNEL_REF.fullmatch(kaggle_ref.strip())
        if reference is None:
            raise TrainingError("Pass an exact Kaggle run reference: owner/notebook-slug/version.")
        owner, slug, version = reference.groups()
        run = Run(
            run_id=f"training-{uuid4().hex[:16]}",
            owner=owner,
            script=None,
            created_at=datetime.now(UTC).isoformat(),
            accelerator=None,
            artifacts=_artifact_names(list(DEFAULT_ARTIFACTS) if artifacts is None else artifacts),
            datasets=[],
            internet=None,
            max_runtime_seconds=None,
            version=int(version),
            submission="tracked",
            kernel_slug=slug,
        )
        self._run_dir(run.run_id).mkdir(parents=True)
        self._save(run)
        return run.describe()

    def _saved_runs(self) -> list[Run]:
        _direct_path(self.state_dir)
        runs = [
            self._load(record.parent.name)
            for record in self.state_dir.glob("*/run.json")
            if _RUN_ID.fullmatch(record.parent.name)
        ]
        return sorted(runs, key=lambda run: run.created_at, reverse=True)

    def list_runs(self) -> list[dict[str, Any]]:
        return [run.describe() for run in self._saved_runs()]

    def _status(self, run: Run, *, timeout: int = 45) -> dict[str, Any]:
        if run.submission == "rejected":
            detail = run.submission_detail or "Kaggle rejected this submission."
            return {**run.describe(), "status": "rejected", "status_detail": detail, **_limit_details(detail)}
        try:
            output = self.kaggle.run("kernels", "status", run.reference, timeout=timeout, cwd=self.workspace)
        except TrainingError as error:
            if run.submission not in _UNCONFIRMED:
                raise
            return self._submission_unknown(run, str(error))
        status = _STATUS.search(output)
        if not status or status[1] != run.reference:
            detail = f"Could not read Kaggle status for the exact reference {run.reference}. {output[-3000:]}"
            if run.submission in _UNCONFIRMED:
                return self._submission_unknown(run, detail)
            raise TrainingError(detail)

        if run.submission in _UNCONFIRMED:
            with self._journal_lock():
                current = self._load(run.run_id)
                if current.submission in _UNCONFIRMED:
                    current.submission = "submitted"
                    if current.submission_detail is None:
                        current.submission_detail = "Verified the recorded version via Kaggle status."
                    self._save(current)
            if current.reference != run.reference:
                return self._status(current, timeout=timeout)
            run = current

        provider_status = status[2].upper()
        state = _STATUS_NAMES.get(provider_status, "unknown")
        detail = output[-3000:]
        result = {
            **run.describe(), "status": state, "provider_status": provider_status,
            "status_detail": detail, **_limit_details(detail),
        }
        if state == "failed":
            result["logs_available_via"] = "kaggle_run_logs"
        return result

    @staticmethod
    def _submission_unknown(run: Run, detail: str) -> dict[str, Any]:
        return {
            **run.describe(), "status": "submission_unknown", "status_detail": detail,
            "next_step": "Check this saved run again. Kaggle has not confirmed the exact version yet.",
        }

    def status(self, run_id: str, wait_seconds: int = 0) -> dict[str, Any]:
        if not 0 <= wait_seconds <= 30:
            raise TrainingError("Wait time must be between 0 and 30 seconds.")
        deadline = monotonic() + wait_seconds
        while True:
            timeout = max(1, math.ceil(deadline - monotonic())) if wait_seconds else 45
            result = self._status(self._load(run_id), timeout=timeout)
            if not wait_seconds or result["status"] in _TERMINAL_STATES:
                return result
            remaining = deadline - monotonic()
            if remaining <= 1:
                return {**result, "wait_expired": True}
            sleep(min(4, remaining - 1))

    def logs(self, run_id: str) -> dict[str, Any]:
        run = self._load(run_id)
        if run.submission in _UNCONFIRMED and self._status(run)["status"] == "submission_unknown":
            raise TrainingError(f"Kaggle has not confirmed version {run.reference}. Check this saved run again.")
        run = self._load(run_id)
        if run.submission == "rejected":
            raise TrainingError(run.submission_detail or f"Kaggle rejected the submission for {run_id}.")
        log = self.kaggle.run("kernels", "logs", run.reference, cwd=self.workspace)
        return {
            "run_id": run_id, "kaggle_ref": run.reference, "log_tail": log[-12000:],
            "truncated": len(log) > 12000, **_limit_details(log),
        }

    @staticmethod
    def _output_files(directory: Path, names: list[str]) -> list[dict[str, Any]]:
        files = []
        missing = []
        for name in names:
            path = _direct_path(directory / name)
            if not path.is_file() or (size := path.stat().st_size) == 0:
                missing.append(name)
            else:
                if path.with_name(path.name + _DOWNLOAD_MARKER).exists():
                    raise TrainingError(f"Kaggle CLI left a partial download for {name}. Retry this run's download.")
                with path.open("rb") as artifact:
                    digest = hashlib.file_digest(artifact, "sha256").hexdigest()
                files.append({"name": name, "path": str(path), "bytes": size, "sha256": digest})
        if missing:
            raise TrainingError("Expected output files are missing or empty: " + ", ".join(missing))
        return files

    @staticmethod
    def _receipt(reference: str, files: list[dict[str, Any]]) -> dict[str, Any]:
        inventory = [
            {key: file[key] for key in ("name", "bytes", "sha256")}
            for file in sorted(files, key=lambda item: item["name"])
        ]
        return {"kaggle_ref": reference, "files": inventory}

    def _cached_files(self, destination: Path, reference: str, names: list[str]) -> list[dict[str, Any]] | None:
        receipt = _direct_path(destination / "receipt.json")
        try:
            metadata = json.loads(receipt.read_text(encoding="utf-8"))
            files = self._output_files(destination / "files", names)
        except (OSError, ValueError, TrainingError):
            return None
        return files if metadata == self._receipt(reference, files) else None

    def _download_pages(self, run: Run, directory: Path, names: list[str], timeout_seconds: int) -> None:
        patterns = "|".join(re.escape(name) for name in names)
        deadline = monotonic() + timeout_seconds
        page_token = ""
        seen = set()
        while page_token not in seen:
            seen.add(page_token)
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TrainingError(f"Kaggle output exceeded the {timeout_seconds}s transfer timeout.")
            # The explicit first-page token also disables the CLI's extra provider log
            # file, which could overwrite a requested artifact with the same name.
            output = self.kaggle.run(
                "kernels", "output", run.reference, "-p", str(directory),
                "--file-pattern", rf"\A(?:{patterns})\Z", "--quiet", "--page-size", "200",
                f"--page-token={page_token}", timeout=math.ceil(remaining), cwd=self.workspace,
            )
            next_page = _OUTPUT_PAGE.search(output)
            if not next_page or all(_direct_path(directory / name).is_file() for name in names):
                return
            page_token = next_page[1]
        raise TrainingError(f"Kaggle repeated an output page token for {run.reference}. Retry the download.")

    def download(
        self, run_id: str, artifacts: list[str] | None = None, timeout_seconds: int = DOWNLOAD_TIMEOUT,
    ) -> dict[str, Any]:
        if not 1 <= timeout_seconds <= 3600:
            raise TrainingError("Download timeout must be between 1 and 3600 seconds.")
        run = self._load(run_id)
        names = _artifact_names(run.artifacts if artifacts is None else artifacts)
        directory = self._run_dir(run_id)
        selection = json.dumps([run.reference, sorted(names)])
        destination = _direct_path(directory / f"artifacts-{hashlib.sha256(selection.encode()).hexdigest()[:16]}")
        with _exclusive_file(
            directory / "download.lock", 0, f"An artifact download is active for {run_id}. Check again shortly.",
        ):
            files = None if run.submission in _UNCONFIRMED else self._cached_files(destination, run.reference, names)
            if files is None:
                state = self._status(run)
                if state["status"] != "complete":
                    raise TrainingError(
                        f"Kaggle reports {state['status']} for {run_id}. Download is available after status is "
                        f"complete. {state['status_detail']}"
                    )
                if state["kaggle_ref"] != run.reference:
                    raise TrainingError(f"Reconciled Kaggle version is {state['kaggle_ref']}. Retry the download.")
                with TemporaryDirectory(prefix="download-", dir=directory) as staging:
                    completed = Path(staging) / "completed"
                    download_dir = completed / "files"
                    download_dir.mkdir(parents=True)
                    self._download_pages(run, download_dir, names, timeout_seconds)
                    files = self._output_files(download_dir, names)
                    receipt = self._receipt(run.reference, files)
                    (completed / "receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
                    if destination.exists():
                        destination.rename(directory / f"unverified-artifacts-{uuid4().hex[:8]}")
                    completed.rename(destination)
                    for file in files:
                        file["path"] = str(destination / "files" / file["name"])
        return {
            "run_id": run_id,
            "kaggle_ref": run.reference,
            "directory": str(destination / "files"),
            "receipt": str(destination / "receipt.json"),
            "files": files,
        }

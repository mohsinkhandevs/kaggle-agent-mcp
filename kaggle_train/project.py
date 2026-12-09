"""Validate and package explicitly selected files for the Kaggle CLI's single code file."""

import base64
import io
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo


MAX_SOURCE_BYTES = 16 * 1024 * 1024
MAX_BUNDLE_BYTES = 4 * 1024 * 1024
MAX_PROJECT_FILES = 128

_INVALID_COMPONENT = re.compile(r'[<>:"|?*\x00-\x1f]')
_DEVICE = re.compile(r"con|prn|aux|nul|conin\$|conout\$|(?:com|lpt)[1-9¹²³]", re.I)
_MODULE = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*")
_LOCAL_NAMES = {
    ".agents", ".aws", ".codex", ".git", ".git-credentials", ".kaggle", ".kaggle-train",
    ".netrc", ".npmrc", ".pypirc", ".ssh", ".venv", "__pycache__", "access_token", "access_token.txt",
    "access_token_cache.json", "credentials.json", "id_ed25519", "id_rsa", "jupyter-url.txt",
    "kaggle.json", "node_modules",
}
_SECRET_CONTENT = re.compile(
    rb"\b(?:KGAT[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9_]{20,}|github_pat_[A-Za-z0-9_]{20,})\b"
    rb"|-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----"
    rb"|https://[A-Za-z0-9.-]*jupyter-proxy\.kaggle\.net/k/",
    re.I,
)
_CREDENTIAL_NAMES = ("access_token", "access_token.txt", "access_token_cache.json", "credentials.json", "kaggle.json")


class ProjectError(Exception):
    """The selected job files cannot be safely prepared."""


def local_only_path(relative: PurePosixPath | Path) -> bool:
    return any(
        part.casefold() in _LOCAL_NAMES or part.casefold() == ".env"
        or part.casefold().startswith(".env.")
        or part.casefold().endswith((".pem", ".p12", ".pfx", ".key"))
        for part in relative.parts
    )


def check_upload_content(data: bytes, label: str) -> None:
    if _SECRET_CONTENT.search(data) or any(
        (secret := os.environ.get(key)) and len(secret) >= 8 and secret.encode() in data
        for key in ("KAGGLE_API_TOKEN", "KAGGLE_KEY", "KAGGLE_JUPYTER_URL")
    ):
        raise ProjectError(f"{label} contains a recognized credential. Remove it before uploading.")


def local_credentials(workspace: Path, jupyter_url_file: Path | None = None) -> set[Path]:
    kaggle_directories = {Path.home() / ".kaggle"}
    if config := os.environ.get("KAGGLE_CONFIG_DIR"):
        kaggle_directories.add(workspace / Path(config).expanduser())
    xdg_config = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config").expanduser()
    kaggle_directories.add(workspace / xdg_config / "kaggle")
    local = {workspace / ".kaggle-train" / "jupyter-url.txt", *kaggle_directories}
    if jupyter_url_file is not None:
        local.add(workspace / jupyter_url_file)
    for name in ("KAGGLE_API_TOKEN", "KAGGLE_API_V1_TOKEN"):
        if value := os.environ.get(name):
            candidate = workspace / value
            try:
                if candidate.is_file():
                    local.add(candidate)
            except (OSError, ValueError):
                continue
    local.update(directory / name for directory in kaggle_directories for name in _CREDENTIAL_NAMES)
    return {path.resolve() for path in local}


def is_local_credential(filename: Path, credentials: set[Path]) -> bool:
    if any(filename.is_relative_to(path) for path in credentials):
        return True
    return filename.is_file() and filename.stat().st_nlink > 1 and any(
        path.is_file() and filename.samefile(path) for path in credentials
    )


def _relative_file(raw: str) -> PurePosixPath:
    path = PurePosixPath(raw.replace("\\", "/"))
    if path.anchor or not path.parts or any(
        part == ".." or part.endswith((" ", ".")) or _INVALID_COMPONENT.search(part)
        or _DEVICE.fullmatch(part.partition(".")[0].rstrip())
        for part in path.parts
    ):
        raise ProjectError("Use portable file paths relative to the configured workspace.")
    return path


def _read_file(workspace: Path, relative: PurePosixPath, credentials: set[Path], limit: int) -> bytes:
    try:
        filename = (workspace / relative).resolve()
        if not filename.is_relative_to(workspace):
            raise ProjectError(f"{relative} leaves the configured workspace.")
        if (
            local_only_path(relative) or local_only_path(filename.relative_to(workspace))
            or is_local_credential(filename, credentials)
        ):
            raise ProjectError(f"{relative} is local-only and cannot be uploaded.")
        if not filename.is_file():
            raise ProjectError(f"Job file does not exist or is not a regular file: {relative}")
        with filename.open("rb") as stream:
            data = stream.read(limit + 1)
    except (OSError, RuntimeError, ValueError) as error:
        raise ProjectError(f"Could not read job file {relative}. {error}") from error
    if len(data) > limit:
        raise ProjectError(
            "Job files exceed the inline upload limit. Move large assets to a private Kaggle dataset "
            "and attach it as a dataset source."
        )
    return data


def _notebook(data: bytes, filename: str) -> dict:
    try:
        notebook = json.loads(data)
    except (UnicodeError, ValueError) as error:
        raise ProjectError(f"{filename} is not valid Jupyter notebook JSON.") from error
    if (
        not isinstance(notebook, dict) or notebook.get("nbformat") != 4
        or not isinstance(notebook.get("nbformat_minor"), int)
        or not isinstance(cells := notebook.get("cells"), list)
        or not isinstance(metadata := notebook.get("metadata"), dict)
    ):
        raise ProjectError(f"{filename} must be a Jupyter notebook in nbformat 4.")
    for field, name in (("kernelspec", "language"), ("language_info", "name")):
        if (
            isinstance(info := metadata.get(field), dict) and isinstance(language := info.get(name), str)
            and language.casefold() != "python"
        ):
            raise ProjectError(f"{filename} declares {language!r}. Choose a Python notebook.")
    runnable = False
    for cell in cells:
        if not isinstance(cell, dict) or cell.get("cell_type") not in ("code", "markdown", "raw"):
            raise ProjectError(f"{filename} contains an invalid notebook cell.")
        source = cell.get("source")
        if not isinstance(source, str) and not (
            isinstance(source, list) and all(isinstance(line, str) for line in source)
        ):
            raise ProjectError(f"{filename} contains a cell without valid source.")
        if cell["cell_type"] == "code":
            runnable |= bool("".join(source).strip())
            cell["outputs"] = []
            cell["execution_count"] = None
    if not runnable:
        raise ProjectError(f"{filename} has no code to run.")
    metadata.pop("widgets", None)
    return notebook


def _archive(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with ZipFile(buffer, "w") as archive:
        for name, contents in sorted(files.items()):
            archive.writestr(ZipInfo(name), contents, compress_type=ZIP_DEFLATED)
    return base64.b64encode(buffer.getvalue())


def _setup_code(files: dict[str, bytes], entry: str, dependencies: tuple[str, ...]) -> str:
    code = ""
    if files:
        code += (
            "import base64 as _ka_base64, io as _ka_io, os as _ka_os, sys as _ka_sys\n"
            "from pathlib import Path as _ka_Path\n"
            "from tempfile import TemporaryDirectory as _ka_TemporaryDirectory\n"
            "from zipfile import ZipFile as _ka_ZipFile\n\n"
            "_ka_project = _ka_TemporaryDirectory(prefix='kaggle-agent-project-')\n"
            "_ka_root = _ka_Path(_ka_project.name)\n"
            f"with _ka_ZipFile(_ka_io.BytesIO(_ka_base64.b64decode({_archive(files)!r}))) as _ka_archive:\n"
            "    _ka_archive.extractall(_ka_root)\n"
            f"_ka_entry = _ka_root / {entry!r}\n"
            "_ka_entry.parent.mkdir(parents=True, exist_ok=True)\n"
            "_ka_os.chdir(_ka_entry.parent)\n"
            "_ka_sys.path[:0] = [str(_ka_entry.parent), str(_ka_root)]\n"
        )
    if dependencies:
        code += (
            "\nfrom importlib.util import find_spec as _ka_find_spec\n"
            "_ka_missing = []\n"
            f"for _ka_name in {dependencies!r}:\n"
            "    try:\n"
            "        if _ka_find_spec(_ka_name) is None:\n"
            "            _ka_missing.append(_ka_name)\n"
            "    except ModuleNotFoundError:\n"
            "        _ka_missing.append(_ka_name)\n"
            "if _ka_missing:\n"
            "    raise ModuleNotFoundError('Kaggle runtime is missing declared dependencies: '"
            " + ', '.join(_ka_missing))\n"
        )
    return code


@dataclass(frozen=True)
class PreparedSource:
    code: bytes
    is_notebook: bool
    entry: str
    project_files: tuple[str, ...]
    dependencies: tuple[str, ...]

    def describe(self) -> dict:
        return {
            "entry": self.entry, "type": "notebook" if self.is_notebook else "script",
            "project_files": list(self.project_files), "dependencies": list(self.dependencies),
            "upload_bytes": len(self.code),
        }


def prepare_source(
    workspace: Path, script: str, *, credential_file: Path | None = None,
    project_files: list[str] | None = None, dependencies: list[str] | None = None,
) -> PreparedSource:
    entry = _relative_file(script)
    is_notebook = entry.suffix.lower() == ".ipynb"
    if not is_notebook and entry.suffix.lower() != ".py":
        raise ProjectError("Choose a .py script or .ipynb notebook inside the workspace.")
    if len(project_files or ()) > MAX_PROJECT_FILES:
        raise ProjectError(f"Select up to {MAX_PROJECT_FILES} additional project files.")
    paths = [_relative_file(name) for name in project_files or ()]
    if len({path.as_posix().casefold() for path in [entry, *paths]}) != len(paths) + 1:
        raise ProjectError("Select each project file once. The entry point is already included.")
    imports = tuple(sorted(set(dependencies or ())))
    if len(imports) > 64 or any(len(name) > 150 or not _MODULE.fullmatch(name) for name in imports):
        raise ProjectError("Declare up to 64 Python import names, such as torch or PIL.Image.")
    credentials = local_credentials(workspace, credential_file)
    entry_name = entry.as_posix()
    budget = MAX_BUNDLE_BYTES if paths or (imports and not is_notebook) else MAX_SOURCE_BYTES
    code = _read_file(workspace, entry, credentials, budget)
    budget -= len(code)
    files = {}
    for relative in paths:
        data = _read_file(workspace, relative, credentials, budget)
        check_upload_content(data, relative.as_posix())
        files[relative.as_posix()] = data
        budget -= len(data)
    if is_notebook:
        notebook = _notebook(code, entry_name)
        if prelude := _setup_code(files, entry_name, imports):
            bootstrap = {
                "cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": prelude,
            }
            if notebook["nbformat_minor"] >= 5:
                taken = {cell.get("id") for cell in notebook["cells"] if isinstance(cell.get("id"), str)}
                bootstrap["id"] = next(
                    name for n in range(len(taken) + 1) if (name := f"kaggle-agent-{n}") not in taken
                )
            notebook["cells"].insert(0, bootstrap)
        code = json.dumps(notebook, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
        check_upload_content(code, entry_name)
    else:
        check_upload_content(code, entry_name)
        try:
            compile(code, entry_name, "exec")
        except (SyntaxError, ValueError) as error:
            raise ProjectError(f"Invalid Python entry point {entry_name}: {error}") from error
        if files or imports:
            files[entry_name] = code
            code = (
                _setup_code(files, entry_name, imports)
                + "import runpy as _ka_runpy\n"
                + "_ka_runpy.run_path(str(_ka_entry), run_name='__main__')\n"
            ).encode("utf-8")
    return PreparedSource(code, is_notebook, entry_name, tuple(sorted(files.keys() - {entry_name})), imports)

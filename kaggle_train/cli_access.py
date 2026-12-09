import argparse
import json
import re
from dataclasses import dataclass, replace
from pathlib import Path, PureWindowsPath

from mcp.server import MCPServer
from mcp.types import ToolAnnotations
from typing_extensions import TypedDict

from .mcp_support import call_tool
from .project import ProjectError, check_upload_content, is_local_credential, local_credentials, local_only_path
from .runner import KaggleCLI, TrainingError


class CLIResponse(TypedDict):
    command: list[str]
    output: str
    truncated: bool


_READ_COMMANDS = frozenset("""
competitions list
competitions files
competitions submissions
competitions submission
competitions team-submissions
competitions submission-limits
competitions episodes
competitions pages list
competitions hosts
competitions settings get
competitions solution status
competitions topics list
competitions topics show
competitions topic-messages
datasets list
datasets files
datasets status
datasets topics list
datasets topics show
kernels list
kernels files
kernels status
kernels logs
kernels topics list
kernels topics show
models list
models topics list
models topics show
models instances files
models instances list
models instances versions list
models instances versions files
forums list
forums topics list
forums topics show
benchmarks quota
benchmarks topics list
benchmarks topics show
benchmarks tasks list
benchmarks tasks status
benchmarks tasks log
benchmarks tasks models
quota
search
""".strip().splitlines())

_WRITE_COMMANDS = frozenset("""
competitions pages delete
competitions host-add
competitions launch
datasets delete
kernels delete
models delete
models instances delete
models instances versions delete
benchmarks tasks run
benchmarks tasks delete
benchmarks tasks publish
""".strip().splitlines())

_DEFAULT_LIST = frozenset("""
competitions pages
competitions topics
datasets topics
kernels topics
models topics
forums
forums topics
benchmarks topics
""".strip().splitlines())

_ALIASES = {
    "c": "competitions", "d": "datasets", "k": "kernels", "m": "models",
    "f": "forums", "b": "benchmarks", "files u": "files upload",
    "kernels update": "kernels push", "kernels get": "kernels pull",
    "models variations": "models instances", "models i": "models instances",
    "models v": "models instances", "models instances v": "models instances versions",
    "benchmarks t": "benchmarks tasks", "benchmarks tasks logs": "benchmarks tasks log",
}

_TERMINAL_ONLY = {
    "config", "config view", "config set", "config unset",
    "auth", "auth login", "auth print-access-token", "auth revoke",
    "benchmarks auth", "benchmarks init",
}
_OUTPUT_LIMIT = 24_000
_DOWNLOAD_DIR = Path(".kaggle-train", "downloads")
_KERNEL_METADATA = "kernel-metadata.json"
_DATASET_METADATA = ("dataset-metadata.json", "datapackage.json")
_MODEL_METADATA = "model-metadata.json"
_VARIATION_METADATA = "model-instance-metadata.json"


@dataclass(frozen=True)
class LocalPathRule:
    flags: tuple[str, str] = ("-p", "--path")
    default: Path | None = None
    mode: str = "input"
    # Single-letter switches that can appear in front of an attached path in a short option cluster.
    switches: str = "q"
    metadata: tuple[str, ...] = ()
    # A plain show/get is read-only, while providing these flags can write local files.
    read_unless: tuple[str, ...] = ()
    # Kaggle uses these IDs in output filenames. Other options in those commands remain opaque.
    reference_flags: tuple[str, ...] = ()
    other_value_flags: tuple[str, ...] = ()
    check_references: bool = False
    upload: bool = False


_LOCAL_RULES = {
    "competitions download": LocalPathRule(
        default=_DOWNLOAD_DIR, mode="download", switches="woq",
        reference_flags=("-c", "--competition"), other_value_flags=("-f", "--file"),
    ),
    "competitions submit": LocalPathRule(flags=("-f", "--file"), upload=True),
    "competitions leaderboard": LocalPathRule(
        default=_DOWNLOAD_DIR, mode="download", switches="sdvq",
        read_unless=("-d", "--download"), reference_flags=("-c", "--competition"),
        other_value_flags=("--format", "--page-size", "--page-token"),
    ),
    "competitions submission-download": LocalPathRule(default=_DOWNLOAD_DIR, mode="download", switches="oq"),
    "competitions replay": LocalPathRule(default=_DOWNLOAD_DIR, mode="download"),
    "competitions logs": LocalPathRule(default=_DOWNLOAD_DIR, mode="download"),
    "competitions pages create": LocalPathRule(flags=("-f", "--file"), upload=True),
    "competitions pages update": LocalPathRule(flags=("-f", "--file"), upload=True),
    "competitions data update": LocalPathRule(mode="upload-tree", upload=True),
    "competitions settings update": LocalPathRule(flags=("-f", "--from-file"), upload=True),
    "competitions solution create": LocalPathRule(upload=True),
    "competitions create": LocalPathRule(default=Path("."), metadata=("competition-metadata.json",), upload=True),
    "datasets download": LocalPathRule(
        default=_DOWNLOAD_DIR, mode="download", switches="woq",
        reference_flags=("-d", "--dataset"), other_value_flags=("-f", "--file"),
    ),
    "datasets create": LocalPathRule(
        default=Path("."), mode="upload-folder", switches="uqt", metadata=_DATASET_METADATA, upload=True,
    ),
    "datasets version": LocalPathRule(
        default=Path("."), mode="upload-folder", switches="qtd", metadata=_DATASET_METADATA, upload=True,
    ),
    "datasets init": LocalPathRule(default=Path("."), mode="metadata-output", metadata=_DATASET_METADATA),
    "datasets metadata": LocalPathRule(default=Path("."), mode="metadata-output", metadata=_DATASET_METADATA),
    "kernels init": LocalPathRule(default=Path("."), mode="metadata-output", metadata=(_KERNEL_METADATA,)),
    "kernels push": LocalPathRule(default=Path("."), metadata=(_KERNEL_METADATA,), upload=True),
    "kernels pull": LocalPathRule(
        default=_DOWNLOAD_DIR, mode="notebook-download", switches="wm",
        metadata=(_KERNEL_METADATA,), reference_flags=("-k", "--kernel"),
    ),
    "kernels output": LocalPathRule(
        default=_DOWNLOAD_DIR, mode="download", switches="woq",
        reference_flags=("-k", "--kernel"), other_value_flags=("--file-pattern", "--page-size", "--page-token"),
    ),
    "models get": LocalPathRule(
        mode="metadata-output", metadata=(_MODEL_METADATA,), read_unless=("-p", "--path"),
    ),
    "models init": LocalPathRule(default=Path("."), mode="metadata-output", metadata=(_MODEL_METADATA,)),
    "models create": LocalPathRule(default=Path("."), metadata=(_MODEL_METADATA,), upload=True),
    "models update": LocalPathRule(default=Path("."), metadata=(_MODEL_METADATA,), upload=True),
    "models instances get": LocalPathRule(
        mode="metadata-output", metadata=(_VARIATION_METADATA,), read_unless=("-p", "--path"),
    ),
    "models instances init": LocalPathRule(default=Path("."), mode="metadata-output", metadata=(_VARIATION_METADATA,)),
    "models instances create": LocalPathRule(
        default=Path("."), mode="upload-folder", metadata=(_VARIATION_METADATA,), upload=True,
    ),
    "models instances update": LocalPathRule(default=Path("."), metadata=(_VARIATION_METADATA,), upload=True),
    "models instances versions create": LocalPathRule(default=Path("."), mode="upload-folder", upload=True),
    "models instances versions download": LocalPathRule(
        default=_DOWNLOAD_DIR, mode="download", switches="fq", check_references=True,
    ),
    "benchmarks leaderboard": LocalPathRule(
        default=_DOWNLOAD_DIR, mode="download", switches="sdvq", read_unless=("-d", "--download"),
        other_value_flags=("--format", "--version"),
    ),
    "benchmarks tasks push": LocalPathRule(flags=("-f", "--file"), switches="v", upload=True),
    "benchmarks tasks download": LocalPathRule(flags=("-o", "--output"), default=_DOWNLOAD_DIR, mode="download", switches="sf"),
}

_POSITIONAL_PATH_COMMANDS = {"competitions init", "files upload"}
_COMMANDS = _READ_COMMANDS | _WRITE_COMMANDS | _LOCAL_RULES.keys() | _POSITIONAL_PATH_COMMANDS
_PREFIXES = {
    " ".join(command.split()[:length])
    for command in _COMMANDS | _TERMINAL_ONLY
    for length in range(1, len(command.split()) + 1)
}
_SILENT_ERRORS = {
    "kernels push": "Kernel push error:",
    "datasets create": "Dataset creation error:",
    "datasets version": "Dataset version creation error:",
    "models create": "Model creation error:",
    "models instances create": "Model instance creation error:",
    "models instances versions create": "Model instance version creation error:",
}


def _command_prefix(arguments: list[str]) -> tuple[str, list[str]]:
    command = ""
    for position, argument in enumerate(arguments):
        candidate = " ".join(filter(None, (command, argument)))
        next_command = _ALIASES.get(candidate, candidate)
        if not argument or " " in argument or next_command not in _PREFIXES:
            return command, arguments[position:]
        command = next_command
    return command, []


def _response(command: list[str], output: str) -> CLIResponse:
    return {
        "command": command,
        "output": output[:_OUTPUT_LIMIT],
        "truncated": len(output) > _OUTPUT_LIMIT,
    }


def _remove_auth_preamble(output: str, heading: str) -> str:
    if output.startswith("Authentication required to call the Kaggle API."):
        _, found, rest = output.partition("\n" + heading)
        if found:
            return heading + rest
    return output


def _help(workspace: Path, kaggle: KaggleCLI, command: list[str]) -> CLIResponse:
    prefix, rest = _command_prefix(command)
    if rest:
        raise TrainingError("Pass only Kaggle command words, such as ['datasets', 'download'].")
    words = prefix.split()
    output = kaggle.run(*words, "--help", timeout=15, cwd=workspace)
    return _response(words, _remove_auth_preamble(output, "usage: "))


class _WorkspaceFiles:
    def __init__(self, root: Path, credential_file: Path | None) -> None:
        self.root = root
        self.credentials = local_credentials(root, credential_file)

    def resolve(self, value: str | Path, *, base: Path | None = None) -> Path:
        raw = str(value)
        win_path = PureWindowsPath(raw)
        if not raw or ":" in raw[len(win_path.drive):] or raw.startswith(("\\\\", "//")):
            raise TrainingError(f"Use a local path inside the configured workspace: {raw!r}")
        path = ((base or self.root) / value).resolve()
        if not path.is_relative_to(self.root):
            raise TrainingError(f"Path leaves the configured workspace: {raw!r}")
        if is_local_credential(path, self.credentials):
            raise TrainingError("Kaggle credentials and the live session URL are local-only.")
        return path

    def check_upload(self, display: Path, path: Path) -> None:
        if local_only_path(display) or local_only_path(path.relative_to(self.root)):
            raise TrainingError("Use a dedicated upload folder or file without local credentials or state.")
        if path.is_file():
            with path.open("rb") as stream:
                check_upload_content(stream.read(64 * 1024), display.name)

    def check_tree(self, path: Path, *, recursive: bool, upload: bool) -> None:
        directories = [path]
        visited = set()
        while directories:
            target = directories.pop()
            if target in visited or not target.is_dir():
                continue
            visited.add(target)
            for entry in target.iterdir():
                if not recursive and entry.is_dir():
                    continue
                resolved = self.resolve(entry)
                if upload:
                    self.check_upload(entry.relative_to(self.root), resolved)
                if recursive and resolved.is_dir():
                    directories.append(resolved)

    def check_metadata(self, path: Path, rule: LocalPathRule) -> None:
        for name in rule.metadata:
            metadata = self.resolve(path / name)
            if not metadata.is_file() or rule.mode == "metadata-output":
                continue
            if rule.upload:
                self.check_upload(Path(name), metadata)
            if name != _KERNEL_METADATA and name not in _DATASET_METADATA:
                continue
            document = json.loads(metadata.read_text(encoding="utf-8"))
            if not isinstance(document, dict):
                raise TrainingError(f"Expected a JSON object in {metadata.name}.")
            if name == _KERNEL_METADATA and isinstance(document.get("code_file"), str):
                code_path = self.resolve(document["code_file"], base=path)
                if rule.upload:
                    self.check_upload(Path(document["code_file"]), code_path)
            if rule.mode == "notebook-download" and isinstance(document.get("id"), str):
                _check_reference(document["id"])
            if name in _DATASET_METADATA and isinstance(document.get("resources"), list):
                for resource in document["resources"]:
                    if isinstance(resource, dict) and isinstance(resource.get("path"), str):
                        resource_path = self.resolve(resource["path"], base=path)
                        if rule.upload:
                            self.check_upload(Path(resource["path"]), resource_path)

    def check_path(self, value: str | Path, rule: LocalPathRule) -> Path:
        path = self.resolve(value)
        if rule.upload:
            self.check_upload(Path(value), path)
        if rule.mode in ("upload-tree", "upload-folder", "download", "notebook-download"):
            self.check_tree(path, recursive=rule.mode != "upload-folder", upload=rule.upload)
        directory = path.parent if rule.mode == "notebook-download" and path.is_file() else path
        self.check_metadata(directory, rule)
        return path


def _split_short_options(arguments: list[str], switches: str) -> list[str]:
    """Disambiguate a cluster such as -qpDIR before inspecting any path flags."""
    tokens = []
    for token in arguments:
        if len(token) <= 2 or token.startswith("--") or token[0] != "-" or not token[1].isalpha():
            tokens.append(token)
            continue
        cluster = token[1:]
        while len(cluster) > 1 and cluster[0] in switches and cluster[1] != "=":
            tokens.append("-" + cluster[0])
            cluster = cluster[1:]
        tokens.append("-" + cluster[0] + ("=" + cluster[1:].removeprefix("=") if len(cluster) > 1 else ""))
    return tokens


def _check_reference(value: str) -> None:
    # Slugs can be qualified with owner, model variant or version segments.
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*(?:/[A-Za-z0-9_][A-Za-z0-9_.-]*)*/?", value):
        raise TrainingError(f"Use a Kaggle resource slug instead of a path or URL: {value!r}")


def _normalize_local_options(
    arguments: list[str], workspace: _WorkspaceFiles, rule: LocalPathRule,
) -> tuple[list[str], bool]:
    cutoff = arguments.index("--") if "--" in arguments else len(arguments)
    tokens = _split_short_options(arguments[:cutoff], rule.switches)
    result = []
    explicit_path = False
    references = []
    writes = not rule.read_unless
    guarded_flags = {
        flag for flag in (*rule.flags, *rule.read_unless, *rule.reference_flags) if flag.startswith("--")
    }
    if "w" in rule.switches:
        guarded_flags.add("--wp")
    if rule.mode == "upload-folder":
        guarded_flags.add("--dir-mode")
        for index, token in enumerate(tokens):
            option, equals, value = token.partition("=")
            if option in ("-r", "--dir-mode") and (
                value if equals else (tokens[index + 1] if index + 1 < len(tokens) else "")
            ) in ("zip", "tar"):
                rule = replace(rule, mode="upload-tree")
                break
    check_refs = rule.check_references or bool(rule.reference_flags or rule.other_value_flags)
    # Validate non-option tokens only on commands that interpolate resource identifiers into local filenames.
    if check_refs:
        references.extend(arguments[cutoff + 1:])
    options = iter(tokens)
    for token in options:
        option, equals, attached = token.partition("=")
        if option.startswith("--") and option not in guarded_flags and any(
            flag.startswith(option) for flag in guarded_flags
        ):
            raise TrainingError(f"Use the full Kaggle option instead of {option!r} on this command.")
        if option in rule.read_unless:
            writes = True
        if option in rule.flags:
            value = attached if equals else next(options, "")
            if not equals and value.startswith("-"):
                raise TrainingError(f"{option} requires a path. Use {option}=PATH for names beginning with '-'.")
            result.extend((rule.flags[1], str(workspace.check_path(value, rule))))
            explicit_path = True
        elif option in ("-w", "--wp") and "w" in rule.switches:
            workspace.check_path(Path("."), rule)
            result.append(token)
            explicit_path = True
        elif option in (*rule.reference_flags, *rule.other_value_flags):
            value = attached if equals else next(options, "")
            if option in rule.reference_flags:
                references.append(value)
            result.extend((token,) if equals else (token, value))
        else:
            if check_refs and not token.startswith("-"):
                references.append(token)
            result.append(token)
    for reference in references:
        _check_reference(reference)
    if writes and rule.default is not None and not explicit_path:
        default = rule.default
        if rule.mode == "notebook-download" and not references and (workspace.root / _KERNEL_METADATA).is_file():
            default = Path(".")
        destination = workspace.check_path(default, rule)
        result.extend((rule.flags[1], str(destination)))
    return result + arguments[cutoff:], writes


class _ArgumentParser(argparse.ArgumentParser):
    def error(self, message: str) -> None:
        raise TrainingError(message)


def _normalize_positional_paths(command: str, arguments: list[str], workspace: _WorkspaceFiles) -> list[str]:
    parser = _ArgumentParser(prog=f"kaggle {command}", add_help=False)
    if command == "competitions init":
        parser.add_argument("folder", nargs="?", default=".")
        options = parser.parse_args(arguments)
        rule = LocalPathRule(mode="metadata-output", metadata=("competition-metadata.json",))
        return [str(workspace.check_path(options.folder, rule))]

    parser.add_argument("paths", nargs="+")
    parser.add_argument("-i", "--inbox-path")
    parser.add_argument("--no-resume", action="store_true")
    parser.add_argument("--no-compress", action="store_true")
    options = parser.parse_args(arguments)
    result = []
    if options.inbox_path is not None:
        result.append(f"--inbox-path={options.inbox_path}")
    if options.no_resume:
        result.append("--no-resume")
    if options.no_compress:
        result.append("--no-compress")
    rule = LocalPathRule(mode="upload-tree", upload=True)
    return result + [str(workspace.check_path(path, rule)) for path in options.paths]


def execute_cli(
    workspace: Path,
    kaggle: KaggleCLI,
    arguments: list[str],
    *,
    timeout_seconds: int = 120,
    read_only: bool = False,
    credential_file: Path | None = None,
) -> CLIResponse:
    """Execute supported, tokenized official Kaggle CLI arguments inside the workspace."""
    if not 1 <= timeout_seconds <= 600:
        raise TrainingError("Kaggle CLI timeout must be between 1 and 600 seconds.")
    workspace = workspace.expanduser().resolve()
    if arguments in (["--version"], ["-v"]):
        output = kaggle.run("--version", timeout=15, cwd=workspace)
        return _response([], _remove_auth_preamble(output, "Kaggle CLI "))
    command, tail = _command_prefix(arguments)
    if tail in (["--help"], ["-h"]):
        return _help(workspace, kaggle, command.split())
    if command in _TERMINAL_ONLY:
        raise TrainingError(f"Use the native Kaggle CLI in your terminal for {command!r}.")
    if command in _DEFAULT_LIST:
        # Resolve shorthand to a leaf so forwarded arguments cannot introduce a new subcommand.
        command += " list"
    if command not in _COMMANDS:
        raise TrainingError("Use kaggle_cli_help to find a supported Kaggle command.")
    try:
        paths = _WorkspaceFiles(workspace, credential_file)
        writes = command not in _READ_COMMANDS
        if command in _LOCAL_RULES:
            tail, writes = _normalize_local_options(tail, paths, _LOCAL_RULES[command])
        if read_only and writes:
            raise TrainingError("Use kaggle_cli_run for Kaggle changes or downloads.")
        if command in _POSITIONAL_PATH_COMMANDS:
            tail = _normalize_positional_paths(command, tail, paths)
    except (OSError, RuntimeError, ValueError, ProjectError) as error:
        raise TrainingError(f"Could not prepare the Kaggle command. {error}") from error

    words = command.split()
    output = kaggle.run(*words, *tail, timeout=timeout_seconds, cwd=workspace)
    if command in _SILENT_ERRORS and any(
        line.startswith(_SILENT_ERRORS[command]) for line in output.splitlines()
    ):
        raise TrainingError(output[-3000:])
    return _response(words, output)


def register_cli_tools(
    mcp: MCPServer, workspace: Path, kaggle: KaggleCLI, *, credential_file: Path | None = None,
) -> None:
    @mcp.tool(annotations=ToolAnnotations(read_only_hint=True, open_world_hint=False))
    async def kaggle_cli_help(command: list[str] | None = None) -> CLIResponse:
        """Get the installed official Kaggle CLI help. Pass command words such as ['datasets', 'download']."""
        return await call_tool(_help, workspace, kaggle, command or [])

    @mcp.tool(annotations=ToolAnnotations(read_only_hint=True, open_world_hint=True))
    async def kaggle_cli_read(arguments: list[str], timeout_seconds: int = 60) -> CLIResponse:
        """Run a read-only Kaggle command, such as ['kernels', 'list', '--mine'].

        Pass separate command words and flags without a leading 'kaggle'. Call kaggle_cli_help
        for exact options. Supports search, quota, competitions, datasets, kernels, models,
        forums and benchmarks. Use Kaggle's native login flow in your terminal first.
        """
        return await call_tool(
            execute_cli, workspace, kaggle, arguments,
            timeout_seconds=timeout_seconds, read_only=True, credential_file=credential_file,
        )

    @mcp.tool(annotations=ToolAnnotations(
        read_only_hint=False, destructive_hint=True, idempotent_hint=False, open_world_hint=True,
    ))
    async def kaggle_cli_run(arguments: list[str], timeout_seconds: int = 120) -> CLIResponse:
        """Run official Kaggle uploads, downloads and mutations using separate argument tokens.

        Use the configured workspace for local files. Dataset and model publication, competition
        submissions, and deletions have the same effects as the native CLI. Discover flags with
        kaggle_cli_help. The host supplies any needed approval for the operation.
        """
        return await call_tool(
            execute_cli, workspace, kaggle, arguments,
            timeout_seconds=timeout_seconds, credential_file=credential_file,
        )

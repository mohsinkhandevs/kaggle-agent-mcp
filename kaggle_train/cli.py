import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .cli_access import execute_cli
from .preflight import check_resources
from .runner import TrainingError, TrainingRuns


def _job_arguments(command: argparse.ArgumentParser) -> None:
    command.add_argument("script", help="Workspace-relative path to a Python script or .ipynb notebook.")
    command.add_argument("--owner", required=True, help="Your Kaggle username slug.")
    command.add_argument("--accelerator", choices=("cpu", "gpu", "tpu"), default="gpu")
    command.add_argument("--machine-shape", help="Override the Kaggle accelerator ID for GPU or TPU.")
    command.add_argument("--artifact", action="append", dest="artifacts", help="Expected file in /kaggle/working.")
    command.add_argument("--dataset", action="append", dest="datasets", help="An existing Kaggle dataset.")
    command.add_argument("--competition", action="append", dest="competitions", help="Competition slug.")
    command.add_argument("--kernel-source", action="append", dest="kernel_sources", help="Notebook output source.")
    command.add_argument("--model-source", action="append", dest="model_sources", help="Kaggle model version.")
    command.add_argument("--internet", action="store_true", help="Enable internet in the remote run.")
    command.add_argument("--max-runtime-seconds", type=int, help="Optional Kaggle execution time limit.")
    command.add_argument("--project-file", action="append", dest="project_files", help="Explicit extra file to upload.")
    command.add_argument("--dependency", action="append", dest="dependencies", help="Python import to check on Kaggle.")


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="kaggle-train",
        description="Use Kaggle resources and submit or recover batch jobs.",
    )
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument(
        "--workspace", type=Path, default=Path.cwd(),
        help="Project directory containing scripts and local run records (default: current directory).",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    submit = commands.add_parser("submit", help="Submit a private Kaggle script or notebook batch job.")
    _job_arguments(submit)
    submit.add_argument("--request-id", help="Stable submission key. Use a new key for an intentional repeat.")
    _job_arguments(commands.add_parser("preflight", help="Validate files, quota and attachment references."))
    track = commands.add_parser("track", help="Record an existing Kaggle run for checks and downloads.")
    track.add_argument("kaggle_ref", help="Exact Kaggle run in owner/notebook-slug/version format.")
    track.add_argument("--artifact", action="append", dest="artifacts", help="Expected output filename.")
    commands.add_parser("list", help="List locally recorded runs, most recent first.")
    status = commands.add_parser("status", help="Check the Kaggle status of a recorded run.")
    status.add_argument("run_id")
    status.add_argument("--wait-seconds", type=int, default=0, help="Poll for this long, up to 30 seconds.")
    commands.add_parser("logs", help="Get the most recent portion of the Kaggle run log.").add_argument("run_id")
    download = commands.add_parser("download", help="Retrieve selected files from a completed Kaggle run.")
    download.add_argument("run_id")
    download.add_argument("--artifact", action="append", dest="artifacts", help="Select an output file.")
    download.add_argument("--timeout-seconds", type=int, default=600, help="Local download timeout.")
    native = commands.add_parser(
        "kaggle", add_help=False, help="Run a supported Kaggle CLI command in the workspace.",
    )
    native.add_argument("-h", "--help", action="store_true", help="Show the installed Kaggle CLI help.")
    native.add_argument("-v", "--version", action="store_true", help="Show the installed Kaggle CLI version.")
    native.add_argument("arguments", nargs=argparse.REMAINDER, help="Kaggle CLI arguments.")

    options = parser.parse_args()
    try:
        runs = TrainingRuns(options.workspace)
        if options.command in ("preflight", "submit"):
            job = vars(options).copy()
            del job["workspace"], job["command"]
            if options.command == "submit":
                result = runs.submit(**job)
            else:
                result = check_resources(runs.kaggle, runs.workspace, runs.preflight(**job))
        elif options.command == "track":
            result = runs.track(options.kaggle_ref, options.artifacts)
        elif options.command == "list":
            result = runs.list_runs()
        elif options.command == "kaggle":
            arguments = options.arguments
            if arguments[:1] == ["--"]:
                arguments = arguments[1:]
            if options.version:
                arguments = ["--version"]
            elif options.help or not arguments:
                arguments = ["--help"]
            result = execute_cli(runs.workspace, runs.kaggle, arguments)
        elif options.command == "status":
            result = runs.status(options.run_id, wait_seconds=options.wait_seconds)
        elif options.command == "download":
            result = runs.download(options.run_id, artifacts=options.artifacts, timeout_seconds=options.timeout_seconds)
        else:
            result = runs.logs(options.run_id)
    except (TrainingError, OSError) as error:
        print(str(error), file=sys.stderr)
        return 1

    print(json.dumps(result, indent=2))
    if options.command == "submit":
        return int(result["submission"] != "submitted")
    return int(options.command == "preflight" and result["status"] == "blocked")


if __name__ == "__main__":
    raise SystemExit(main())

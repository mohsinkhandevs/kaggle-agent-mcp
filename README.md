# Kaggle Agent MCP

Run private Kaggle batch jobs from a coding agent, recover them after a restart, and download outputs from the exact notebook version. Kaggle Agent MCP runs locally over stdio and uses the official Kaggle CLI with your existing Kaggle credentials.

| Workflow | What you can do |
| --- | --- |
| **Batch jobs** | Preflight Python scripts and notebooks, submit to Kaggle CPU, GPU, or TPU, inspect logs, and retrieve weights, metrics, checkpoints, or videos. |
| **Kaggle resources** | Check quota and use supported CLI commands for notebooks, datasets, models, competitions, and benchmarks. |
| **Live notebooks** | Connect to a running Kaggle Jupyter session, execute cells in its kernel, and transfer small files. |

Private visibility and disabled remote internet are the defaults for batch jobs. Accelerator availability and access to gated inputs depend on your Kaggle account. See the [capability and verification matrix](docs/capabilities.md).

## Quick start

### Let your agent set it up

Paste this into Codex or another local coding agent that can install software and configure MCP servers.

> Set up Kaggle Agent MCP from `https://github.com/mohsinkhandevs/kaggle-agent-mcp`. Follow its README to install it in a virtual environment and register `kaggle_training` with a local job workspace. Reuse my Kaggle login or run `kaggle auth login` and wait for me to approve it in the browser. Verify setup by reading Kaggle quota through the MCP without submitting a job.

Approve the Kaggle sign-in in your browser if prompted. If your agent needs a new chat to load the server, open one and ask it to check Kaggle quota.

### Install manually

You need Python 3.11 or later, a Kaggle account, and a local checkout of this repository. Run these commands from the checkout.

#### Windows PowerShell

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install .
.\.venv\Scripts\kaggle.exe kernels list --mine --page-size 5
~~~

#### macOS or Linux

~~~bash
python3 -m venv .venv
.venv/bin/python -m pip install .
.venv/bin/kaggle kernels list --mine --page-size 5
~~~

If Kaggle requests sign-in, run `kaggle auth login` with the same virtual environment's Kaggle executable. The CLI opens the browser for first-time authorization and manages its credential storage. Use your Kaggle profile username as `owner` when submitting. [Kaggle authentication](https://github.com/Kaggle/kaggle-cli/blob/main/docs/README.md#authentication)

## Connect Codex or another MCP client

Add the following entry to Codex's `config.toml`. Replace both paths with absolute paths on your machine. The workspace contains the scripts you submit and the outputs you download. Point it at your checkout for the bundled examples, or at a dedicated project workspace for routine use.

~~~toml
[mcp_servers.kaggle_training]
command = 'C:\path\to\kaggle-agent-mcp\.venv\Scripts\kaggle-train-mcp.exe'
args = ['--workspace', 'C:\path\to\job-workspace']
tool_timeout_sec = 660
~~~

On macOS or Linux, the launcher is `/path/to/kaggle-agent-mcp/.venv/bin/kaggle-train-mcp`. Other MCP clients can launch the same executable with `--workspace` over stdio. Open a new Codex chat and ask the agent to call `kaggle_cli_read` with `["quota"]`. If it still shows an old tool list after an update, quit and reopen Codex. [Codex MCP configuration](https://developers.openai.com/codex/mcp)

<details>
<summary>Optional tool-specific Codex approvals</summary>

If you want Codex to approve the recurring batch submit and download calls, add these entries to your existing configuration. These settings apply to the two MCP tools. Use the job workspace as the Codex project when you also need to edit files there.

~~~toml
[mcp_servers.kaggle_training.tools.kaggle_submit_job]
approval_mode = "approve"

[mcp_servers.kaggle_training.tools.kaggle_download_artifacts]
approval_mode = "approve"
~~~

</details>

## Run your first job

With the checkout as the configured workspace, ask your coding agent to run the bundled CPU example.

> Use `kaggle_training` to preflight and run `examples/train.py` privately on Kaggle CPU. Download `model.pt` and `metrics.json`, verify that the weights load, and give me the Kaggle version and local paths.

Other examples you can paste into your agent:

- **Train on GPU** — “Check Kaggle GPU quota, preflight `train.py`, submit it as a private job, then download the weights and metrics and verify them with a small inference test.”
- **Render video** — “Run `examples/render_video.py` privately on Kaggle CPU. Download `video.mp4` and decode it to check playback.”
- **Recover a run** — “Recover `RUN_ID`, check its recorded Kaggle version and logs, then fetch `checkpoints/best.pt` and `metrics.json` when it completes.”

### Batch tools

| Tool | Use |
| --- | --- |
| `kaggle_preflight_job` | Validate selected files and settings, and check quota and attachment access through read-only calls. |
| `kaggle_submit_job` | Start a private job and save its local run ID and Kaggle notebook version. Keep the same `request_id` if you retry an interrupted submission. |
| `kaggle_list_runs` / `kaggle_track_run` | Recover saved run IDs, or track an existing `OWNER/NOTEBOOK/VERSION`. |
| `kaggle_run_status` / `kaggle_run_logs` | Check the recorded version and diagnose failures. Status can poll for up to 30 seconds per call. |
| `kaggle_download_artifacts` | Retrieve selected files from the completed version. The receipt records the notebook version, sizes, and SHA-256 hashes. |

If submission returns `submission_unknown`, check the saved run's status. Identical default submissions reuse the recorded run. Use a new `request_id` for an intentional repeat once the earlier submission is resolved. Keep the workspace's `.kaggle-train/` directory to recover runs after a restart.

### Files, outputs, and compute limits

- **Entry point** — Submit a workspace-relative Python script or Python nbformat 4 notebook. A standalone entry point can be up to 16 MiB. For a small multi-file project, list up to 128 additional `project_files` within 4 MiB total, including the entry point. Bundled jobs run from the entry point's directory. Declare required Python import names in `dependencies` to check them on Kaggle before the entry point runs. A script wrapped for dependency checks uses the 4 MiB bundle limit.
- **Inputs** — Attach existing resources with `datasets`, `competitions`, `kernel_sources`, or `model_sources`. Large assets can go in a separate private Kaggle dataset. Stage only the intended files and read mounted inputs under `/kaggle/input`. Keep local credentials outside uploads. [Kaggle dataset commands](https://github.com/Kaggle/kaggle-cli/blob/main/docs/datasets.md)
- **Outputs** — Write to absolute paths under `/kaggle/working` and list the files you want in `artifacts`. Nested paths such as `checkpoints/best.pt` are supported. The defaults are `model.pt` and `metrics.json`. Load trusted model weights into the intended architecture for a small inference check. For video, use a full decode such as `ffmpeg -v error -xerror -i video.mp4 -f null -`.
- **Compute** — Set `accelerator` and a bounded `max_runtime_seconds`. Check quota before using GPU or TPU. If a run hits a provider limit, inspect its status and logs. Reduce VRAM use with smaller batches or compatible precision. Split long runs into bounded stages that save checkpoints. Reduce intermediates if storage fills up. Use a smaller Kaggle workload or wait for the quota reset when needed. [Kaggle accelerator options](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md#kaggle-kernels-push)

### Run from the terminal

The examples below assume `kaggle-train` is on your virtual environment's PATH. On Windows you can invoke `.\.venv\Scripts\kaggle-train.exe` directly. On macOS or Linux, use `.venv/bin/kaggle-train`. Replace `YOUR_USERNAME` and `RUN_ID` with your values.

~~~text
kaggle-train --workspace . preflight examples/train.py --owner YOUR_USERNAME --accelerator cpu --max-runtime-seconds 600
kaggle-train --workspace . submit examples/train.py --owner YOUR_USERNAME --accelerator cpu --max-runtime-seconds 600
kaggle-train --workspace . status RUN_ID --wait-seconds 30
kaggle-train --workspace . logs RUN_ID
kaggle-train --workspace . download RUN_ID
~~~

The terminal also supports `track OWNER/NOTEBOOK/VERSION` to recover a job submitted elsewhere, and `download RUN_ID --timeout-seconds SECONDS` for transfers that need more time than your MCP client allows.

## Browse and manage Kaggle resources

Use `kaggle_cli_help` to check the installed command syntax, `kaggle_cli_read` for queries, and `kaggle_cli_run` for downloads and mutations. Pass words and flags as separate tokens.

| Tool | Example argument |
| --- | --- |
| `kaggle_cli_help` | `command: ["datasets", "download"]` |
| `kaggle_cli_read` | `arguments: ["kernels", "list", "--mine"]` |
| `kaggle_cli_read` | `arguments: ["quota"]` |
| `kaggle_cli_run` | `arguments: ["datasets", "download", "OWNER/DATASET", "-p", "data"]` |

File operations are scoped to the configured workspace. Supported downloads with a default destination go under `.kaggle-train/downloads/`. Kaggle may require a browser step for competition rules, gated licenses, or account verification. Run authentication and credential setup through the native CLI. [Kaggle CLI reference](https://github.com/Kaggle/kaggle-cli/tree/main/docs)

## Connect to a live notebook

1. Open the notebook on Kaggle, choose an accelerator, and start a session. Run one cell to start the kernel.
2. Open **Run → Kaggle Jupyter Server → Manually Connect** and copy the **VS Code Compatible URL**.
3. Save it as a single line in a private local file. Use `--jupyter-url-file` followed by its absolute path in the MCP launch arguments, or store it at `.kaggle-train/jupyter-url.txt` in the workspace. Treat the URL like a password.
4. Use `kaggle_live_kernels` to find the kernel and `kaggle_live_execute` to run cells. Variables persist in the same kernel. You can list, upload, and download files up to 2 MiB per transfer and interrupt a running cell.

When a session expires, start a new session and replace its URL. The live client has passed state, reconnect, and transfer checks against a local Jupyter server. A hosted Kaggle live test requires an active URL. Batch jobs use the Kaggle CLI independently. [Kaggle external editor instructions](https://www.kaggle.com/docs/notebooks)

## Update or roll back

Install the desired revision with the same virtual environment and keep the registration pointed at the original launcher and job workspace. On Windows, quit Codex before replacing the launcher. Keep the previous wheel if you want an offline rollback.

~~~text
python -m pip wheel --no-deps --wheel-dir dist .
python -m pip install .
python -m pip check
kaggle-train-mcp --version
~~~

Run these commands using the virtual environment from the checkout of the desired revision. To restore a saved wheel with the same dependencies, run `python -m pip install --no-index --no-deps --force-reinstall PATH_TO_WHEEL`. Open a fresh Codex chat and verify quota and saved runs.

## Contributing

Create a branch and open a pull request into `main`. Run the tests in the installed environment before requesting review. GitHub Actions tests Windows and Linux with Python 3.11 and 3.12.

~~~text
python -m unittest discover -s tests -v
~~~

The default tests use local fixtures. To run the optional real Jupyter integration test, set `KAGGLE_TEST_JUPYTER_PYTHON` to a Python executable with `jupyter_server` and `ipykernel` installed.

## License

[MIT](LICENSE)

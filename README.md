# MCP-Universe

This repository is now focused on one job:

- run the remote RL environment
- expose a session-scoped MCP tool plane
- target AMD GPUs through ROCm

It is no longer the original all-in-one benchmark, dashboard, evaluator, or trainer repository.

## Kept Runtime Surface

The remaining runtime path is intentionally small:

- `setup_rl_env.sh`
- `mcpuniverse/mcp/gateway.py`
- `mcpuniverse/mcp/servers/repo_tools/`
- `mcpuniverse/mcp/servers/rocm_tools/`
- `mcpuniverse/mcp/servers/google_search/`
- `mcpuniverse/mcp/servers/python_code_sandbox/`
- minimal shared utilities under `mcpuniverse/common/`
- minimal MCP client/config code under `mcpuniverse/mcp/`

## Included MCP Servers

The configured MCP servers are:

- `repo-tools`
- `rocm-tools`
- `google-search`
- `python-code-sandbox`

`repo-tools` and `rocm-tools` are the remote RL env core. They share the same session workspace root and can operate on the same `session_id` from separate server processes.

## MCP Function Reference

### `repo-tools`

- `create_session`
  Creates a session-scoped workspace plus execution budgets for tool calls, wallclock time, and per-tool timeout.
- `release_session`
  Marks a session as released so it can no longer execute tools and becomes eligible for TTL cleanup.
- `workspace_init_from_local_path`
  Copies, hardlinks, or read-only symlinks a local host repo or file into the session workspace.
- `workspace_read_file`
  Reads a text file from the session workspace with optional line slicing and sha256 metadata.
- `workspace_write_file`
  Overwrites or appends to a workspace file, with optional optimistic hash checking via `expected_sha256_before`.
- `command_run`
  Runs an arbitrary command inside the workspace with optional `working_dir`, extra environment variables, timeout, and tracked artifact paths.
- `artifact_read_text`
  Reads log files or other text artifacts from the workspace using `head`, `tail`, or bounded full reads.
- `artifact_read_json`
  Reads a JSON artifact and can return either the whole object or a JSON-pointer-selected subvalue.
- `python_env_prepare`
  Creates or reuses a session-local virtualenv and installs editable packages, requirements files, and direct packages into it.
- `native_build_run`
  Runs configure/build/install command sequences for native extensions or CMake/Ninja workflows and records artifacts plus a session-local cache marker.

### `rocm-tools`

- `create_session`
  Creates a session-scoped workspace plus execution budgets for ROCm tool usage.
- `release_session`
  Marks a ROCm session as released so it can no longer execute tools.
- `rocminfo_query`
  Runs `rocminfo` and optionally filters lines by case-insensitive substrings.
- `rocm_agent_enumerator_query`
  Runs `rocm_agent_enumerator` and extracts visible agents plus detected GPU architectures.
- `amd_smi_query`
  Runs safe read-only `amd-smi` presets for version, inventory, metrics, process state, or topology.
- `rocm_smi_query`
  Runs safe read-only `rocm-smi` presets for overview, product info, topology, or metrics JSON.
- `hipconfig_query`
  Runs `hipconfig` in `full`, `version`, or `path` mode.
- `hipcc_compile`
  Compiles HIP sources inside the session workspace and returns structured artifact metadata for the produced binary.
- `task_phase_run`
  Reads a task `config.yaml` and executes its `compile`, `correctness`, or `performance` command in a session-scoped working directory.
- `rocprofv3_profile`
  Wraps an arbitrary workload command with `rocprofv3`, stores artifacts in the session workspace, and returns structured command results.
- `rocprof_compute_analyze`
  Runs `rocprof-compute profile` followed by `rocprof-compute analyze`, keeping all outputs under the session workspace.
- `benchmark_compare`
  Compares current versus baseline benchmark metrics, extracts a numeric metric via JSON pointer, and returns ratio, delta, speedup, and stability metadata.

### `Magpie`
- A lightweight, general-purpose framework for evaluating GPU kernel correctness and performance.


### `google-search`

- `search`
  Executes a Google web search through SerpAPI and returns formatted top results.

### `python-code-sandbox`

- `execute_python_code`
  Sends Python code to an isolated sandbox backend and returns the execution payload, stdout, stderr, and exit code information.

## Shared Session Model

`repo-tools` and `rocm-tools` both use the same session workspace layout and budget model:

- one session per trajectory or task attempt
- one workspace root per session
- persistent `session.json` metadata on disk
- process-independent session recovery from the shared workspace root

This means you can:

- create a session with `repo-tools`
- materialize and modify a repo inside that session
- run tests or builds with `repo-tools`
- compare benchmark outputs or run ROCm profilers with `rocm-tools`

## AMD / ROCm Setup

This repository assumes:

- Linux
- AMD GPU
- ROCm installed
- Python virtual environment at `.venv`

Create the environment with:

```bash
make setup
```

This target:

- detects the local ROCm installation
- creates `.venv`
- installs ROCm PyTorch
- installs the reduced Python dependency set

If you also need `rocprof-compute` Python-side dependencies:

```bash
make setup-rocprof-compute
```

## Run The Gateway

Start the remote MCP gateway with:

```bash
./setup_rl_env.sh
```

By default this:

- activates `.venv`
- exports `MCPUNIVERSE_PYTHON=.venv/bin/python3`
- exports `PYTORCH_ROCM_ARCH=gfx942` if unset
- launches the MCP gateway in SSE mode
- exposes the configured MCP servers from `mcpuniverse/mcp/configs/server_list.json`
- listens on port `8001`

## Environment Variables

See [.env.example](./.env.example) for the current environment surface.

Most important variables are:

- `MCP_GATEWAY_ADDRESS`
- `MCPUNIVERSE_PYTHON`
- `PYTORCH_ROCM_ARCH`
- `MCPUNIVERSE_SESSION_BASE_DIR`
- `MCPUNIVERSE_SESSION_TTL_S`
- `MCPUNIVERSE_SESSION_CLEANUP_INTERVAL_S`

Optional server-specific variables are:

- `SERP_API_KEY` for `google-search`
- `SANDBOX_ADDRESS` for `python-code-sandbox`
- `SANDBOX_HOST_PORT` for `python-code-sandbox`

Backward-compatible `ROCM_TOOLS_*` session environment variables are still respected.

## Smoke Check

Run a basic syntax smoke check with:

```bash
make smoke
```

You can also verify the core entrypoints directly:

```bash
source .venv/bin/activate
python -m mcpuniverse.mcp.gateway --help
python -m mcpuniverse.mcp.servers.repo_tools --help
python -m mcpuniverse.mcp.servers.rocm_tools --help
```

## Targeted Tests

The currently maintained MCP unit tests can be run with:

```bash
source .venv/bin/activate
pytest -q \
  tests/mcp/servers/repo_tools \
  tests/mcp/servers/rocm_tools \
  tests/mcp/servers/google/test_google_search.py \
  tests/mcp/servers/python_code_sandbox/test_python_code_sandbox.py
```

## Notes

- Trainer-side logic is intentionally not included here anymore.
- Reward-plane and VERL-side integration are tracked in `log/rocm_verl_remote_tool_plane_plan.md`, but they are not implemented in this trimmed repository.
- If you add new tool-plane functionality, keep the split clear:
  `repo-tools` for repo/workspace/build execution, `rocm-tools` for ROCm-specific execution and performance analysis.

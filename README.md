# MCP-Universe

This repository has been trimmed down to a single purpose:

- run the remote RL environment
- expose the ROCm MCP tool plane
- target AMD GPUs through ROCm

It is no longer intended to be the original all-in-one benchmarking, agent, dashboard, or trainer repository.

## Kept Runtime Surface

The remaining runtime path is intentionally small:

- `setup_rl_env.sh`
- `mcpuniverse/mcp/gateway.py`
- `mcpuniverse/mcp/servers/rocm_tools/`
- minimal shared utilities under `mcpuniverse/common/`
- minimal MCP client/config code under `mcpuniverse/mcp/`

The only configured MCP server is:

- `rocm-tools`

## What `rocm-tools` Provides

The remote tool plane is designed for AMD ROCm environments and currently supports:

- session creation and release
- session-scoped workspaces
- budget enforcement
- `rocminfo`
- `hipconfig`
- `hipcc`
- `rocm_agent_enumerator`
- `amd-smi`
- `rocm-smi`
- task phase execution from `config.yaml`
- `rocprofv3`
- `rocprof-compute`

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

## Run The RL Env Gateway

Start the remote gateway with:

```bash
./setup_rl_env.sh
```

By default this:

- activates `.venv`
- exports `MCPUNIVERSE_PYTHON=.venv/bin/python3`
- exports `PYTORCH_ROCM_ARCH=gfx942` if unset
- launches the MCP gateway in SSE mode
- exposes only `rocm-tools`
- listens on port `8001`

## Minimal Environment Variables

See [.env.example](./.env.example) for the reduced environment surface.

Most useful variables are:

- `MCP_GATEWAY_ADDRESS`
- `MCPUNIVERSE_PYTHON`
- `PYTORCH_ROCM_ARCH`
- `ROCM_TOOLS_BASE_DIR`
- `ROCM_TOOLS_SESSION_TTL_S`
- `ROCM_TOOLS_CLEANUP_INTERVAL_S`

## Smoke Check

Run a basic syntax smoke check with:

```bash
make smoke
```

You can also verify the entrypoints directly:

```bash
source .venv/bin/activate
python -m mcpuniverse.mcp.gateway --help
python -m mcpuniverse.mcp.servers.rocm_tools --help
```

## Notes

- Trainer-side logic is intentionally not included here anymore.
- Benchmark, dashboard, evaluator, general-agent, and non-ROCm MCP server code has been removed.
- If you need a feature that used to live in the broader repository shape, add it back only if it is part of the remote RL Env responsibility boundary.

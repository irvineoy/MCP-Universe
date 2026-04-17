"""FastMCP wrapper for the ROCm tools server."""

from __future__ import annotations

import click
from mcp.server.fastmcp import FastMCP

from mcpuniverse.common.logger import get_logger

from .workspace_manager import (
    DEFAULT_MAX_TOOL_CALLS,
    DEFAULT_MAX_WALLCLOCK_S,
    DEFAULT_PER_TOOL_TIMEOUT_S,
    ROCmToolService,
    SessionWorkspaceManager,
)


def build_server(
    port: int,
    workspace_manager: SessionWorkspaceManager | None = None,
    service: ROCmToolService | None = None,
) -> FastMCP:
    """Build the FastMCP server for ROCm tools."""
    workspace_manager = workspace_manager or SessionWorkspaceManager()
    service = service or ROCmToolService(workspace_manager)

    mcp = FastMCP("rocm-tools", port=port)
    setattr(mcp, "_rocm_tools_workspace_manager", workspace_manager)
    setattr(mcp, "_rocm_tool_service", service)

    @mcp.tool()
    async def create_session(
        max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
        max_wallclock_s: int = DEFAULT_MAX_WALLCLOCK_S,
        per_tool_timeout_s: int = DEFAULT_PER_TOOL_TIMEOUT_S,
    ) -> dict:
        """
        Create a session-scoped ROCm workspace with an execution budget.

        Args:
            max_tool_calls: Maximum number of tool calls allowed in this session.
            max_wallclock_s: Maximum session lifetime in seconds.
            per_tool_timeout_s: Maximum runtime allowed for each tool call.
        """
        return await service.create_session(
            max_tool_calls=max_tool_calls,
            max_wallclock_s=max_wallclock_s,
            per_tool_timeout_s=per_tool_timeout_s,
        )

    @mcp.tool()
    async def release_session(session_id: str) -> dict:
        """
        Release a session so it can no longer execute tools.

        Args:
            session_id: Session identifier returned by create_session.
        """
        return await service.release_session(session_id=session_id)

    @mcp.tool()
    async def rocminfo_query(
        session_id: str,
        grep_keys: list[str] | None = None,
        timeout_sec: int | None = None,
    ) -> dict:
        """
        Query ROCm runtime and GPU information using rocminfo.

        Args:
            session_id: Session identifier returned by create_session.
            grep_keys: Optional list of case-insensitive substrings used to filter relevant lines.
            timeout_sec: Optional timeout for this call. Must not exceed the session budget.
        """
        return await service.rocminfo_query(
            session_id=session_id,
            grep_keys=grep_keys,
            timeout_sec=timeout_sec,
        )

    @mcp.tool()
    async def hipconfig_query(
        session_id: str,
        mode: str = "full",
        timeout_sec: int | None = None,
    ) -> dict:
        """
        Query HIP/ROCm installation details using hipconfig.

        Args:
            session_id: Session identifier returned by create_session.
            mode: One of "full", "version", or "path".
            timeout_sec: Optional timeout for this call. Must not exceed the session budget.
        """
        return await service.hipconfig_query(
            session_id=session_id,
            mode=mode,
            timeout_sec=timeout_sec,
        )

    @mcp.tool()
    async def hipcc_compile(
        session_id: str,
        source_files: list[str],
        output_path: str,
        hip_arch: str | None = None,
        extra_flags: list[str] | None = None,
        timeout_sec: int = DEFAULT_PER_TOOL_TIMEOUT_S,
    ) -> dict:
        """
        Compile HIP source files inside the session workspace using hipcc.

        Args:
            session_id: Session identifier returned by create_session.
            source_files: Workspace-relative source file paths.
            output_path: Workspace-relative output binary path.
            hip_arch: Optional ROCm architecture, for example "gfx942".
            extra_flags: Optional extra flags passed directly to hipcc.
            timeout_sec: Optional timeout for this call. Must not exceed the session budget.
        """
        return await service.hipcc_compile(
            session_id=session_id,
            source_files=source_files,
            output_path=output_path,
            hip_arch=hip_arch,
            extra_flags=extra_flags,
            timeout_sec=timeout_sec,
        )

    @mcp.tool()
    async def rocm_agent_enumerator_query(
        session_id: str,
        timeout_sec: int | None = None,
    ) -> dict:
        """
        Query visible ROCm agents and GPU architectures using rocm_agent_enumerator.

        Args:
            session_id: Session identifier returned by create_session.
            timeout_sec: Optional timeout for this call. Must not exceed the session budget.
        """
        return await service.rocm_agent_enumerator_query(
            session_id=session_id,
            timeout_sec=timeout_sec,
        )

    @mcp.tool()
    async def amd_smi_query(
        session_id: str,
        mode: str = "metric",
        device: str = "all",
        timeout_sec: int | None = None,
    ) -> dict:
        """
        Query read-only device state using amd-smi safe presets.

        Args:
            session_id: Session identifier returned by create_session.
            mode: One of "version", "list", "static", "metric", "process", or "topology".
            device: GPU selector forwarded to amd-smi for non-version modes.
            timeout_sec: Optional timeout for this call. Must not exceed the session budget.
        """
        return await service.amd_smi_query(
            session_id=session_id,
            mode=mode,
            device=device,
            timeout_sec=timeout_sec,
        )

    @mcp.tool()
    async def rocm_smi_query(
        session_id: str,
        mode: str = "overview",
        timeout_sec: int | None = None,
    ) -> dict:
        """
        Query read-only device state using rocm-smi safe presets.

        Args:
            session_id: Session identifier returned by create_session.
            mode: One of "overview", "product_and_usage", "topology_json", or "metrics_json".
            timeout_sec: Optional timeout for this call. Must not exceed the session budget.
        """
        return await service.rocm_smi_query(
            session_id=session_id,
            mode=mode,
            timeout_sec=timeout_sec,
        )

    @mcp.tool()
    async def task_phase_run(
        session_id: str,
        phase: str,
        config_path: str = "config.yaml",
        extra_env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
    ) -> dict:
        """
        Execute a task's compile/correctness/performance command from its config.yaml.

        Args:
            session_id: Session identifier returned by create_session.
            phase: One of "compile", "correctness", or "performance".
            config_path: Workspace-relative config.yaml path for the task.
            extra_env: Optional environment overrides, e.g. {"TRITON_PRINT_AUTOTUNING": "1"}.
            timeout_sec: Optional timeout for this call. Must not exceed the session budget.
        """
        return await service.task_phase_run(
            session_id=session_id,
            phase=phase,
            config_path=config_path,
            extra_env=extra_env,
            timeout_sec=timeout_sec,
        )

    @mcp.tool()
    async def rocprofv3_profile(
        session_id: str,
        command: list[str],
        output_dir: str = "profiles/rocprofv3",
        working_dir: str | None = None,
        profiler_args: list[str] | None = None,
        extra_env: dict[str, str] | None = None,
        timeout_sec: int = DEFAULT_PER_TOOL_TIMEOUT_S,
    ) -> dict:
        """
        Profile an arbitrary workload command with rocprofv3 inside the session workspace.

        Args:
            session_id: Session identifier returned by create_session.
            command: Command argv to profile, e.g. ["python3", "scripts/task_runner.py", "performance"].
            output_dir: Workspace-relative directory where rocprofv3 outputs will be written.
            working_dir: Optional workspace-relative directory used as the profiled command's cwd.
            profiler_args: Optional extra rocprofv3 arguments. Defaults to ["--kernel-trace", "--summary"].
            extra_env: Optional environment overrides for the profiled workload.
            timeout_sec: Optional timeout for this call. Must not exceed the session budget.
        """
        return await service.rocprofv3_profile(
            session_id=session_id,
            command=command,
            output_dir=output_dir,
            working_dir=working_dir,
            profiler_args=profiler_args,
            extra_env=extra_env,
            timeout_sec=timeout_sec,
        )

    @mcp.tool()
    async def rocprof_compute_analyze(
        session_id: str,
        command: list[str],
        output_dir: str = "profiles/rocprof_compute",
        working_dir: str | None = None,
        workload_name: str | None = None,
        profile_args: list[str] | None = None,
        analyze_args: list[str] | None = None,
        extra_env: dict[str, str] | None = None,
        timeout_sec: int = 180,
    ) -> dict:
        """
        Run rocprof-compute profile plus a follow-up CLI analysis on a workload command.

        Args:
            session_id: Session identifier returned by create_session.
            command: Command argv to profile, e.g. ["python3", "scripts/task_runner.py", "performance"].
            output_dir: Workspace-relative workload directory used by rocprof-compute.
            working_dir: Optional workspace-relative directory used as the profiled command's cwd.
            workload_name: Optional workload label stored by rocprof-compute. Defaults to output_dir basename.
            profile_args: Optional extra arguments for `rocprof-compute profile`.
                When omitted, the tool also enables `--format-rocprof-output rocpd` for reliable analysis.
            analyze_args: Optional extra arguments for `rocprof-compute analyze`. Defaults to ["--list-stats"].
            extra_env: Optional environment overrides for the profiled workload.
            timeout_sec: Optional timeout for this call. Must not exceed the session budget.
        """
        return await service.rocprof_compute_analyze(
            session_id=session_id,
            command=command,
            output_dir=output_dir,
            working_dir=working_dir,
            workload_name=workload_name,
            profile_args=profile_args,
            analyze_args=analyze_args,
            extra_env=extra_env,
            timeout_sec=timeout_sec,
        )

    @mcp.tool()
    async def benchmark_compare(
        session_id: str,
        current_report_path: str | None = None,
        baseline_report_path: str | None = None,
        current_metrics: dict | None = None,
        baseline_metrics: dict | None = None,
        metric_path: str = "/summary/median_ms",
        metric_name: str = "execution_time_ms",
        lower_is_better: bool = True,
        min_samples: int = 1,
    ) -> dict:
        """
        Compare a current benchmark report or metric object against a baseline.

        Args:
            session_id: Session identifier returned by create_session.
            current_report_path: Optional workspace-relative JSON report path for the current run.
            baseline_report_path: Optional workspace-relative JSON report path for the baseline.
            current_metrics: Optional parsed metrics dictionary for the current run.
            baseline_metrics: Optional parsed metrics dictionary for the baseline.
            metric_path: JSON pointer locating the scalar metric to compare.
            metric_name: Human-readable label for the metric in the response.
            lower_is_better: Whether a lower value means better performance.
            min_samples: Minimum sample count required on both sides for the comparison to be marked stable.
        """
        return await service.benchmark_compare(
            session_id=session_id,
            current_report_path=current_report_path,
            baseline_report_path=baseline_report_path,
            current_metrics=current_metrics,
            baseline_metrics=baseline_metrics,
            metric_path=metric_path,
            metric_name=metric_name,
            lower_is_better=lower_is_better,
            min_samples=min_samples,
        )

    return mcp


@click.command()
@click.option(
    "--transport",
    type=click.Choice(["stdio", "sse"]),
    default="stdio",
    help="Transport type",
)
@click.option("--port", default="8000", help="Port to listen on for SSE")
def main(transport: str, port: str):
    """Start the ROCm tools MCP server."""
    assert transport.lower() in ["stdio", "sse"], "Transport should be `stdio` or `sse`"
    logger = get_logger("Service:rocm-tools")
    logger.info("Starting the ROCm tools MCP server")
    mcp = build_server(int(port))
    mcp.run(transport=transport.lower())


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter

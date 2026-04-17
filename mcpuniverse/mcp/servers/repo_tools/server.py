"""FastMCP wrapper for repository and workspace tools."""

from __future__ import annotations

import click
from mcp.server.fastmcp import FastMCP

from mcpuniverse.common.logger import get_logger
from mcpuniverse.mcp.servers.rocm_tools.workspace_manager import (
    DEFAULT_MAX_TOOL_CALLS,
    DEFAULT_MAX_WALLCLOCK_S,
    DEFAULT_PER_TOOL_TIMEOUT_S,
    SessionWorkspaceManager,
)

from .service import RepoToolService


def build_server(
    port: int,
    workspace_manager: SessionWorkspaceManager | None = None,
    service: RepoToolService | None = None,
) -> FastMCP:
    """Build the FastMCP server for repo and workspace tools."""
    workspace_manager = workspace_manager or SessionWorkspaceManager()
    service = service or RepoToolService(workspace_manager)

    mcp = FastMCP("repo-tools", port=port)
    setattr(mcp, "_repo_tools_workspace_manager", workspace_manager)
    setattr(mcp, "_repo_tool_service", service)

    @mcp.tool()
    async def create_session(
        max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
        max_wallclock_s: int = DEFAULT_MAX_WALLCLOCK_S,
        per_tool_timeout_s: int = DEFAULT_PER_TOOL_TIMEOUT_S,
    ) -> dict:
        """Create a session-scoped workspace with an execution budget."""
        return await service.create_session(
            max_tool_calls=max_tool_calls,
            max_wallclock_s=max_wallclock_s,
            per_tool_timeout_s=per_tool_timeout_s,
        )

    @mcp.tool()
    async def release_session(session_id: str) -> dict:
        """Release a session so it can no longer execute tools."""
        return await service.release_session(session_id=session_id)

    @mcp.tool()
    async def workspace_init_from_local_path(
        session_id: str,
        source_path: str,
        dest_path: str = "repo",
        mode: str = "copy",
        include_globs: list[str] | None = None,
        exclude_globs: list[str] | None = None,
        overwrite: bool = False,
        read_only: bool = False,
    ) -> dict:
        """Copy, hardlink, or symlink a local repo or file into the session workspace."""
        return await service.workspace_init_from_local_path(
            session_id=session_id,
            source_path=source_path,
            dest_path=dest_path,
            mode=mode,
            include_globs=include_globs,
            exclude_globs=exclude_globs,
            overwrite=overwrite,
            read_only=read_only,
        )

    @mcp.tool()
    async def workspace_read_file(
        session_id: str,
        path: str,
        encoding: str = "utf-8",
        start_line: int | None = None,
        max_lines: int | None = None,
        max_bytes: int = 65536,
        with_sha256: bool = True,
    ) -> dict:
        """Read a workspace file with optional line slicing and sha256 metadata."""
        return await service.workspace_read_file(
            session_id=session_id,
            path=path,
            encoding=encoding,
            start_line=start_line,
            max_lines=max_lines,
            max_bytes=max_bytes,
            with_sha256=with_sha256,
        )

    @mcp.tool()
    async def workspace_write_file(
        session_id: str,
        path: str,
        content: str,
        mode: str = "overwrite",
        encoding: str = "utf-8",
        create_parent: bool = True,
        expected_sha256_before: str | None = None,
    ) -> dict:
        """Write or append text to a workspace file with optional optimistic concurrency checking."""
        return await service.workspace_write_file(
            session_id=session_id,
            path=path,
            content=content,
            mode=mode,
            encoding=encoding,
            create_parent=create_parent,
            expected_sha256_before=expected_sha256_before,
        )

    @mcp.tool()
    async def command_run(
        session_id: str,
        command: list[str],
        working_dir: str | None = None,
        extra_env: dict[str, str] | None = None,
        timeout_sec: int | None = None,
        artifact_paths: list[str] | None = None,
    ) -> dict:
        """Run an arbitrary command inside the session workspace."""
        return await service.command_run(
            session_id=session_id,
            command=command,
            working_dir=working_dir,
            extra_env=extra_env,
            timeout_sec=timeout_sec,
            artifact_paths=artifact_paths,
        )

    @mcp.tool()
    async def artifact_read_text(
        session_id: str,
        path: str,
        encoding: str = "utf-8",
        mode: str = "tail",
        max_lines: int = 200,
        max_bytes: int = 65536,
    ) -> dict:
        """Read a text artifact from the session workspace."""
        return await service.artifact_read_text(
            session_id=session_id,
            path=path,
            encoding=encoding,
            mode=mode,
            max_lines=max_lines,
            max_bytes=max_bytes,
        )

    @mcp.tool()
    async def artifact_read_json(
        session_id: str,
        path: str,
        json_pointer: str | None = None,
        max_bytes: int = 1048576,
    ) -> dict:
        """Read and optionally slice a JSON artifact from the session workspace."""
        return await service.artifact_read_json(
            session_id=session_id,
            path=path,
            json_pointer=json_pointer,
            max_bytes=max_bytes,
        )

    @mcp.tool()
    async def python_env_prepare(
        session_id: str,
        working_dir: str = "repo",
        env_dir: str = ".venv",
        python_bin: str = "python3",
        recreate: bool = False,
        editable_install_paths: list[str] | None = None,
        requirements_files: list[str] | None = None,
        packages: list[str] | None = None,
        extra_index_urls: list[str] | None = None,
        timeout_sec: int = 1800,
    ) -> dict:
        """Create or reuse a Python virtualenv and install repo dependencies inside it."""
        return await service.python_env_prepare(
            session_id=session_id,
            working_dir=working_dir,
            env_dir=env_dir,
            python_bin=python_bin,
            recreate=recreate,
            editable_install_paths=editable_install_paths,
            requirements_files=requirements_files,
            packages=packages,
            extra_index_urls=extra_index_urls,
            timeout_sec=timeout_sec,
        )

    @mcp.tool()
    async def native_build_run(
        session_id: str,
        working_dir: str = "repo",
        build_dir: str | None = None,
        configure_command: list[str] | None = None,
        build_command: list[str] | None = None,
        install_command: list[str] | None = None,
        extra_env: dict[str, str] | None = None,
        timeout_sec: int = 1800,
        cache_key: str | None = None,
        artifact_paths: list[str] | None = None,
    ) -> dict:
        """Run configure/build/install commands for a native extension or CMake/Ninja workflow."""
        return await service.native_build_run(
            session_id=session_id,
            working_dir=working_dir,
            build_dir=build_dir,
            configure_command=configure_command,
            build_command=build_command,
            install_command=install_command,
            extra_env=extra_env,
            timeout_sec=timeout_sec,
            cache_key=cache_key,
            artifact_paths=artifact_paths,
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
    """Start the repo tools MCP server."""
    assert transport.lower() in ["stdio", "sse"], "Transport should be `stdio` or `sse`"
    logger = get_logger("Service:repo-tools")
    logger.info("Starting the repo tools MCP server")
    mcp = build_server(int(port))
    mcp.run(transport=transport.lower())


if __name__ == "__main__":
    main()  # pylint: disable=no-value-for-parameter

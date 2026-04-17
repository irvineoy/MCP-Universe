"""Repo- and workspace-oriented MCP tools built on top of session workspaces."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Optional, Sequence

from mcpuniverse.mcp.servers.rocm_tools.workspace_manager import (
    DEFAULT_MAX_TOOL_CALLS,
    DEFAULT_MAX_WALLCLOCK_S,
    DEFAULT_PER_TOOL_TIMEOUT_S,
    InvalidArgumentsError,
    InvalidWorkspacePathError,
    ROCmToolError,
    ROCmToolService,
    SessionWorkspaceManager,
)


class RepoToolService(ROCmToolService):
    """Business logic for repository-oriented MCP tools."""

    async def workspace_init_from_local_path(
        self,
        session_id: str,
        source_path: str,
        dest_path: str = "repo",
        mode: str = "copy",
        include_globs: Optional[List[str]] = None,
        exclude_globs: Optional[List[str]] = None,
        overwrite: bool = False,
        read_only: bool = False,
    ) -> Dict[str, Any]:
        validation_error = self._validate_string_list(include_globs, "include_globs", allow_empty=True)
        if validation_error is not None:
            return self._error_response(validation_error, session_id=session_id)
        validation_error = self._validate_string_list(exclude_globs, "exclude_globs", allow_empty=True)
        if validation_error is not None:
            return self._error_response(validation_error, session_id=session_id)
        if not isinstance(source_path, str) or not source_path.strip():
            return self._error_response(
                InvalidArgumentsError("source_path must be a non-empty string."),
                session_id=session_id,
            )
        if not os.path.isabs(source_path):
            return self._error_response(
                InvalidArgumentsError("source_path must be an absolute host path."),
                session_id=session_id,
            )
        if mode not in {"copy", "hardlink", "symlink_ro"}:
            return self._error_response(
                InvalidArgumentsError(
                    "Unsupported workspace init mode.",
                    {"mode": mode, "supported_modes": ["copy", "hardlink", "symlink_ro"]},
                ),
                session_id=session_id,
            )
        if not isinstance(overwrite, bool):
            return self._error_response(
                InvalidArgumentsError("overwrite must be a boolean."),
                session_id=session_id,
            )
        if not isinstance(read_only, bool):
            return self._error_response(
                InvalidArgumentsError("read_only must be a boolean."),
                session_id=session_id,
            )
        if mode == "hardlink" and read_only:
            return self._error_response(
                InvalidArgumentsError("read_only is not supported together with hardlink mode."),
                session_id=session_id,
            )
        if mode == "symlink_ro" and (include_globs or exclude_globs):
            return self._error_response(
                InvalidArgumentsError("symlink_ro mode does not support include_globs or exclude_globs."),
                session_id=session_id,
            )

        source = Path(source_path).resolve()
        if not source.exists():
            return self._error_response(
                InvalidArgumentsError("source_path does not exist.", {"source_path": source_path}),
                session_id=session_id,
            )

        try:
            call_context = self.workspace_manager.prepare_tool_call(
                session_id=session_id,
                tool_name="workspace_init_from_local_path",
            )
            resolved_dest = self.workspace_manager.resolve_workspace_path(
                session_id=session_id,
                relative_path=dest_path,
                must_exist=False,
                create_parent=True,
            )
            if resolved_dest.exists() or resolved_dest.is_symlink():
                if not overwrite:
                    raise InvalidWorkspacePathError(
                        "Destination path already exists in the session workspace.",
                        {"path": dest_path},
                    )
                self._remove_existing_path(resolved_dest)

            if mode == "symlink_ro":
                resolved_dest.symlink_to(source, target_is_directory=source.is_dir())
                effective_read_only = True
            elif source.is_dir():
                self._copy_tree(
                    source=source,
                    dest=resolved_dest,
                    mode=mode,
                    include_globs=include_globs or [],
                    exclude_globs=exclude_globs or [],
                )
                effective_read_only = read_only
            else:
                self._copy_file(
                    source=source,
                    dest=resolved_dest,
                    mode=mode,
                    include_globs=include_globs or [],
                    exclude_globs=exclude_globs or [],
                )
                effective_read_only = read_only

            if effective_read_only and mode != "hardlink":
                self._apply_read_only(resolved_dest)

            file_count, dir_count, total_bytes = self._summarize_tree(resolved_dest)
            top_level_entries = self._top_level_entries(resolved_dest)
        except ROCmToolError as exc:
            return self._error_response(exc, session_id=session_id)

        return {
            "ok": True,
            "session_id": session_id,
            "tool_name": "workspace_init_from_local_path",
            "source_path": str(source),
            "dest_path": dest_path,
            "resolved_dest_path": str(resolved_dest),
            "mode": mode,
            "read_only": effective_read_only,
            "file_count": file_count,
            "dir_count": dir_count,
            "total_bytes": total_bytes,
            "top_level_entries": top_level_entries,
            "budget_state": call_context.budget_state,
            "artifacts": self._collect_artifacts(session_id, [dest_path]),
            "error": None,
        }

    async def workspace_read_file(
        self,
        session_id: str,
        path: str,
        encoding: str = "utf-8",
        start_line: Optional[int] = None,
        max_lines: Optional[int] = None,
        max_bytes: int = 65536,
        with_sha256: bool = True,
    ) -> Dict[str, Any]:
        if start_line is not None and (not isinstance(start_line, int) or start_line <= 0):
            return self._error_response(
                InvalidArgumentsError("start_line must be a positive integer when provided."),
                session_id=session_id,
            )
        if max_lines is not None and (not isinstance(max_lines, int) or max_lines <= 0):
            return self._error_response(
                InvalidArgumentsError("max_lines must be a positive integer when provided."),
                session_id=session_id,
            )
        if not isinstance(max_bytes, int) or max_bytes <= 0:
            return self._error_response(
                InvalidArgumentsError("max_bytes must be a positive integer."),
                session_id=session_id,
            )
        if not isinstance(with_sha256, bool):
            return self._error_response(
                InvalidArgumentsError("with_sha256 must be a boolean."),
                session_id=session_id,
            )

        try:
            call_context = self.workspace_manager.prepare_tool_call(
                session_id=session_id,
                tool_name="workspace_read_file",
            )
            resolved = self.workspace_manager.resolve_workspace_path(
                session_id=session_id,
                relative_path=path,
                must_exist=True,
            )
            if not resolved.is_file():
                raise InvalidWorkspacePathError(
                    "workspace_read_file expects a file path.",
                    {"path": path},
                )

            raw_data = resolved.read_bytes()
            sha256 = hashlib.sha256(raw_data).hexdigest() if with_sha256 else None
            is_binary = b"\x00" in raw_data
            try:
                decoded = raw_data.decode(encoding)
            except UnicodeDecodeError:
                is_binary = True
                decoded = ""

            response = {
                "ok": True,
                "session_id": session_id,
                "tool_name": "workspace_read_file",
                "path": path,
                "exists": True,
                "is_binary": is_binary,
                "encoding": encoding,
                "size_bytes": len(raw_data),
                "sha256": sha256,
                "budget_state": call_context.budget_state,
                "error": None,
            }
            if is_binary:
                response.update({
                    "text": "",
                    "truncated": False,
                    "start_line": start_line or 1,
                    "end_line": (start_line or 1) - 1,
                })
                return response

            lines = decoded.splitlines()
            selected_start = start_line or 1
            start_index = selected_start - 1
            selected_lines = lines[start_index:]
            truncated = False
            if max_lines is not None and len(selected_lines) > max_lines:
                selected_lines = selected_lines[:max_lines]
                truncated = True
            text = "\n".join(selected_lines)
            encoded_text = text.encode(encoding)
            if len(encoded_text) > max_bytes:
                text = encoded_text[:max_bytes].decode(encoding, errors="replace")
                truncated = True
            response.update({
                "text": text,
                "truncated": truncated or start_index > len(lines),
                "start_line": selected_start,
                "end_line": start_index + len(selected_lines),
            })
            return response
        except ROCmToolError as exc:
            return self._error_response(exc, session_id=session_id)
        except OSError as exc:
            return self._error_response(
                InvalidArgumentsError(
                    "Failed to read the requested file.",
                    {"path": path, "error": str(exc)},
                ),
                session_id=session_id,
            )

    async def workspace_write_file(
        self,
        session_id: str,
        path: str,
        content: str,
        mode: str = "overwrite",
        encoding: str = "utf-8",
        create_parent: bool = True,
        expected_sha256_before: Optional[str] = None,
    ) -> Dict[str, Any]:
        if mode not in {"overwrite", "append"}:
            return self._error_response(
                InvalidArgumentsError(
                    "Unsupported workspace write mode.",
                    {"mode": mode, "supported_modes": ["overwrite", "append"]},
                ),
                session_id=session_id,
            )
        if not isinstance(content, str):
            return self._error_response(
                InvalidArgumentsError("content must be a string."),
                session_id=session_id,
            )
        if not isinstance(create_parent, bool):
            return self._error_response(
                InvalidArgumentsError("create_parent must be a boolean."),
                session_id=session_id,
            )
        if expected_sha256_before is not None and (
            not isinstance(expected_sha256_before, str) or not expected_sha256_before.strip()
        ):
            return self._error_response(
                InvalidArgumentsError("expected_sha256_before must be a non-empty string when provided."),
                session_id=session_id,
            )

        try:
            call_context = self.workspace_manager.prepare_tool_call(
                session_id=session_id,
                tool_name="workspace_write_file",
            )
            resolved = self.workspace_manager.resolve_workspace_path(
                session_id=session_id,
                relative_path=path,
                must_exist=False,
                create_parent=create_parent,
            )
            if resolved.exists() and resolved.is_dir():
                raise InvalidWorkspacePathError(
                    "workspace_write_file cannot write to a directory path.",
                    {"path": path},
                )
            previous_sha256 = None
            if resolved.exists():
                previous_sha256 = hashlib.sha256(resolved.read_bytes()).hexdigest()
            if expected_sha256_before is not None and previous_sha256 != expected_sha256_before:
                raise InvalidArgumentsError(
                    "expected_sha256_before does not match the current file content.",
                    {"path": path, "expected_sha256_before": expected_sha256_before, "actual_sha256": previous_sha256},
                )

            created = not resolved.exists()
            payload = content.encode(encoding)
            write_mode = "ab" if mode == "append" else "wb"
            with open(resolved, write_mode) as handle:
                handle.write(payload)
            sha256_after = hashlib.sha256(resolved.read_bytes()).hexdigest()
        except ROCmToolError as exc:
            return self._error_response(exc, session_id=session_id)
        except OSError as exc:
            return self._error_response(
                InvalidArgumentsError(
                    "Failed to write the requested file.",
                    {"path": path, "error": str(exc)},
                ),
                session_id=session_id,
            )

        artifact = self._collect_artifacts(session_id, [path])[0]
        return {
            "ok": True,
            "session_id": session_id,
            "tool_name": "workspace_write_file",
            "path": path,
            "created": created,
            "bytes_written": len(payload),
            "previous_sha256": previous_sha256,
            "sha256_after": sha256_after,
            "artifact": artifact,
            "budget_state": call_context.budget_state,
            "error": None,
        }

    async def command_run(
        self,
        session_id: str,
        command: List[str],
        working_dir: Optional[str] = None,
        extra_env: Optional[Dict[str, str]] = None,
        timeout_sec: Optional[int] = None,
        artifact_paths: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        validation_error = self._validate_string_list(command, "command", allow_empty=False)
        if validation_error is not None:
            return self._error_response(validation_error, session_id=session_id)
        validation_error = self._validate_string_list(artifact_paths, "artifact_paths", allow_empty=True)
        if validation_error is not None:
            return self._error_response(validation_error, session_id=session_id)
        env_error = self._validate_env_mapping(extra_env)
        if env_error is not None:
            return self._error_response(env_error, session_id=session_id)

        try:
            resolved_working_dir = self._resolve_optional_working_dir(
                session_id=session_id,
                working_dir=working_dir,
            )
        except ROCmToolError as exc:
            return self._error_response(exc, session_id=session_id)

        effective_artifact_paths = self._normalize_artifact_paths(
            session_id=session_id,
            working_dir=resolved_working_dir,
            artifact_paths=artifact_paths or [],
        )
        result = await self._execute_command(
            session_id=session_id,
            tool_name="command_run",
            argv=command,
            timeout_sec=timeout_sec,
            artifact_paths=effective_artifact_paths,
            cwd_path=resolved_working_dir,
            env=self._build_command_env(extra_env, resolved_working_dir),
        )
        if working_dir is not None:
            result["working_dir"] = working_dir
        if extra_env:
            result["extra_env"] = dict(extra_env)
        return result

    async def artifact_read_text(
        self,
        session_id: str,
        path: str,
        encoding: str = "utf-8",
        mode: str = "tail",
        max_lines: int = 200,
        max_bytes: int = 65536,
    ) -> Dict[str, Any]:
        if mode not in {"full", "head", "tail"}:
            return self._error_response(
                InvalidArgumentsError(
                    "Unsupported artifact text read mode.",
                    {"mode": mode, "supported_modes": ["full", "head", "tail"]},
                ),
                session_id=session_id,
            )
        if not isinstance(max_lines, int) or max_lines <= 0:
            return self._error_response(
                InvalidArgumentsError("max_lines must be a positive integer."),
                session_id=session_id,
            )
        if not isinstance(max_bytes, int) or max_bytes <= 0:
            return self._error_response(
                InvalidArgumentsError("max_bytes must be a positive integer."),
                session_id=session_id,
            )

        try:
            call_context = self.workspace_manager.prepare_tool_call(
                session_id=session_id,
                tool_name="artifact_read_text",
            )
            resolved = self.workspace_manager.resolve_workspace_path(
                session_id=session_id,
                relative_path=path,
                must_exist=True,
            )
            if not resolved.is_file():
                raise InvalidWorkspacePathError(
                    "artifact_read_text expects a file path.",
                    {"path": path},
                )
            raw_data = resolved.read_bytes()
            decoded = raw_data.decode(encoding)
            lines = decoded.splitlines()
            if mode == "head":
                selected_lines = lines[:max_lines]
                truncated = len(lines) > len(selected_lines)
            elif mode == "tail":
                selected_lines = lines[-max_lines:]
                truncated = len(lines) > len(selected_lines)
            else:
                selected_lines = lines
                truncated = False
                if len(selected_lines) > max_lines:
                    selected_lines = selected_lines[:max_lines]
                    truncated = True
            text = "\n".join(selected_lines)
            if len(text.encode(encoding)) > max_bytes:
                text = text.encode(encoding)[:max_bytes].decode(encoding, errors="replace")
                truncated = True
            return {
                "ok": True,
                "session_id": session_id,
                "tool_name": "artifact_read_text",
                "path": path,
                "encoding": encoding,
                "exists": True,
                "text": text,
                "truncated": truncated,
                "size_bytes": len(raw_data),
                "line_count_estimate": len(lines),
                "budget_state": call_context.budget_state,
                "error": None,
            }
        except ROCmToolError as exc:
            return self._error_response(exc, session_id=session_id)
        except (OSError, UnicodeDecodeError) as exc:
            return self._error_response(
                InvalidArgumentsError(
                    "Failed to read artifact as text.",
                    {"path": path, "error": str(exc)},
                ),
                session_id=session_id,
            )

    async def artifact_read_json(
        self,
        session_id: str,
        path: str,
        json_pointer: Optional[str] = None,
        max_bytes: int = 1048576,
    ) -> Dict[str, Any]:
        if json_pointer is not None and (not isinstance(json_pointer, str) or not json_pointer.startswith("/")):
            return self._error_response(
                InvalidArgumentsError("json_pointer must start with '/' when provided."),
                session_id=session_id,
            )
        if not isinstance(max_bytes, int) or max_bytes <= 0:
            return self._error_response(
                InvalidArgumentsError("max_bytes must be a positive integer."),
                session_id=session_id,
            )

        try:
            call_context = self.workspace_manager.prepare_tool_call(
                session_id=session_id,
                tool_name="artifact_read_json",
            )
            resolved = self.workspace_manager.resolve_workspace_path(
                session_id=session_id,
                relative_path=path,
                must_exist=True,
            )
            if not resolved.is_file():
                raise InvalidWorkspacePathError(
                    "artifact_read_json expects a file path.",
                    {"path": path},
                )
            size_bytes = resolved.stat().st_size
            if size_bytes > max_bytes:
                raise InvalidArgumentsError(
                    "JSON artifact exceeds max_bytes.",
                    {"path": path, "size_bytes": size_bytes, "max_bytes": max_bytes},
                )
            data = json.loads(resolved.read_text(encoding="utf-8"))
            selected = data if json_pointer is None else self._resolve_json_pointer(data, json_pointer)
            return {
                "ok": True,
                "session_id": session_id,
                "tool_name": "artifact_read_json",
                "path": path,
                "exists": True,
                "data": selected,
                "selected_by_json_pointer": json_pointer is not None,
                "size_bytes": size_bytes,
                "budget_state": call_context.budget_state,
                "error": None,
            }
        except ROCmToolError as exc:
            return self._error_response(exc, session_id=session_id)
        except (OSError, json.JSONDecodeError) as exc:
            return self._error_response(
                InvalidArgumentsError(
                    "Failed to read artifact as JSON.",
                    {"path": path, "error": str(exc)},
                ),
                session_id=session_id,
            )

    async def python_env_prepare(
        self,
        session_id: str,
        working_dir: str = "repo",
        env_dir: str = ".venv",
        python_bin: str = "python3",
        recreate: bool = False,
        editable_install_paths: Optional[List[str]] = None,
        requirements_files: Optional[List[str]] = None,
        packages: Optional[List[str]] = None,
        extra_index_urls: Optional[List[str]] = None,
        timeout_sec: int = 1800,
    ) -> Dict[str, Any]:
        validation_error = self._validate_string_list(editable_install_paths, "editable_install_paths", allow_empty=True)
        if validation_error is not None:
            return self._error_response(validation_error, session_id=session_id)
        validation_error = self._validate_string_list(requirements_files, "requirements_files", allow_empty=True)
        if validation_error is not None:
            return self._error_response(validation_error, session_id=session_id)
        validation_error = self._validate_string_list(packages, "packages", allow_empty=True)
        if validation_error is not None:
            return self._error_response(validation_error, session_id=session_id)
        validation_error = self._validate_string_list(extra_index_urls, "extra_index_urls", allow_empty=True)
        if validation_error is not None:
            return self._error_response(validation_error, session_id=session_id)
        if not isinstance(recreate, bool):
            return self._error_response(
                InvalidArgumentsError("recreate must be a boolean."),
                session_id=session_id,
            )
        if not isinstance(python_bin, str) or not python_bin.strip():
            return self._error_response(
                InvalidArgumentsError("python_bin must be a non-empty string."),
                session_id=session_id,
            )

        try:
            resolved_working_dir = self._resolve_optional_working_dir(session_id=session_id, working_dir=working_dir)
            workspace_root = self.workspace_manager.get_workspace_root(session_id)
            resolved_env_dir = self._resolve_path_from_cwd(
                session_id=session_id,
                cwd=resolved_working_dir,
                path_value=env_dir,
                must_exist=False,
                create_parent=True,
            )
            call_context = self.workspace_manager.prepare_tool_call(
                session_id=session_id,
                tool_name="python_env_prepare",
                requested_timeout_s=timeout_sec,
            )
            if recreate and resolved_env_dir.exists():
                shutil.rmtree(resolved_env_dir)
            reused_existing = resolved_env_dir.exists()

            commands = []
            if not reused_existing:
                commands.append(("create_venv", [python_bin, "-m", "venv", self._path_from_cwd(resolved_env_dir, resolved_working_dir)]))

            python_executable = resolved_env_dir / "bin" / "python"
            pip_executable = resolved_env_dir / "bin" / "pip"

            for editable_path in editable_install_paths or []:
                resolved_editable = self._resolve_path_from_cwd(
                    session_id=session_id,
                    cwd=resolved_working_dir,
                    path_value=editable_path,
                    must_exist=True,
                )
                commands.append(
                    (
                        f"install_editable:{editable_path}",
                        [
                            str(pip_executable),
                            "install",
                            "-e",
                            self._path_from_cwd(resolved_editable, resolved_working_dir),
                        ],
                    )
                )

            for requirements_file in requirements_files or []:
                resolved_requirements = self._resolve_path_from_cwd(
                    session_id=session_id,
                    cwd=resolved_working_dir,
                    path_value=requirements_file,
                    must_exist=True,
                )
                commands.append(
                    (
                        f"install_requirements:{requirements_file}",
                        [
                            str(pip_executable),
                            "install",
                            "-r",
                            self._path_from_cwd(resolved_requirements, resolved_working_dir),
                        ],
                    )
                )

            if packages:
                package_command = [str(pip_executable), "install"]
                for url in extra_index_urls or []:
                    package_command.extend(["--extra-index-url", url])
                package_command.extend(packages)
                commands.append(("install_packages", package_command))

            step_results = await self._run_command_sequence(
                call_context=call_context,
                working_dir=resolved_working_dir,
                env=self._build_command_env(None, resolved_working_dir),
                commands=commands,
            )
        except ROCmToolError as exc:
            return self._error_response(exc, session_id=session_id)

        top_level_error = next((step["error"] for step in step_results if not step["ok"]), None)
        return {
            "ok": top_level_error is None,
            "session_id": session_id,
            "tool_name": "python_env_prepare",
            "working_dir": working_dir,
            "env_dir": str(resolved_env_dir.relative_to(workspace_root)),
            "python_executable": str(python_executable.relative_to(workspace_root)),
            "pip_executable": str(pip_executable.relative_to(workspace_root)),
            "reused_existing": reused_existing,
            "install_steps": [
                {
                    "name": step["name"],
                    "ok": step["ok"],
                    "command": step["command"],
                    "elapsed_s": step["elapsed_s"],
                }
                for step in step_results
            ],
            "artifact": self._collect_artifacts(
                session_id,
                [str(resolved_env_dir.relative_to(workspace_root))],
            )[0],
            "budget_state": call_context.budget_state,
            "error": top_level_error,
        }

    async def native_build_run(
        self,
        session_id: str,
        working_dir: str = "repo",
        build_dir: Optional[str] = None,
        configure_command: Optional[List[str]] = None,
        build_command: Optional[List[str]] = None,
        install_command: Optional[List[str]] = None,
        extra_env: Optional[Dict[str, str]] = None,
        timeout_sec: int = 1800,
        cache_key: Optional[str] = None,
        artifact_paths: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        validation_error = self._validate_string_list(configure_command, "configure_command", allow_empty=True)
        if validation_error is not None:
            return self._error_response(validation_error, session_id=session_id)
        validation_error = self._validate_string_list(build_command, "build_command", allow_empty=False)
        if validation_error is not None:
            return self._error_response(validation_error, session_id=session_id)
        validation_error = self._validate_string_list(install_command, "install_command", allow_empty=True)
        if validation_error is not None:
            return self._error_response(validation_error, session_id=session_id)
        validation_error = self._validate_string_list(artifact_paths, "artifact_paths", allow_empty=True)
        if validation_error is not None:
            return self._error_response(validation_error, session_id=session_id)
        env_error = self._validate_env_mapping(extra_env)
        if env_error is not None:
            return self._error_response(env_error, session_id=session_id)
        if cache_key is not None and (not isinstance(cache_key, str) or not cache_key.strip()):
            return self._error_response(
                InvalidArgumentsError("cache_key must be a non-empty string when provided."),
                session_id=session_id,
            )

        try:
            resolved_working_dir = self._resolve_optional_working_dir(session_id=session_id, working_dir=working_dir)
            workspace_root = self.workspace_manager.get_workspace_root(session_id)
            resolved_build_dir = None
            if build_dir is not None:
                resolved_build_dir = self._resolve_path_from_cwd(
                    session_id=session_id,
                    cwd=resolved_working_dir,
                    path_value=build_dir,
                    must_exist=False,
                    create_parent=True,
                )
                resolved_build_dir.mkdir(parents=True, exist_ok=True)
            normalized_artifacts = self._normalize_artifact_paths(
                session_id=session_id,
                working_dir=resolved_working_dir,
                artifact_paths=artifact_paths or [],
            )
            if resolved_build_dir is not None:
                normalized_artifacts = [
                    str(resolved_build_dir.relative_to(workspace_root)),
                    *normalized_artifacts,
                ]

            call_context = self.workspace_manager.prepare_tool_call(
                session_id=session_id,
                tool_name="native_build_run",
                requested_timeout_s=timeout_sec,
            )

            cache_marker = self._cache_marker_path(session_id, cache_key) if cache_key else None
            cache_hit = bool(
                cache_marker
                and cache_marker.exists()
                and (resolved_build_dir is None or resolved_build_dir.exists())
            )
            if cache_hit:
                return {
                    "ok": True,
                    "session_id": session_id,
                    "tool_name": "native_build_run",
                    "working_dir": working_dir,
                    "build_dir": None if resolved_build_dir is None else str(resolved_build_dir.relative_to(workspace_root)),
                    "cache_key": cache_key,
                    "cache_hit": True,
                    "configure_result": None,
                    "build_result": None,
                    "install_result": None,
                    "artifacts": self._collect_artifacts(session_id, normalized_artifacts),
                    "budget_state": call_context.budget_state,
                    "error": None,
                }

            commands = []
            if configure_command:
                commands.append(("configure", configure_command))
            commands.append(("build", build_command))
            if install_command:
                commands.append(("install", install_command))

            step_results = await self._run_command_sequence(
                call_context=call_context,
                working_dir=resolved_working_dir,
                env=self._build_command_env(extra_env, resolved_working_dir),
                commands=commands,
            )
            if cache_marker and all(step["ok"] for step in step_results):
                cache_marker.parent.mkdir(parents=True, exist_ok=True)
                cache_marker.write_text(json.dumps({"cache_key": cache_key}, indent=2), encoding="utf-8")
        except ROCmToolError as exc:
            return self._error_response(exc, session_id=session_id)
        except OSError as exc:
            return self._error_response(
                InvalidArgumentsError("Failed to persist native build cache marker.", {"error": str(exc)}),
                session_id=session_id,
            )

        configure_result = next((step for step in step_results if step["name"] == "configure"), None)
        build_result = next((step for step in step_results if step["name"] == "build"), None)
        install_result = next((step for step in step_results if step["name"] == "install"), None)
        top_level_error = next((step["error"] for step in step_results if not step["ok"]), None)

        return {
            "ok": top_level_error is None,
            "session_id": session_id,
            "tool_name": "native_build_run",
            "working_dir": working_dir,
            "build_dir": None if resolved_build_dir is None else str(resolved_build_dir.relative_to(workspace_root)),
            "cache_key": cache_key,
            "cache_hit": False,
            "configure_result": self._step_result_payload(configure_result),
            "build_result": self._step_result_payload(build_result),
            "install_result": self._step_result_payload(install_result),
            "artifacts": self._collect_artifacts(session_id, normalized_artifacts),
            "budget_state": call_context.budget_state,
            "error": top_level_error,
        }

    async def _run_command_sequence(
        self,
        call_context: Any,
        working_dir: Path,
        env: Dict[str, str],
        commands: Sequence[tuple[str, List[str]]],
    ) -> List[Dict[str, Any]]:
        elapsed_so_far = 0.0
        results = []
        for name, argv in commands:
            remaining_timeout = max(0.001, call_context.effective_timeout_s - elapsed_so_far)
            raw_result = await self.command_runner(argv, working_dir, remaining_timeout, env)
            step_result = self._build_subcommand_result(argv, raw_result)
            step_result["name"] = name
            results.append(step_result)
            elapsed_so_far += float(step_result.get("elapsed_s") or 0.0)
            if not step_result["ok"]:
                break
        return results

    @staticmethod
    def _step_result_payload(step_result: Optional[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
        if step_result is None:
            return None
        return {
            "ok": step_result["ok"],
            "command": step_result["command"],
            "stdout": step_result["stdout"],
            "stderr": step_result["stderr"],
            "exit_code": step_result["exit_code"],
            "timed_out": step_result["timed_out"],
            "elapsed_s": step_result["elapsed_s"],
            "error": step_result["error"],
        }

    def _resolve_path_from_cwd(
        self,
        session_id: str,
        cwd: Path,
        path_value: str,
        *,
        must_exist: bool,
        create_parent: bool = False,
    ) -> Path:
        if not isinstance(path_value, str) or not path_value.strip():
            raise InvalidArgumentsError("path_value must be a non-empty string.")
        if os.path.isabs(path_value):
            raise InvalidWorkspacePathError(
                "Session workspace paths must be relative.",
                {"path": path_value},
            )
        workspace_root = self.workspace_manager.get_workspace_root(session_id)
        relative_to_workspace = str((cwd / path_value).resolve().relative_to(workspace_root.resolve()))
        return self.workspace_manager.resolve_workspace_path(
            session_id=session_id,
            relative_path=relative_to_workspace,
            must_exist=must_exist,
            create_parent=create_parent,
        )

    def _normalize_artifact_paths(
        self,
        session_id: str,
        working_dir: Path,
        artifact_paths: Sequence[str],
    ) -> List[str]:
        workspace_root = self.workspace_manager.get_workspace_root(session_id)
        normalized = []
        for artifact_path in artifact_paths:
            resolved = self._resolve_path_from_cwd(
                session_id=session_id,
                cwd=working_dir,
                path_value=artifact_path,
                must_exist=False,
                create_parent=False,
            )
            normalized.append(str(resolved.relative_to(workspace_root)))
        return normalized

    @staticmethod
    def _path_from_cwd(path_value: Path, cwd: Path) -> str:
        try:
            return str(path_value.relative_to(cwd))
        except ValueError:
            return str(path_value)

    @staticmethod
    def _remove_existing_path(path_value: Path) -> None:
        if path_value.is_symlink() or path_value.is_file():
            path_value.unlink()
        elif path_value.exists():
            shutil.rmtree(path_value)

    def _copy_tree(
        self,
        source: Path,
        dest: Path,
        mode: str,
        include_globs: Sequence[str],
        exclude_globs: Sequence[str],
    ) -> None:
        dest.mkdir(parents=True, exist_ok=True)
        for root, dirs, files in os.walk(source):
            root_path = Path(root)
            rel_root = root_path.relative_to(source)
            dirs[:] = [
                dirname
                for dirname in dirs
                if not self._matches_any(rel_root / dirname, exclude_globs)
            ]
            current_dest = dest / rel_root
            current_dest.mkdir(parents=True, exist_ok=True)
            for filename in files:
                rel_file = rel_root / filename
                if self._matches_any(rel_file, exclude_globs):
                    continue
                if include_globs and not self._matches_any(rel_file, include_globs):
                    continue
                self._copy_file_basic(
                    source=root_path / filename,
                    dest=current_dest / filename,
                    mode=mode,
                )

    def _copy_file(
        self,
        source: Path,
        dest: Path,
        mode: str,
        include_globs: Sequence[str],
        exclude_globs: Sequence[str],
    ) -> None:
        rel_name = Path(source.name)
        if self._matches_any(rel_name, exclude_globs):
            raise InvalidArgumentsError(
                "source_path is excluded by exclude_globs.",
                {"source_path": str(source)},
            )
        if include_globs and not self._matches_any(rel_name, include_globs):
            raise InvalidArgumentsError(
                "source_path is filtered out by include_globs.",
                {"source_path": str(source)},
            )
        dest.parent.mkdir(parents=True, exist_ok=True)
        self._copy_file_basic(source=source, dest=dest, mode=mode)

    @staticmethod
    def _copy_file_basic(source: Path, dest: Path, mode: str) -> None:
        if mode == "copy":
            shutil.copy2(source, dest)
        elif mode == "hardlink":
            os.link(source, dest)
        else:
            raise InvalidArgumentsError("Unsupported file copy mode.", {"mode": mode})

    @staticmethod
    def _matches_any(relative_path: Path, patterns: Sequence[str]) -> bool:
        normalized = PurePosixPath(relative_path.as_posix())
        return any(normalized.match(pattern) for pattern in patterns)

    @staticmethod
    def _apply_read_only(path_value: Path) -> None:
        if path_value.is_symlink():
            return
        if path_value.is_file():
            path_value.chmod(path_value.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
            return
        for root, dirs, files in os.walk(path_value):
            root_path = Path(root)
            root_path.chmod(root_path.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
            for dirname in dirs:
                dir_path = root_path / dirname
                if dir_path.is_symlink():
                    continue
                dir_path.chmod(dir_path.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
            for filename in files:
                file_path = root_path / filename
                if file_path.is_symlink():
                    continue
                file_path.chmod(file_path.stat().st_mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))

    @staticmethod
    def _summarize_tree(path_value: Path) -> tuple[int, int, int]:
        if path_value.is_file():
            return 1, 0, path_value.stat().st_size
        file_count = 0
        dir_count = 0
        total_bytes = 0
        for root, dirs, files in os.walk(path_value):
            dir_count += len(dirs)
            for filename in files:
                file_count += 1
                total_bytes += (Path(root) / filename).stat().st_size
        return file_count, dir_count, total_bytes

    @staticmethod
    def _top_level_entries(path_value: Path) -> List[str]:
        if path_value.is_file():
            return [path_value.name]
        return sorted(entry.name for entry in path_value.iterdir())

    def _cache_marker_path(self, session_id: str, cache_key: str) -> Path:
        safe_key = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()
        return self.workspace_manager.resolve_workspace_path(
            session_id=session_id,
            relative_path=f"tmp/native_build_cache/{safe_key}.json",
            must_exist=False,
            create_parent=True,
        )


def build_default_repo_service(
    workspace_manager: Optional[SessionWorkspaceManager] = None,
) -> RepoToolService:
    """Build a repo-tool service with default budget values."""
    return RepoToolService(workspace_manager or SessionWorkspaceManager())


__all__ = [
    "DEFAULT_MAX_TOOL_CALLS",
    "DEFAULT_MAX_WALLCLOCK_S",
    "DEFAULT_PER_TOOL_TIMEOUT_S",
    "RepoToolService",
    "SessionWorkspaceManager",
    "build_default_repo_service",
]

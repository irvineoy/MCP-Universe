"""Session and workspace management for ROCm MCP tools."""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import shutil
import threading
import time
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Awaitable, Callable, Dict, List, Optional, Sequence

try:
    import yaml
except ImportError:  # pragma: no cover - exercised via error handling instead
    yaml = None


DEFAULT_BASE_DIR = "/tmp/mcpuniverse_rocm_tools"
DEFAULT_SESSION_TTL_S = 3600
DEFAULT_CLEANUP_INTERVAL_S = 60.0
DEFAULT_MAX_TOOL_CALLS = 16
DEFAULT_MAX_WALLCLOCK_S = 900
DEFAULT_PER_TOOL_TIMEOUT_S = 120
DEFAULT_SESSION_SUBDIRS = ("src", "build", "logs", "profiles", "tmp")


class ROCmToolError(RuntimeError):
    """Base exception for structured ROCm tool errors."""

    code = "rocm_tool_error"

    def __init__(self, message: str, details: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}


class InvalidArgumentsError(ROCmToolError):
    """Raised when tool arguments are invalid."""

    code = "invalid_arguments"


class SessionNotFoundError(ROCmToolError):
    """Raised when a session does not exist."""

    code = "session_not_found"


class SessionReleasedError(ROCmToolError):
    """Raised when a released session is used again."""

    code = "session_released"


class BudgetExceededError(ROCmToolError):
    """Raised when a session budget is exhausted."""

    code = "budget_exceeded"


class InvalidWorkspacePathError(ROCmToolError):
    """Raised when a workspace-relative path is invalid."""

    code = "invalid_workspace_path"


@dataclass
class ToolBudget:
    """Budget enforced for each session."""

    max_tool_calls: int
    max_wallclock_s: int
    per_tool_timeout_s: int


@dataclass
class SessionState:
    """In-memory state for a single session."""

    session_id: str
    workspace_root: str
    created_at: float
    created_monotonic: float
    last_activity_at: float
    last_activity_monotonic: float
    released_at: Optional[float]
    tool_calls_used: int
    budget: ToolBudget


@dataclass
class ToolCallContext:
    """Prepared context for a tool call after budget checks."""

    session_id: str
    workspace_root: Path
    effective_timeout_s: float
    budget_state: Dict[str, Any]


CommandRunner = Callable[
    [Sequence[str], Path, float, Optional[Dict[str, str]]],
    Awaitable[Dict[str, Any]],
]


class SessionWorkspaceManager:
    """Manage session-scoped workspaces and enforce execution budgets."""

    def __init__(
        self,
        base_dir: Optional[str] = None,
        session_ttl_s: int = DEFAULT_SESSION_TTL_S,
        cleanup_interval_s: float = DEFAULT_CLEANUP_INTERVAL_S,
        start_cleanup_thread: bool = True,
    ):
        resolved_base_dir = (
            base_dir
            or os.environ.get("MCPUNIVERSE_SESSION_BASE_DIR")
            or os.environ.get("ROCM_TOOLS_BASE_DIR", DEFAULT_BASE_DIR)
        )
        self.base_dir = Path(resolved_base_dir).resolve()
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.session_ttl_s = int(
            os.environ.get(
                "MCPUNIVERSE_SESSION_TTL_S",
                os.environ.get("ROCM_TOOLS_SESSION_TTL_S", str(session_ttl_s)),
            )
        )
        self.cleanup_interval_s = float(
            os.environ.get(
                "MCPUNIVERSE_SESSION_CLEANUP_INTERVAL_S",
                os.environ.get("ROCM_TOOLS_CLEANUP_INTERVAL_S", str(cleanup_interval_s)),
            )
        )
        self._sessions: Dict[str, SessionState] = {}
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._cleanup_thread: Optional[threading.Thread] = None

        if start_cleanup_thread:
            self._cleanup_thread = threading.Thread(
                target=self._cleanup_loop,
                name="rocm-tools-cleanup",
                daemon=True,
            )
            self._cleanup_thread.start()

    def close(self) -> None:
        """Stop the background cleanup thread."""
        self._stop_event.set()
        if self._cleanup_thread and self._cleanup_thread.is_alive():
            self._cleanup_thread.join(timeout=1.0)

    def create_session(
        self,
        max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
        max_wallclock_s: int = DEFAULT_MAX_WALLCLOCK_S,
        per_tool_timeout_s: int = DEFAULT_PER_TOOL_TIMEOUT_S,
    ) -> SessionState:
        """Create a new session-scoped workspace."""
        self._validate_positive_int(max_tool_calls, "max_tool_calls")
        self._validate_positive_int(max_wallclock_s, "max_wallclock_s")
        self._validate_positive_int(per_tool_timeout_s, "per_tool_timeout_s")

        session_id = f"rocm-session-{uuid.uuid4().hex[:12]}"
        created_at = time.time()
        created_monotonic = time.monotonic()
        workspace_root = self.base_dir / session_id
        workspace_root.mkdir(parents=True, exist_ok=False)
        for subdir in DEFAULT_SESSION_SUBDIRS:
            (workspace_root / subdir).mkdir(parents=True, exist_ok=True)

        state = SessionState(
            session_id=session_id,
            workspace_root=str(workspace_root),
            created_at=created_at,
            created_monotonic=created_monotonic,
            last_activity_at=created_at,
            last_activity_monotonic=created_monotonic,
            released_at=None,
            tool_calls_used=0,
            budget=ToolBudget(
                max_tool_calls=max_tool_calls,
                max_wallclock_s=max_wallclock_s,
                per_tool_timeout_s=per_tool_timeout_s,
            ),
        )

        with self._lock:
            self._sessions[session_id] = state
            self._persist_session(state)
        return state

    def release_session(self, session_id: str) -> SessionState:
        """Mark a session as released. TTL cleanup removes it later."""
        with self._lock:
            state = self._require_session(session_id)
            if state.released_at is None:
                now_real = time.time()
                now_mono = time.monotonic()
                state.released_at = now_real
                state.last_activity_at = now_real
                state.last_activity_monotonic = now_mono
                self._persist_session(state)
            return state

    def get_workspace_root(self, session_id: str) -> Path:
        """Return the workspace root for a session."""
        with self._lock:
            return Path(self._require_session(session_id).workspace_root)

    def get_session_state(self, session_id: str) -> SessionState:
        """Return the current state for a session."""
        with self._lock:
            return self._require_session(session_id)

    def prepare_tool_call(
        self,
        session_id: str,
        tool_name: str,
        requested_timeout_s: Optional[int] = None,
    ) -> ToolCallContext:
        """Check session validity and consume one tool-call budget unit."""
        with self._lock:
            state = self._require_session(session_id)

            if state.released_at is not None:
                raise SessionReleasedError(
                    f"Session '{session_id}' has already been released.",
                    {"session_id": session_id, "tool_name": tool_name},
                )

            now_mono = time.monotonic()
            elapsed_s = now_mono - state.created_monotonic
            remaining_wallclock_s = state.budget.max_wallclock_s - elapsed_s
            if remaining_wallclock_s <= 0:
                raise BudgetExceededError(
                    "Session wallclock budget is exhausted.",
                    {
                        "session_id": session_id,
                        "tool_name": tool_name,
                        "limit": "max_wallclock_s",
                        "elapsed_s": round(elapsed_s, 6),
                    },
                )

            if state.tool_calls_used >= state.budget.max_tool_calls:
                raise BudgetExceededError(
                    "Session tool-call budget is exhausted.",
                    {
                        "session_id": session_id,
                        "tool_name": tool_name,
                        "limit": "max_tool_calls",
                        "tool_calls_used": state.tool_calls_used,
                    },
                )

            if requested_timeout_s is None:
                requested_timeout_s = state.budget.per_tool_timeout_s
            else:
                self._validate_positive_int(requested_timeout_s, "requested_timeout_s")
                if requested_timeout_s > state.budget.per_tool_timeout_s:
                    raise BudgetExceededError(
                        "Requested timeout exceeds per-tool timeout budget.",
                        {
                            "session_id": session_id,
                            "tool_name": tool_name,
                            "requested_timeout_s": requested_timeout_s,
                            "per_tool_timeout_s": state.budget.per_tool_timeout_s,
                        },
                    )

            effective_timeout_s = min(float(requested_timeout_s), float(remaining_wallclock_s))
            if effective_timeout_s <= 0:
                raise BudgetExceededError(
                    "No remaining wallclock budget for tool execution.",
                    {
                        "session_id": session_id,
                        "tool_name": tool_name,
                        "remaining_wallclock_s": round(remaining_wallclock_s, 6),
                    },
                )

            state.tool_calls_used += 1
            state.last_activity_at = time.time()
            state.last_activity_monotonic = now_mono
            self._persist_session(state)

            return ToolCallContext(
                session_id=session_id,
                workspace_root=Path(state.workspace_root),
                effective_timeout_s=effective_timeout_s,
                budget_state=self._budget_state_locked(state),
            )

    def resolve_workspace_path(
        self,
        session_id: str,
        relative_path: str,
        *,
        must_exist: bool = False,
        create_parent: bool = False,
    ) -> Path:
        """Resolve a workspace-relative path and prevent path traversal."""
        if not isinstance(relative_path, str) or not relative_path.strip():
            raise InvalidArgumentsError("Workspace path must be a non-empty string.")
        if os.path.isabs(relative_path):
            raise InvalidWorkspacePathError(
                "Workspace paths must be relative to the session workspace.",
                {"path": relative_path},
            )

        workspace_root = self.get_workspace_root(session_id).resolve()
        resolved_path = (workspace_root / relative_path).resolve()
        if not self._is_relative_to(resolved_path, workspace_root):
            raise InvalidWorkspacePathError(
                "Workspace path escapes the session workspace.",
                {"path": relative_path},
            )

        if must_exist and not resolved_path.exists():
            raise InvalidWorkspacePathError(
                "Workspace path does not exist.",
                {"path": relative_path},
            )

        if create_parent:
            resolved_path.parent.mkdir(parents=True, exist_ok=True)
        return resolved_path

    def write_text_file(self, session_id: str, relative_path: str, content: str) -> Path:
        """Utility used by unit tests to materialize session files."""
        target_path = self.resolve_workspace_path(
            session_id,
            relative_path,
            must_exist=False,
            create_parent=True,
        )
        target_path.write_text(content, encoding="utf-8")
        with self._lock:
            state = self._require_session(session_id)
            state.last_activity_at = time.time()
            state.last_activity_monotonic = time.monotonic()
            self._persist_session(state)
        return target_path

    def cleanup_expired_sessions(self) -> List[str]:
        """Remove sessions that exceed the configured TTL."""
        with self._lock:
            now_real = time.time()
            expired_sessions = []
            for session_id, state in list(self._sessions.items()):
                if self._is_expired_locked(state, now_real):
                    expired_sessions.append(session_id)

            for session_id in expired_sessions:
                self._delete_session_locked(session_id)

        return expired_sessions

    def session_snapshot(self, session_id: str) -> Dict[str, Any]:
        """Return a public session snapshot."""
        with self._lock:
            state = self._require_session(session_id)
            return {
                "session_id": state.session_id,
                "created_at": state.created_at,
                "released_at": state.released_at,
                "workspace_layout": list(DEFAULT_SESSION_SUBDIRS),
                "budget": asdict(state.budget),
                "budget_state": self._budget_state_locked(state),
            }

    def _cleanup_loop(self) -> None:
        while not self._stop_event.wait(self.cleanup_interval_s):
            self.cleanup_expired_sessions()

    def _persist_session(self, state: SessionState) -> None:
        session_file = Path(state.workspace_root) / "session.json"
        payload = asdict(state)
        payload["budget"] = asdict(state.budget)
        session_file.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")

    def _require_session(self, session_id: str) -> SessionState:
        state = self._sessions.get(session_id)
        if state is None:
            state = self._load_session_from_disk(session_id)
            if state is not None:
                self._sessions[session_id] = state
        if state is None:
            raise SessionNotFoundError(
                f"Unknown session '{session_id}'.",
                {"session_id": session_id},
            )
        return state

    def _load_session_from_disk(self, session_id: str) -> Optional[SessionState]:
        session_file = self.base_dir / session_id / "session.json"
        if not session_file.is_file():
            return None

        try:
            payload = json.loads(session_file.read_text(encoding="utf-8"))
            budget_payload = payload["budget"]
            created_at = float(payload["created_at"])
            last_activity_at = float(payload["last_activity_at"])
            now_real = time.time()
            now_mono = time.monotonic()
            created_monotonic = now_mono - max(0.0, now_real - created_at)
            last_activity_monotonic = now_mono - max(0.0, now_real - last_activity_at)
            return SessionState(
                session_id=str(payload["session_id"]),
                workspace_root=str((self.base_dir / session_id).resolve()),
                created_at=created_at,
                created_monotonic=created_monotonic,
                last_activity_at=last_activity_at,
                last_activity_monotonic=last_activity_monotonic,
                released_at=payload.get("released_at"),
                tool_calls_used=int(payload["tool_calls_used"]),
                budget=ToolBudget(
                    max_tool_calls=int(budget_payload["max_tool_calls"]),
                    max_wallclock_s=int(budget_payload["max_wallclock_s"]),
                    per_tool_timeout_s=int(budget_payload["per_tool_timeout_s"]),
                ),
            )
        except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError):
            return None

    def _budget_state_locked(self, state: SessionState) -> Dict[str, Any]:
        elapsed_s = max(0.0, time.monotonic() - state.created_monotonic)
        remaining_wallclock_s = max(0.0, state.budget.max_wallclock_s - elapsed_s)
        remaining_tool_calls = max(0, state.budget.max_tool_calls - state.tool_calls_used)
        return {
            "max_tool_calls": state.budget.max_tool_calls,
            "tool_calls_used": state.tool_calls_used,
            "remaining_tool_calls": remaining_tool_calls,
            "max_wallclock_s": state.budget.max_wallclock_s,
            "elapsed_s": round(elapsed_s, 6),
            "remaining_wallclock_s": round(remaining_wallclock_s, 6),
            "per_tool_timeout_s": state.budget.per_tool_timeout_s,
            "released": state.released_at is not None,
        }

    def _is_expired_locked(self, state: SessionState, now_real: float) -> bool:
        last_reference = state.released_at if state.released_at is not None else state.last_activity_at
        return (now_real - last_reference) >= self.session_ttl_s

    def _delete_session_locked(self, session_id: str) -> None:
        state = self._sessions.pop(session_id, None)
        if state is None:
            return
        shutil.rmtree(state.workspace_root, ignore_errors=True)

    @staticmethod
    def _is_relative_to(path: Path, root: Path) -> bool:
        try:
            path.relative_to(root)
            return True
        except ValueError:
            return False

    @staticmethod
    def _validate_positive_int(value: int, field_name: str) -> None:
        if not isinstance(value, int) or value <= 0:
            raise InvalidArgumentsError(f"{field_name} must be a positive integer.", {field_name: value})


class ROCmToolService:
    """Business logic for the ROCm MCP tools, independent from FastMCP."""

    def __init__(
        self,
        workspace_manager: SessionWorkspaceManager,
        command_runner: Optional[CommandRunner] = None,
    ):
        self.workspace_manager = workspace_manager
        self.command_runner = command_runner or self._run_subprocess

    async def create_session(
        self,
        max_tool_calls: int = DEFAULT_MAX_TOOL_CALLS,
        max_wallclock_s: int = DEFAULT_MAX_WALLCLOCK_S,
        per_tool_timeout_s: int = DEFAULT_PER_TOOL_TIMEOUT_S,
    ) -> Dict[str, Any]:
        try:
            state = self.workspace_manager.create_session(
                max_tool_calls=max_tool_calls,
                max_wallclock_s=max_wallclock_s,
                per_tool_timeout_s=per_tool_timeout_s,
            )
        except ROCmToolError as exc:
            return self._error_response(exc)

        return {
            "ok": True,
            "session_id": state.session_id,
            "released": False,
            "workspace_layout": list(DEFAULT_SESSION_SUBDIRS),
            "budget": asdict(state.budget),
            "budget_state": self.workspace_manager.session_snapshot(state.session_id)["budget_state"],
            "error": None,
        }

    async def release_session(self, session_id: str) -> Dict[str, Any]:
        try:
            state = self.workspace_manager.release_session(session_id)
        except ROCmToolError as exc:
            return self._error_response(exc, session_id=session_id)

        return {
            "ok": True,
            "session_id": state.session_id,
            "released": True,
            "cleanup_ttl_s": self.workspace_manager.session_ttl_s,
            "budget_state": self.workspace_manager.session_snapshot(state.session_id)["budget_state"],
            "error": None,
        }

    async def rocminfo_query(
        self,
        session_id: str,
        grep_keys: Optional[List[str]] = None,
        timeout_sec: Optional[int] = None,
    ) -> Dict[str, Any]:
        if grep_keys is not None and (not isinstance(grep_keys, list) or not all(isinstance(x, str) for x in grep_keys)):
            return self._error_response(
                InvalidArgumentsError("grep_keys must be a list of strings."),
                session_id=session_id,
            )

        result = await self._execute_command(
            session_id=session_id,
            tool_name="rocminfo_query",
            argv=["rocminfo"],
            timeout_sec=timeout_sec,
        )
        if result["ok"]:
            result["matched_lines"] = self._filter_output_lines(result.get("stdout", ""), grep_keys or [])
        return result

    async def hipconfig_query(
        self,
        session_id: str,
        mode: str = "full",
        timeout_sec: Optional[int] = None,
    ) -> Dict[str, Any]:
        mode_to_args = {
            "full": ["--full"],
            "version": ["--version"],
            "path": ["--path"],
        }
        args = mode_to_args.get(mode)
        if args is None:
            return self._error_response(
                InvalidArgumentsError(
                    "Unsupported hipconfig mode.",
                    {"mode": mode, "supported_modes": sorted(mode_to_args)},
                ),
                session_id=session_id,
            )

        result = await self._execute_command(
            session_id=session_id,
            tool_name="hipconfig_query",
            argv=["hipconfig", *args],
            timeout_sec=timeout_sec,
        )
        if result["ok"]:
            result["mode"] = mode
        return result

    async def hipcc_compile(
        self,
        session_id: str,
        source_files: List[str],
        output_path: str,
        hip_arch: Optional[str] = None,
        extra_flags: Optional[List[str]] = None,
        timeout_sec: int = DEFAULT_PER_TOOL_TIMEOUT_S,
    ) -> Dict[str, Any]:
        if not isinstance(source_files, list) or not source_files or not all(isinstance(x, str) for x in source_files):
            return self._error_response(
                InvalidArgumentsError("source_files must be a non-empty list of strings."),
                session_id=session_id,
            )
        if not isinstance(output_path, str) or not output_path.strip():
            return self._error_response(
                InvalidArgumentsError("output_path must be a non-empty string."),
                session_id=session_id,
            )
        if extra_flags is not None and (not isinstance(extra_flags, list) or not all(isinstance(x, str) for x in extra_flags)):
            return self._error_response(
                InvalidArgumentsError("extra_flags must be a list of strings."),
                session_id=session_id,
            )
        if hip_arch is not None and (not isinstance(hip_arch, str) or not hip_arch.strip()):
            return self._error_response(
                InvalidArgumentsError("hip_arch must be a non-empty string when provided."),
                session_id=session_id,
            )

        try:
            resolved_sources = [
                self.workspace_manager.resolve_workspace_path(session_id, source_file, must_exist=True)
                for source_file in source_files
            ]
            resolved_output = self.workspace_manager.resolve_workspace_path(
                session_id,
                output_path,
                must_exist=False,
                create_parent=True,
            )
        except ROCmToolError as exc:
            return self._error_response(exc, session_id=session_id)

        workspace_root = self.workspace_manager.get_workspace_root(session_id)
        argv = ["hipcc", *[str(path.relative_to(workspace_root)) for path in resolved_sources]]
        if hip_arch:
            argv.append(f"--offload-arch={hip_arch}")
        if extra_flags:
            argv.extend(extra_flags)
        argv.extend(["-o", str(resolved_output.relative_to(workspace_root))])

        result = await self._execute_command(
            session_id=session_id,
            tool_name="hipcc_compile",
            argv=argv,
            timeout_sec=timeout_sec,
            artifact_paths=[output_path],
        )

        if result["ok"]:
            output_artifact = next((artifact for artifact in result["artifacts"] if artifact["path"] == output_path), None)
            if output_artifact is None or not output_artifact["exists"]:
                result["ok"] = False
                result["error"] = {
                    "code": "expected_artifact_missing",
                    "message": "hipcc completed successfully but the expected output binary was not created.",
                    "details": {"output_path": output_path},
                }
            else:
                result["compiled_binary"] = output_path
                result["source_files"] = source_files
                result["hip_arch"] = hip_arch
        return result

    async def rocm_agent_enumerator_query(
        self,
        session_id: str,
        timeout_sec: Optional[int] = None,
    ) -> Dict[str, Any]:
        result = await self._execute_command(
            session_id=session_id,
            tool_name="rocm_agent_enumerator_query",
            argv=["rocm_agent_enumerator"],
            timeout_sec=timeout_sec,
        )
        if result["ok"]:
            raw_agents = [line.strip() for line in result.get("stdout", "").splitlines() if line.strip()]
            deduped_agents = list(dict.fromkeys(raw_agents))
            gpu_arches = [agent for agent in deduped_agents if agent.startswith("gfx") and agent != "gfx000"]
            result["agents"] = deduped_agents
            result["gpu_arches"] = gpu_arches
            result["default_arch"] = gpu_arches[0] if gpu_arches else (deduped_agents[0] if deduped_agents else None)
        return result

    async def amd_smi_query(
        self,
        session_id: str,
        mode: str = "metric",
        device: str = "all",
        timeout_sec: Optional[int] = None,
    ) -> Dict[str, Any]:
        if not isinstance(device, str) or not device.strip():
            return self._error_response(
                InvalidArgumentsError("device must be a non-empty string."),
                session_id=session_id,
            )

        mode_to_args = {
            "version": ["version"],
            "list": ["list", "-e", "-g", device],
            "static": ["static", "-g", device],
            "metric": ["metric", "-u", "-p", "-t", "-g", device],
            "process": ["process", "-g", device],
            "topology": ["topology", "-g", device],
        }
        argv = mode_to_args.get(mode)
        if argv is None:
            return self._error_response(
                InvalidArgumentsError(
                    "Unsupported amd-smi mode.",
                    {"mode": mode, "supported_modes": sorted(mode_to_args)},
                ),
                session_id=session_id,
            )

        result = await self._execute_command(
            session_id=session_id,
            tool_name="amd_smi_query",
            argv=["amd-smi", *argv],
            timeout_sec=timeout_sec,
        )
        if result["ok"]:
            result["mode"] = mode
            result["device"] = None if mode == "version" else device
        return result

    async def rocm_smi_query(
        self,
        session_id: str,
        mode: str = "overview",
        timeout_sec: Optional[int] = None,
    ) -> Dict[str, Any]:
        mode_to_args = {
            "overview": ["-a"],
            "product_and_usage": ["--showproductname", "-i", "-u", "-t"],
            "topology_json": ["--showtopo", "--json"],
            "metrics_json": ["--showmetrics", "--json"],
        }
        args = mode_to_args.get(mode)
        if args is None:
            return self._error_response(
                InvalidArgumentsError(
                    "Unsupported rocm-smi mode.",
                    {"mode": mode, "supported_modes": sorted(mode_to_args)},
                ),
                session_id=session_id,
            )

        result = await self._execute_command(
            session_id=session_id,
            tool_name="rocm_smi_query",
            argv=["rocm-smi", *args],
            timeout_sec=timeout_sec,
        )
        if result["ok"]:
            result["mode"] = mode
        return result

    async def task_phase_run(
        self,
        session_id: str,
        phase: str,
        config_path: str = "config.yaml",
        extra_env: Optional[Dict[str, str]] = None,
        timeout_sec: Optional[int] = None,
    ) -> Dict[str, Any]:
        if phase not in {"compile", "correctness", "performance"}:
            return self._error_response(
                InvalidArgumentsError(
                    "Unsupported task phase.",
                    {"phase": phase, "supported_phases": ["compile", "correctness", "performance"]},
                ),
                session_id=session_id,
            )
        env_error = self._validate_env_mapping(extra_env)
        if env_error is not None:
            return self._error_response(env_error, session_id=session_id)

        try:
            config_file = self.workspace_manager.resolve_workspace_path(
                session_id,
                config_path,
                must_exist=True,
            )
            if yaml is None:
                raise InvalidArgumentsError(
                    "PyYAML is required for task_phase_run but is not installed in the MCP server environment."
                )
            config_data = yaml.safe_load(config_file.read_text(encoding="utf-8")) or {}
        except ROCmToolError as exc:
            return self._error_response(exc, session_id=session_id)
        except Exception as exc:  # pylint: disable=broad-exception-caught
            return self._error_response(
                InvalidArgumentsError(
                    "Failed to parse task config.",
                    {"config_path": config_path, "error": str(exc)},
                ),
                session_id=session_id,
            )

        command_key = f"{phase}_command"
        command_value = config_data.get(command_key)
        if isinstance(command_value, str):
            command_text = command_value
        elif isinstance(command_value, list) and len(command_value) == 1 and isinstance(command_value[0], str):
            command_text = command_value[0]
        else:
            return self._error_response(
                InvalidArgumentsError(
                    "Task config must provide exactly one command string for the requested phase.",
                    {"config_path": config_path, "phase": phase, "command_key": command_key},
                ),
                session_id=session_id,
            )

        command_argv = shlex.split(command_text)
        if not command_argv:
            return self._error_response(
                InvalidArgumentsError(
                    "Resolved task command is empty.",
                    {"config_path": config_path, "phase": phase, "command_key": command_key},
                ),
                session_id=session_id,
            )

        workspace_root = self.workspace_manager.get_workspace_root(session_id)
        config_dir = config_file.parent
        report_path = str((config_dir / "build" / f"{phase}_report.json").relative_to(workspace_root))

        result = await self._execute_command(
            session_id=session_id,
            tool_name="task_phase_run",
            argv=command_argv,
            timeout_sec=timeout_sec,
            artifact_paths=[report_path],
            cwd_path=config_dir,
            env=self._build_command_env(
                base_env=extra_env,
                working_dir=config_dir,
            ),
        )
        result["phase"] = phase
        result["config_path"] = str(config_file.relative_to(workspace_root))
        result["resolved_command"] = command_argv
        if extra_env:
            result["extra_env"] = dict(extra_env)

        parsed_report = self._read_json_artifact(session_id, report_path)
        if parsed_report is not None:
            result["report_path"] = report_path
            result["parsed_report"] = parsed_report
        return result

    async def rocprofv3_profile(
        self,
        session_id: str,
        command: List[str],
        output_dir: str = "profiles/rocprofv3",
        working_dir: Optional[str] = None,
        profiler_args: Optional[List[str]] = None,
        extra_env: Optional[Dict[str, str]] = None,
        timeout_sec: int = DEFAULT_PER_TOOL_TIMEOUT_S,
    ) -> Dict[str, Any]:
        validation_error = self._validate_string_list(command, "command", allow_empty=False)
        if validation_error is not None:
            return self._error_response(validation_error, session_id=session_id)
        if not isinstance(output_dir, str) or not output_dir.strip():
            return self._error_response(
                InvalidArgumentsError("output_dir must be a non-empty string."),
                session_id=session_id,
            )
        validation_error = self._validate_string_list(profiler_args, "profiler_args", allow_empty=True)
        if validation_error is not None:
            return self._error_response(validation_error, session_id=session_id)
        env_error = self._validate_env_mapping(extra_env)
        if env_error is not None:
            return self._error_response(env_error, session_id=session_id)

        try:
            resolved_output_dir = self.workspace_manager.resolve_workspace_path(
                session_id,
                output_dir,
                must_exist=False,
                create_parent=True,
            )
            resolved_output_dir.mkdir(parents=True, exist_ok=True)
            resolved_working_dir = self._resolve_optional_working_dir(
                session_id=session_id,
                working_dir=working_dir,
            )
        except ROCmToolError as exc:
            return self._error_response(exc, session_id=session_id)

        effective_profiler_args = list(profiler_args or ["--kernel-trace", "--summary"])
        argv = [
            "rocprofv3",
            *effective_profiler_args,
            "-d",
            str(resolved_output_dir),
            "--",
            *command,
        ]
        result = await self._execute_command(
            session_id=session_id,
            tool_name="rocprofv3_profile",
            argv=argv,
            timeout_sec=timeout_sec,
            artifact_paths=[output_dir],
            cwd_path=resolved_working_dir,
            env=self._build_command_env(
                base_env=extra_env,
                working_dir=resolved_working_dir,
            ),
        )
        if result["ok"]:
            result["profile_command"] = command
            result["profiler_args"] = effective_profiler_args
            result["output_dir"] = output_dir
            if working_dir is not None:
                result["working_dir"] = working_dir
            if extra_env:
                result["extra_env"] = dict(extra_env)
        return result

    async def rocprof_compute_analyze(
        self,
        session_id: str,
        command: List[str],
        output_dir: str = "profiles/rocprof_compute",
        working_dir: Optional[str] = None,
        workload_name: Optional[str] = None,
        profile_args: Optional[List[str]] = None,
        analyze_args: Optional[List[str]] = None,
        extra_env: Optional[Dict[str, str]] = None,
        timeout_sec: int = 180,
    ) -> Dict[str, Any]:
        validation_error = self._validate_string_list(command, "command", allow_empty=False)
        if validation_error is not None:
            return self._error_response(validation_error, session_id=session_id)
        if not isinstance(output_dir, str) or not output_dir.strip():
            return self._error_response(
                InvalidArgumentsError("output_dir must be a non-empty string."),
                session_id=session_id,
            )
        if workload_name is not None and (not isinstance(workload_name, str) or not workload_name.strip()):
            return self._error_response(
                InvalidArgumentsError("workload_name must be a non-empty string when provided."),
                session_id=session_id,
            )
        validation_error = self._validate_string_list(profile_args, "profile_args", allow_empty=True)
        if validation_error is not None:
            return self._error_response(validation_error, session_id=session_id)
        validation_error = self._validate_string_list(analyze_args, "analyze_args", allow_empty=True)
        if validation_error is not None:
            return self._error_response(validation_error, session_id=session_id)
        env_error = self._validate_env_mapping(extra_env)
        if env_error is not None:
            return self._error_response(env_error, session_id=session_id)
        effective_workload_name = workload_name or Path(output_dir).name or "rocprof_compute"
        if "/" in effective_workload_name:
            return self._error_response(
                InvalidArgumentsError('workload_name must not contain "/".'),
                session_id=session_id,
            )

        try:
            resolved_output_dir = self.workspace_manager.resolve_workspace_path(
                session_id,
                output_dir,
                must_exist=False,
                create_parent=True,
            )
            resolved_output_dir.mkdir(parents=True, exist_ok=True)
            call_context = self.workspace_manager.prepare_tool_call(
                session_id=session_id,
                tool_name="rocprof_compute_analyze",
                requested_timeout_s=timeout_sec,
            )
            resolved_working_dir = self._resolve_optional_working_dir(
                session_id=session_id,
                working_dir=working_dir,
            )
        except ROCmToolError as exc:
            return self._error_response(exc, session_id=session_id)

        effective_profile_args = list(profile_args or [])
        if "--format-rocprof-output" not in effective_profile_args:
            effective_profile_args.extend(["--format-rocprof-output", "rocpd"])
        effective_analyze_args = list(analyze_args or ["--list-stats"])
        effective_env = self._build_command_env(
            base_env=extra_env,
            working_dir=resolved_working_dir,
        )

        profile_argv = [
            "rocprof-compute",
            "profile",
            "-n",
            effective_workload_name,
            "-p",
            str(resolved_output_dir),
            *effective_profile_args,
            "--",
            *command,
        ]
        profile_raw_result = await self.command_runner(
            profile_argv,
            resolved_working_dir,
            call_context.effective_timeout_s,
            effective_env,
        )
        profile_result = self._build_subcommand_result(profile_argv, profile_raw_result)

        analysis_result = None
        if profile_result["ok"]:
            remaining_timeout = max(
                0.001,
                call_context.effective_timeout_s - float(profile_result.get("elapsed_s") or 0.0),
            )
            analysis_argv = [
                "rocprof-compute",
                "analyze",
                "-p",
                str(resolved_output_dir),
                *effective_analyze_args,
            ]
            analysis_raw_result = await self.command_runner(
                analysis_argv,
                resolved_working_dir,
                remaining_timeout,
                effective_env,
            )
            analysis_result = self._build_subcommand_result(analysis_argv, analysis_raw_result)

        top_level_ok = profile_result["ok"] and (analysis_result is None or analysis_result["ok"])
        top_level_error = None
        if not profile_result["ok"]:
            top_level_error = profile_result["error"]
        elif analysis_result is not None and not analysis_result["ok"]:
            top_level_error = analysis_result["error"]

        result = {
            "ok": top_level_ok,
            "session_id": session_id,
            "tool_name": "rocprof_compute_analyze",
            "workload_name": effective_workload_name,
            "profile_command": command,
            "output_dir": output_dir,
            "profile_args": effective_profile_args,
            "analyze_args": effective_analyze_args,
            "budget_state": call_context.budget_state,
            "artifacts": self._collect_artifacts(session_id, [output_dir]),
            "profile_result": profile_result,
            "analysis_result": analysis_result,
            "error": top_level_error,
        }
        if extra_env:
            result["extra_env"] = dict(extra_env)
        if working_dir is not None:
            result["working_dir"] = working_dir
        return result

    async def benchmark_compare(
        self,
        session_id: str,
        current_report_path: Optional[str] = None,
        baseline_report_path: Optional[str] = None,
        current_metrics: Optional[Dict[str, Any]] = None,
        baseline_metrics: Optional[Dict[str, Any]] = None,
        metric_path: str = "/summary/median_ms",
        metric_name: str = "execution_time_ms",
        lower_is_better: bool = True,
        min_samples: int = 1,
    ) -> Dict[str, Any]:
        if current_report_path is None and current_metrics is None:
            return self._error_response(
                InvalidArgumentsError(
                    "Provide either current_report_path or current_metrics for benchmark comparison."
                ),
                session_id=session_id,
            )
        if baseline_report_path is None and baseline_metrics is None:
            return self._error_response(
                InvalidArgumentsError(
                    "Provide either baseline_report_path or baseline_metrics for benchmark comparison."
                ),
                session_id=session_id,
            )
        if not isinstance(metric_path, str) or not metric_path.startswith("/"):
            return self._error_response(
                InvalidArgumentsError("metric_path must be a JSON pointer string starting with '/'."),
                session_id=session_id,
            )
        if not isinstance(metric_name, str) or not metric_name.strip():
            return self._error_response(
                InvalidArgumentsError("metric_name must be a non-empty string."),
                session_id=session_id,
            )
        if not isinstance(lower_is_better, bool):
            return self._error_response(
                InvalidArgumentsError("lower_is_better must be a boolean."),
                session_id=session_id,
            )
        if not isinstance(min_samples, int) or min_samples <= 0:
            return self._error_response(
                InvalidArgumentsError("min_samples must be a positive integer."),
                session_id=session_id,
            )
        if current_metrics is not None and not isinstance(current_metrics, dict):
            return self._error_response(
                InvalidArgumentsError("current_metrics must be a dictionary when provided."),
                session_id=session_id,
            )
        if baseline_metrics is not None and not isinstance(baseline_metrics, dict):
            return self._error_response(
                InvalidArgumentsError("baseline_metrics must be a dictionary when provided."),
                session_id=session_id,
            )

        try:
            call_context = self.workspace_manager.prepare_tool_call(
                session_id=session_id,
                tool_name="benchmark_compare",
            )
            resolved_current_metrics = current_metrics or self._require_json_artifact(
                session_id=session_id,
                artifact_path=current_report_path,
            )
            resolved_baseline_metrics = baseline_metrics or self._require_json_artifact(
                session_id=session_id,
                artifact_path=baseline_report_path,
            )
            current_value = self._extract_numeric_json_pointer(resolved_current_metrics, metric_path)
            baseline_value = self._extract_numeric_json_pointer(resolved_baseline_metrics, metric_path)
        except ROCmToolError as exc:
            return self._error_response(exc, session_id=session_id)

        delta = current_value - baseline_value
        delta_pct = None if baseline_value == 0 else (delta / baseline_value) * 100.0
        ratio = None if baseline_value == 0 else current_value / baseline_value
        speedup = self._compute_speedup(
            baseline_value=baseline_value,
            current_value=current_value,
            lower_is_better=lower_is_better,
        )
        current_samples = self._extract_sample_count(resolved_current_metrics)
        baseline_samples = self._extract_sample_count(resolved_baseline_metrics)
        stable = self._is_stable_compare(current_samples, baseline_samples, min_samples)

        current_source = (
            "current_metrics" if current_metrics is not None else current_report_path
        )
        baseline_source = (
            "baseline_metrics" if baseline_metrics is not None else baseline_report_path
        )
        ratio_text = "n/a" if ratio is None else f"{ratio:.6f}"
        speedup_text = "n/a" if speedup is None else f"{speedup:.6f}x"
        compare_summary = (
            f"{metric_name}: baseline={baseline_value:.6f}, current={current_value:.6f}, "
            f"ratio={ratio_text}, speedup={speedup_text}, stable={stable}"
        )

        return {
            "ok": True,
            "session_id": session_id,
            "tool_name": "benchmark_compare",
            "metric_name": metric_name,
            "metric_path": metric_path,
            "baseline_value": baseline_value,
            "current_value": current_value,
            "delta": delta,
            "delta_pct": delta_pct,
            "ratio": ratio,
            "speedup": speedup,
            "lower_is_better": lower_is_better,
            "samples": {
                "baseline": baseline_samples,
                "current": current_samples,
            },
            "stable": stable,
            "min_samples": min_samples,
            "current_source": current_source,
            "baseline_source": baseline_source,
            "compare_summary": compare_summary,
            "budget_state": call_context.budget_state,
            "artifacts": self._collect_artifacts(
                session_id,
                [path for path in [current_report_path, baseline_report_path] if path],
            ),
            "error": None,
        }

    async def _execute_command(
        self,
        session_id: str,
        tool_name: str,
        argv: Sequence[str],
        timeout_sec: Optional[int] = None,
        artifact_paths: Optional[List[str]] = None,
        cwd_path: Optional[Path] = None,
        env: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        try:
            call_context = self.workspace_manager.prepare_tool_call(
                session_id=session_id,
                tool_name=tool_name,
                requested_timeout_s=timeout_sec,
            )
        except ROCmToolError as exc:
            return self._error_response(exc, session_id=session_id)

        command_result = await self.command_runner(
            argv,
            cwd_path or call_context.workspace_root,
            call_context.effective_timeout_s,
            env,
        )

        result = {
            "ok": bool(command_result.get("ok", False)),
            "session_id": session_id,
            "tool_name": tool_name,
            "command": list(argv),
            "stdout": command_result.get("stdout", ""),
            "stderr": command_result.get("stderr", ""),
            "exit_code": command_result.get("exit_code"),
            "timed_out": bool(command_result.get("timed_out", False)),
            "elapsed_s": command_result.get("elapsed_s"),
            "budget_state": call_context.budget_state,
            "artifacts": self._collect_artifacts(session_id, artifact_paths or []),
            "error": command_result.get("error"),
        }
        return result

    def _collect_artifacts(self, session_id: str, artifact_paths: List[str]) -> List[Dict[str, Any]]:
        artifacts = []
        for artifact_path in artifact_paths:
            try:
                resolved = self.workspace_manager.resolve_workspace_path(
                    session_id,
                    artifact_path,
                    must_exist=False,
                    create_parent=False,
                )
                exists = resolved.exists()
                artifacts.append({
                    "path": artifact_path,
                    "exists": exists,
                    "is_dir": resolved.is_dir() if exists else False,
                    "size_bytes": resolved.stat().st_size if exists else None,
                })
            except ROCmToolError as exc:
                artifacts.append({
                    "path": artifact_path,
                    "exists": False,
                    "is_dir": False,
                    "size_bytes": None,
                    "error": {
                        "code": exc.code,
                        "message": exc.message,
                        "details": exc.details,
                    },
                })
        return artifacts

    @staticmethod
    def _filter_output_lines(output: str, grep_keys: List[str]) -> List[str]:
        if not grep_keys:
            return []
        lowered_keys = [key.lower() for key in grep_keys]
        matched_lines = []
        for line in output.splitlines():
            if any(key in line.lower() for key in lowered_keys):
                matched_lines.append(line)
        return matched_lines

    @staticmethod
    async def _run_subprocess(
        argv: Sequence[str],
        cwd: Path,
        timeout_s: float,
        extra_env: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        start = time.monotonic()
        env = os.environ.copy()
        if extra_env:
            env.update(extra_env)
        try:
            process = await asyncio.create_subprocess_exec(
                *argv,
                cwd=str(cwd),
                env=env,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except FileNotFoundError as exc:
            return {
                "ok": False,
                "stdout": "",
                "stderr": str(exc),
                "exit_code": 127,
                "timed_out": False,
                "elapsed_s": round(time.monotonic() - start, 6),
                "error": {
                    "code": "command_not_found",
                    "message": f"Command '{argv[0]}' is not available on the remote host.",
                    "details": {"command": list(argv)},
                },
            }
        except Exception as exc:  # pylint: disable=broad-exception-caught
            return {
                "ok": False,
                "stdout": "",
                "stderr": str(exc),
                "exit_code": None,
                "timed_out": False,
                "elapsed_s": round(time.monotonic() - start, 6),
                "error": {
                    "code": "subprocess_start_failed",
                    "message": "Failed to start the subprocess.",
                    "details": {"command": list(argv)},
                },
            }

        try:
            stdout, stderr = await asyncio.wait_for(process.communicate(), timeout=timeout_s)
        except asyncio.TimeoutError:
            process.kill()
            stdout, stderr = await process.communicate()
            return {
                "ok": False,
                "stdout": stdout.decode("utf-8", errors="replace"),
                "stderr": stderr.decode("utf-8", errors="replace"),
                "exit_code": None,
                "timed_out": True,
                "elapsed_s": round(time.monotonic() - start, 6),
                "error": {
                    "code": "tool_timeout",
                    "message": "Tool execution exceeded the effective timeout.",
                    "details": {"effective_timeout_s": round(timeout_s, 6), "command": list(argv)},
                },
            }

        elapsed_s = round(time.monotonic() - start, 6)
        decoded_stdout = stdout.decode("utf-8", errors="replace")
        decoded_stderr = stderr.decode("utf-8", errors="replace")
        if process.returncode != 0:
            return {
                "ok": False,
                "stdout": decoded_stdout,
                "stderr": decoded_stderr,
                "exit_code": process.returncode,
                "timed_out": False,
                "elapsed_s": elapsed_s,
                "error": {
                    "code": "command_failed",
                    "message": "The command exited with a non-zero status code.",
                    "details": {"command": list(argv), "exit_code": process.returncode},
                },
            }

        return {
            "ok": True,
            "stdout": decoded_stdout,
            "stderr": decoded_stderr,
            "exit_code": process.returncode,
            "timed_out": False,
            "elapsed_s": elapsed_s,
            "error": None,
        }

    def _read_json_artifact(self, session_id: str, artifact_path: str) -> Optional[Any]:
        # This helper is only used after command completion, so it should never affect tool budgets.
        try:
            resolved = self.workspace_manager.resolve_workspace_path(
                session_id,
                artifact_path,
                must_exist=True,
            )
            return json.loads(resolved.read_text(encoding="utf-8"))
        except (ROCmToolError, json.JSONDecodeError, OSError):
            return None

    def _require_json_artifact(self, session_id: str, artifact_path: Optional[str]) -> Dict[str, Any]:
        if not isinstance(artifact_path, str) or not artifact_path.strip():
            raise InvalidArgumentsError("artifact_path must be a non-empty string.")
        parsed = self._read_json_artifact(session_id, artifact_path)
        if not isinstance(parsed, dict):
            raise InvalidArgumentsError(
                "Benchmark report must be a JSON object.",
                {"artifact_path": artifact_path},
            )
        return parsed

    @staticmethod
    def _build_subcommand_result(argv: Sequence[str], command_result: Dict[str, Any]) -> Dict[str, Any]:
        return {
            "ok": bool(command_result.get("ok", False)),
            "command": list(argv),
            "stdout": command_result.get("stdout", ""),
            "stderr": command_result.get("stderr", ""),
            "exit_code": command_result.get("exit_code"),
            "timed_out": bool(command_result.get("timed_out", False)),
            "elapsed_s": command_result.get("elapsed_s"),
            "error": command_result.get("error"),
        }

    @staticmethod
    def _validate_string_list(
        value: Optional[List[str]],
        field_name: str,
        *,
        allow_empty: bool,
    ) -> Optional[ROCmToolError]:
        if value is None:
            if allow_empty:
                return None
            return InvalidArgumentsError(f"{field_name} must be provided as a non-empty list of strings.")
        if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
            return InvalidArgumentsError(f"{field_name} must be a list of non-empty strings.")
        if not allow_empty and not value:
            return InvalidArgumentsError(f"{field_name} must be a non-empty list of strings.")
        return None

    def _resolve_optional_working_dir(
        self,
        session_id: str,
        working_dir: Optional[str],
    ) -> Path:
        workspace_root = self.workspace_manager.get_workspace_root(session_id)
        if working_dir is None:
            return workspace_root
        resolved = self.workspace_manager.resolve_workspace_path(
            session_id,
            working_dir,
            must_exist=True,
        )
        if not resolved.is_dir():
            raise InvalidWorkspacePathError(
                "working_dir must resolve to a directory inside the session workspace.",
                {"path": working_dir},
            )
        return resolved

    def _build_command_env(
        self,
        base_env: Optional[Dict[str, str]],
        working_dir: Path,
    ) -> Dict[str, str]:
        env = dict(base_env or {})
        if "TORCH_EXTENSIONS_DIR" not in env:
            torch_extensions_dir = working_dir / ".torch_extensions"
            torch_extensions_dir.mkdir(parents=True, exist_ok=True)
            env["TORCH_EXTENSIONS_DIR"] = str(torch_extensions_dir)
        return env

    @staticmethod
    def _validate_env_mapping(value: Optional[Dict[str, str]]) -> Optional[ROCmToolError]:
        if value is None:
            return None
        if not isinstance(value, dict):
            return InvalidArgumentsError("extra_env must be a dictionary of string keys and values.")
        for key, item in value.items():
            if not isinstance(key, str) or not key:
                return InvalidArgumentsError("extra_env keys must be non-empty strings.")
            if not isinstance(item, str):
                return InvalidArgumentsError("extra_env values must be strings.")
        return None

    @staticmethod
    def _extract_numeric_json_pointer(document: Any, pointer: str) -> float:
        target = ROCmToolService._resolve_json_pointer(document, pointer)
        if isinstance(target, bool) or not isinstance(target, (int, float)):
            raise InvalidArgumentsError(
                "Resolved benchmark metric is not numeric.",
                {"metric_path": pointer, "resolved_type": type(target).__name__},
            )
        return float(target)

    @staticmethod
    def _resolve_json_pointer(document: Any, pointer: str) -> Any:
        if pointer == "":
            return document
        if not pointer.startswith("/"):
            raise InvalidArgumentsError("JSON pointer must start with '/'.", {"pointer": pointer})

        current = document
        for raw_part in pointer.split("/")[1:]:
            part = raw_part.replace("~1", "/").replace("~0", "~")
            if isinstance(current, list):
                try:
                    index = int(part)
                except ValueError as exc:
                    raise InvalidArgumentsError(
                        "JSON pointer path segment is not a valid list index.",
                        {"pointer": pointer, "segment": part},
                    ) from exc
                if index < 0 or index >= len(current):
                    raise InvalidArgumentsError(
                        "JSON pointer list index is out of range.",
                        {"pointer": pointer, "segment": part},
                    )
                current = current[index]
            elif isinstance(current, dict):
                if part not in current:
                    raise InvalidArgumentsError(
                        "JSON pointer key not found in artifact.",
                        {"pointer": pointer, "segment": part},
                    )
                current = current[part]
            else:
                raise InvalidArgumentsError(
                    "JSON pointer traverses a non-container value.",
                    {"pointer": pointer, "segment": part},
                )
        return current

    @staticmethod
    def _extract_sample_count(document: Dict[str, Any]) -> Optional[int]:
        candidates = [
            document.get("sample_count"),
            document.get("num_samples"),
            document.get("count"),
        ]
        summary = document.get("summary")
        if isinstance(summary, dict):
            candidates.extend(
                [
                    summary.get("sample_count"),
                    summary.get("num_samples"),
                    summary.get("count"),
                ]
            )
        for candidate in candidates:
            if isinstance(candidate, bool):
                continue
            if isinstance(candidate, int) and candidate >= 0:
                return candidate
            if isinstance(candidate, float) and candidate >= 0 and candidate.is_integer():
                return int(candidate)
        return None

    @staticmethod
    def _is_stable_compare(
        current_samples: Optional[int],
        baseline_samples: Optional[int],
        min_samples: int,
    ) -> bool:
        if current_samples is None or baseline_samples is None:
            return min_samples <= 1
        return current_samples >= min_samples and baseline_samples >= min_samples

    @staticmethod
    def _compute_speedup(
        baseline_value: float,
        current_value: float,
        lower_is_better: bool,
    ) -> Optional[float]:
        if baseline_value <= 0 or current_value <= 0:
            return None
        if lower_is_better:
            return baseline_value / current_value
        return current_value / baseline_value

    def _error_response(self, exc: ROCmToolError, session_id: Optional[str] = None) -> Dict[str, Any]:
        resolved_session_id = session_id or exc.details.get("session_id")
        budget_state = None
        if resolved_session_id:
            try:
                budget_state = self.workspace_manager.session_snapshot(resolved_session_id)["budget_state"]
            except ROCmToolError:
                budget_state = None

        response = {
            "ok": False,
            "session_id": resolved_session_id,
            "error": {
                "code": exc.code,
                "message": exc.message,
                "details": exc.details,
            },
        }
        if budget_state is not None:
            response["budget_state"] = budget_state
        return response

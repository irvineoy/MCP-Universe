import json
import tempfile
import unittest
from pathlib import Path

from mcpuniverse.mcp.servers.repo_tools.server import build_server
from mcpuniverse.mcp.servers.repo_tools.service import RepoToolService
from mcpuniverse.mcp.servers.rocm_tools.workspace_manager import SessionWorkspaceManager


def _extract_payload(result):
    if isinstance(result, dict):
        return result
    if isinstance(result, list) and result:
        first = result[0]
        if hasattr(first, "data"):
            return first.data
        if hasattr(first, "text"):
            return json.loads(first.text)
    if hasattr(result, "content") and result.content:
        first = result.content[0]
        if hasattr(first, "data"):
            return first.data
        if hasattr(first, "text"):
            return json.loads(first.text)
    raise AssertionError(f"Unable to extract payload from result: {result!r}")


class TestRepoToolsServer(unittest.IsolatedAsyncioTestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.workspace_manager = SessionWorkspaceManager(
            base_dir=self.temp_dir.name,
            session_ttl_s=60,
            cleanup_interval_s=3600.0,
            start_cleanup_thread=False,
        )
        self.host_source = Path(self.temp_dir.name) / "host_source"
        (self.host_source / "pkg").mkdir(parents=True, exist_ok=True)
        (self.host_source / "pkg" / "__init__.py").write_text("", encoding="utf-8")
        (self.host_source / "pkg" / "kernel.py").write_text("print('kernel')\n", encoding="utf-8")
        (self.host_source / "notes.tmp").write_text("ignore me\n", encoding="utf-8")

    def tearDown(self):
        self.workspace_manager.close()
        self.temp_dir.cleanup()

    def _build_server(self, command_runner=None):
        service = RepoToolService(self.workspace_manager, command_runner=command_runner)
        return build_server(
            port=12345,
            workspace_manager=self.workspace_manager,
            service=service,
        )

    async def test_server_tools(self):
        server = self._build_server()
        tools = await server.list_tools()
        tool_names = {tool.name for tool in tools}

        self.assertEqual(
            tool_names,
            {
                "create_session",
                "release_session",
                "workspace_init_from_local_path",
                "workspace_read_file",
                "workspace_write_file",
                "command_run",
                "artifact_read_text",
                "artifact_read_json",
                "python_env_prepare",
                "native_build_run",
            },
        )

    async def test_workspace_init_from_local_path_copies_local_repo(self):
        server = self._build_server()
        create_payload = _extract_payload(await server.call_tool("create_session", arguments={"per_tool_timeout_s": 10}))
        session_id = create_payload["session_id"]

        payload = _extract_payload(
            await server.call_tool(
                "workspace_init_from_local_path",
                arguments={
                    "session_id": session_id,
                    "source_path": str(self.host_source),
                    "dest_path": "repo",
                    "mode": "copy",
                    "include_globs": ["**/*.py", "*.py"],
                    "exclude_globs": ["*.tmp"],
                },
            )
        )

        self.assertTrue(payload["ok"])
        self.assertEqual(payload["dest_path"], "repo")
        self.assertIn("pkg", payload["top_level_entries"])
        self.assertTrue((self.workspace_manager.get_workspace_root(session_id) / "repo" / "pkg" / "kernel.py").is_file())
        self.assertFalse((self.workspace_manager.get_workspace_root(session_id) / "repo" / "notes.tmp").exists())

    async def test_workspace_read_file_returns_requested_slice(self):
        server = self._build_server()
        create_payload = _extract_payload(await server.call_tool("create_session", arguments={"per_tool_timeout_s": 10}))
        session_id = create_payload["session_id"]
        self.workspace_manager.write_text_file(session_id, "repo/main.py", "line1\nline2\nline3\n")

        payload = _extract_payload(
            await server.call_tool(
                "workspace_read_file",
                arguments={
                    "session_id": session_id,
                    "path": "repo/main.py",
                    "start_line": 2,
                    "max_lines": 2,
                },
            )
        )

        self.assertTrue(payload["ok"])
        self.assertEqual(payload["text"], "line2\nline3")
        self.assertEqual(payload["start_line"], 2)
        self.assertEqual(payload["end_line"], 3)
        self.assertFalse(payload["is_binary"])
        self.assertIsNotNone(payload["sha256"])

    async def test_workspace_write_file_appends_with_hash_check(self):
        server = self._build_server()
        create_payload = _extract_payload(await server.call_tool("create_session", arguments={"per_tool_timeout_s": 10}))
        session_id = create_payload["session_id"]
        target = self.workspace_manager.write_text_file(session_id, "repo/config.txt", "alpha\n")
        previous_sha = __import__("hashlib").sha256(target.read_bytes()).hexdigest()

        payload = _extract_payload(
            await server.call_tool(
                "workspace_write_file",
                arguments={
                    "session_id": session_id,
                    "path": "repo/config.txt",
                    "content": "beta\n",
                    "mode": "append",
                    "expected_sha256_before": previous_sha,
                },
            )
        )

        self.assertTrue(payload["ok"])
        self.assertFalse(payload["created"])
        self.assertEqual(payload["bytes_written"], len("beta\n".encode("utf-8")))
        self.assertEqual(target.read_text(encoding="utf-8"), "alpha\nbeta\n")

    async def test_command_run_executes_with_working_dir_and_artifacts(self):
        async def fake_runner(argv, cwd, timeout_s, env):
            self.assertEqual(list(argv), ["python3", "scripts/run.py"])
            self.assertEqual(Path(cwd), self.workspace_manager.get_workspace_root(session_id) / "repo")
            self.assertEqual(timeout_s, 20.0)
            self.assertEqual(env["MY_FLAG"], "1")
            self.assertEqual(
                env["TORCH_EXTENSIONS_DIR"],
                str(self.workspace_manager.get_workspace_root(session_id) / "repo" / ".torch_extensions"),
            )
            artifact = Path(cwd) / "build" / "result.json"
            artifact.parent.mkdir(parents=True, exist_ok=True)
            artifact.write_text('{"ok": true}', encoding="utf-8")
            return {
                "ok": True,
                "stdout": "done",
                "stderr": "",
                "exit_code": 0,
                "timed_out": False,
                "elapsed_s": 0.05,
                "error": None,
            }

        server = self._build_server(command_runner=fake_runner)
        create_payload = _extract_payload(await server.call_tool("create_session", arguments={"per_tool_timeout_s": 20}))
        session_id = create_payload["session_id"]
        self.workspace_manager.write_text_file(session_id, "repo/.keep", "")

        payload = _extract_payload(
            await server.call_tool(
                "command_run",
                arguments={
                    "session_id": session_id,
                    "command": ["python3", "scripts/run.py"],
                    "working_dir": "repo",
                    "extra_env": {"MY_FLAG": "1"},
                    "timeout_sec": 20,
                    "artifact_paths": ["build/result.json"],
                },
            )
        )

        self.assertTrue(payload["ok"])
        self.assertEqual(payload["working_dir"], "repo")
        self.assertEqual(payload["stdout"], "done")
        self.assertEqual(payload["artifacts"][0]["path"], "repo/build/result.json")
        self.assertTrue(payload["artifacts"][0]["exists"])

    async def test_artifact_read_text_returns_tail(self):
        server = self._build_server()
        create_payload = _extract_payload(await server.call_tool("create_session", arguments={"per_tool_timeout_s": 10}))
        session_id = create_payload["session_id"]
        self.workspace_manager.write_text_file(session_id, "logs/run.log", "a\nb\nc\nd\n")

        payload = _extract_payload(
            await server.call_tool(
                "artifact_read_text",
                arguments={
                    "session_id": session_id,
                    "path": "logs/run.log",
                    "mode": "tail",
                    "max_lines": 2,
                },
            )
        )

        self.assertTrue(payload["ok"])
        self.assertEqual(payload["text"], "c\nd")
        self.assertEqual(payload["line_count_estimate"], 4)
        self.assertTrue(payload["truncated"])

    async def test_artifact_read_json_applies_json_pointer(self):
        server = self._build_server()
        create_payload = _extract_payload(await server.call_tool("create_session", arguments={"per_tool_timeout_s": 10}))
        session_id = create_payload["session_id"]
        self.workspace_manager.write_text_file(
            session_id,
            "build/performance_report.json",
            json.dumps({"summary": {"median_ms": 1.23}, "sample_count": 5}),
        )

        payload = _extract_payload(
            await server.call_tool(
                "artifact_read_json",
                arguments={
                    "session_id": session_id,
                    "path": "build/performance_report.json",
                    "json_pointer": "/summary/median_ms",
                },
            )
        )

        self.assertTrue(payload["ok"])
        self.assertEqual(payload["data"], 1.23)
        self.assertTrue(payload["selected_by_json_pointer"])

    async def test_python_env_prepare_runs_expected_install_steps(self):
        seen = []

        async def fake_runner(argv, cwd, timeout_s, env):
            seen.append((list(argv), Path(cwd), timeout_s, dict(env)))
            return {
                "ok": True,
                "stdout": "ok",
                "stderr": "",
                "exit_code": 0,
                "timed_out": False,
                "elapsed_s": 0.1,
                "error": None,
            }

        server = self._build_server(command_runner=fake_runner)
        create_payload = _extract_payload(await server.call_tool("create_session", arguments={"per_tool_timeout_s": 40}))
        session_id = create_payload["session_id"]
        self.workspace_manager.write_text_file(session_id, "repo/requirements.txt", "pytest\n")

        payload = _extract_payload(
            await server.call_tool(
                "python_env_prepare",
                arguments={
                    "session_id": session_id,
                    "working_dir": "repo",
                    "env_dir": ".venv",
                    "python_bin": "python3",
                    "requirements_files": ["requirements.txt"],
                    "packages": ["wheel"],
                    "extra_index_urls": ["https://example.com/simple"],
                    "timeout_sec": 40,
                },
            )
        )

        self.assertTrue(payload["ok"])
        self.assertEqual(len(seen), 3)
        self.assertEqual(seen[0][0], ["python3", "-m", "venv", ".venv"])
        self.assertEqual(
            seen[1][0][-2:],
            ["-r", "requirements.txt"],
        )
        self.assertIn("--extra-index-url", seen[2][0])
        self.assertEqual(payload["working_dir"], "repo")
        self.assertEqual(payload["env_dir"], "repo/.venv")
        self.assertEqual(len(payload["install_steps"]), 3)

    async def test_native_build_run_uses_cache_marker_after_first_success(self):
        seen = []

        async def fake_runner(argv, cwd, timeout_s, env):
            seen.append((list(argv), Path(cwd), timeout_s, dict(env)))
            if argv == ["cmake", "--build", "build"]:
                artifact = Path(cwd) / "build" / "output.so"
                artifact.parent.mkdir(parents=True, exist_ok=True)
                artifact.write_text("binary", encoding="utf-8")
            return {
                "ok": True,
                "stdout": "ok",
                "stderr": "",
                "exit_code": 0,
                "timed_out": False,
                "elapsed_s": 0.2,
                "error": None,
            }

        server = self._build_server(command_runner=fake_runner)
        create_payload = _extract_payload(await server.call_tool("create_session", arguments={"per_tool_timeout_s": 60}))
        session_id = create_payload["session_id"]
        self.workspace_manager.write_text_file(session_id, "repo/.keep", "")

        first_payload = _extract_payload(
            await server.call_tool(
                "native_build_run",
                arguments={
                    "session_id": session_id,
                    "working_dir": "repo",
                    "build_dir": "build",
                    "configure_command": ["cmake", "-S", ".", "-B", "build"],
                    "build_command": ["cmake", "--build", "build"],
                    "install_command": ["cmake", "--install", "build"],
                    "cache_key": "repo-build-v1",
                    "artifact_paths": ["build/output.so"],
                    "timeout_sec": 60,
                },
            )
        )

        second_payload = _extract_payload(
            await server.call_tool(
                "native_build_run",
                arguments={
                    "session_id": session_id,
                    "working_dir": "repo",
                    "build_dir": "build",
                    "configure_command": ["cmake", "-S", ".", "-B", "build"],
                    "build_command": ["cmake", "--build", "build"],
                    "install_command": ["cmake", "--install", "build"],
                    "cache_key": "repo-build-v1",
                    "artifact_paths": ["build/output.so"],
                    "timeout_sec": 60,
                },
            )
        )

        self.assertTrue(first_payload["ok"])
        self.assertFalse(first_payload["cache_hit"])
        self.assertEqual(len(seen), 3)
        self.assertEqual(seen[0][0], ["cmake", "-S", ".", "-B", "build"])
        self.assertEqual(seen[1][0], ["cmake", "--build", "build"])
        self.assertEqual(seen[2][0], ["cmake", "--install", "build"])
        self.assertTrue(first_payload["artifacts"][1]["exists"])
        self.assertTrue(second_payload["ok"])
        self.assertTrue(second_payload["cache_hit"])
        self.assertEqual(len(seen), 3)


if __name__ == "__main__":
    unittest.main()

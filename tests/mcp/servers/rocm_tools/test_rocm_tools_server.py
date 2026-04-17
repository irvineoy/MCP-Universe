import json
import tempfile
import unittest
from pathlib import Path

from mcpuniverse.mcp.servers.repo_tools.server import build_server as build_repo_server
from mcpuniverse.mcp.servers.rocm_tools.server import build_server
from mcpuniverse.mcp.servers.rocm_tools.workspace_manager import (
    ROCmToolService,
    SessionWorkspaceManager,
)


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


class TestROCmToolsServer(unittest.IsolatedAsyncioTestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.workspace_manager = SessionWorkspaceManager(
            base_dir=self.temp_dir.name,
            session_ttl_s=60,
            cleanup_interval_s=3600.0,
            start_cleanup_thread=False,
        )

    def tearDown(self):
        self.workspace_manager.close()
        self.temp_dir.cleanup()

    def _build_server(self, command_runner=None):
        service = ROCmToolService(self.workspace_manager, command_runner=command_runner)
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
                "rocminfo_query",
                "rocm_agent_enumerator_query",
                "amd_smi_query",
                "rocm_smi_query",
                "hipconfig_query",
                "hipcc_compile",
                "task_phase_run",
                "rocprofv3_profile",
                "rocprof_compute_analyze",
                "benchmark_compare",
            },
        )

    async def test_create_and_release_session(self):
        server = self._build_server()

        create_result = await server.call_tool("create_session", arguments={"max_tool_calls": 2})
        create_payload = _extract_payload(create_result)
        self.assertTrue(create_payload["ok"])
        session_id = create_payload["session_id"]

        release_result = await server.call_tool("release_session", arguments={"session_id": session_id})
        release_payload = _extract_payload(release_result)
        self.assertTrue(release_payload["ok"])
        self.assertTrue(release_payload["released"])

    async def test_rocminfo_query_filters_output(self):
        async def fake_runner(argv, cwd, timeout_s, env):
            self.assertEqual(list(argv), ["rocminfo"])
            self.assertEqual(Path(cwd), self.workspace_manager.get_workspace_root(session_id))
            self.assertEqual(timeout_s, 9.0)
            self.assertIsNone(env)
            return {
                "ok": True,
                "stdout": "Marketing Name: AMD Instinct MI300X\ngfx942\nOther line\n",
                "stderr": "",
                "exit_code": 0,
                "timed_out": False,
                "elapsed_s": 0.01,
                "error": None,
            }

        server = self._build_server(command_runner=fake_runner)
        create_payload = _extract_payload(await server.call_tool("create_session", arguments={"per_tool_timeout_s": 9}))
        session_id = create_payload["session_id"]

        result = await server.call_tool(
            "rocminfo_query",
            arguments={"session_id": session_id, "grep_keys": ["Marketing Name", "gfx"]},
        )
        payload = _extract_payload(result)

        self.assertTrue(payload["ok"])
        self.assertEqual(
            payload["matched_lines"],
            ["Marketing Name: AMD Instinct MI300X", "gfx942"],
        )

    async def test_hipconfig_query_full(self):
        async def fake_runner(argv, _cwd, timeout_s, env):
            self.assertEqual(list(argv), ["hipconfig", "--full"])
            self.assertEqual(timeout_s, 11.0)
            self.assertIsNone(env)
            return {
                "ok": True,
                "stdout": "HIP version: 6.2.0\nROCM_PATH=/opt/rocm\n",
                "stderr": "",
                "exit_code": 0,
                "timed_out": False,
                "elapsed_s": 0.02,
                "error": None,
            }

        server = self._build_server(command_runner=fake_runner)
        create_payload = _extract_payload(await server.call_tool("create_session", arguments={"per_tool_timeout_s": 11}))
        session_id = create_payload["session_id"]

        result = await server.call_tool(
            "hipconfig_query",
            arguments={"session_id": session_id, "mode": "full"},
        )
        payload = _extract_payload(result)

        self.assertTrue(payload["ok"])
        self.assertEqual(payload["mode"], "full")
        self.assertIn("HIP version", payload["stdout"])

    async def test_hipcc_compile_returns_artifact_metadata(self):
        async def fake_runner(argv, cwd, timeout_s, env):
            self.assertEqual(
                list(argv),
                ["hipcc", "src/main.hip", "--offload-arch=gfx942", "-O3", "-o", "build/main"],
            )
            self.assertEqual(timeout_s, 30.0)
            self.assertIsNone(env)
            (Path(cwd) / "build" / "main").write_text("fake-binary", encoding="utf-8")
            return {
                "ok": True,
                "stdout": "compile ok",
                "stderr": "",
                "exit_code": 0,
                "timed_out": False,
                "elapsed_s": 0.03,
                "error": None,
            }

        server = self._build_server(command_runner=fake_runner)
        create_payload = _extract_payload(await server.call_tool("create_session", arguments={"per_tool_timeout_s": 30}))
        session_id = create_payload["session_id"]
        self.workspace_manager.write_text_file(
            session_id,
            "src/main.hip",
            "#include <hip/hip_runtime.h>\nint main() { return 0; }\n",
        )

        result = await server.call_tool(
            "hipcc_compile",
            arguments={
                "session_id": session_id,
                "source_files": ["src/main.hip"],
                "output_path": "build/main",
                "hip_arch": "gfx942",
                "extra_flags": ["-O3"],
                "timeout_sec": 30,
            },
        )
        payload = _extract_payload(result)

        self.assertTrue(payload["ok"])
        self.assertEqual(payload["compiled_binary"], "build/main")
        self.assertEqual(payload["artifacts"][0]["path"], "build/main")
        self.assertTrue(payload["artifacts"][0]["exists"])

    async def test_budget_errors_are_structured(self):
        async def fake_runner(_argv, _cwd, _timeout_s, _env):
            return {
                "ok": True,
                "stdout": "ok",
                "stderr": "",
                "exit_code": 0,
                "timed_out": False,
                "elapsed_s": 0.01,
                "error": None,
            }

        server = self._build_server(command_runner=fake_runner)
        create_payload = _extract_payload(await server.call_tool("create_session", arguments={"max_tool_calls": 1}))
        session_id = create_payload["session_id"]

        first_payload = _extract_payload(await server.call_tool("rocminfo_query", arguments={"session_id": session_id}))
        self.assertTrue(first_payload["ok"])

        second_payload = _extract_payload(await server.call_tool("hipconfig_query", arguments={"session_id": session_id}))
        self.assertFalse(second_payload["ok"])
        self.assertEqual(second_payload["error"]["code"], "budget_exceeded")
        self.assertIn("budget_state", second_payload)

    async def test_rocm_agent_enumerator_query_parses_arches(self):
        async def fake_runner(argv, _cwd, timeout_s, env):
            self.assertEqual(list(argv), ["rocm_agent_enumerator"])
            self.assertEqual(timeout_s, 6.0)
            self.assertIsNone(env)
            return {
                "ok": True,
                "stdout": "gfx000\ngfx942\ngfx942\n",
                "stderr": "",
                "exit_code": 0,
                "timed_out": False,
                "elapsed_s": 0.01,
                "error": None,
            }

        server = self._build_server(command_runner=fake_runner)
        create_payload = _extract_payload(await server.call_tool("create_session", arguments={"per_tool_timeout_s": 6}))
        session_id = create_payload["session_id"]

        payload = _extract_payload(
            await server.call_tool("rocm_agent_enumerator_query", arguments={"session_id": session_id})
        )

        self.assertTrue(payload["ok"])
        self.assertEqual(payload["agents"], ["gfx000", "gfx942"])
        self.assertEqual(payload["gpu_arches"], ["gfx942"])
        self.assertEqual(payload["default_arch"], "gfx942")

    async def test_amd_smi_query_uses_safe_metric_preset(self):
        async def fake_runner(argv, _cwd, timeout_s, env):
            self.assertEqual(list(argv), ["amd-smi", "metric", "-u", "-p", "-t", "-g", "all"])
            self.assertEqual(timeout_s, 8.0)
            self.assertIsNone(env)
            return {
                "ok": True,
                "stdout": "metric ok",
                "stderr": "",
                "exit_code": 0,
                "timed_out": False,
                "elapsed_s": 0.01,
                "error": None,
            }

        server = self._build_server(command_runner=fake_runner)
        create_payload = _extract_payload(await server.call_tool("create_session", arguments={"per_tool_timeout_s": 8}))
        session_id = create_payload["session_id"]

        payload = _extract_payload(
            await server.call_tool("amd_smi_query", arguments={"session_id": session_id, "mode": "metric"})
        )

        self.assertTrue(payload["ok"])
        self.assertEqual(payload["mode"], "metric")
        self.assertEqual(payload["device"], "all")

    async def test_rocm_smi_query_uses_safe_preset(self):
        async def fake_runner(argv, _cwd, timeout_s, env):
            self.assertEqual(list(argv), ["rocm-smi", "--showtopo", "--json"])
            self.assertEqual(timeout_s, 7.0)
            self.assertIsNone(env)
            return {
                "ok": True,
                "stdout": "{\"topology\": []}",
                "stderr": "",
                "exit_code": 0,
                "timed_out": False,
                "elapsed_s": 0.01,
                "error": None,
            }

        server = self._build_server(command_runner=fake_runner)
        create_payload = _extract_payload(await server.call_tool("create_session", arguments={"per_tool_timeout_s": 7}))
        session_id = create_payload["session_id"]

        payload = _extract_payload(
            await server.call_tool("rocm_smi_query", arguments={"session_id": session_id, "mode": "topology_json"})
        )

        self.assertTrue(payload["ok"])
        self.assertEqual(payload["mode"], "topology_json")

    async def test_task_phase_run_executes_config_command_and_parses_report(self):
        async def fake_runner(argv, cwd, timeout_s, env):
            self.assertEqual(list(argv), ["python3", "scripts/task_runner.py", "performance"])
            self.assertEqual(Path(cwd), self.workspace_manager.get_workspace_root(session_id) / "task")
            self.assertEqual(timeout_s, 25.0)
            self.assertEqual(env["TRITON_PRINT_AUTOTUNING"], "1")
            self.assertEqual(
                env["TORCH_EXTENSIONS_DIR"],
                str(self.workspace_manager.get_workspace_root(session_id) / "task" / ".torch_extensions"),
            )
            report_dir = Path(cwd) / "build"
            report_dir.mkdir(parents=True, exist_ok=True)
            (report_dir / "performance_report.json").write_text(
                json.dumps({"test_cases": [{"test_case_id": "perf1", "execution_time_ms": 1.23}]}),
                encoding="utf-8",
            )
            return {
                "ok": True,
                "stdout": "Performance: 1.23 ms",
                "stderr": "",
                "exit_code": 0,
                "timed_out": False,
                "elapsed_s": 0.02,
                "error": None,
            }

        server = self._build_server(command_runner=fake_runner)
        create_payload = _extract_payload(await server.call_tool("create_session", arguments={"per_tool_timeout_s": 25}))
        session_id = create_payload["session_id"]
        self.workspace_manager.write_text_file(
            session_id,
            "task/config.yaml",
            "performance_command:\n  - python3 scripts/task_runner.py performance\n",
        )

        payload = _extract_payload(
            await server.call_tool(
                "task_phase_run",
                arguments={
                    "session_id": session_id,
                    "phase": "performance",
                    "config_path": "task/config.yaml",
                    "extra_env": {"TRITON_PRINT_AUTOTUNING": "1"},
                },
            )
        )

        self.assertTrue(payload["ok"])
        self.assertEqual(payload["phase"], "performance")
        self.assertEqual(payload["report_path"], "task/build/performance_report.json")
        self.assertEqual(payload["parsed_report"]["test_cases"][0]["execution_time_ms"], 1.23)
        self.assertEqual(payload["artifacts"][0]["path"], "task/build/performance_report.json")
        self.assertTrue(payload["artifacts"][0]["exists"])

    async def test_rocprofv3_profile_wraps_command_and_collects_output_dir(self):
        async def fake_runner(argv, cwd, timeout_s, env):
            self.assertEqual(
                list(argv),
                [
                    "rocprofv3",
                    "--kernel-trace",
                    "--summary",
                    "-d",
                    str(self.workspace_manager.get_workspace_root(session_id) / "profiles" / "rocprofv3"),
                    "--",
                    "python3",
                    "scripts/task_runner.py",
                    "performance",
                ],
            )
            self.assertEqual(Path(cwd), self.workspace_manager.get_workspace_root(session_id) / "task")
            self.assertEqual(timeout_s, 40.0)
            self.assertEqual(env["TRITON_PRINT_AUTOTUNING"], "1")
            self.assertEqual(
                env["TORCH_EXTENSIONS_DIR"],
                str(self.workspace_manager.get_workspace_root(session_id) / "task" / ".torch_extensions"),
            )
            (Path(cwd) / "profiles" / "rocprofv3").mkdir(parents=True, exist_ok=True)
            return {
                "ok": True,
                "stdout": "profile ok",
                "stderr": "",
                "exit_code": 0,
                "timed_out": False,
                "elapsed_s": 0.03,
                "error": None,
            }

        server = self._build_server(command_runner=fake_runner)
        create_payload = _extract_payload(await server.call_tool("create_session", arguments={"per_tool_timeout_s": 40}))
        session_id = create_payload["session_id"]
        self.workspace_manager.write_text_file(session_id, "task/.keep", "")

        payload = _extract_payload(
            await server.call_tool(
                "rocprofv3_profile",
                arguments={
                    "session_id": session_id,
                    "command": ["python3", "scripts/task_runner.py", "performance"],
                    "working_dir": "task",
                    "extra_env": {"TRITON_PRINT_AUTOTUNING": "1"},
                    "timeout_sec": 40,
                },
            )
        )

        self.assertTrue(payload["ok"])
        self.assertEqual(payload["output_dir"], "profiles/rocprofv3")
        self.assertEqual(payload["working_dir"], "task")
        self.assertEqual(payload["profiler_args"], ["--kernel-trace", "--summary"])
        self.assertTrue(payload["artifacts"][0]["exists"])
        self.assertTrue(payload["artifacts"][0]["is_dir"])

    async def test_rocprof_compute_analyze_profiles_then_analyzes(self):
        seen = []

        async def fake_runner(argv, cwd, timeout_s, env):
            seen.append((list(argv), Path(cwd), timeout_s, env))
            if argv[:2] == ["rocprof-compute", "profile"]:
                (Path(cwd) / "profiles" / "rocprof_compute").mkdir(parents=True, exist_ok=True)
                return {
                    "ok": True,
                    "stdout": "profile ok",
                    "stderr": "",
                    "exit_code": 0,
                    "timed_out": False,
                    "elapsed_s": 1.25,
                    "error": None,
                }
            if argv[:2] == ["rocprof-compute", "analyze"]:
                return {
                    "ok": True,
                    "stdout": "analysis ok",
                    "stderr": "",
                    "exit_code": 0,
                    "timed_out": False,
                    "elapsed_s": 0.5,
                    "error": None,
                }
            raise AssertionError(f"Unexpected argv: {argv!r}")

        server = self._build_server(command_runner=fake_runner)
        create_payload = _extract_payload(await server.call_tool("create_session", arguments={"per_tool_timeout_s": 50}))
        session_id = create_payload["session_id"]
        self.workspace_manager.write_text_file(session_id, "task/.keep", "")

        payload = _extract_payload(
            await server.call_tool(
                "rocprof_compute_analyze",
                arguments={
                    "session_id": session_id,
                    "command": ["python3", "scripts/task_runner.py", "performance"],
                    "working_dir": "task",
                    "extra_env": {"TRITON_PRINT_AUTOTUNING": "1"},
                    "timeout_sec": 50,
                },
            )
        )

        self.assertTrue(payload["ok"])
        self.assertEqual(len(seen), 2)
        self.assertEqual(
            seen[0][0],
            [
                "rocprof-compute",
                "profile",
                "-n",
                "rocprof_compute",
                "-p",
                str(self.workspace_manager.get_workspace_root(session_id) / "profiles" / "rocprof_compute"),
                "--format-rocprof-output",
                "rocpd",
                "--",
                "python3",
                "scripts/task_runner.py",
                "performance",
            ],
        )
        self.assertEqual(
            seen[1][0],
            [
                "rocprof-compute",
                "analyze",
                "-p",
                str(self.workspace_manager.get_workspace_root(session_id) / "profiles" / "rocprof_compute"),
                "--list-stats",
            ],
        )
        self.assertEqual(seen[0][1], self.workspace_manager.get_workspace_root(session_id) / "task")
        self.assertEqual(seen[1][1], self.workspace_manager.get_workspace_root(session_id) / "task")
        self.assertEqual(seen[0][3]["TRITON_PRINT_AUTOTUNING"], "1")
        self.assertEqual(seen[1][3]["TRITON_PRINT_AUTOTUNING"], "1")
        self.assertEqual(
            seen[0][3]["TORCH_EXTENSIONS_DIR"],
            str(self.workspace_manager.get_workspace_root(session_id) / "task" / ".torch_extensions"),
        )
        self.assertEqual(
            seen[1][3]["TORCH_EXTENSIONS_DIR"],
            str(self.workspace_manager.get_workspace_root(session_id) / "task" / ".torch_extensions"),
        )
        self.assertAlmostEqual(seen[1][2], 48.75, places=3)
        self.assertEqual(payload["working_dir"], "task")
        self.assertEqual(payload["profile_args"], ["--format-rocprof-output", "rocpd"])
        self.assertEqual(payload["profile_result"]["stdout"], "profile ok")
        self.assertEqual(payload["analysis_result"]["stdout"], "analysis ok")
        self.assertEqual(payload["artifacts"][0]["path"], "profiles/rocprof_compute")
        self.assertTrue(payload["artifacts"][0]["exists"])
        self.assertTrue(payload["artifacts"][0]["is_dir"])

    async def test_benchmark_compare_reads_session_created_by_repo_tools(self):
        repo_workspace_manager = SessionWorkspaceManager(
            base_dir=self.temp_dir.name,
            session_ttl_s=60,
            cleanup_interval_s=3600.0,
            start_cleanup_thread=False,
        )
        repo_server = build_repo_server(
            port=12346,
            workspace_manager=repo_workspace_manager,
        )
        rocm_workspace_manager = SessionWorkspaceManager(
            base_dir=self.temp_dir.name,
            session_ttl_s=60,
            cleanup_interval_s=3600.0,
            start_cleanup_thread=False,
        )
        rocm_server = build_server(
            port=12347,
            workspace_manager=rocm_workspace_manager,
            service=ROCmToolService(rocm_workspace_manager),
        )

        try:
            create_payload = _extract_payload(await repo_server.call_tool("create_session", arguments={"per_tool_timeout_s": 12}))
            session_id = create_payload["session_id"]

            payload = _extract_payload(
                await rocm_server.call_tool(
                    "benchmark_compare",
                    arguments={
                        "session_id": session_id,
                        "current_metrics": {"summary": {"median_ms": 8.0}, "sample_count": 5},
                        "baseline_metrics": {"summary": {"median_ms": 10.0}, "sample_count": 5},
                        "metric_path": "/summary/median_ms",
                        "metric_name": "median_ms",
                        "lower_is_better": True,
                        "min_samples": 3,
                    },
                )
            )
        finally:
            repo_workspace_manager.close()
            rocm_workspace_manager.close()

        self.assertTrue(payload["ok"])
        self.assertEqual(payload["metric_name"], "median_ms")
        self.assertEqual(payload["current_value"], 8.0)
        self.assertEqual(payload["baseline_value"], 10.0)
        self.assertAlmostEqual(payload["speedup"], 1.25, places=6)
        self.assertTrue(payload["stable"])
        self.assertIn("speedup=1.250000x", payload["compare_summary"])


if __name__ == "__main__":
    unittest.main()

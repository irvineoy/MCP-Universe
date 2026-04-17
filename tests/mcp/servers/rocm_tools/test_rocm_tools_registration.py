import unittest

from mcpuniverse.mcp.manager import MCPManager


class TestROCmToolsRegistration(unittest.IsolatedAsyncioTestCase):

    async def test_rocm_tools_registered_and_listable(self):
        manager = MCPManager()
        self.assertIn("rocm-tools", manager.list_server_names())

        client = await manager.build_client(server_name="rocm-tools")
        tools = await client.list_tools()
        tool_names = {tool.name for tool in tools}
        await client.cleanup()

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


if __name__ == "__main__":
    unittest.main()

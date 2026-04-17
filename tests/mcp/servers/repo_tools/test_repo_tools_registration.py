import unittest

from mcpuniverse.mcp.manager import MCPManager


class TestRepoToolsRegistration(unittest.IsolatedAsyncioTestCase):

    async def test_repo_tools_registered_and_listable(self):
        manager = MCPManager()
        self.assertIn("repo-tools", manager.list_server_names())

        client = await manager.build_client(server_name="repo-tools")
        tools = await client.list_tools()
        tool_names = {tool.name for tool in tools}
        await client.cleanup()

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


if __name__ == "__main__":
    unittest.main()

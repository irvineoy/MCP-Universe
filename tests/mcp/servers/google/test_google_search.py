import json
import unittest
from unittest.mock import AsyncMock, patch

from mcpuniverse.mcp.manager import MCPManager
from mcpuniverse.mcp.servers.google_search.server import build_server


def _extract_text(result):
    if isinstance(result, tuple) and result:
        result = result[0]
    if isinstance(result, str):
        return result
    if isinstance(result, list) and result:
        first = result[0]
        if hasattr(first, "text"):
            return first.text
        if hasattr(first, "data"):
            return json.dumps(first.data)
    if hasattr(result, "content") and result.content:
        first = result.content[0]
        if hasattr(first, "text"):
            return first.text
        if hasattr(first, "data"):
            return json.dumps(first.data)
    raise AssertionError(f"Unable to extract text from result: {result!r}")


class TestGoogleSearch(unittest.IsolatedAsyncioTestCase):

    async def test_manager_lists_search_tool(self):
        manager = MCPManager()
        client = await manager.build_client(server_name="google-search")
        tools = await client.list_tools()
        self.assertEqual({tool.name for tool in tools}, {"search"})
        await client.cleanup()

    @patch("mcpuniverse.mcp.servers.google_search.server._search", new_callable=AsyncMock)
    async def test_search_tool_formats_results(self, mock_search):
        mock_search.return_value = [
            {
                "position": 1,
                "title": "AMD ROCm",
                "snippet": "ROCm software stack",
                "link": "https://rocm.docs.amd.com/",
            }
        ]

        server = build_server(port=12345)
        result = await server.call_tool("search", arguments={"query": "amd rocm"})
        text = _extract_text(result)

        self.assertEqual(
            text,
            json.dumps(mock_search.return_value[0], ensure_ascii=False, indent=2),
        )
        mock_search.assert_awaited_once_with(query="amd rocm")


if __name__ == "__main__":
    unittest.main()

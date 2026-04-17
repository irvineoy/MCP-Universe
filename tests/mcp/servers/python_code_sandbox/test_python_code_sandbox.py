import json
import unittest
from unittest.mock import AsyncMock, patch

from mcpuniverse.mcp.manager import MCPManager
from mcpuniverse.mcp.servers.python_code_sandbox.server import build_server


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


class _FakeResponse:

    def __init__(self, status_code: int, payload: dict):
        self.status_code = status_code
        self._payload = payload
        self.text = json.dumps(payload)

    def json(self):
        return self._payload


class TestLLMSandbox(unittest.IsolatedAsyncioTestCase):

    async def test_manager_lists_execute_tool(self):
        manager = MCPManager()
        client = await manager.build_client(server_name="python-code-sandbox")
        tools = await client.list_tools()
        self.assertEqual({tool.name for tool in tools}, {"execute_python_code"})
        await client.cleanup()

    @patch(
        "mcpuniverse.mcp.servers.python_code_sandbox.server._post_execution_request",
        new_callable=AsyncMock,
    )
    async def test_execute_python_code_returns_sandbox_payload(self, mock_post):
        mock_post.return_value = _FakeResponse(
            200,
            {
                "success": True,
                "exit_code": 0,
                "output": "Hello, World!\n",
                "error": "",
            },
        )

        server = build_server(port=12345)
        result = await server.call_tool(
            "execute_python_code",
            arguments={"code": "print('Hello, World!')"},
        )
        payload = _extract_payload(result)

        self.assertTrue(payload["success"])
        self.assertEqual(payload["exit_code"], 0)
        self.assertEqual(payload["output"], "Hello, World!\n")
        self.assertEqual(payload["error"], "")
        mock_post.assert_awaited_once()


if __name__ == "__main__":
    unittest.main()

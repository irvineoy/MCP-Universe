import tempfile
import time
import unittest
from pathlib import Path

from mcpuniverse.mcp.servers.rocm_tools.workspace_manager import (
    DEFAULT_SESSION_SUBDIRS,
    BudgetExceededError,
    InvalidWorkspacePathError,
    SessionWorkspaceManager,
)


class TestSessionWorkspaceManager(unittest.TestCase):

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.manager = SessionWorkspaceManager(
            base_dir=self.temp_dir.name,
            session_ttl_s=1,
            cleanup_interval_s=3600.0,
            start_cleanup_thread=False,
        )

    def tearDown(self):
        self.manager.close()
        self.temp_dir.cleanup()

    def test_create_and_release_session(self):
        session = self.manager.create_session(
            max_tool_calls=3,
            max_wallclock_s=120,
            per_tool_timeout_s=15,
        )
        workspace_root = Path(session.workspace_root)

        self.assertTrue(workspace_root.is_dir())
        for subdir in DEFAULT_SESSION_SUBDIRS:
            self.assertTrue((workspace_root / subdir).is_dir())

        snapshot = self.manager.session_snapshot(session.session_id)
        self.assertEqual(snapshot["budget"]["max_tool_calls"], 3)
        self.assertFalse(snapshot["budget_state"]["released"])

        released = self.manager.release_session(session.session_id)
        self.assertIsNotNone(released.released_at)
        released_snapshot = self.manager.session_snapshot(session.session_id)
        self.assertTrue(released_snapshot["budget_state"]["released"])

    def test_prepare_tool_call_enforces_tool_budget(self):
        session = self.manager.create_session(
            max_tool_calls=1,
            max_wallclock_s=60,
            per_tool_timeout_s=10,
        )

        call_ctx = self.manager.prepare_tool_call(session.session_id, "rocminfo_query", requested_timeout_s=5)
        self.assertEqual(call_ctx.session_id, session.session_id)
        self.assertEqual(call_ctx.effective_timeout_s, 5.0)
        self.assertEqual(call_ctx.budget_state["tool_calls_used"], 1)

        with self.assertRaises(BudgetExceededError):
            self.manager.prepare_tool_call(session.session_id, "hipconfig_query", requested_timeout_s=5)

    def test_prepare_tool_call_enforces_timeout_budget(self):
        session = self.manager.create_session(
            max_tool_calls=2,
            max_wallclock_s=60,
            per_tool_timeout_s=7,
        )

        with self.assertRaises(BudgetExceededError):
            self.manager.prepare_tool_call(session.session_id, "hipconfig_query", requested_timeout_s=8)

    def test_cleanup_expired_released_session(self):
        session = self.manager.create_session(
            max_tool_calls=2,
            max_wallclock_s=60,
            per_tool_timeout_s=10,
        )
        workspace_root = Path(session.workspace_root)
        self.manager.release_session(session.session_id)

        with self.manager._lock:  # pylint: disable=protected-access
            self.manager._sessions[session.session_id].released_at = time.time() - 10  # pylint: disable=protected-access

        removed_sessions = self.manager.cleanup_expired_sessions()
        self.assertIn(session.session_id, removed_sessions)
        self.assertFalse(workspace_root.exists())

    def test_resolve_workspace_path_rejects_path_traversal(self):
        session = self.manager.create_session(
            max_tool_calls=2,
            max_wallclock_s=60,
            per_tool_timeout_s=10,
        )

        with self.assertRaises(InvalidWorkspacePathError):
            self.manager.resolve_workspace_path(session.session_id, "../escape.txt")


if __name__ == "__main__":
    unittest.main()

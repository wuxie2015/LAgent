from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from src.application.memory_manager import MemoryManager
from src.domain.memory import MemoryState
from src.domain.memory.fact import merge_facts
from src.domain.memory.state import StorageError
from src.domain.memory.task import apply_tasks
from src.service.memory_store import JsonMemoryStore
from test_layered_memory import fact, finish, task


class SessionTests(unittest.TestCase):
    def test_new_session_isolates_dialogue_and_tasks_but_shares_facts(self):
        with tempfile.TemporaryDirectory() as directory, JsonMemoryStore(Path(directory)) as store:
            memory = MemoryManager("system", store)
            first = memory.start_session()
            turn = finish(memory, "请创建 SESSION_ONLY 报告", "等待资料")
            candidate = deepcopy(memory.state)
            merge_facts(candidate, [fact(turn)], [turn])
            apply_tasks(candidate, [task(turn)], candidate.recent_turns[-1])
            memory._commit(candidate)
            old_messages = deepcopy(memory.state.recent_turns)
            second = memory.start_session()
            self.assertNotEqual(first, second)
            self.assertEqual(memory.state.recent_turns, [])
            self.assertEqual(memory.state.tasks, [])
            self.assertIsNone(memory.state.active_task_id)
            self.assertEqual(memory.state.facts[0]["value"], "中文")
            self.assertEqual(memory.state.maintenance["pending_turn_ids"], [])
            self.assertEqual(memory.state.next_sequence, 2)
            previous = store.load_session(memory.state.sessions[0])
            self.assertEqual(previous["recent_turns"], old_messages)
            self.assertEqual(len(previous["tasks"]), 1)
            self.assertNotIn("facts", previous)
            memory.begin_turn("你好")
            context = json.dumps(memory.build_context([]), ensure_ascii=False)
            self.assertIn("中文", context)
            self.assertNotIn("SESSION_ONLY", context)

    def test_legacy_snapshot_keeps_history_and_gets_stable_session_identity(self):
        with tempfile.TemporaryDirectory() as directory, JsonMemoryStore(Path(directory)) as store:
            memory = MemoryManager("system", store)
            finish(memory, "旧对话")
            legacy = memory.state.to_dict()
            for key in ("session_id", "session_started_at", "sessions"):
                legacy.pop(key)
            store._write(store.path, legacy)
            one = MemoryState.from_dict(legacy)
            two = MemoryState.from_dict(legacy)
            self.assertEqual(one.session_id, two.session_id)
            restored = MemoryManager("system", store)
            restored.start_session()
            previous = store.load_session(restored.state.sessions[0])
            self.assertEqual(previous["recent_turns"][0]["messages"][0]["content"], "旧对话")
            self.assertFalse(restored.state.recent_turns)

    def test_failed_rollover_preserves_existing_active_state(self):
        with tempfile.TemporaryDirectory() as directory, JsonMemoryStore(Path(directory)) as store:
            memory = MemoryManager("system", store)
            finish(memory)
            before = memory.state.to_dict()
            with patch.object(store, "archive_session", side_effect=StorageError("write failure")):
                with self.assertRaises(StorageError):
                    memory.start_session()
            self.assertEqual(memory.state.to_dict(), before)
            self.assertEqual(store.load().to_dict(), before)

    def test_rollover_can_retry_after_snapshot_was_written_but_commit_failed(self):
        with tempfile.TemporaryDirectory() as directory, JsonMemoryStore(Path(directory)) as store:
            memory = MemoryManager("system", store)
            finish(memory, "保留原文")
            before = memory.state.to_dict()
            with patch.object(store, "commit", side_effect=StorageError("commit failed")):
                with self.assertRaises(StorageError):
                    memory.start_session()
            self.assertEqual(memory.state.to_dict(), before)
            memory.start_session()
            self.assertEqual(len(memory.state.sessions), 1)
            saved = store.load_session(memory.state.sessions[0])
            self.assertEqual(saved["recent_turns"], before["recent_turns"])

    def test_previous_session_archives_are_not_orphans_and_clear_all_removes_sessions(self):
        with tempfile.TemporaryDirectory() as directory, JsonMemoryStore(Path(directory)) as store:
            memory = MemoryManager("system", store)
            turn = finish(memory)
            candidate = deepcopy(memory.state)
            candidate.archives.append(store.archive(turn, candidate.memory_epoch))
            candidate.recent_turns = []
            memory._commit(candidate)
            memory.start_session()
            self.assertEqual(store.orphan_count(memory.state), 0)
            self.assertTrue((Path(directory) / "sessions").exists())
            self.assertEqual(memory.clear_all(), [])
            self.assertFalse(store.load().sessions)
            self.assertFalse((Path(directory) / "sessions").exists())

    def test_cli_generates_a_different_session_on_every_restart(self):
        with tempfile.TemporaryDirectory() as directory:
            env = dict(os.environ, MODEL_PROVIDER="ollama", MEMORY_DIR=directory,
                       MEMORY_ENABLED="true", SCHEDULER_ENABLED="false", SUBAGENT_ENABLED="false")
            session_ids = []
            for _ in range(2):
                result = subprocess.run([sys.executable, "-B", "-m", "src"], input="/memory\n/exit\n",
                                        text=True, capture_output=True, env=env, timeout=10)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertNotIn("启动失败", result.stdout)
                state = json.loads((Path(directory) / "memory.json").read_text())
                session_ids.append(state["session_id"])
            self.assertNotEqual(*session_ids)
            self.assertEqual(len(state["sessions"]), 1)

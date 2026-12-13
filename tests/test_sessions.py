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
from src.domain.memory import MemoryError, MemoryState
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

    def test_resume_session_restores_current_and_archived_sessions_with_global_facts(self):
        with tempfile.TemporaryDirectory() as directory, JsonMemoryStore(Path(directory)) as store:
            memory = MemoryManager("system", store)
            first = memory.start_session()
            t1 = finish(memory, "请创建第一会话的报告", "等待资料")
            candidate = deepcopy(memory.state)
            apply_tasks(candidate, [task(t1)], candidate.recent_turns[-1])
            memory._commit(candidate)

            # Resuming the currently active session preserves turns and tasks untouched.
            self.assertEqual(memory.resume_session(first), first)
            self.assertEqual(len(memory.state.recent_turns), 1)
            self.assertEqual(len(memory.state.tasks), 1)

            # Start a second session and add a global fact + another turn.
            second = memory.start_session()
            self.assertNotEqual(first, second)
            t2 = finish(memory, "以后默认用中文回复", "好的")
            candidate = deepcopy(memory.state)
            merge_facts(candidate, [fact(t2)], [t2])
            memory._commit(candidate)

            # Resume the first (archived) session: restores first's turns/tasks, keeps global facts & monotonic seq.
            self.assertEqual(memory.resume_session(first), first)
            self.assertEqual(memory.state.session_id, first)
            self.assertEqual(memory.state.recent_turns[0]["messages"][0]["content"], "请创建第一会话的报告")
            self.assertEqual(len(memory.state.tasks), 1)
            self.assertEqual(memory.state.facts[0]["value"], "中文")
            self.assertGreaterEqual(memory.state.next_sequence, 3)
            self.assertEqual(store.orphan_count(memory.state), 0)
            self.assertIn(second, {ref["session_id"] for ref in memory.state.sessions})
            self.assertNotIn(first, {ref["session_id"] for ref in memory.state.sessions})

            # Unknown session fails cleanly without changing active state.
            before = memory.state.to_dict()
            with self.assertRaises(MemoryError):
                memory.resume_session("session_does_not_exist")
            self.assertEqual(memory.state.to_dict(), before)

    def test_cli_prints_session_id_on_exit_and_resumes_via_flag(self):
        with tempfile.TemporaryDirectory() as directory:
            mem_dir = Path(directory)
            # Pre-populate a session with 1 completed turn so we can verify dialogue survives resume.
            with JsonMemoryStore(mem_dir) as store:
                m = MemoryManager("system", store)
                first_id = m.start_session()
                finish(m, "上次聊的秘密代号是星尘", "已记住星尘")

            env = dict(
                os.environ,
                MODEL_PROVIDER="ollama",
                MEMORY_DIR=str(mem_dir),
                MEMORY_ENABLED="true",
                SCHEDULER_ENABLED="false",
                SUBAGENT_ENABLED="false",
                MULTIMODAL_ENABLED="false",
            )
            # 1) Resume active session directly via --session, then exit and verify banner shows session ID.
            res1 = subprocess.run(
                [sys.executable, "-B", "-m", "src", "--session", first_id],
                input="/session\n/exit\n",
                text=True,
                capture_output=True,
                env=env,
                timeout=15,
            )
            self.assertEqual(res1.returncode, 0, res1.stderr)
            self.assertIn(f"已恢复会话：{first_id}", res1.stdout)
            self.assertIn("最近对话 1 轮", res1.stdout)
            self.assertIn(f"当前会话 ID：{first_id}", res1.stdout)
            self.assertIn(f"./run.sh --session {first_id}", res1.stdout)

            # 2) Start a fresh default session (archives first_id), verify exit prints new ID.
            res2 = subprocess.run(
                [sys.executable, "-B", "-m", "src"],
                input="/exit\n",
                text=True,
                capture_output=True,
                env=env,
                timeout=15,
            )
            self.assertEqual(res2.returncode, 0, res2.stderr)
            second_id = json.loads((mem_dir / "memory.json").read_text())["session_id"]
            self.assertNotEqual(first_id, second_id)
            self.assertIn(f"当前会话 ID：{second_id}", res2.stdout)

            # 3) Resume archived first_id with -s flag and verify original turn is back!
            res3 = subprocess.run(
                [sys.executable, "-B", "-m", "src", "-s", first_id],
                input="/exit\n",
                text=True,
                capture_output=True,
                env=env,
                timeout=15,
            )
            self.assertEqual(res3.returncode, 0, res3.stderr)
            self.assertIn(f"已恢复会话：{first_id}", res3.stdout)
            self.assertIn("最近对话 1 轮", res3.stdout)
            restored_state = json.loads((mem_dir / "memory.json").read_text())
            self.assertEqual(restored_state["session_id"], first_id)
            self.assertEqual(restored_state["recent_turns"][0]["messages"][0]["content"], "上次聊的秘密代号是星尘")

            # 4) Invalid session ID gives clear startup error.
            res_bad = subprocess.run(
                [sys.executable, "-B", "-m", "src", "--session", "session_unknown_123"],
                input="",
                text=True,
                capture_output=True,
                env=env,
                timeout=15,
            )
            self.assertEqual(res_bad.returncode, 0, res_bad.stderr)
            self.assertIn("启动失败", res_bad.stdout)
            self.assertIn("未找到会话", res_bad.stdout)

import json
import unittest

from src.application.memory_manager import MemoryManager
from src.application.tool_execution import _validate
from src.domain.memory.state import MemoryValidationError
from src.domain.memory.task import apply_tasks, is_task_request
from src.service.memory_extractor import ModelMemoryExtractor


class CapturingModel:
    def chat_structured(self, messages, schema):
        self.schema = schema
        contract = json.loads(messages[0]["content"].split("\n")[-1])
        self.contract = contract
        field = "facts" if "facts" in schema["properties"] else "changes"
        return {"message": {"content": json.dumps({
            "schema_version": 1, "source_turn_ids": contract["source_turn_ids"], field: []})}}

    def chat(self, *args):
        raise AssertionError("Structured extraction must use chat_structured")


class MemorySchemaTests(unittest.TestCase):
    def test_explicit_writing_request_is_recognized(self):
        self.assertTrue(is_task_request("请写一份关于远程办公的双人辩论稿。"))
        self.assertTrue(is_task_request("帮我写一封邮件。"))
        self.assertTrue(is_task_request("请写一份报告解释为什么通信失败。"))
        self.assertFalse(is_task_request("我写的稿子怎么样？"))

    def setUp(self):
        self.memory = MemoryManager("system")
        self.memory.begin_turn("请创建 demo.py 并运行")
        self.memory.append_message({"role": "assistant", "content": "我已创建并运行了 Python 脚本。"})
        self.memory.finish_turn("completed")
        self.turn = self.memory.state.recent_turns[-1]
        self.model = CapturingModel()
        self.extractor = ModelMemoryExtractor(self.model)

    def test_task_schema_only_permits_real_user_goal_sources(self):
        self.extractor.propose_task_changes(self.memory._batch(self.turn, "tasks"))
        user = {"turn_id": self.turn["id"], "message_id": self.turn["user_message_id"]}
        item = self.model.schema["properties"]["changes"]["items"]["anyOf"][0]
        self.assertEqual(item["properties"]["evidence"]["items"]["enum"], [user])
        self.assertNotIn("task_id", item["properties"])
        valid = {"goal": "创建 demo.py", "status": "in_progress", "evidence": [user]}
        _validate(valid, item)
        with self.assertRaises(ValueError):
            _validate(dict(valid, evidence=[{"turn_id": self.turn["id"],
                                           "message_id": self.turn["final_message_id"]}]), item)
        with self.assertRaises(ValueError):
            _validate(dict(valid, task_id="invented"), item)

    def test_completed_task_schema_requires_real_completion_evidence(self):
        memory = MemoryManager("system")
        memory.begin_turn("请写一份辩论稿")
        memory.append_message({"role": "assistant", "content": "正方与反方的稿件正文"})
        memory.finish_turn("completed")
        turn = memory.state.recent_turns[-1]
        self.extractor.propose_task_changes(memory._batch(turn, "tasks"))
        completed = self.model.schema["properties"]["changes"]["items"]["anyOf"][1]
        self.assertIn("completion_evidence", completed["required"])
        self.assertEqual(completed["properties"]["completion_evidence"]["minItems"], 1)
        self.assertEqual(completed["properties"]["completion_evidence"]["items"]["enum"],
                         [{"turn_id": turn["id"], "message_id": turn["final_message_id"]}])

    def test_fact_schema_requires_exact_header_and_known_sources(self):
        self.extractor.extract_facts(self.memory._batch(self.turn, "facts"))
        schema = self.model.schema
        _validate({"schema_version": 1, "source_turn_ids": [self.turn["id"]], "facts": []}, schema)
        for invalid in ({"facts": []}, {"schema_version": 1, "source_turn_ids": ["wrong"], "facts": []}):
            with self.assertRaises(ValueError):
                _validate(invalid, schema)
        source_types = schema["properties"]["facts"]["items"]["properties"]["source_type"]["enum"]
        self.assertNotIn("tool_observed", source_types)

    def test_assistant_only_fragment_cannot_create_a_fact(self):
        fragment = dict(self.turn, messages=[self.turn["messages"][-1]])
        self.assertEqual(self.extractor.extract_facts(self.memory._batch(self.turn, "facts", fragment)), [])
        facts = self.model.schema["properties"]["facts"]
        self.assertEqual(facts["maxItems"], 0)
        evidence = facts["items"]["properties"]["evidence"]
        self.assertEqual((evidence["minItems"], evidence["maxItems"]), (0, 0))

    def test_structured_shape_does_not_bypass_execution_evidence_check(self):
        self.extractor.propose_task_changes(self.memory._batch(self.turn, "tasks"))
        change = {"goal": "创建 demo.py 并运行", "status": "completed",
                  "evidence": self.model.contract["required_user_evidence"],
                  "completion_evidence": self.model.contract["allowed_completion_evidence"]}
        with self.assertRaisesRegex(MemoryValidationError, "缺少实际执行证据"):
            apply_tasks(self.memory.state, [change], self.turn)

    def test_no_schema_compliant_reply_is_silently_accepted(self):
        class Wrong(CapturingModel):
            def chat_structured(self, messages, schema):
                return {"message": {"content": '{"facts":[]}' }}
        with self.assertRaisesRegex(MemoryValidationError, "提取schema无效"):
            ModelMemoryExtractor(Wrong()).extract_facts(self.memory._batch(self.turn, "facts"))

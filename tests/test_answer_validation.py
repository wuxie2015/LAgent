import unittest

from src.application.agent import Agent
from src.application.memory_manager import MemoryManager
from src.domain.delegation import SubagentPolicy


def response(text="", tools=None):
    return {"message": {"role": "assistant", "content": text, "tool_calls": tools or []}}


class SequenceModel:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.tools = []
        self.contexts = []

    def chat(self, messages, tools):
        self.contexts.append(messages)
        self.tools.append(tools)
        return next(self.replies)


class AnswerValidationTests(unittest.TestCase):
    def test_fabricated_execution_is_corrected_without_executing_or_storing_claim(self):
        claim = '好的，我已为您创建并运行了 "Hello, World!" Python 脚本。运行结果如下：\nHello, World!'
        memory = MemoryManager("system")
        memory.begin_turn("旧任务")
        memory.append_message({"role": "assistant", "content": claim})
        memory.finish_turn("completed")
        model = SequenceModel([response(claim), response("收到，测试消息已收到。")])
        agent = Agent(model, [], "system", memory=memory)
        self.assertEqual(agent.ask("测试"), "收到，测试消息已收到。")
        turn = memory.state.recent_turns[-1]
        self.assertEqual(turn["tool_executions"], [])
        self.assertNotIn(claim, str(turn))
        self.assertEqual(len(model.tools), 2)
        self.assertEqual(model.tools[-1], [])
        self.assertIn("无工具调用", model.contexts[-1][0]["content"])
        quoted = SequenceModel([response('已创建 "demo.py"。'), response("尚未创建文件。")])
        self.assertEqual(Agent(quoted, [], "system").ask("测试"), "尚未创建文件。")
        self.assertEqual(len(quoted.tools), 2)

    def test_repeated_claim_is_replaced_and_turn_fails_within_budget(self):
        claim = "我已创建并运行了 Python 脚本。"
        model = SequenceModel([response(claim), response(claim)])
        agent = Agent(model, [], "system", execution_policy=SubagentPolicy(max_calls=2))
        answer = agent.ask("测试")
        self.assertIn("缺少文件写入、代码运行", answer)
        turn = agent.memory.state.recent_turns[-1]
        self.assertEqual(turn["status"], "failed")
        self.assertEqual(turn["failure"]["type"], "unsupported_execution_claim")
        self.assertNotIn(claim, str(turn))
        self.assertEqual(agent.last_run_metrics["model_calls_charged"], 2)

    def test_correction_cannot_start_a_new_file_operation(self):
        class Tool:
            name = "write_file"
            definition = {"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}
            calls = 0

            def run(self):
                self.calls += 1
                return {"path": "unexpected.py", "status": "created"}
        tool = Tool()
        call = {"function": {"name": "write_file", "arguments": {}}}
        model = SequenceModel([response("我已创建 Python 脚本。"), response(tools=[call])])
        agent = Agent(model, [tool], "system")
        self.assertIn("可靠回答", agent.ask("测试"))
        self.assertEqual(tool.calls, 0)
        self.assertEqual(agent.memory.state.recent_turns[-1]["tool_executions"], [])

    def test_write_success_does_not_prove_run_success(self):
        class Tool:
            name = "write_file"
            definition = {"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}

            def run(self):
                return {"path": "demo.py", "status": "created"}
        call = {"function": {"name": "write_file", "arguments": {}}}
        model = SequenceModel([response(tools=[call]), response("我已创建并运行了 Python 脚本。"),
                               response("已创建 demo.py，尚未运行。")])
        agent = Agent(model, [Tool()], "system")
        self.assertEqual(agent.ask("创建 demo.py"), "已创建 demo.py，尚未运行。")
        self.assertEqual(len(agent.memory.state.recent_turns[-1]["tool_executions"]), 1)
        self.assertEqual(model.tools[-1], [])

    def test_failed_execution_cannot_support_completion(self):
        class Tool:
            name = "run_python"
            definition = {"type": "function", "function": {"name": name, "parameters": {"type": "object"}}}

            def run(self):
                return {"exit_code": 1, "timed_out": False}
        call = {"function": {"name": "run_python", "arguments": {}}}
        model = SequenceModel([response(tools=[call]), response("已运行成功。"),
                               response("程序返回非零退出码，验证失败。")])
        self.assertEqual(Agent(model, [Tool()], "system").ask("运行脚本"), "程序返回非零退出码，验证失败。")

    def test_greetings_and_quoted_examples_pass_without_extra_call(self):
        for answer in ("こんにちは！", "Hello!", '示例回复是“我已创建并运行了 Python 脚本”。',
                       '示例代码如下。\n```python\nprint("已运行成功")\n```'):
            with self.subTest(answer=answer):
                model = SequenceModel([response(answer)])
                self.assertEqual(Agent(model, [], "system").ask("解释示例"), answer)
                self.assertEqual(len(model.tools), 1)

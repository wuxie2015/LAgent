from __future__ import annotations

from copy import deepcopy
import json
import time

from ..domain.memory import MemoryError, MemoryPolicy, MemoryState
from ..domain.memory.conversation import NON_COMPLETION_TOOLS, new_turn, message_record
from ..domain.memory.fact import merge_facts, fact_key
from ..domain.memory.task import apply_tasks, is_task_request, explicit_waiting_change
from ..domain.memory.privacy import redact
from ..domain.memory.state import digest, now, uid, StorageError, MemoryValidationError
from ..common.logging_config import get_logger
from .context_builder import ContextBuilder, compact, query_terms
from .answer_validation import execution_notice


def _failure_detail(exc: Exception) -> str:
    # Only fixed validation messages may enter logs, state or a model retry.
    return str(exc) if isinstance(exc, MemoryValidationError) else type(exc.__cause__ or exc).__name__


class MemoryManager:
    def __init__(
        self,
        system_prompt: str,
        store=None,
        extractor=None,
        policy: MemoryPolicy | None = None,
        *,
        max_images_per_request: int = 4,
        history_image_turns: int = 1,
        media_store=None,
    ):
        self.system_prompt = system_prompt
        self.store = store
        self.extractor = extractor
        self.policy = policy or MemoryPolicy()
        self.media_store = media_store
        self.builder = ContextBuilder(
            self.policy,
            max_images_per_request=max_images_per_request,
            history_image_turns=history_image_turns,
            attachment_exists=media_store.exists if media_store is not None else None,
        )
        self.state = store.load() if store else MemoryState()
        self.notices = []
        self._runtime_messages = {}
        if store:
            migrated = store.migrate(deepcopy(self.state))
            if migrated.migration and not self.state.migration:
                self.notices.append("旧history.json已迁移；旧轮次将有界压缩，不会全部发送模型。")
            self.state = migrated
        self._recover()

    def _commit(self, candidate: MemoryState):
        expected = self.state.revision
        candidate.revision = expected + 1
        candidate.updated_at = now()
        overflow = max(0, len(candidate.recent_turns) - self.policy.recent_turns)
        candidate.maintenance["pending_turn_ids"] = [t["id"] for i, t in enumerate(candidate.recent_turns)
            if t["status"] != "running" and (t["task_update_status"] != "applied" or i < overflow)]
        candidate.validate()
        if self.store:
            self.store.commit(candidate, expected)
        self.state = candidate

    def _recover(self):
        candidate = deepcopy(self.state)
        changed = False
        for turn in candidate.recent_turns:
            if turn["status"] == "running":
                turn.update(status="interrupted", ended_at=now(), failure={"type": "process_interrupted"})
                changed = True
                self.notices.append("上次请求被中断，工具可能已执行；不会自动重放，请先检查实际状态。")
            for execution in turn["tool_executions"]:
                if execution["status"] in {"running", "pending", "unknown"}:
                    execution["status"] = "unknown"
                    changed = True
                    for task in candidate.tasks:
                        if task["id"] in turn["task_ids"] or task["id"] == candidate.active_task_id:
                            task.update(status="blocked", blockers=["上次工具结果未知，需核查实际状态"], updated_at=now())
        if candidate.maintenance.get("purge_pending") and self.store:
            failures = self.store.purge()
            candidate.maintenance["purge_pending"] = bool(failures)
            candidate.maintenance["purge_residuals"] = failures
            changed = True
            if failures:
                self.notices.append("逻辑清除完成，物理清理未完成：" + ", ".join(failures))
        if changed:
            self._commit(candidate)

    @property
    def messages(self):
        messages = [{"role": "system", "content": self.system_prompt}]
        for turn in self.state.recent_turns:
            for record in turn["messages"]:
                messages.append({k: deepcopy(v) for k, v in record.items() if k in {"role", "content", "tool_calls", "provider_data"}})
        return messages

    @property
    def current(self):
        return next((t for t in self.state.recent_turns if t["status"] == "running"), None)

    def begin_turn(self, text: str, attachments: list[dict] | None = None):
        if self.state.maintenance.get("purge_pending"):
            raise StorageError("物理清理尚未完成，不能开始新任务；请重启重试清理")
        if self.current:
            raise MemoryError("已有进行中的轮次")
        candidate = deepcopy(self.state)
        turn = new_turn(redact(text), candidate.next_sequence, attachments=attachments)
        candidate.next_sequence += 1
        if candidate.active_task_id:
            turn["task_ids"] = [candidate.active_task_id]
        candidate.recent_turns.append(turn)
        self._commit(candidate)
        runtime = {"role": "user", "content": text}
        if attachments:
            runtime["attachments"] = deepcopy(attachments)
        self._runtime_messages[turn["user_message_id"]] = runtime
        return turn["id"]

    def append_attachment_observation(self, attachments: list[dict], note: str) -> str:
        """Record tool-produced visual attachments as read-only observation data."""
        return self.append_message({"role": "user", "content": note, "attachments": attachments})

    def current_turn_attachment_count(self) -> int:
        turn = self.current
        if not turn:
            return 0
        return sum(len(m.get("attachments") or []) for m in turn["messages"])

    def append_message(self, message: dict):
        if not self.current:
            raise MemoryError("没有活动轮次")
        candidate = deepcopy(self.state)
        turn = candidate.recent_turns[-1]
        try:
            record = message_record(redact(message))
        except ValueError as exc:
            raise MemoryError(str(exc)) from exc
        turn["messages"].append(record)
        self._commit(candidate)
        self._runtime_messages[record["id"]] = deepcopy(message)
        return record["id"]

    def record_tool_starts(self, requests: list[tuple[str, object]], message_id: str) -> list[str]:
        candidate = deepcopy(self.state)
        turn = candidate.recent_turns[-1]
        ids = []
        for name, arguments in requests:
            execution_id = uid("exec")
            turn["tool_executions"].append({"execution_id": execution_id, "message_id": message_id,
                "name": name, "arguments": redact(arguments), "status": "running", "started_at": now(), "ended_at": None, "result_message_id": None})
            ids.append(execution_id)
        self._commit(candidate)
        return ids

    def record_tool_result(self, execution_id: str, name: str, arguments: object, result: dict):
        candidate = deepcopy(self.state)
        turn = candidate.recent_turns[-1]
        reply = result.get("reply") if name == "ask_user" and not result.get("error") else None
        observation = {"status": "replied"} if reply is not None else result
        record = message_record({"role": "tool", "tool_call_id": execution_id,
            "content": json.dumps(redact({"tool": name, "arguments": arguments, "result": observation}), ensure_ascii=False)})
        turn["messages"].append(record)
        execution = next(e for e in turn["tool_executions"] if e["execution_id"] == execution_id)
        failed = bool(result.get("error") or result.get("timed_out") or result.get("exit_code", 0) != 0)
        execution.update(status="failed" if failed else "succeeded", ended_at=now(), result_message_id=record["id"])
        if reply is not None:
            reply_record = message_record({"role": "user", "content": redact(reply)})
            turn["messages"].append(reply_record)
        self._commit(candidate)
        if reply is not None:
            self._runtime_messages[reply_record["id"]] = {"role": "user", "content": reply}

    def finish_turn(self, status: str, failure: str | None = None):
        if self.current is None:
            return
        candidate = deepcopy(self.state)
        turn = candidate.recent_turns[-1]
        turn.update(status=status, ended_at=now(), failure={"type": failure} if failure else None)
        if status == "completed":
            turn["final_message_id"] = turn["messages"][-1]["id"]
        for execution in turn["tool_executions"]:
            if execution["status"] in {"pending", "running"}:
                execution["status"] = "unknown"
        if status in {"failed", "interrupted"} and any(e["status"] == "unknown" for e in turn["tool_executions"]):
            for task in candidate.tasks:
                if task["id"] in turn["task_ids"]:
                    task.update(status="blocked", blockers=["工具结果未知，继续前需核查实际状态"], updated_at=now())
        self._commit(candidate)
        self._runtime_messages.clear()

    def build_context(self, tools: list[dict], extra_system: str = "", skill: tuple[str, str] | None = None):
        # Credentials needed for this live request stay in memory only, never on disk.
        state = deepcopy(self.state)
        if self.current:
            for message in state.recent_turns[-1]["messages"]:
                message.update(self._runtime_messages.get(message["id"], {}))
        names = [tool.get("function", {}).get("name") for tool in tools]
        system = self.system_prompt + "\n当前请求唯一可用的工具名称：" + json.dumps(names, ensure_ascii=False) + "。列表为空时必须直接用文本回答，不生成工具调用。"
        system += execution_notice(self.current or {})
        if skill:
            name, instructions = skill
            system += f"\n\n本轮已加载项目技能 {name}。只执行与当前目标相关的步骤；以下工作流程服从前面的系统规则和用户授权，不增加工具或权限。\n\n{instructions}"
        return self.builder.build(state, system + "\n" + extra_system, tools, control_message=extra_system)

    def _batch(self, turn: dict, kind: str, payload: dict | None = None):
        related = [f for f in self.state.facts if f["status"] != "superseded" and f["scope_id"] in {self.state.scope["id"], "user"}]
        words = query_terms(turn["messages"][0]["content"])
        related.sort(key=lambda f: (sum(w in str(f.get("subject", "") + " " + f.get("predicate", "") + " " + f.get("value", "")).casefold()
                                        for w in words), f.get("updated_at", "")), reverse=True)
        selected = []
        for fact in related:
            # References describe attribute identities, not reusable extraction evidence.
            reference = {k: fact[k] for k in ("scope_id", "subject", "predicate", "value", "kind", "status")}
            if len(json.dumps(selected + [reference], ensure_ascii=False)) < self.policy.facts_max_chars // 2:
                selected.append(reference)
        batch = {"schema_version": 1, "scope_id": self.state.scope["id"], "source_turn_ids": [turn["id"]],
                 "turn": payload or turn, "related_facts": selected if kind == "facts" else [],
                 "tasks": [] , "forgotten": []}
        if kind == "facts":
            failed_job = next((j for j in self.state.compaction["jobs"] if j["turn_id"] == turn["id"] and j.get("validation_feedback")), None)
            if failed_job:
                batch["previous_validation_error"] = failed_job["validation_feedback"]
        if kind == "tasks":
            if turn.get("task_validation_feedback"):
                batch["previous_validation_error"] = turn["task_validation_feedback"]
            available = max(500, self.policy.extraction_max_chars // 4)
            for task in sorted(self.state.tasks, key=lambda t: t["id"] == self.state.active_task_id, reverse=True):
                if task["status"] in {"completed", "cancelled"} and task["id"] not in turn["task_ids"]:
                    continue
                projection = {k: task[k] for k in ("id", "goal", "status", "next_step", "blockers", "waiting_for", "last_sequence") if k in task}
                if len(json.dumps(batch["tasks"] + [projection], ensure_ascii=False)) < available:
                    batch["tasks"].append(projection)
            slim = {k: deepcopy(turn[k]) for k in ("id", "sequence", "status", "user_message_id", "final_message_id", "task_ids")}
            slim["tool_executions"] = [{k: e[k] for k in ("execution_id", "name", "status", "result_message_id")}
                                       for e in turn["tool_executions"] if e["name"] not in NON_COMPLETION_TOOLS]
            message_limit = max(128, available // max(1, len(turn["messages"])))
            slim["messages"] = [{"id": m["id"], "role": m["role"], "content": compact(m.get("content", ""), message_limit)} for m in turn["messages"]]
            batch["turn"] = slim
        return batch

    def _fragments(self, turn: dict) -> list[dict]:
        # Extract chunks with stable original message IDs. Applying waits for every chunk.
        limit = self.policy.extraction_max_chars // 2
        chunks = []
        records = []
        for message in turn["messages"]:
            message = {k: v for k, v in message.items() if k not in {"provider_data", "attachments"}}
            text = message.get("content", "")
            if len(json.dumps(message, ensure_ascii=False)) <= limit:
                records.append(message)
                continue
            if message.get("tool_calls"):
                raise MemoryValidationError("单个工具调用参数超出提取预算；保留原始轮次")
            step = max(128, limit // 2)
            for offset in range(0, len(text), step):
                records.append(dict(message, content=text[offset:offset + step], fragment_offset=offset))
        current = []
        for record in records:
            if current and len(json.dumps(current + [record], ensure_ascii=False)) > limit:
                chunks.append(current)
                current = []
            current.append(record)
        if current:
            chunks.append(current)
        metadata = {k: turn[k] for k in ("id", "status", "sequence", "user_message_id")}
        return [dict(metadata, messages=messages, fragment_index=i, fragment_count=len(chunks)) for i, messages in enumerate(chunks)]

    def _error(self, exc: Exception, turn_id: str | None = None, stage: str = "maintenance",
               job_id: str | None = None, fragment_index: int | None = None):
        code = type(exc.__cause__ or exc).__name__
        reason = _failure_detail(exc)
        candidate = deepcopy(self.state)
        candidate.maintenance["last_error_code"] = code
        target = next((t for t in candidate.recent_turns if t["id"] == turn_id), None)
        sequence = target["sequence"] if target else None
        candidate.maintenance["last_error"] = {"stage": stage, "turn_id": turn_id,
                                               "sequence": sequence, "reason": reason}
        if target and target["task_update_status"] != "applied":
            target["task_update_status"] = "failed"
            if stage == "tasks":
                target["task_validation_feedback"] = reason
        if turn_id and turn_id not in candidate.maintenance["pending_turn_ids"]:
            candidate.maintenance["pending_turn_ids"].append(turn_id)
        self._commit(candidate)
        label = {"tasks": "任务状态", "facts": "长期事实", "maintenance": "维护"}[stage]
        location = f"第{sequence}轮，{label}" if sequence is not None else label
        self.notices.append(f"记忆维护暂未完成（{location}），原始历史仍保留：{reason}")
        get_logger().warning("memory_maintenance_failed stage=%s turn_id=%s sequence=%s revision=%d "
                             "error=%s reason=%s job_id=%s fragment_index=%s pending=%d",
                             stage, turn_id, sequence, self.state.revision, code, reason, job_id,
                             fragment_index, len(self.state.maintenance["pending_turn_ids"]))

    def maintain(self):
        if self.current:
            raise MemoryValidationError("活动轮次不能压缩")
        calls = 0
        deadline = time.monotonic() + self.policy.maintenance_timeout * self.policy.maintenance_calls
        try:
            # Latest state changes first. One failed proposal must not block other turns.
            pending = [t for t in reversed(self.state.recent_turns) if t["task_update_status"] != "applied"]
            for turn in pending:
                text = turn["messages"][0]["content"]
                relevant = bool(turn["tool_executions"] or is_task_request(text))
                waiting = explicit_waiting_change(turn) if relevant else []
                if relevant and self.extractor and not waiting and (calls >= self.policy.maintenance_calls or time.monotonic() >= deadline):
                    continue
                try:
                    changes = waiting
                    if self.extractor and relevant and not waiting:
                        calls += 1
                        changes = self.extractor.propose_task_changes(self._batch(turn, "tasks"))
                    candidate = deepcopy(self.state)
                    target = next(t for t in candidate.recent_turns if t["id"] == turn["id"])
                    apply_tasks(candidate, changes, target)
                    target["task_update_status"] = "applied"
                    target.pop("task_validation_feedback", None)
                    self._commit(candidate)
                    if changes:
                        get_logger().info("memory_tasks_updated turn_id=%s revision=%d changes=%d", turn["id"], self.state.revision, len(changes))
                except StorageError:
                    raise
                except Exception as exc:
                    self._error(exc, turn["id"], "tasks")
            attempted = set()
            while len(self.state.recent_turns) > self.policy.recent_turns:
                if self.extractor is None or calls >= self.policy.maintenance_calls or time.monotonic() >= deadline:
                    break
                overflow = len(self.state.recent_turns) - self.policy.recent_turns
                turn = next((t for t in self.state.recent_turns[:overflow]
                             if t["id"] not in attempted and t["task_update_status"] == "applied"), None)
                if turn is None:
                    break
                attempted.add(turn["id"])
                checksum = digest(turn)
                job_id = digest({"turn": turn["id"], "hash": checksum, "policy": 1})
                candidate = deepcopy(self.state)
                job = next((j for j in candidate.compaction["jobs"] if j["job_id"] == job_id), None)
                if job is None:
                    job = {"job_id": job_id, "turn_id": turn["id"], "source_hash": checksum, "policy_version": 1, "status": "pending", "attempts": 0, "next_fragment": 0, "proposals": []}
                    candidate.compaction["jobs"].append(job)
                job["attempts"] += 1
                self._commit(candidate)
                fragments = self._fragments(turn)
                job = next(j for j in self.state.compaction["jobs"] if j["job_id"] == job_id)
                while job["next_fragment"] < len(fragments) and calls < self.policy.maintenance_calls and time.monotonic() < deadline:
                    fragment = fragments[job["next_fragment"]]
                    calls += 1
                    try:
                        proposals = self.extractor.extract_facts(self._batch(turn, "facts", fragment))
                        # Validate before saving proposals or accepting the next fragment.
                        probe = deepcopy(self.state)
                        merge_facts(probe, proposals, [turn])
                    except StorageError:
                        raise
                    except Exception as exc:
                        candidate = deepcopy(self.state)
                        failed_job = next(j for j in candidate.compaction["jobs"] if j["job_id"] == job_id)
                        # Only our fixed validation messages are fed back, never raw model output.
                        failed_job["validation_feedback"] = _failure_detail(exc)
                        self._commit(candidate)
                        self._error(exc, turn["id"], "facts", job_id, job["next_fragment"])
                        break
                    candidate = deepcopy(self.state)
                    update = next(j for j in candidate.compaction["jobs"] if j["job_id"] == job_id)
                    update["proposals"].extend(proposals)
                    update["next_fragment"] += 1
                    self._commit(candidate)
                    job = update
                if job["next_fragment"] < len(fragments):
                    continue
                candidate = deepcopy(self.state)
                fact_ids = merge_facts(candidate, job["proposals"], [turn])
                ref = self.store.archive(turn, candidate.memory_epoch) if self.store else {"turn_id": turn["id"], "hash": checksum, "epoch": candidate.memory_epoch, "path": None}
                candidate.archives.append(ref)
                candidate.compaction["receipts"].append({"job_id": job_id, "turn_id": turn["id"], "source_hash": checksum, "applied_revision": candidate.revision + 1, "fact_ids": fact_ids, "archive": ref})
                candidate.compaction["jobs"] = [j for j in candidate.compaction["jobs"] if j["job_id"] != job_id]
                candidate.recent_turns = [t for t in candidate.recent_turns if t["id"] != turn["id"]]
                candidate.maintenance["pending_turn_ids"] = [x for x in candidate.maintenance["pending_turn_ids"] if x != turn["id"]]
                self._commit(candidate)
                get_logger().info("memory_compacted turn_id=%s job_id=%s revision=%d facts=%d recent=%d", turn["id"], job_id, self.state.revision, len(fact_ids), len(self.state.recent_turns))
            if self.state.maintenance["last_error_code"] and all(t["task_update_status"] == "applied" for t in self.state.recent_turns) and len(self.state.recent_turns) <= self.policy.recent_turns:
                candidate = deepcopy(self.state)
                candidate.maintenance.update(last_error_code=None, last_error=None, pending_turn_ids=[])
                self._commit(candidate)
        except MemoryError:
            # Storage failures must stop the agent; extractor/validation failures are recoverable.
            raise
        except Exception as exc:
            raise MemoryError("模型维护失败：" + type(exc).__name__) from exc
        if len(self.state.recent_turns) >= self.policy.backlog_warning_turns:
            self.notices.append("记忆积压达到阈值，本次只加载容量内的最近对话；可用 /memory retry 重试。")

    def maintain_safely(self):
        try:
            self.maintain()
        except StorageError:
            raise
        except MemoryError as exc:
            # Save the failure classification only; no raw potentially private model output in logs.
            target = next((t for t in self.state.recent_turns if t["task_update_status"] != "applied"), None)
            if target is None and len(self.state.recent_turns) > self.policy.recent_turns:
                target = self.state.recent_turns[0]
            self._error(exc, target["id"] if target else None)

    def reset(self):
        candidate = deepcopy(self.state)
        candidate.recent_turns = []
        candidate.compaction["jobs"] = []
        candidate.active_task_id = None
        candidate.maintenance = {"pending_turn_ids": [], "last_error_code": None}
        for task in candidate.tasks:
            if task["status"] not in {"completed", "cancelled"}:
                task.update(status="blocked", blockers=["对话已重置，继续前需核查状态和授权"], updated_at=now())
        self._commit(candidate)
        self._runtime_messages.clear()

    def start_session(self):
        if self.current:
            raise MemoryError("活动轮次不能切换会话")
        if self.state.maintenance.get("purge_pending"):
            raise StorageError("物理清理尚未完成，不能开始新会话")
        sessions = deepcopy(self.state.sessions)
        if self.store and (self.state.revision or self.state.recent_turns or self.state.tasks):
            sessions.append(self.store.archive_session(self.state))
        candidate = MemoryState(
            revision=self.state.revision, memory_epoch=self.state.memory_epoch,
            created_at=self.state.created_at, scope=deepcopy(self.state.scope),
            next_sequence=self.state.next_sequence, facts=deepcopy(self.state.facts),
            forgotten=deepcopy(self.state.forgotten), migration=deepcopy(self.state.migration),
            sessions=sessions)
        self._commit(candidate)
        self._runtime_messages.clear()
        self.notices.clear()
        return self.state.session_id

    def resume_session(self, session_id: str) -> str:
        target_id = (session_id or "").strip()
        if not target_id:
            raise MemoryError("会话 ID 不能为空")
        if self.current:
            raise MemoryError("活动轮次不能切换会话")
        if self.state.maintenance.get("purge_pending"):
            raise StorageError("物理清理尚未完成，不能恢复会话")
        if target_id == self.state.session_id:
            self._runtime_messages.clear()
            return self.state.session_id
        if self.store is None:
            raise MemoryError("记忆持久化未启用，无法恢复历史会话")
        target_ref = next((ref for ref in self.state.sessions if ref["session_id"] == target_id), None)
        if target_ref is None:
            raise MemoryError(f"未找到会话：{target_id}")
        snapshot = self.store.load_session(target_ref)
        sessions = [deepcopy(ref) for ref in self.state.sessions if ref["session_id"] != target_id]
        if self.state.recent_turns or self.state.tasks or self.state.archives:
            sessions.append(self.store.archive_session(self.state))
        candidate = MemoryState(
            revision=self.state.revision,
            memory_epoch=self.state.memory_epoch,
            created_at=self.state.created_at,
            scope=deepcopy(self.state.scope),
            next_sequence=max(self.state.next_sequence, snapshot.get("next_sequence", 1)),
            recent_turns=deepcopy(snapshot.get("recent_turns", [])),
            facts=deepcopy(self.state.facts),
            tasks=deepcopy(snapshot.get("tasks", [])),
            active_task_id=snapshot.get("active_task_id"),
            compaction=deepcopy(snapshot.get("compaction", {"jobs": [], "receipts": []})),
            archives=deepcopy(snapshot.get("archives", [])),
            forgotten=deepcopy(self.state.forgotten),
            maintenance=deepcopy(snapshot.get("maintenance", {"pending_turn_ids": [], "last_error_code": None})),
            migration=deepcopy(self.state.migration),
            session_id=snapshot["session_id"],
            session_started_at=snapshot["session_started_at"],
            sessions=sessions,
        )
        self._commit(candidate)
        self._runtime_messages.clear()
        self.notices.clear()
        return self.state.session_id

    def forget_fact(self, fact_id: str):
        candidate = deepcopy(self.state)
        fact = next((f for f in candidate.facts if f["id"] == fact_id), None)
        if fact is None:
            raise MemoryError("事实ID不存在")
        key = fact_key(fact)
        # Remove all versions of this attribute; no hidden superseded value should reactivate.
        candidate.facts = [f for f in candidate.facts if fact_key(f) != key]
        candidate.forgotten.append({"key": key, "through_sequence": candidate.next_sequence - 1, "deleted_at": now()})
        # Pending proposals must not retain the forgotten value.
        for job in candidate.compaction["jobs"]:
            job["proposals"] = [p for p in job["proposals"] if fact_key(dict(p, scope_id=p.get("scope_id", candidate.scope["id"]))) != key]
        self._commit(candidate)

    def clear_all(self):
        self._runtime_messages.clear()
        candidate = MemoryState(scope=deepcopy(self.state.scope))
        candidate.maintenance["purge_pending"] = True
        self._commit(candidate)
        failures = self.store.purge() if self.store else []
        candidate = deepcopy(self.state)
        candidate.maintenance.update(purge_pending=bool(failures), purge_residuals=failures)
        self._commit(candidate)
        return failures

    def use_task(self, task_id: str):
        candidate = deepcopy(self.state)
        task = next((t for t in candidate.tasks if t["id"] == task_id and t["status"] not in {"completed", "cancelled"}), None)
        if task is None:
            raise MemoryError("未完成任务ID不存在")
        candidate.active_task_id = task_id
        self._commit(candidate)

    def cancel_task(self, task_id: str):
        candidate = deepcopy(self.state)
        task = next((t for t in candidate.tasks if t["id"] == task_id), None)
        if task is None:
            raise MemoryError("任务ID不存在")
        task.update(status="cancelled", updated_at=now())
        if candidate.active_task_id == task_id:
            candidate.active_task_id = None
        self._commit(candidate)

    def summary(self):
        return {"session_id": self.state.session_id, "previous_sessions": len(self.state.sessions),
                "recent_turns": len(self.state.recent_turns), "facts": len(self.state.facts), "unfinished_tasks": sum(t["status"] not in {"completed", "cancelled"} for t in self.state.tasks), "active_task_id": self.state.active_task_id, "maintenance": self.state.maintenance, "revision": self.state.revision, "archives": len(self.state.archives), "orphan_archives": self.store.orphan_count(self.state) if self.store else 0}

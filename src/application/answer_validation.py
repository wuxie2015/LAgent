"""Check explicit file-edit and execution claims against this turn's tools."""
import re


_DONE = r"(?:已(?:经)?(?:(?!未|没有|无法|不能)[^。！？\n，,；;]){0,24}|成功)"
_CLAIMS = {
    "文件写入": re.compile(
        _DONE + r"(?:创建|新建|修改|写入|保存|生成)[^。！？\n]{0,45}(?:文件|脚本|代码|目录|\.[a-z0-9]{1,8}\b)"
        r"|(?:文件|脚本|代码|目录)[^。！？\n]{0,12}已(?:经)?(?:创建|修改|写入|保存)"
        r"|\bI(?: have|['’]ve)? (?:created|modified|saved|written)\b[^.!?\n]{0,50}\b(?:file|script|code)\b",
        re.I),
    "代码运行": re.compile(
        _DONE + r"(?:运行|执行|测试|验证)(?:了|过|成功|完成|代码|脚本|程序|命令|测试|[\s，。]|$)"
        r"|(?:代码|脚本|程序|命令|测试)已(?:经)?(?:运行|执行|通过)"
        r"|\bI(?: have|['’]ve)? (?:run|ran|executed|tested)\b", re.I),
}


def unsupported_claims(answer, turn):
    # Do not treat code, block quotes, and quoted examples as current actions.
    prose = re.sub(r"```[\s\S]*?```", "", answer)
    prose = "\n".join(line for line in prose.splitlines() if not line.lstrip().startswith(">"))
    prose = re.sub(r'[“「『"](?:我|已|I\b)[^”」』"\n]*[”」』"]', "", prose)
    prose = "\n".join(line for line in prose.splitlines()
                      if not re.match(r"\s*(?:之前|此前|上次|历史记录|例如|比如|示例|假设)", line))
    succeeded = {execution["name"] for execution in turn.get("tool_executions", [])
                 if execution["status"] == "succeeded"}
    support = {
        "文件写入": bool(succeeded & {"write_file", "shell"}),
        "代码运行": bool(succeeded & {"run_python", "shell"}),
    }
    return [label for label, pattern in _CLAIMS.items() if pattern.search(prose) and not support[label]]


def execution_notice(turn):
    executions = turn.get("tool_executions", [])
    summary = "，".join(f"{e['name']}={e['status']}" for e in executions) or "无工具调用"
    return ("\n应用核对的本轮工具执行状态：" + summary +
            "。只依据本轮成功结果声明文件写入或代码运行。历史回答中的完成声明不能作为本轮执行证明。")

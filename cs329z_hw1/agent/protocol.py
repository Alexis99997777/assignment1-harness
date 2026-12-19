"""
Problem 6 (tool_protocol): the text format that lets the LLM call tools.
========================================================================

Protocol 位置：**agent ↔ LLM**（不是 agent ↔ 工具）
  因为 LLM 的接口只能吐字符串，我们要让它用字符串表达
  "我要调工具 X，参数是 Y"，然后解析回结构。

----------------------------------------------------------------------
格式设计（可以写进 design memo）
----------------------------------------------------------------------

   <可选的前置文本>
   <tool_call>{"name": "add", "args": {"a": 17, "b": 25}}</tool_call>

三个要点：
  1. 分隔符用 <tool_call> / </tool_call>（XML 风格）
  2. payload 是严格的 JSON
     → 1 vs 1.0 vs "1" vs true 都能保持 JSON 类型
  3. 关键技巧：写入前把 payload 里所有 "<" 替换成 "\\u003c"
     → payload 里绝不会出现 "<tool_call>" 子串
     → 嵌套调用（args 本身包含 tool_call 文本）也不会误解析

----------------------------------------------------------------------
3 个函数的分工
----------------------------------------------------------------------
  render_tools(schemas) -> str      给 LLM 看的"工具说明书"
  parse_response(text)  -> Parsed   解析 LLM 回复（真·生产环节）
  format_call(text,call)-> str      给 ScriptedLM 用的伪造函数
                                    （真实 LLM 不用）

----------------------------------------------------------------------
测试覆盖的 5 类情况
----------------------------------------------------------------------
  1. round trip: parse(format(text, call)) 还原 name/args/text
  2. 嵌套: args 的字符串本身包含 <tool_call>...
  3. 两个 call → error
  4. 截断: 切 reply 任意位置都不能 raise
  5. 乱码: "{", "}", "<<"...任何输入都不能 raise
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

from cs329z_hw1.types import ParsedResponse, ToolCall

# ----------------------------------------------------------------------
# 分隔符常量
# ----------------------------------------------------------------------
# 两个都以 "<" 开头，只要 payload 里没有 "<"，就不会假阳性
START = "<tool_call>"
END = "</tool_call>"


# ======================================================================
# format_call
# ======================================================================
# 给定 (text, call) 产出一条合法 reply 字符串。
# 只在测试里被 ScriptedLM 用；真实 LLM 自己按规则写格式。
def format_call(text: str, call: ToolCall) -> str:
    # ---- 1. 把 call 编码成 JSON ----
    # 不要修改 call.args（测试会检查 call 对象没被改）
    # ensure_ascii=False → unicode 字符原样保留（café / 日本語 / 😀）
    payload = json.dumps(
        {"name": call.name, "args": call.args},
        ensure_ascii=False,
    )

    # ---- 2. 关键：转义所有 "<" ----
    # 为什么：args 里可能含 "<tool_call>" 字面字符串；json.dumps
    # 不会动它（JSON 规范允许 < 原样出现在字符串里）。
    # 不转义就会在 payload 里出现假的 START 分隔符。
    # 做法：所有 "<" 换成 "<"（6 字符 JSON 转义）
    # JSON 解析器会把 "<" 解回 "<"，round-trip 无损
    safe_payload = payload.replace("<", "\\u003c")

    # ---- 3. 拼最终字符串 ----
    stripped = text.strip()
    if stripped:
        return f"{stripped}\n{START}{safe_payload}{END}"
    # 空 text → 直接是 call，仍然是非空字符串
    return f"{START}{safe_payload}{END}"


# ======================================================================
# parse_response
# ======================================================================
# 读一条 reply，拆出 text / tool_call / error
# 永不 raise（测试硬要求）
def parse_response(text: str) -> ParsedResponse:
    # 容错：None 当空串
    if text is None:
        text = ""

    # ---- 1. 扫描所有 <tool_call> 位置 ----
    # str.find 循环比正则更简单、不容易出错
    start_positions: List[int] = []
    i = 0
    while True:
        j = text.find(START, i)
        if j < 0:
            break
        start_positions.append(j)
        i = j + 1  # 下一次从 j+1 开始找

    # ---- 2. 扫描所有 </tool_call> 位置 ----
    end_positions: List[int] = []
    i = 0
    while True:
        j = text.find(END, i)
        if j < 0:
            break
        end_positions.append(j)
        i = j + 1

    n_starts = len(start_positions)

    # ---- Case A: 没有 <tool_call> → 纯文本回复（最终答案）----
    # 可能有孤立的 </tool_call>（奇怪但不是 call），当纯文本
    if n_starts == 0:
        return ParsedResponse(text=text.strip(), tool_call=None, error=None)

    # ---- Case B: 多个 <tool_call> → 两个 call，不允许 ----
    # format 保证 payload 里不含 "<"，所以多次出现一定是真的多个 call
    if n_starts > 1:
        return ParsedResponse(
            text="",
            tool_call=None,
            error=f"Reply contains {n_starts} tool calls; at most one is allowed per reply.",
        )

    # ---- Case C: 恰好 1 个 <tool_call> ----
    start = start_positions[0]
    matching_ends = [e for e in end_positions if e > start]

    # ---- C1: 没有配对的 </tool_call> → 截断在 call 内部 ----
    if not matching_ends:
        return ParsedResponse(
            text="",
            tool_call=None,
            error="Tool call was cut off before </tool_call>.",
        )

    end = matching_ends[0]
    payload = text[start + len(START) : end]

    # ---- C2: 尝试解析 JSON ----
    # 需要容错：模型可能写错或半截 JSON
    try:
        obj = json.loads(payload)
    except json.JSONDecodeError as e:
        return ParsedResponse(
            text="",
            tool_call=None,
            error=f"Tool call payload is not valid JSON: {e.msg}",
        )

    # ---- C3: JSON 结构检查 ----
    if not isinstance(obj, dict):
        return ParsedResponse(
            text="",
            tool_call=None,
            error=f"Tool call payload must be a JSON object, got {type(obj).__name__}.",
        )
    name = obj.get("name")
    if not isinstance(name, str) or not name:
        return ParsedResponse(
            text="",
            tool_call=None,
            error="Tool call payload is missing a non-empty 'name' field.",
        )
    args = obj.get("args", {})
    if not isinstance(args, dict):
        return ParsedResponse(
            text="",
            tool_call=None,
            error="Tool call 'args' must be a JSON object.",
        )

    # ---- C4: 成功 ----
    # text 是 <tool_call> 前面的内容；</tool_call> 之后的忽略
    text_before = text[:start].strip()
    return ParsedResponse(
        text=text_before,
        tool_call=ToolCall(name=name, args=args),
        error=None,
    )


# ======================================================================
# render_tools
# ======================================================================
# 给 LLM 看的"工具说明书"，塞到 system prompt 里
def render_tools(schemas: List[Dict[str, Any]]) -> str:
    lines: List[str] = []

    # ---- 顶部：格式说明 ----
    # 示例 + 规则，让模型一眼看懂
    lines.append(
        "You have the tools listed below. To call a tool, write a reply "
        "that ends with ONE tool call in this exact format:"
    )
    lines.append("")
    lines.append(f'{START}{{"name": "<tool_name>", "args": {{...}}}}{END}')
    lines.append("")
    lines.append("Rules:")
    lines.append("  * args must be a JSON object; use the EXACT parameter names below.")
    lines.append("  * Use correct JSON types: numbers are numbers (not strings),")
    lines.append("    booleans are true/false, null is null.")
    lines.append("  * At most ONE tool call per reply.")
    lines.append("  * If no tool is needed, reply with plain text (no tool_call block).")
    lines.append("")
    lines.append("Available tools:")
    lines.append("")

    # ---- 每个工具一段 ----
    for s in schemas:
        name = s.get("name", "<unnamed>")
        desc = s.get("description", "")
        params = s.get("parameters", {})

        lines.append(f"### {name}")
        if desc:
            lines.append(desc)
        # 整个 JSON Schema 原样展示
        # 测试要求参数名出现在输出里 → dump 完整 schema 就一定包含
        lines.append("parameters (JSON Schema):")
        lines.append(json.dumps(params, indent=2, ensure_ascii=False))
        lines.append("")

    return "\n".join(lines)

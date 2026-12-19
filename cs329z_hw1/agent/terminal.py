"""
Problem 10 (terminal): the run_terminal tool implementation.
============================================================

把课程给的 sandbox.run_terminal 包装成一个 agent 工具。

---------------------------------------------------------------------
Status 映射规则（handout 第 18 页）
---------------------------------------------------------------------
sandbox.run_terminal() 返回 TerminalResult（永不 raise），我们要把它
翻译成 registry 的 ToolResult 状态：

  exit_code == 0            → "ok"           （命令跑成功）
  exit_code != 0            → "tool_error"   （非零退出码）
  timed_out                 → "tool_error"   （超时被杀）
  rejected (allowlist)      → "tool_error"   （沙箱拒绝执行）

实现技巧：registry 只在 fn **raise** 时才给 tool_error。
所以非 ok 情况我们都用 `raise RuntimeError(...)`。
registry.execute 会把 exc 的消息塞进 ToolResult.content。

---------------------------------------------------------------------
Large output handling（design decision）
---------------------------------------------------------------------
问题：一条 `ls` / `python3 -c` 可能打几十万字符，直接塞 LM 会：
  * 爆 context_budget
  * 下次调用更爆

现代 agent 系统的做法：
  mini-swe-agent    全部原样塞进 context（短会话 OK，长会话爆）
  Codex CLI         head + tail 截断                 ← 我们选这个
  OpenHands / Claude Code / Gemini  截断 + 写到文件让模型 re-read
  summarize         再调一次 LLM 生成摘要

**我们选 head + tail**：
  * 最简单，不花钱（不调 LLM）
  * 保留开头（通常有总结/标题）+ 结尾（通常是结果）
  * 中间插一段 "[... N chars elided ...]" 让模型知道被截了
  * 模型要看细节可以再跑一条 grep/head/tail 命令

预算：按 config.context_budget 的 1/10 给 tool output
  context_budget=16000 → 1600 tokens per output ≈ 6400 chars
  context_budget=6000  → 600 tokens per output  ≈ 2400 chars

这个比例让 3-5 个 tool_result 加起来还能塞进一轮 messages。
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from cs329z_hw1 import sandbox

# ----------------------------------------------------------------------
# 输出截断的两个参数
# ----------------------------------------------------------------------
# tokens.py 规定 4 chars = 1 token，我们按这个估算
CHARS_PER_TOKEN = 4

# 每个输出至少保留这么多 token，防止 context_budget 太小时输出完全被吞
MIN_OUTPUT_TOKENS = 300


def _truncate(text: str, max_chars: int) -> str:
    """
    把 text 截成 head + "[... elided ...]" + tail 的形式。
    如果 text 本身够短，原样返回。
    """
    if len(text) <= max_chars:
        return text
    # 预留中间提示的空间
    half = (max_chars - 60) // 2
    head = text[:half]
    tail = text[-half:]
    elided = len(text) - len(head) - len(tail)
    return (
        f"{head}\n"
        f"\n[... {elided} characters elided; "
        f"run `grep` / `head` / `tail` / `sed -n '<lines>'` to see more ...]\n\n"
        f"{tail}"
    )


def _format_result(result: sandbox.TerminalResult, max_chars_per_stream: int) -> str:
    """组装"ok 时返回给模型"的字符串。"""
    stdout = _truncate(result.stdout, max_chars_per_stream)
    stderr = _truncate(result.stderr, max_chars_per_stream)
    return (
        f"exit_code: {result.exit_code}\n"
        f"stdout:\n{stdout}\n"
        f"stderr:\n{stderr}"
    )


# ======================================================================
# 对外接口：给 cardinal_tools.py 的 run_terminal fn 用
# ======================================================================
def run(
    cmd: str,
    *,
    workspace: Optional[Path],
    timeout: float,
    context_budget: int,
) -> str:
    """
    执行 cmd，返回给模型看的字符串。
    非 "ok" 情况一律 raise，让 registry 把它变成 tool_error。
    """
    # ---- 预算：输出上限按 context_budget 的 1/10 分配 ----
    # 为什么 1/10：一轮 messages 里有 system prompt + user + 多个 assistant
    # + 多个 tool_result，给每个 tool_result 约 10% 预算最稳
    max_output_tokens = max(MIN_OUTPUT_TOKENS, context_budget // 10)
    # 两路流各一半（stdout 和 stderr）
    max_chars_per_stream = (max_output_tokens * CHARS_PER_TOKEN) // 2

    # ---- 调 sandbox（永不 raise）----
    result = sandbox.run_terminal(cmd, workspace=workspace, timeout=timeout)

    # ---- 分发四种结果 ----
    # 1) 被 allowlist 拒绝
    if result.rejected:
        # content 必须含有被拒程序名（测试检查 "curl" 在 content 里）
        # result.reason 已经包含了这个（sandbox 的格式 "'curl' is not an allowed program"）
        raise RuntimeError(f"Command rejected by sandbox. {result.reason}")

    # 2) 超时被杀
    # 测试要求 content 匹配 r"tim(ed|e)[ -]?out|time limit|killed"
    # result.reason 已经写了 "Timed out after X seconds"，天然满足
    if result.timed_out:
        stdout = _truncate(result.stdout, max_chars_per_stream)
        stderr = _truncate(result.stderr, max_chars_per_stream)
        raise RuntimeError(
            f"{result.reason}\n"
            f"stdout so far:\n{stdout}\n"
            f"stderr so far:\n{stderr}"
        )

    # 3) 非零退出码
    if result.exit_code != 0:
        # 把 exit_code / stdout / stderr 都带上，模型才能诊断
        # 测试 test_exit_code_and_stderr_are_visible 要求三者都在 content 里
        raise RuntimeError(_format_result(result, max_chars_per_stream))

    # 4) 成功：正常返回
    # 测试 test_exit_code_zero_is_visible 要求 content 里有 "0"
    return _format_result(result, max_chars_per_stream)

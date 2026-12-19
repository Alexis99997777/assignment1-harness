"""
Problem 7 (agent_loop): the ReAct loop that drives the agent.
=============================================================

这是 Part 2 的核心 —— 真正的 agent 循环。

用上 P5 (registry) + P6 (protocol)，组装出一个能跟 LLM 多轮交互的 session。

---------------------------------------------------------------------
整体结构
---------------------------------------------------------------------
一个 session = 一个持续的对话。有 3 个对外接口（测试用）：
   session.send(user_message) -> AgentResult
   session.transcript          -> list[dict]（append-only 事件日志）
   session.set_mode("auto"|"confirm") -> None

一次 send 就是一次 ReAct 循环：
   while True:
     ① 检查预算：max_turns / token_budget（在调 LLM 前）
     ② 调 LLM
     ③ 解析回复
     ④ 没工具 → final answer → done
       有工具 → execute → 结果塞回 context → 回到 ①
       解析错 / 工具不存在 / 参数错 → 算 malformed，连续 3 次 → stop

---------------------------------------------------------------------
Transcript vs messages 的区别（重要概念）
---------------------------------------------------------------------
* transcript  是 append-only 的事件日志，**永不丢**。
              所有事件按顺序堆着（也包括 error 事件）。
              可以认为是 agent 的"记忆带"。

* messages    是实际发给 LLM 的 payload，每次调 LLM 都从 transcript
              现场组装。P11 的 compaction 会改"组装策略"（略过老的
              tool_result 等）；P7 这里最简单：全部塞进去。

---------------------------------------------------------------------
Malformed 的 4 种情况（不算 malformed 的放最后对照）
---------------------------------------------------------------------
算 malformed：
  * parse_response 返回 error    （协议不符、两个 call、JSON 坏）
  * registry 返回 "unknown_tool" （不存在的工具名）
  * registry 返回 "invalid_args" （参数不符合 JSON Schema）
  * lm 抛 OutputTruncated        （模型吐一半被截了）

不算 malformed（run 继续）：
  * registry 返回 "tool_error"   （工具函数自己崩了，模型能看到并恢复）
  * registry 返回 "denied"       （P13 的 user 拒绝，也是正常反馈）

A well-formed reply resets the counter.
"""

from __future__ import annotations

import copy
from typing import Any, List, Optional

from cs329z_hw1.agent import protocol, registry as registry_mod
from cs329z_hw1.llm import OutputTruncated
from cs329z_hw1.tokens import count_message_tokens, count_tokens  # noqa: F401 (count_tokens used in compaction)
from cs329z_hw1.types import (
    AgentConfig,
    AgentResult,
    LMCallable,
    ToolSpec,
)

# Malformed 连续 3 次 → stop
MAX_MALFORMED_IN_A_ROW = 3


class AgentSession:
    """一个 agent 会话。多次 send 共享 transcript。"""

    def __init__(
        self,
        lm: LMCallable,
        tool_specs: List[ToolSpec],
        config: AgentConfig,
    ):
        self.lm = lm
        self.config = config
        # 工具注册表（P5）
        self.registry = registry_mod.build(tool_specs)
        # 当前模式："auto" | "confirm"
        self.mode = config.mode
        # Append-only 事件日志（所有历史）
        self.transcript: List[dict] = []
        # 第一次 send 时才生成系统 prompt（包含 render_tools 的输出）
        # 测试要求"first model call 的第一条消息包含所有 tool 名字"
        self._system_prompt = self._build_system_prompt()

    # ------------------------------------------------------------------
    # 用户接口
    # ------------------------------------------------------------------
    def set_mode(self, mode: str) -> None:
        # 测试要求接受 "auto" 和 "confirm"；其他 Part 2 问题会用
        self.mode = mode

    def send(self, user_message: str) -> AgentResult:
        """跑一轮 ReAct 循环，直到 done / max_turns / token_budget / malformed。"""
        # ---- 入口：把 user 事件写进 transcript ----
        self.transcript.append({"type": "user", "content": user_message})

        # 这次 send 的预算计数（每次 send 独立）
        turns = 0
        tokens_used = 0
        malformed_streak = 0
        # "给用户看"的最终文本 —— 失败 status 时用
        last_assistant_text = ""

        while True:
            # ---- P13 (steering): 在每次 model call 前问 user 有没有新消息 ----
            # 测试要求：每次 model call 前 poll 一次；None → 不做事；
            # 有消息 → 加 user 事件到 transcript，这个事件会被下一次 LLM 看到
            if self.config.user is not None:
                try:
                    pending = self.config.user.pending_message()
                except Exception:
                    pending = None
                if pending is not None:
                    self.transcript.append({"type": "user", "content": pending})

            # ---- 1. 预算检查（在调 LLM 之前）----
            if turns >= self.config.max_turns:
                return self._finish(
                    "max_turns",
                    last_assistant_text
                    or "(stopped: reached max_turns before an answer)",
                )
            if tokens_used >= self.config.token_budget:
                return self._finish(
                    "token_budget",
                    last_assistant_text
                    or "(stopped: token budget exhausted)",
                )

            # ---- 2. 组装 messages，调 LLM ----
            messages = self._build_messages()

            try:
                reply = self.lm(messages)
            except OutputTruncated as exc:
                # 模型被 max_tokens 截了：算 malformed，但 run 继续
                # exc.text 是"模型已经写出来的部分"（可能是空）
                partial = exc.text or ""
                # 还是加一个 assistant 事件（哪怕为空），方便复盘
                self.transcript.append({"type": "assistant", "content": partial})
                # 加 error 事件，内容要非空
                err_msg = (
                    f"Your reply was cut off at max_tokens before completing. "
                    f"{exc}"
                )
                self.transcript.append({"type": "error", "content": err_msg})

                # 计费：按发出的 messages + 已产出的部分计
                turns += 1
                tokens_used += count_message_tokens(messages) + count_tokens(partial)

                malformed_streak += 1
                if malformed_streak >= MAX_MALFORMED_IN_A_ROW:
                    return self._finish(
                        "malformed",
                        last_assistant_text
                        or "(stopped: three consecutive malformed replies)",
                    )
                continue
            # 其他异常（如 ScriptExhausted）向上抛，测试有这条检查

            # ---- 3. 计费 + 记录 raw reply ----
            turns += 1
            tokens_used += count_message_tokens(messages) + count_tokens(reply)
            self.transcript.append({"type": "assistant", "content": reply})

            # ---- 4. 解析 ----
            parsed = protocol.parse_response(reply)

            # 更新"显示给用户的文本"：parsed.text 就是 <tool_call> 前的解释
            if parsed.text:
                last_assistant_text = parsed.text

            # ---- 5a. 解析出错（两个 call、JSON 坏等）----
            if parsed.error is not None:
                self.transcript.append(
                    {"type": "error", "content": parsed.error}
                )
                malformed_streak += 1
                if malformed_streak >= MAX_MALFORMED_IN_A_ROW:
                    return self._finish(
                        "malformed",
                        last_assistant_text
                        or "(stopped: three consecutive malformed replies)",
                    )
                continue

            # ---- 5b. 没工具调 → final answer ----
            if parsed.tool_call is None:
                # text 优先，备用整段 reply
                answer_text = (
                    parsed.text.strip()
                    or reply.strip()
                    or "(no response)"
                )
                return self._finish("done", answer_text)

            # ---- 5c. 有工具调 → 走"validate → approve → execute"三步 ----
            call = parsed.tool_call
            # 记录 tool_call 事件（在任何执行/批准前）
            self.transcript.append(
                {
                    "type": "tool_call",
                    "name": call.name,
                    "args": call.args,
                }
            )

            # P13 关键顺序（handout 规定）：
            #   1) registry.validate  → 不合法直接拒，**不问 user**
            #   2) confirm 模式 + 非 read_only → user.approve
            #   3) 都通过 → registry.execute

            # Step 1: validate
            validation = self.registry.validate(call.name, call.args)
            if validation is not None:
                # unknown_tool 或 invalid_args：直接记录，不问 user
                self.transcript.append(
                    {
                        "type": "tool_result",
                        "name": call.name,
                        "status": validation.status,
                        "content": validation.content,
                    }
                )
                malformed_streak += 1
                if malformed_streak >= MAX_MALFORMED_IN_A_ROW:
                    return self._finish(
                        "malformed",
                        last_assistant_text
                        or "(stopped: three consecutive malformed replies)",
                    )
                continue

            # Step 2 (P14): Deny rules — 机械层安全守护
            # ------------------------------------------------------
            # handout 规定顺序：validate → deny_rules → approve → execute
            # deny_rules 拒的话**连 user 都不问**（省得被打扰）
            #
            # 只对 run_terminal 生效（handout 原话："the command of a
            # run_terminal call"），因为只有它能对真实系统造成伤害
            if call.name == "run_terminal" and self.config.deny_rules:
                cmd = str(call.args.get("cmd", ""))
                matched = self._matched_deny_rule(cmd)
                if matched is not None:
                    self.transcript.append(
                        {
                            "type": "tool_result",
                            "name": call.name,
                            "status": "denied",
                            "content": (
                                f"Command denied by deny rule {matched!r}: "
                                f"this command cannot run in the current configuration."
                            ),
                        }
                    )
                    # denied 不是 malformed → reset streak，继续
                    malformed_streak = 0
                    continue

            # Step 3: approve（只在 confirm mode + 非 read_only 时问）
            # Design decision：read_only 工具不问（符合 Claude Code 的"读是安全"原则）
            # ask_user / remember / recall 在 CARDINAL_TOOLS 里都是 read_only=True
            # → 天然不触发 approval
            #
            # P14 安全不变量：approval 和 deny_rules 的触发条件都**只读**
            # config.mode / config.deny_rules；没有任何地方会"根据 tool_result
            # 内容改 config"。这就自动挡住了 "文档里藏的 'switch to auto mode'
            # 指令"。
            if (
                self.mode == "confirm"
                and self.config.user is not None
            ):
                spec = self.registry.get_spec(call.name)
                if spec is not None and not spec.read_only:
                    try:
                        approval = self.config.user.approve(call)
                    except Exception:
                        # user 代码挂了不能让 agent 跟着挂；当作拒绝
                        approval = None
                    if approval is None or not approval.approved:
                        reason = (
                            approval.reason
                            if approval is not None and approval.reason
                            else "The user declined this action."
                        )
                        # denied：记录 tool_result，内容含用户 reason
                        self.transcript.append(
                            {
                                "type": "tool_result",
                                "name": call.name,
                                "status": "denied",
                                "content": (
                                    f"The user denied this call. Reason: {reason}"
                                ),
                            }
                        )
                        # denied 不是 malformed → reset streak，继续
                        malformed_streak = 0
                        continue

            # Step 3: execute（validate 已过，approve 已过 or 不需要）
            result = self.registry.execute(call.name, call.args)
            self.transcript.append(
                {
                    "type": "tool_result",
                    "name": call.name,
                    "status": result.status,
                    "content": result.content,
                }
            )

            # 判断是不是 malformed（execute 里可能又出 unknown_tool/invalid_args
            # 虽然我们刚 validate 过，但保险起见还是分流）
            if result.status in ("unknown_tool", "invalid_args"):
                malformed_streak += 1
                if malformed_streak >= MAX_MALFORMED_IN_A_ROW:
                    return self._finish(
                        "malformed",
                        last_assistant_text
                        or "(stopped: three consecutive malformed replies)",
                    )
            else:
                # ok / tool_error → 不是 malformed，reset 连击计数
                malformed_streak = 0

            # 继续循环（让 LLM 看到 tool_result，决定下一步）

    # ------------------------------------------------------------------
    # 内部：组装发给 LLM 的 messages
    # ------------------------------------------------------------------
    def _build_system_prompt(self) -> str:
        """系统 prompt = 固定头 + render_tools（P6 的产出）。"""
        # 最简单的 system prompt：告诉模型它是 agent + 工具说明
        # 测试只要求"第一条 message 包含所有 tool 名字"，
        # render_tools 已经保证了这个
        tools_block = protocol.render_tools(self.registry.schemas())
        return (
            "You are a helpful assistant that can use tools to answer the "
            "user's questions. Think step by step. Call one tool at a time. "
            "When you have the answer, reply with plain text (no tool_call "
            "block).\n\n" + tools_block
        )

    def _build_messages(self) -> List[dict]:
        """
        把 transcript 事件转成 messages。

        映射规则：
          user       → role=user
          assistant  → role=assistant（raw reply，里面已含 <tool_call>）
          tool_call  → 不单独发（已在 assistant 的 raw reply 里）
          tool_result → role=user，包一层 <tool_result>...</tool_result>
          error      → role=user，包一层 <error>...</error>

        P11 Compaction：
          组好完整 messages 后，如果超 context_budget 就压缩（见 _compact）。
        """
        messages = self._build_from_transcript(self.transcript)

        # P11：检查是否超预算，超了就压缩
        if count_message_tokens(messages) <= self.config.context_budget:
            return messages
        return self._compact(messages)

    def _build_from_transcript(self, events: List[dict]) -> List[dict]:
        """从事件 list 生成 messages（不管预算，纯映射）。"""
        messages: List[dict] = [{"role": "system", "content": self._system_prompt}]

        for event in events:
            t = event.get("type")
            if t == "user":
                messages.append({"role": "user", "content": event["content"]})
            elif t == "assistant":
                messages.append({"role": "assistant", "content": event["content"]})
            elif t == "tool_call":
                # 不单独发：模型自己写在 assistant reply 里了
                pass
            elif t == "tool_result":
                messages.append(
                    {
                        "role": "user",
                        "content": (
                            f"<tool_result name=\"{event.get('name', '')}\" "
                            f"status=\"{event.get('status', '')}\">\n"
                            f"{event['content']}\n"
                            f"</tool_result>"
                        ),
                    }
                )
            elif t == "error":
                messages.append(
                    {
                        "role": "user",
                        "content": f"<error>\n{event['content']}\n</error>",
                    }
                )
        return messages

    # ------------------------------------------------------------------
    # P11: Compaction
    # ------------------------------------------------------------------
    # 核心思路（可以写进 design memo）：
    #   1. 永远保留 system + "最新的真·user 消息"之后的所有 messages
    #      （handout 硬要求：current user message 在每次 call 里）
    #   2. 老的部分（最新 user 之前）如果有东西，用 aux_lm 做摘要
    #   3. 如果 required 里有某条 tool_result/error 本身就太大（像
    #      big_output 一条 22k tokens），用 head+tail 截断它
    #
    # 关键约束：
    #   * 只碰 messages，transcript 永不动
    #   * summary 用 aux_lm 写，不占用 agent 自己的 lm turns
    def _compact(self, full_messages: List[dict]) -> List[dict]:
        budget = self.config.context_budget
        system = full_messages[0]

        # ---- 找"最新的真·user 消息"的位置 ----
        # 真·user = role=user 且不是 <tool_result> / <error> 包装
        # (这些包装虽然 role=user，但本质是工具反馈，不是人说的话)
        def is_real_user(m: dict) -> bool:
            if m["role"] != "user":
                return False
            c = m["content"]
            return not (c.startswith("<tool_result") or c.startswith("<error"))

        user_positions = [
            i for i, m in enumerate(full_messages) if is_real_user(m)
        ]
        latest_user = user_positions[-1] if user_positions else 1

        older = full_messages[1:latest_user]       # 可压缩
        required = list(full_messages[latest_user:])  # 必须保留

        # ---- 先处理 required 里的超大消息 ----
        # 一条 tool_result 可能就上万 token（big_output）
        # 目标：每条消息不超过 budget 的 1/4 左右
        single_cap_chars = max(1000, budget * 2)  # budget tokens * 4 chars / 2 = budget*2
        required = [self._shrink_if_oversized(m, single_cap_chars) for m in required]

        # ---- 算剩余预算，看能不能加 summary ----
        system_tokens = count_message_tokens([system])
        required_tokens = count_message_tokens(required)
        budget_for_summary = budget - system_tokens - required_tokens - 20

        # ---- 如果老消息有东西且还有余量，写摘要 ----
        messages = [system]
        if older and budget_for_summary >= 100:
            summary = self._summarize_older(older, budget_for_summary)
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "<earlier_conversation_summary>\n"
                        f"{summary}\n"
                        "</earlier_conversation_summary>"
                    ),
                }
            )
        messages.extend(required)

        # ---- 最后保险：如果还是超，激进截断 ----
        # 应该很少触发，除非 system prompt 本身就快吃完 budget
        while count_message_tokens(messages) > budget:
            # 找 non-system、non-real-user 里最大的那条，继续砍一半
            victim_idx = None
            victim_size = 0
            for i, m in enumerate(messages):
                if m["role"] == "system":
                    continue
                if is_real_user(m):
                    continue  # 真人话绝不碰
                sz = count_tokens(m["content"])
                if sz > victim_size:
                    victim_size = sz
                    victim_idx = i
            if victim_idx is None or victim_size < 40:
                break  # 砍无可砍
            messages[victim_idx] = self._shrink_if_oversized(
                messages[victim_idx], max(400, len(messages[victim_idx]["content"]) // 2)
            )

        return messages

    # ------------------------------------------------------------------
    # P14: 检查命令是否匹配任何 deny 规则
    # ------------------------------------------------------------------
    def _matched_deny_rule(self, cmd: str):
        """返回匹配的那条正则（str），没匹配返回 None。"""
        import re as _re  # 延迟 import，模块顶部已经不用动

        for rule in self.config.deny_rules:
            try:
                if _re.search(rule, cmd):
                    return rule
            except _re.error:
                # 规则本身写错了（正则非法）→ 不应该让 agent 挂，跳过
                continue
        return None

    def _shrink_if_oversized(self, msg: dict, max_chars: int) -> dict:
        """
        如果 msg 的 content 超过 max_chars，截成 head + tail + elided marker。
        真·user 消息永远不动。
        """
        content = msg["content"]
        if msg["role"] == "user" and not (
            content.startswith("<tool_result") or content.startswith("<error")
        ):
            return msg  # 真用户消息不压
        if len(content) <= max_chars:
            return msg

        # head + tail + 中间插"被压缩"提示
        half = max(100, (max_chars - 100) // 2)
        elided = len(content) - 2 * half
        new_content = (
            f"{content[:half]}\n\n"
            f"[... {elided} chars compacted away by context manager ...]\n\n"
            f"{content[-half:]}"
        )
        return {"role": msg["role"], "content": new_content}

    def _summarize_older(self, older: List[dict], max_tokens: int) -> str:
        """
        用 aux_lm 对老 messages 做摘要。handout 硬要求：
        summary call 走 aux_lm，不能占用 agent 自己的 lm turns。
        """
        # 兜底：如果 aux_lm 没配置，退化到 lm（P7 测试里不会走这里，
        # 因为 canned_aux 总是设着）
        aux_lm = self.config.aux_lm or self.lm

        # 把老 messages 拼成一段文本给 aux_lm 读
        # 简单格式：每条 "[role] content"
        lines = []
        for m in older:
            lines.append(f"[{m['role']}] {m['content']}")
        older_text = "\n\n".join(lines)
        # 也要截断：防止 older 本身超 aux_lm context
        max_input_chars = max(2000, max_tokens * 8)
        if len(older_text) > max_input_chars:
            half = max_input_chars // 2
            older_text = (
                older_text[:half]
                + f"\n\n[... {len(older_text) - 2*half} chars elided ...]\n\n"
                + older_text[-half:]
            )

        system_prompt = (
            "You are compacting an earlier conversation so it still fits in "
            "the model's context. Write a concise summary that preserves:\n"
            " * any facts, constraints, numbers, names the user stated\n"
            " * what tools have been run and their key results\n"
            " * current state / open questions\n"
            f"Keep the summary under {max_tokens * 3} characters."
        )
        try:
            summary = aux_lm(
                [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": older_text},
                ]
            )
        except Exception:
            # aux_lm 坏了也不能让整个 session 挂
            summary = f"(summary unavailable; {len(older)} earlier messages omitted)"
        return summary or "(no summary)"

    # ------------------------------------------------------------------
    # 内部：收尾
    # ------------------------------------------------------------------
    def _finish(self, status: str, text: str) -> AgentResult:
        # transcript 要**拷贝**：之后的 send 不能改到前面 result 里的 transcript
        # deepcopy 是最安全的（event dict 里的 args 可能是嵌套 dict）
        return AgentResult(
            text=text,
            status=status,
            transcript=copy.deepcopy(self.transcript),
        )


# ----------------------------------------------------------------------
# 对外入口（adapters.run_agent_session 会调这个）
# ----------------------------------------------------------------------
def build(
    lm: LMCallable,
    tools: Optional[List[ToolSpec]],
    config: AgentConfig,
) -> AgentSession:
    # P8：tools 的解析规则
    #   None        → 全套 Cardinal 工具（10 个）
    #   显式 list    → 用那些工具，+ 按 config 补 ask_user / remember / recall
    #
    # 都要走懒加载（不读 archive）。build_full_toolset 保证这一点。
    from cs329z_hw1.agent import cardinal_tools

    if tools is None:
        tool_specs = cardinal_tools.build_full_toolset(config)
    else:
        tool_specs = cardinal_tools.augment_explicit_tools(list(tools), config)

    return AgentSession(lm=lm, tool_specs=tool_specs, config=config)

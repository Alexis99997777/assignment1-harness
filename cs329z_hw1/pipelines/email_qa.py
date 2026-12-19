"""
Problem 4 (email_qa): multi-hop RAG over the email archive.
===========================================================

这是 Part 1 的最后一题，第一次见"**LLM 自己决定搜什么**"。

整体思路（一个"微型 agent"，但循环是我们写的，模型只决定搜或答）：

  loop 最多 HOP_BUDGET=3 次 search：
    1. 给模型发 system + question + 已检索到的邮件摘要
    2. 模型回复要么是 "SEARCH: <query>" 要么是 "ANSWER: <text>"
    3. 如果是 SEARCH → 调 search(query, k=5)，把结果加进 context，再 loop
    4. 如果是 ANSWER → 解析答案 + support ids，返回
    5. 如果 budget 用完了 → 强制再问一次模型要 ANSWER

关键约束（测试检查）：
  * search() 调用次数 ≤ 3，不管模型回复什么
  * support 里的 id 必须是本次 search 真返回过的
    （模型可能瞎编 em-99999，要过滤）
  * 不能 raise，就算 search 返回空、model 回复空/乱码

设计取舍：
  * 用自定义文本格式 (SEARCH:/ANSWER:/SUPPORT:)，解析宽松：
    - 找到 "SEARCH:" / "<search>" / "next query:" / 'action":"search"'
      就当作想搜
    - 否则当作想答，整个 reply 当 answer
  * em-XXXXX 的 id 用正则扫全文抠出来，然后过滤 allowed set
  * 给模型看邮件时只给 subject + body 前 500 字符，省 token
"""

from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional, Set

from cs329z_hw1.types import Email, LMCallable

# ----------------------------------------------------------------------
# 常量
# ----------------------------------------------------------------------
# handout 规定 hop budget = 3（最多调 search 3 次）
HOP_BUDGET = 3

# 每次 search 返回多少邮件。handout 说 "You choose k"。
# 5 是 FakeSearch 的默认值，也是比较均衡的数字：
# - 太小（1-2）→ 多跳时信息不够
# - 太大（20+）→ context 爆炸、噪声多
K_PER_SEARCH = 5


# ----------------------------------------------------------------------
# System prompt：告诉模型它能做什么
# ----------------------------------------------------------------------
# 两件事：
#   1. 定义两种动作的文本格式
#   2. 强调 support 必须用真实见过的 id
SYSTEM_PROMPT = """\
You answer questions about an email archive. For each question you may
call a search tool up to 3 times, then you must give a final answer.

Reply with ONE of the following, nothing else:

  SEARCH: <one line keyword query>

      Use this to retrieve more emails. Write short, specific keywords
      (names, places, projects). Do not repeat a previous query.

  ANSWER: <short answer, usually one phrase or sentence>
  SUPPORT: em-XXXXX, em-XXXXX

      Use this when you can answer from the retrieved emails. The
      SUPPORT line lists ids of the emails that actually support the
      answer. ONLY list ids that appeared in the search results shown
      to you. If no email supports an answer, write:
          ANSWER: None
          SUPPORT:

Rules:
- Base the answer on retrieved emails only. Do not guess from memory.
- If after 3 searches you still cannot find the answer, reply with
  ANSWER: None / SUPPORT: (empty).
- One SEARCH line per reply, or one ANSWER+SUPPORT pair per reply.
  Never both.
"""


# ----------------------------------------------------------------------
# 解析器
# ----------------------------------------------------------------------

# 匹配 em-XXXXX（5 位数字，题目里的 id 格式）
_ID_RE = re.compile(r"\bem-\d{4,6}\b", re.IGNORECASE)

# 识别"模型想要再搜一次"的各种写法：
#   SEARCH: foo bar
#   next query: foo bar
#   <search>foo bar</search>
#   "action": "search", "query": "foo bar"
_SEARCH_PATTERNS = [
    # SEARCH: xxx 或 Search: xxx（放在最前面优先匹配）
    re.compile(r"(?:^|\n)\s*search\s*[:\-]\s*(.+?)(?:\n|$)", re.IGNORECASE),
    # Next query: xxx
    re.compile(r"next\s+query\s*[:\-]\s*(.+?)(?:\n|$)", re.IGNORECASE),
    # <search>xxx</search>
    re.compile(r"<\s*search\s*>(.+?)<\s*/\s*search\s*>", re.IGNORECASE | re.DOTALL),
    # JSON-ish: "action": "search", "query": "xxx"
    re.compile(r'"query"\s*:\s*"([^"]+)"', re.IGNORECASE),
]

# 识别"模型给出答案"的明确前缀
_ANSWER_RE = re.compile(r"(?:^|\n)\s*answer\s*[:\-]\s*(.+?)(?:\n\s*support\b|$)", re.IGNORECASE | re.DOTALL)


def _parse_reply(reply: str) -> Dict[str, Any]:
    """
    把模型回复解析成一个决策 dict:
      {"action": "search", "query": "..."}
      {"action": "answer", "answer": str|None, "support_ids": [...]}
    """
    text = (reply or "").strip()

    # ---- 先试"找搜索意图"----
    # 注意顺序：我们优先识别明确的 SEARCH: 格式；
    # 如果同一回复里既有 SEARCH: 又有 ANSWER:（罕见），SEARCH 优先
    for pat in _SEARCH_PATTERNS:
        m = pat.search(text)
        if m:
            query = m.group(1).strip().strip('"\'')
            if query:
                return {"action": "search", "query": query}

    # ---- 没有搜索意图 → 当答案处理 ----
    # 优先找 "ANSWER: xxx"；没有就把整段当答案
    answer_text: Optional[str]
    m = _ANSWER_RE.search(text)
    if m:
        answer_text = m.group(1).strip()
        # 模型写 "ANSWER: None" 要当作"没答案"
        if answer_text.lower() in ("none", "null", "n/a", ""):
            answer_text = None
    elif text:
        # 没有明确前缀，把整段当答案（但去掉开头的 "ANSWER"/"SUPPORT" 残片）
        answer_text = text
    else:
        # 回复完全是空 → 没答案
        answer_text = None

    # ---- 从全文抠所有 em-XXXXX 的 id ----
    # 用 dict.fromkeys 保留顺序 + 去重
    support_ids = list(dict.fromkeys(_ID_RE.findall(text)))
    # 统一小写一下（测试里 id 都是小写的）
    support_ids = [sid.lower() for sid in support_ids]

    return {"action": "answer", "answer": answer_text, "support_ids": support_ids}


# ----------------------------------------------------------------------
# 把邮件格式化成 LLM 能读的文本
# ----------------------------------------------------------------------
# 每封邮件给：id、subject、body 前 500 字符
# 为什么截 500：防止一次 search 回 5 封超长邮件把 context 爆掉
def _format_emails(emails: List[Email]) -> str:
    if not emails:
        return "(no results)"
    blocks = []
    for e in emails:
        subject = e.get("subject", "") or "(no subject)"
        body = (e.get("body", "") or "").strip()
        if len(body) > 500:
            body = body[:500] + "…"
        blocks.append(
            f"[{e['id']}] from={e.get('from','')} subject={subject!r}\n{body}"
        )
    return "\n---\n".join(blocks)


# ----------------------------------------------------------------------
# 对外入口
# ----------------------------------------------------------------------
def run(
    question: str,
    search: Callable[[str, int], List[Email]],
    lm: LMCallable,
) -> Dict[str, Any]:
    # 记录"本次调用里 search 真返回过"的所有 id，用来过滤模型瞎编的 id
    allowed_ids: Set[str] = set()

    # 记录检索到的邮件文本块，一次次累加喂给模型
    retrieved_blocks: List[str] = []
    # 记录已用过的 query，用于防止死循环时的信息展示
    used_queries: List[str] = []

    searches_done = 0
    # 多做 1 次迭代：3 次 search + 最后 1 次强制答案；
    # 但为了简化，我们允许最多 HOP_BUDGET+1 次 LM 调用
    # 实际上 search 的次数由 searches_done 保护
    max_lm_calls = HOP_BUDGET + 1

    # 存最后一次解析结果，用于兜底返回
    last_parsed: Dict[str, Any] = {"action": "answer", "answer": None, "support_ids": []}

    for _ in range(max_lm_calls):
        # ---- 组装 user message：question + 已有检索结果 + 预算提示 ----
        parts = [f"QUESTION: {question}"]
        if retrieved_blocks:
            parts.append("RETRIEVED EMAILS SO FAR:\n" + "\n===\n".join(retrieved_blocks))
        else:
            parts.append("(no retrieval done yet)")
        remaining = HOP_BUDGET - searches_done
        parts.append(f"Searches remaining: {remaining}")
        if remaining == 0:
            # 明确提示：必须 ANSWER，不许再 SEARCH
            parts.append(
                "You have used all searches. Reply with ANSWER / SUPPORT only, "
                "even if the answer is None."
            )
        user_msg = "\n\n".join(parts)

        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_msg},
        ]

        # ---- 调 LLM ----
        reply = lm(messages)
        parsed = _parse_reply(reply)
        last_parsed = parsed

        # ---- 分发：搜索 vs 答案 ----
        if parsed["action"] == "search":
            # 如果 budget 用完了还想搜 → 不再给搜，下一轮会收到"必须 ANSWER"的提示
            if searches_done >= HOP_BUDGET:
                # 立刻退出循环；下面兜底把答案解析为 None
                break

            query = parsed["query"]
            used_queries.append(query)
            # 调外部 search 函数（测试里可能返回空 list）
            emails = search(query, K_PER_SEARCH)

            # 记录所有返回过的 id，供 support 过滤用
            for e in emails:
                allowed_ids.add(e["id"])

            # 把这批结果拼进 context
            retrieved_blocks.append(
                f"[search #{searches_done + 1}] query={query!r}\n"
                + _format_emails(emails)
            )
            searches_done += 1
            continue

        # action == "answer" → 跳出循环返回
        break

    # ---- 组装最终结果 ----
    answer = last_parsed.get("answer")
    raw_support = last_parsed.get("support_ids", [])
    # 关键：只保留 search 真返回过的 id（防止模型瞎编）
    support = [sid for sid in raw_support if sid in allowed_ids]

    return {"answer": answer, "support": support}

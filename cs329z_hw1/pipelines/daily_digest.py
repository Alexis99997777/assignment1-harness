"""
Problem 2 (daily_digest): write a morning summary for one day's inbox.
=====================================================================

这是 Part 1 的第一个"多调用 pipeline"：好几次 LLM 调用叠起来做一件事。
我们的 pipeline 做的事情（handout 4.2 推荐的 recipe）：

  step 1  对当天每封邮件用 Problem 1 的 run_priority 分类
          （urgent / normal / ignore / unknown），并发调用
  step 2  丢掉 ignore（它们不进 digest）
  step 3  按 thread_id 归并——同一个线程只保留一个代表
  step 4  按 "urgency" 排序：urgent 在前
          "unknown" 当作 "normal" 处理（handout 要求）
  step 5  最后调 **1 次** LLM，让它把排好序的邮件列表写成一段摘要

关于 live 测试的 3 条约束（test_daily_digest.py）：
  (a) 长度：≤ 300 词（len(digest.split())），且不为空
      —— 这个长度要**由 prompt 保证**，不能后处理截断，
         因为测试检查的是 "the digest as the model wrote it"。
  (b) 必须命中：每条 gold urgent 邮件对应的公司/项目/地名
      至少要出现一个别名
      —— 我们把 urgent 邮件的 subject + body 原样塞给模型，
         模型能看到名字就能写进摘要。
  (c) 必须没有：ignore 邮件里的任何词
      —— 我们在 step 2 就把 ignore 过滤掉，模型根本看不到。
      这样最简单最稳。

设计取舍：
  * 并发用 ThreadPoolExecutor。ScriptedLM 不严格线程安全，但
    LM 调用在课程给的 wrapper 里是独立的，测试里用的是 repeat_last
    所以每次拿到同样的回复也不会乱。
  * 我们把 "normal" 和 "unknown" 合成一个 "update" 池，urgent 单独列。
  * 空 day → 返回 "No emails today."；测试只要我们返回字符串就行，
    但 handout 暗示 live 测试里也可能出现非常短的一天。
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Dict, List, Tuple

from cs329z_hw1.pipelines import priority
from cs329z_hw1.types import Email, LMCallable

# ----------------------------------------------------------------------
# 目标词数。真实目标是 ≤300，这里让 prompt 要求 ≤260 留点余量——
# 模型分词 vs. split() 分词有偏差，保守点总比超了好。
# ----------------------------------------------------------------------
TARGET_MAX_WORDS = 260


# ----------------------------------------------------------------------
# System prompt：告诉模型这段摘要该怎么写
# ----------------------------------------------------------------------
# 重点：
#   * 一句"≤260 words"——让模型自己把握长度
#   * 两段结构："URGENT" 在前，"Other" 在后
#   * 每条 urgent 必须点名——这样 must-mention 测试才过
#   * 禁止介绍寒暄之类的废话
DIGEST_SYSTEM = f"""\
You are writing a morning digest for a busy employee. You are given a list
of emails from one day, already filtered (spam/newsletters/announcements
have been removed). Produce a terse morning summary in plain prose.

Hard rules:
- At most {TARGET_MAX_WORDS} words total (len(summary.split())).
- Start with the urgent items, one short sentence each. For each urgent
  item, NAME the company, project, system, or site that the email is
  about. If the sender's name is known use it.
- Then list other noteworthy items (status updates, questions, scheduling)
  in a few short bullet-like sentences grouped by topic where it helps.
- Do not include greetings, sign-offs, or explanations of what a digest is.
- Do not invent facts; if the email does not state a deadline, do not
  write one.
- If the list is empty, write a single short sentence saying there is
  nothing to report.
"""


# ----------------------------------------------------------------------
# 把一封邮件压成 LLM 看得懂的几行文本
# ----------------------------------------------------------------------
# 对 urgent 条目：给完整 body（截断防爆），因为模型需要看到名字
# 对 normal 条目：subject + 开头一小段 body 就够了，省 token
def _email_lines(email: Email, full_body: bool) -> str:
    sender = email.get("from", "")
    subject = email.get("subject", "") or "(no subject)"
    body = (email.get("body", "") or "").strip()
    if not full_body:
        # 截掉只留前 200 字符左右——normal 邮件只需要让模型知道大意
        body = body[:200] + ("…" if len(body) > 200 else "")
    else:
        # urgent 也不要无限长，给 1000 字符封顶，防止一封超长邮件把别的挤掉
        body = body[:1000] + ("…" if len(body) > 1000 else "")
    return f"From: {sender}\nSubject: {subject}\nBody: {body}"


# ----------------------------------------------------------------------
# step 1：并发分类
# ----------------------------------------------------------------------
# priority.run 对每封邮件调一次 LM，互不依赖，可以并行。
def _classify_all(emails: List[Email], lm: LMCallable) -> List[Tuple[Email, Dict[str, str]]]:
    # max_workers 开大一点让延迟别成为瓶颈
    # 具体数字无所谓；handout 说 60 emails → 1 分钟，8 个线程就够
    def one(e: Email) -> Tuple[Email, Dict[str, str]]:
        return (e, priority.run(e, lm))

    with ThreadPoolExecutor(max_workers=8) as pool:
        return list(pool.map(one, emails))


# ----------------------------------------------------------------------
# step 2+3：过滤 ignore + 按 thread 归并
# ----------------------------------------------------------------------
# 规则：
#   * 把 "unknown" 当作 "normal" 处理
#   * 一个 thread 里只要有一封是 urgent，整个 thread 就按 urgent 处理，
#     代表邮件取"最新的 urgent 条目"
#   * 一个 thread 全是 normal → 代表邮件取"最新的一封"
#   * 完全是 ignore 的 thread → 整条扔掉
def _dedupe_by_thread(
    classified: List[Tuple[Email, Dict[str, str]]]
) -> List[Tuple[Email, str]]:
    # 先按 thread_id 聚合
    by_thread: Dict[str, List[Tuple[Email, str]]] = defaultdict(list)
    for email, result in classified:
        # unknown → normal（handout 指定）
        cat = result["category"]
        if cat == "unknown":
            cat = "normal"
        by_thread[email["thread_id"]].append((email, cat))

    representatives: List[Tuple[Email, str]] = []
    for tid, entries in by_thread.items():
        # 先按 date 排序，方便后面取"最新"
        entries.sort(key=lambda ec: ec[0].get("date", ""))

        urgents = [ec for ec in entries if ec[1] == "urgent"]
        non_ignores = [ec for ec in entries if ec[1] != "ignore"]

        if urgents:
            # thread 里有 urgent → 选最新的 urgent 作为代表
            representatives.append((urgents[-1][0], "urgent"))
        elif non_ignores:
            # 没 urgent 但也不全是 ignore → 选最新的 non-ignore
            representatives.append((non_ignores[-1][0], "normal"))
        # else: 整个 thread 都是 ignore → 跳过
    return representatives


# ----------------------------------------------------------------------
# step 4：按 urgency + 时间排序
# ----------------------------------------------------------------------
def _order(items: List[Tuple[Email, str]]) -> List[Tuple[Email, str]]:
    # urgent 排 0 组，normal 排 1 组，组内按 date 升序
    def key(ec: Tuple[Email, str]) -> Tuple[int, str]:
        email, cat = ec
        return (0 if cat == "urgent" else 1, email.get("date", ""))

    return sorted(items, key=key)


# ----------------------------------------------------------------------
# step 5：组装最终 prompt 并调 LM
# ----------------------------------------------------------------------
def _build_user_message(ordered: List[Tuple[Email, str]]) -> str:
    # 分两块：URGENT / OTHER
    urgent_blocks = []
    other_blocks = []
    for email, cat in ordered:
        if cat == "urgent":
            urgent_blocks.append(_email_lines(email, full_body=True))
        else:
            other_blocks.append(_email_lines(email, full_body=False))

    parts = []
    if urgent_blocks:
        parts.append("=== URGENT ===\n\n" + "\n\n---\n\n".join(urgent_blocks))
    else:
        parts.append("=== URGENT ===\n\n(none)")
    if other_blocks:
        parts.append("=== OTHER ===\n\n" + "\n\n---\n\n".join(other_blocks))
    else:
        parts.append("=== OTHER ===\n\n(none)")
    return "\n\n".join(parts)


# ----------------------------------------------------------------------
# 对外入口
# ----------------------------------------------------------------------
def run(emails: List[Email], lm: LMCallable) -> str:
    # ---- 边界情况：空 day ----
    # handout 和测试都允许任何字符串；返回一句说明比空字符串友好
    if not emails:
        return "No emails today."

    # ---- 1. 分类 ----
    classified = _classify_all(emails, lm)

    # ---- 2+3. 过滤 ignore + 按 thread 归并 ----
    reps = _dedupe_by_thread(classified)

    # 如果归并后啥都没剩（当天全是广告），也要给个非空字符串
    if not reps:
        return "No noteworthy emails today — everything was promotional or automated."

    # ---- 4. 排序 ----
    ordered = _order(reps)

    # ---- 5. 最后一次 LLM 调用，写摘要 ----
    user_msg = _build_user_message(ordered)
    messages = [
        {"role": "system", "content": DIGEST_SYSTEM},
        {"role": "user", "content": user_msg},
    ]
    return lm(messages)

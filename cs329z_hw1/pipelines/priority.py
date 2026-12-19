"""
Problem 1 (priority): classify one email as urgent / normal / ignore.
====================================================================

这个 pipeline 只调一次 LLM，做"把一封邮件归类"这一件事。

整体思路：
  1. 在 system prompt 里把分类规则（rubric）告诉模型，并要求它用固定
     两行格式回复：
         CATEGORY: <urgent|normal|ignore>
         REASON:   <一句话解释>
  2. 把邮件格式化成 "From / To / Date / Subject / Body" 的纯文本塞进
     user message。
  3. 调 lm(messages) 拿到一个字符串。
  4. 从字符串里抠出 label 和 reason：
     - 先找 "CATEGORY: xxx" 这种结构化行；没有就在全文里扫描
       urgent / normal / ignore 这三个词。
     - 一个 label 都找不到 -> 返回 "unknown"。
       （测试里 "garbage", "", "whitespace", "refusal",
        '{"label": "high", ...}' 这些回复必须给 unknown。）
     - 多个 label 出现时，取"最后一个"。因为 reasoning 模型经常先
       自言自语再给出最终答案（例："Let me think ... Final: normal"）。

设计取舍：
  * 我们选择"宽松解析"：就算模型没按格式回，只要文本里出现过一个
  label 词就接受。这样 live 测试更容易过。
  * 代价：如果模型在 reason 里偶然写了别的 label 名，可能误判。
  我们加了 "CATEGORY:" 优先匹配来降低这种风险。
"""

from __future__ import annotations

import re

from cs329z_hw1.types import Email, LMCallable


# ----------------------------------------------------------------------
# 常量
# ----------------------------------------------------------------------

# 测试的合法输出是这 4 个之一（前 3 个 + "unknown"）。
CATEGORIES = ("urgent", "normal", "ignore")


# ----------------------------------------------------------------------
# System prompt：把 rubric 压缩给模型
# ----------------------------------------------------------------------
# 注意：规则是 data/priority_rubric.md 的浓缩版。handout 里 Section 7 的
# memo 说"prompt is the lever"，这里就是我们能调的唯一地方。
#
# 关键点：
#   * 从"收件人视角"判断，不是"对公司重不重要"。
#   * "两个工作日内要动"才算 urgent，光有 "URGENT" 字样不算。
#   * 群发 / 广告 / 自动通知就算说 "act now" 也算 ignore。
#   * 强制两行格式，方便我们解析。
SYSTEM_PROMPT = """\
You classify one email for the person it is addressed to. Judge it from the
recipient's point of view, at the time it was sent. Pick exactly one label:

- urgent: the recipient must act or decide the same day, the next working
  day, or by a stated deadline no more than two working days away. The
  email must ask the recipient to do something (or report a live problem
  the recipient is responsible for) AND state or clearly imply that time
  pressure.
- normal: legitimate work or personal mail written for this recipient (or
  a small working group) with no deadline in the next two working days.
  Status updates, FYIs, questions, documents for review, scheduling for
  later dates, replies in a thread, short personal notes.
- ignore: mail the recipient can leave unread at no cost: advertising,
  newsletters, announcements to large employee lists, automated notices
  that ask nothing of the recipient.

Rules of thumb:
- The wording does not decide the label. "URGENT" in the subject with no
  ask is not urgent. A calm "I need your signature by 3 PM today" is.
- Mass mailings are ignore even when they say "act now".
- An automated notice that asks THIS specific recipient to act is normal,
  or urgent if the deadline is within two working days.
- A working day is Monday to Friday, counted from the email's date.

Reply with exactly two lines, nothing else:

CATEGORY: <urgent|normal|ignore>
REASON: <one short sentence explaining why>
"""


# ----------------------------------------------------------------------
# 把 Email dict 变成模型要读的纯文本
# ----------------------------------------------------------------------
# Email 是 TypedDict（types.py），所以用 email["subject"] 读字段，
# 不是 email.subject。
#
# 几个边界情况（handout 第 6 页"Example (email_fixture)"提到的）：
#   * subject 可能是空字符串
#   * body 可能是单行或空
#   * to 可能是空 list
#   * "from" 是 Python 关键字，所以只能用 email["from"] 读
def _format_email(email: Email) -> str:
    sender = email.get("from", "")
    # to 是 list[str]，有时候是空；用 "(no recipient)" 占位比空行好读
    to = ", ".join(email.get("to") or []) or "(no recipient)"
    date = email.get("date", "")
    # 空 subject 用占位符，让模型知道这封邮件本来就没 subject
    subject = email.get("subject", "") or "(blank subject)"
    body = email.get("body", "") or "(empty body)"
    return (
        f"From: {sender}\n"
        f"To: {to}\n"
        f"Date: {date}\n"
        f"Subject: {subject}\n"
        f"\n"
        f"{body}"
    )


# ----------------------------------------------------------------------
# 解析器：从模型回复里抠 label 和 reason
# ----------------------------------------------------------------------

# 匹配单独出现的 label 词（\b 是词边界，避免匹到 "normally" 里面的
# "normal"）。re.IGNORECASE 让 "URGENT" / "Normal" / "ignore" 都能命中。
_LABEL_RE = re.compile(r"\b(urgent|normal|ignore)\b", re.IGNORECASE)

# 结构化行：优先匹配 "CATEGORY: xxx"，也接受 "category - xxx"、
# "Category xxx" 之类的变体。
_CATEGORY_LINE_RE = re.compile(
    r"category\s*[:\-]?\s*(urgent|normal|ignore)", re.IGNORECASE
)

# reason 行同理
_REASON_LINE_RE = re.compile(r"reason\s*[:\-]?\s*(.+)", re.IGNORECASE)


def _extract_label(reply: str) -> str | None:
    """返回 'urgent' / 'normal' / 'ignore'，或 None 表示"回复里没有 label"。"""
    # 空回复、纯空白 -> 没 label
    if not reply or not reply.strip():
        return None

    # 1) 先试结构化匹配（CATEGORY: xxx）
    m = _CATEGORY_LINE_RE.search(reply)
    if m:
        return m.group(1).lower()

    # 2) 退一步：扫全文找所有 label 词
    matches = _LABEL_RE.findall(reply)
    if not matches:
        # 比如 reply = '{"label": "high", ...}' 这种，三个词一个都没出现
        return None

    # 3) 多个 label 都出现时，取最后一个
    #    理由：reasoning 模型经常先自言自语再给结论，
    #    测试里 "Let me think ... Final: normal" 这种例子最后一个是对的。
    return matches[-1].lower()


def _extract_reason(reply: str, label: str | None) -> str:
    """返回非空字符串。测试要求 reason 永远不能是空串。"""
    # 1) 优先找 "REASON: xxx"
    if reply:
        m = _REASON_LINE_RE.search(reply)
        if m:
            reason = m.group(1).strip()
            if reason:
                # 截断一下，防止模型写长篇大论
                return reason[:400]

    # 2) 没有结构化行：拿回复的最后一行当作 reason
    cleaned = (reply or "").strip()
    if cleaned:
        last_line = cleaned.splitlines()[-1].strip()
        return (last_line or cleaned)[:400]

    # 3) 回复完全是空的（空串/纯空白）：label 肯定是 None，
    #    但 reason 还是不能空，给个占位
    if label is None:
        return "model returned no label"
    return f"model replied {label}"


# ----------------------------------------------------------------------
# 对外入口：adapters.run_priority 会调这个
# ----------------------------------------------------------------------
def run(email: Email, lm: LMCallable) -> dict:
    # 组装 messages：system 装规则，user 装邮件正文
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": _format_email(email)},
    ]

    # 唯一的一次 LLM 调用。lm 可能是真实 LM，也可能是 ScriptedLM
    # （确定性测试里），我们这段代码不用关心是哪种。
    reply = lm(messages)

    # 解析回复
    label = _extract_label(reply)
    reason = _extract_reason(reply, label)

    # 兜底：如果 label 不在合法范围 -> "unknown"
    category = label if label in CATEGORIES else "unknown"

    return {"category": category, "reason": reason}

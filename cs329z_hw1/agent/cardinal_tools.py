"""
Problem 8 (cardinal): assemble the Cardinal toolset.
====================================================

把 Part 1 的 pipeline + 新工具都包成 agent 可用的 ToolSpec。

---------------------------------------------------------------------
10 个工具（cardinal.py 固定了 name / parameters / read_only）：
---------------------------------------------------------------------
  Part 1 pipelines → 工具:
    search_emails     (BM25 over emails)       ← P3 包装
    read_email        (by id)                   ← 新
    email_qa          (multi-hop RAG)           ← P4 包装
    daily_digest      (morning summary)         ← P2 包装

  新的 agent 原生工具:
    search_docs       (BM25 over company docs)  ← P9
    read_doc          (read lines of a doc)     ← P9
    run_terminal      (sandboxed shell)         ← P10
    remember          (store a fact)            ← P12
    recall            (retrieve facts)          ← P12
    ask_user          (ask the human)           ← P13

---------------------------------------------------------------------
P8 测试只检查 3 件事：
---------------------------------------------------------------------
  1. tools=None  → 10 个工具名都在 system prompt 里
  2. 创建 session 不读 emails.jsonl（lazy init）
  3. tools=<list> → 精确那些工具，加:
     - ask_user (if config.user)
     - remember / recall (if config.memory_dir)

测试不执行工具！所以这里的实现只要"注册时不炸、被调用时能跑"即可。
实现细节还没补的（P9/P10/P12/P13）先用占位函数。

---------------------------------------------------------------------
Lazy init 的关键
---------------------------------------------------------------------
Email 索引建一次要 3 秒 + 58MB 内存，所以：
  * __init__ 时**不建**
  * 第一次调 search_emails/read_email/email_qa 时才建
  * 建好后 cache 起来给后续调用用

共享状态用 dict 包起来放在闭包里（简单，不用 class）：
    state = {"email_index": None, "archive": None, ...}
    def ensure_email_index(): if state["email_index"] is None: ...
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional

from cs329z_hw1 import data
from cs329z_hw1.cardinal import CARDINAL_TOOLS, cardinal_spec
from cs329z_hw1.types import AgentConfig, ToolSpec


# ======================================================================
# 全部 10 个 Cardinal 工具：tools=None 时用
# ======================================================================
def build_full_toolset(config: AgentConfig) -> List[ToolSpec]:
    """
    返回 10 个 ToolSpec。创建时不读 archive。
    """
    # 共享的 lazy state，所有 email 工具共用
    state: Dict[str, Any] = {
        "email_index": None,
        "email_archive": None,
        "doc_index": None,
    }

    # ---- email 相关的 lazy loader ----
    def _ensure_email_index():
        """第一次调 email 工具时建 BM25 index。建一次，之后复用。"""
        if state["email_index"] is None:
            # 延迟 import 避免环的问题
            from cs329z_hw1.pipelines import bm25

            archive = data.load_emails()
            docs = [data.email_text(e) for e in archive]
            state["email_archive"] = archive
            state["email_index"] = bm25.build(docs)
        return state["email_index"], state["email_archive"]

    # ---- doc 相关的 lazy loader ----
    def _ensure_doc_index():
        if state["doc_index"] is None:
            # P9 里 run_build_doc_index 会实现
            from cs329z_hw1 import adapters

            state["doc_index"] = adapters.run_build_doc_index(data.load_docs())
        return state["doc_index"]

    # ------------------------------------------------------------------
    # 每个工具的 fn（函数本体）
    # ------------------------------------------------------------------
    # 所有 fn 的签名要和 CARDINAL_TOOLS[name]["parameters"] 匹配
    # 可选参数在这里给默认值（handout 说"optional 参数模型可能不传"）

    def search_emails(query: str, k: int = 5) -> str:
        """BM25 搜邮件，返回命中的 id + subject + from。"""
        from cs329z_hw1.pipelines import bm25

        index, archive = _ensure_email_index()
        results = bm25.search(index, query, k)
        if not results:
            return "(no results)"
        lines = []
        for doc_id, score in results:
            e = archive[doc_id]
            lines.append(
                f"[{e['id']}] score={score:.2f} "
                f"from={e.get('from', '')} "
                f"subject={e.get('subject', '') or '(no subject)'}"
            )
        return "\n".join(lines)

    def read_email(email_id: str) -> str:
        """按 id 读一封完整邮件。"""
        _, archive = _ensure_email_index()
        # 简单线性查找。archive 2 万多封，也就几毫秒
        # 真正高频场景会建 id→index 的字典缓存
        for e in archive:
            if e["id"] == email_id:
                return (
                    f"id: {e['id']}\n"
                    f"from: {e.get('from', '')}\n"
                    f"to: {', '.join(e.get('to') or [])}\n"
                    f"date: {e.get('date', '')}\n"
                    f"subject: {e.get('subject', '') or '(no subject)'}\n"
                    f"\n"
                    f"{e.get('body', '')}"
                )
        return f"(no email with id {email_id!r})"

    def email_qa(question: str) -> str:
        """P4 multi-hop RAG 包装成工具。"""
        from cs329z_hw1.pipelines import bm25, email_qa as email_qa_mod

        index, archive = _ensure_email_index()
        # email_qa 需要一个 search(query, k) -> list[Email] 回调
        def _search(query: str, k: int):
            return [archive[i] for i, _ in bm25.search(index, query, k)]

        # handout 规定：Part 1 pipeline 里的 LLM 调用用 aux_lm 而不是 agent 的 lm
        aux_lm = config.aux_lm
        if aux_lm is None:
            # 为了防 None，这里兜底返回一句话
            return "email_qa: aux_lm not configured"
        result = email_qa_mod.run(question, _search, aux_lm)
        answer = result.get("answer") or "(no answer)"
        support = result.get("support") or []
        return f"ANSWER: {answer}\nSUPPORT: {', '.join(support)}"

    def daily_digest(date: str) -> str:
        """P2 digest 包装成工具。"""
        from cs329z_hw1.pipelines import daily_digest as digest_mod

        aux_lm = config.aux_lm
        if aux_lm is None:
            return "daily_digest: aux_lm not configured"
        emails = data.emails_on(date)
        return digest_mod.run(emails, aux_lm)

    def search_docs(query: str, k: int = 5) -> str:
        """P9 的文档检索（现在先走 adapters）。"""
        from cs329z_hw1 import adapters

        index = _ensure_doc_index()
        results = adapters.run_search_docs(index, query, k)
        if not results:
            return "(no results)"
        lines = []
        for r in results:
            lines.append(
                f"[{r['doc_id']}] {r.get('title','')}\n"
                f"  {r.get('snippet','')}"
            )
        return "\n\n".join(lines)

    def read_doc(doc_id: str, start_line: int = 1) -> str:
        """读一段文档。P9 实现。"""
        from cs329z_hw1 import adapters

        index = _ensure_doc_index()
        window = adapters.run_read_doc(index, doc_id, start_line)
        return (
            f"doc_id: {window['doc_id']}\n"
            f"lines {window['start_line']}-{window['end_line']} of {window['total_lines']}\n"
            f"\n"
            f"{window['text']}"
        )

    def run_terminal(cmd: str) -> str:
        """P10: 沙箱执行 + head/tail 截断防爆 context。"""
        from cs329z_hw1.agent import terminal

        # 把 config 的 3 个参数传进去。非 "ok" 情况会 raise → registry 变 tool_error
        return terminal.run(
            cmd,
            workspace=config.workspace,
            timeout=config.terminal_timeout,
            context_budget=config.context_budget,
        )

    def remember(fact: str) -> str:
        """P12: 持久化到 config.memory_dir/facts.jsonl"""
        from cs329z_hw1.agent import memory

        return memory.remember(fact, config.memory_dir)

    def recall(query: str) -> str:
        """P12: 从 config.memory_dir 读 facts + BM25 匹配"""
        from cs329z_hw1.agent import memory

        return memory.recall(query, config.memory_dir)

    def ask_user(question: str) -> str:
        """P13 实现。"""
        if config.user is None:
            return "(no user to ask)"
        return config.user.ask(question)

    # ------------------------------------------------------------------
    # 组装 ToolSpec。描述文字是我们写的（给 LLM 读）。
    # ------------------------------------------------------------------
    # 描述里要讲清：
    #   * 这个工具什么时候用
    #   * 参数含义
    #   * 返回值是什么
    # 写得清楚模型调用准确率就高（live 测试的核心）
    specs = [
        cardinal_spec(
            "search_emails",
            "Search the email archive with BM25. Returns a short list of "
            "matching emails with their id, sender, and subject. Use the "
            "returned id with read_email to see the full body. "
            "Args: query (keywords, be specific), k (default 5).",
            search_emails,
        ),
        cardinal_spec(
            "read_email",
            "Fetch the full text of one email by its id (e.g. 'em-12345'). "
            "Returns from / to / date / subject / body.",
            read_email,
        ),
        cardinal_spec(
            "email_qa",
            "Answer a natural-language question about the email archive by "
            "running a multi-hop retrieval + reading pipeline. Use for "
            "complex questions ('who leads X', 'when did Y happen'). "
            "Returns an answer and a list of supporting email ids.",
            email_qa,
        ),
        cardinal_spec(
            "daily_digest",
            "Return a short summary of all emails from one calendar day "
            "(UTC). The date must be YYYY-MM-DD. Classifies emails by "
            "urgency and groups by thread.",
            daily_digest,
        ),
        cardinal_spec(
            "search_docs",
            "Search the Cardinal Energy internal documents (employee "
            "handbook, HR / expense policies, org chart, product docs). "
            "Returns matching documents with a short snippet. Follow up "
            "with read_doc for the full content.",
            search_docs,
        ),
        cardinal_spec(
            "read_doc",
            "Read a bounded window of one document (up to 1500 tokens). "
            "start_line is 1-based. Use the returned end_line + 1 as the "
            "next start_line to continue reading.",
            read_doc,
        ),
        cardinal_spec(
            "run_terminal",
            "Run one shell command in a sandbox. The sandbox has a copy of "
            "emails.jsonl and the docs directory but no network. Returns "
            "stdout + stderr + exit_code.",
            run_terminal,
        ),
        cardinal_spec(
            "remember",
            "Save one short fact to persistent memory. Use for things the "
            "user says explicitly ('my badge is 58213', 'call me Sam'). "
            "Available across future sessions with the same memory dir.",
            remember,
        ),
        cardinal_spec(
            "recall",
            "Search your persistent memory for facts matching the query. "
            "Returns matching facts or an empty-result message.",
            recall,
        ),
        cardinal_spec(
            "ask_user",
            "Ask the user a clarifying question, e.g. when a request is "
            "ambiguous ('do you mean the 2024 policy or 2025?'). Returns "
            "the user's answer.",
            ask_user,
        ),
    ]

    return specs


# ======================================================================
# 当 tools 是显式 list 时：按 config 决定要不要补 ask_user/remember/recall
# ======================================================================
def augment_explicit_tools(
    tools: List[ToolSpec], config: AgentConfig
) -> List[ToolSpec]:
    """
    tests 说：
      * config.user 非空    → 加 ask_user
      * config.memory_dir 非空 → 加 remember + recall
      * 否则**不要**加别的 Cardinal 工具
    """
    result = list(tools)

    # 这些补充工具的 fn 用和 full toolset 相同的实现，所以我们再 build 一次
    # 取出需要的那几个。简单，但有点浪费（build_full_toolset 构造了 10 个）
    # 不过 P8 的测试里没执行这些工具，所以代价可以忽略
    full = {s.name: s for s in build_full_toolset(config)}

    existing_names = {s.name for s in result}
    if config.user is not None and "ask_user" not in existing_names:
        result.append(full["ask_user"])
    if config.memory_dir is not None:
        if "remember" not in existing_names:
            result.append(full["remember"])
        if "recall" not in existing_names:
            result.append(full["recall"])
    return result

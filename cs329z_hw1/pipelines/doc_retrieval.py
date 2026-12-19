"""
Problem 9 (search_docs): retrieval over Cardinal Energy company documents.
==========================================================================

两个工具构成一对"search + read"组合（Claude Code / Cursor 都是这个模式）：
  search_docs  ─ 用 BM25 找相关文档 + 给一小段"证据片段"（snippet）
  read_doc     ─ 给定 doc_id + 起始行，返回一段有界的文本窗口

为什么要分成 "search 返回 snippet"、"read 翻页" 两步？
  * 一次 search 返回 5 份文档的 **全文** 会把 context 撑爆
    (一份员工手册 ~ 4,600 词 = ~1500 token)
  * 给 snippet 让模型快速判断"这份值不值得读"
  * 让模型主动调 read_doc 才完整读 → 它决定要不要花 context

---------------------------------------------------------------------
Index 数据结构（我们自己设计）
---------------------------------------------------------------------
一个 dict，装 3 样东西：
  bm25_index   P3 的 BM25Index（全文建的）
  docs         list[dict]（原始 docs，保顺序）
  by_id        dict[doc_id → doc]（O(1) 查找用）

---------------------------------------------------------------------
Snippet 策略（design decision）
---------------------------------------------------------------------
    1. tokenize query，拿到 query 词集合
    2. 扫描 doc 文本，找第一个 query 词首次出现的位置
    3. 以这个位置为中心取约 600 字符的"原文切片"
    4. 修剪到词边界、空白边界，避免切到半截单词
    5. 如果 query 词都没出现（罕见、BM25 已排除），退化到文档开头

为什么这么写？
  * 原文切片 → 保证 ≥4 连续词和文档匹配（测试硬要求）
  * "第一次出现" → 对"仅出现一次的稀有词"直接命中（测试 case）
  * ≤ 600 字符 → 稳稳在 150 token 预算内

---------------------------------------------------------------------
Read 策略
---------------------------------------------------------------------
简单：按行拆，累加字符数直到接近 token 上限，返回 `lines[start-1:end]`
  * 保证至少 1 行（防死循环）
  * 用 count_tokens 判上限
  * end_line 永远 <= total_lines
"""

from __future__ import annotations

from typing import Any, Dict, List

from cs329z_hw1.pipelines import bm25
from cs329z_hw1.tokenizer import tokenize
from cs329z_hw1.tokens import count_tokens
from cs329z_hw1.types import DocWindow, SearchResult

# ----------------------------------------------------------------------
# 常量（handout 规定）
# ----------------------------------------------------------------------
SNIPPET_MAX_TOKENS = 150
WINDOW_MAX_TOKENS = 1500

# 字符预算：按 "4 chars / token"（tokens.py 里的换算）
# 留点余量防止边界 case 超了
SNIPPET_CHAR_BUDGET = SNIPPET_MAX_TOKENS * 4 - 40  # ~ 560 字符
WINDOW_CHAR_BUDGET = WINDOW_MAX_TOKENS * 4 - 100   # ~ 5900 字符


# ======================================================================
# 建索引
# ======================================================================
def build_index(docs: List[dict]) -> Dict[str, Any]:
    """
    输入：data.load_docs() 返回的 list[dict]（每个 dict 有 doc_id/title/text）
    输出：一个 dict，装 BM25 index + docs + by_id

    注意：BM25 的 doc_id 是"在传入 docs 列表中的位置"（整数），
          而 handout 里的 doc_id 是"文件名不带 .md"（字符串）。
          我们记一个 position → string_id 的对照表。
    """
    # 对 text 做 BM25 建索引
    texts = [d["text"] for d in docs]
    index = bm25.build(texts)

    # dict 包起来，方便 search/read 共享
    return {
        "bm25_index": index,
        "docs": docs,                        # 顺序和 BM25 position 一致
        "by_id": {d["doc_id"]: d for d in docs},
    }


# ======================================================================
# search_docs：top-k 文档 + 每个一段 snippet
# ======================================================================
def search_docs(index: Dict[str, Any], query: str, k: int = 5) -> List[SearchResult]:
    docs = index["docs"]
    bm25_index = index["bm25_index"]

    # ---- 用 BM25 排序 ----
    ranked = bm25.search(bm25_index, query, k)

    # ---- 组装 SearchResult ----
    q_tokens = set(tokenize(query))
    results: List[SearchResult] = []
    for position, _score in ranked:
        doc = docs[position]
        snippet = _make_snippet(doc["text"], q_tokens)
        results.append(
            {
                "doc_id": doc["doc_id"],
                "title": doc["title"],
                "snippet": snippet,
            }
        )
    return results


# ----------------------------------------------------------------------
# snippet 构造器（内部）
# ----------------------------------------------------------------------
def _make_snippet(text: str, q_tokens: set) -> str:
    """
    在 text 里找第一个 query 词出现的位置，以此为中心切一小段。
    保证返回的是 text 的**原文子串**（→ 自然和 doc 共享连续词）。
    """
    if not text:
        return ""

    # ---- 找第一个 query 词的字符位置 ----
    # 全文小写化一次用于查找，偏移量和原文一致
    lower = text.lower()
    hit_pos = -1
    for term in q_tokens:
        # tokenize 返回的是 [a-z0-9]+，不含空格或标点
        # 在原文里找完整的词边界：前后都是非字母数字
        # 用简单的 str.find 加手动边界检查
        start = 0
        while True:
            pos = lower.find(term, start)
            if pos < 0:
                break
            before = lower[pos - 1] if pos > 0 else " "
            after_idx = pos + len(term)
            after = lower[after_idx] if after_idx < len(lower) else " "
            if not before.isalnum() and not after.isalnum():
                # 找到一个完整词
                if hit_pos < 0 or pos < hit_pos:
                    hit_pos = pos
                break
            start = pos + 1

    # ---- 没找到任何 query 词：退化到文档开头 ----
    if hit_pos < 0:
        hit_pos = 0

    # ---- 以 hit_pos 为中心切 ----
    half = SNIPPET_CHAR_BUDGET // 2
    start = max(0, hit_pos - half)
    end = min(len(text), start + SNIPPET_CHAR_BUDGET)
    # 如果右边够不着预算，向左扩一下
    start = max(0, end - SNIPPET_CHAR_BUDGET)

    snippet = text[start:end]

    # ---- 修剪到词边界（前后都切在空白处）----
    # 避免切出 "yee handbook" 这种半截词
    # 左端：第一个空白之后
    if start > 0:
        first_ws = snippet.find(" ")
        if 0 <= first_ws < 20:  # 只修一小段，别把 snippet 吃掉大半
            snippet = snippet[first_ws + 1 :]
    # 右端：最后一个空白之前
    if end < len(text):
        last_ws = snippet.rfind(" ")
        if last_ws > len(snippet) - 20:
            snippet = snippet[:last_ws]

    snippet = snippet.strip()

    # ---- 保险：如果不小心超了 token 上限，硬切 ----
    # 我们已经控制在 ~560 chars，下面这段大概率不会触发
    while count_tokens(snippet) > SNIPPET_MAX_TOKENS:
        snippet = snippet.rsplit(" ", 1)[0]
        if not snippet:
            break

    # 加省略号提示（可选的"人话化"）
    if start > 0:
        snippet = "…" + snippet
    if end < len(text):
        snippet = snippet + "…"

    return snippet


# ======================================================================
# read_doc：按行读一个有界窗口
# ======================================================================
def read_doc(index: Dict[str, Any], doc_id: str, start_line: int = 1) -> DocWindow:
    # ---- 校验 doc_id ----
    # doc_id 是精确字符串匹配（测试用 "EMPLOYEE-HANDBOOK"、"...md" 都会 raise）
    by_id = index["by_id"]
    if doc_id not in by_id:
        raise LookupError(f"Unknown doc_id: {doc_id!r}")
    doc = by_id[doc_id]
    lines = doc["text"].splitlines()
    total_lines = len(lines)

    # ---- 校验 start_line ----
    # 合法范围 1 <= start_line <= total_lines
    # test_start_line_one_past_the_end 要求 total+1 也必须 raise
    if not isinstance(start_line, int) or start_line < 1 or start_line > total_lines:
        raise ValueError(
            f"start_line {start_line} is out of range for {doc_id!r} "
            f"(valid 1..{total_lines})"
        )

    # ---- 累加行直到接近 token 预算 ----
    # 规则：至少包含 1 行；再加一行会超预算就停
    end_line = start_line
    acc_text = lines[start_line - 1]

    for next_line in range(start_line + 1, total_lines + 1):
        candidate = acc_text + "\n" + lines[next_line - 1]
        if count_tokens(candidate) > WINDOW_MAX_TOKENS:
            break
        acc_text = candidate
        end_line = next_line

    return {
        "doc_id": doc_id,
        "start_line": start_line,
        "end_line": end_line,
        "total_lines": total_lines,
        "text": acc_text,
    }

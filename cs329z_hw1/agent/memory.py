"""
Problem 12 (memory): persistent memory across sessions.
========================================================

两个工具：
  remember(fact)  把一条 fact 存到 memory_dir 下的文件
  recall(query)   搜已存的 facts，返回匹配结果（或"没找到"）

handout 规定：
  * 所有存的东西必须在 memory_dir 下的文件里
  * 新 session 用同一个 memory_dir 能读到
  * 不同 memory_dir 之间**完全隔离**
  * recall 在空仓库上 → status "ok" + 非空 content（不要让 LLM 困惑）
  * 两个工具都不需要 user 批准

---------------------------------------------------------------------
存储设计（可以写进 design memo）
---------------------------------------------------------------------
格式: memory_dir/facts.jsonl
      一行一个 JSON 对象：{"fact": "...", "ts": "..."}

为什么用 JSONL 不用别的？
  * append-only，并发友好
  * 每行一条 fact，不会因为一条坏数据炸整个文件
  * 新 session 读进来就是 list，用起来直观

---------------------------------------------------------------------
Recall 策略
---------------------------------------------------------------------
用我们 P3 写的 BM25。但有几个 fallback：
  * 0 条 fact     → "没存任何东西" 提示（status 仍是 "ok"）
  * 1 条 fact     → 直接返回
  * BM25 无匹配   → 返回所有 facts（宁可多给也别让模型以为是空）
  * BM25 有匹配   → 返回 top-k

Tradeoff：这个"没匹配就全给"策略对小仓库（几十条）很好，
          大仓库会把 context 撑大。P11 compaction 兜底。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional

# 文件名固定；想加 version 可以后续加到 metadata
FACTS_FILE = "facts.jsonl"


def _facts_path(memory_dir: Path) -> Path:
    return Path(memory_dir) / FACTS_FILE


# ======================================================================
# 读所有 facts
# ======================================================================
def load_facts(memory_dir: Path) -> List[str]:
    """从 memory_dir/facts.jsonl 读出所有已存 fact。目录不存在 → []。"""
    path = _facts_path(memory_dir)
    if not path.exists():
        return []
    facts: List[str] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            # 容错：读到坏的一行跳过，别炸
            continue
        fact = obj.get("fact")
        if isinstance(fact, str) and fact.strip():
            facts.append(fact.strip())
    return facts


# ======================================================================
# remember：存一条 fact
# ======================================================================
def remember(fact: str, memory_dir: Optional[Path]) -> str:
    """
    append 一条 fact。
    返回给模型看的简短确认信息。
    """
    if memory_dir is None:
        # 兜底：没配 memory_dir 却调了 remember（P8 装配应该不会给）
        return "(memory_dir not configured; nothing stored)"

    md = Path(memory_dir)
    md.mkdir(parents=True, exist_ok=True)

    path = _facts_path(md)
    # append 模式：多 session 并发时也 OK（每次一个短行）
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps({"fact": fact}, ensure_ascii=False) + "\n")

    preview = fact if len(fact) <= 120 else fact[:120] + "…"
    return f"Stored: {preview}"


# ======================================================================
# recall：搜 facts
# ======================================================================
def recall(query: str, memory_dir: Optional[Path]) -> str:
    """
    在已存 facts 里搜 query，返回"人话"字符串。
    永远返回非空字符串（测试硬要求）。
    """
    if memory_dir is None:
        return "(memory_dir not configured; nothing to recall)"

    facts = load_facts(Path(memory_dir))

    # 空仓库：友好提示，status 仍然是 "ok"
    if not facts:
        return (
            "No facts have been stored yet. Use the remember tool to save "
            "things worth keeping (names, IDs, preferences)."
        )

    # 只有一条：直接返回
    if len(facts) == 1:
        return f"1 fact stored:\n- {facts[0]}"

    # 多条：用 BM25 排序
    # 延迟 import 避免模块循环依赖
    from cs329z_hw1.pipelines import bm25

    index = bm25.build(facts)
    results = bm25.search(index, query, k=5)

    if results:
        lines = [f"{len(results)} matching fact(s) for query {query!r}:"]
        for doc_id, _score in results:
            lines.append(f"- {facts[doc_id]}")
        return "\n".join(lines)

    # BM25 无命中（query 里的词没出现在任何 fact 里）：
    # 返回所有 facts 兜底 —— 让模型自己判断
    lines = [
        f"No keyword match for {query!r}. Returning all {len(facts)} stored facts:"
    ]
    for fact in facts:
        lines.append(f"- {fact}")
    return "\n".join(lines)

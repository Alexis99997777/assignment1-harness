"""
Problem 3 (bm25): build a BM25 retriever from scratch, with an inverted index.
=============================================================================

这是整个作业里唯一一个**不调 LLM** 的 problem，纯信息检索算法。
我们按 handout 4.3 的公式实现 BM25。

公式复习（Lucene 版，handout 第 8–9 页）：

    score(q, d) =  Σ   IDF(t)  ·  f(t,d) · (k1 + 1)
                  t∈q            ─────────────────────────────────
                                 f(t,d) + k1 · (1 - b + b · |d|/avgdl)

    IDF(t) = ln( (N - n_t + 0.5) / (n_t + 0.5)  +  1 )    ← Lucene 加的 +1

    k1 = 1.5,  b = 0.75,  N = 文档总数,  n_t = 含 t 的文档数,
    f(t,d) = t 在 d 里的次数,  |d| = d 的 token 数,
    avgdl = |d| 的平均值

----------------------------------------------------------------------
数据结构：**倒排索引**（inverted index）
----------------------------------------------------------------------
一个"词 → [(doc_id, tf), ...]"的映射。这是 BM25/ES/Lucene 的核心。

为什么必须用倒排索引？测试里有一条：
   "200,000 docs, 3 of which contain 'quokka', search 必须 < 2ms"
如果你写成"扫每个文档 → 算 tf → 打分"，循环 200k 次，就算每次 1μs
也要 200 ms，直接挂掉。倒排索引只需要摸 3 条 posting。

----------------------------------------------------------------------
索引长这样（概念图）：
----------------------------------------------------------------------
docs = ["apple banana apple",
        "banana cherry",
        "cherry cherry cherry date"]

tokenize 后：
  doc 0 tokens = ["apple", "banana", "apple"]   长度 3
  doc 1 tokens = ["banana", "cherry"]           长度 2
  doc 2 tokens = ["cherry", "cherry", "cherry", "date"]  长度 4

倒排：
  "apple"  -> [(0, 2)]                        ← apple 在 doc 0 出现 2 次
  "banana" -> [(0, 1), (1, 1)]
  "cherry" -> [(1, 1), (2, 3)]
  "date"   -> [(2, 1)]

还要记：
  doc_lengths = [3, 2, 4]
  N = 3
  avgdl = (3+2+4)/3 = 3.0
  doc_freq["apple"] = 1      ← len(postings["apple"])

----------------------------------------------------------------------
查询流程：
----------------------------------------------------------------------
query = "cherry date"
  1) tokenize + 去重 → {"cherry", "date"}
  2) 每个词查倒排：
       "cherry" → [(1,1), (2,3)]
       "date"   → [(2,1)]
  3) 累加分数到每个 doc 的 score bucket：
       doc 1: 只有 cherry 的贡献
       doc 2: cherry + date 两个贡献
  4) 排序（score 降序，doc_id 升序），取 top-k

注意：只碰过"包含 query 词的文档"，别的文档一个都没扫。
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import List, Tuple

from cs329z_hw1.tokenizer import tokenize

# ----------------------------------------------------------------------
# BM25 参数（handout 规定）
# ----------------------------------------------------------------------
K1 = 1.5
B = 0.75


# ----------------------------------------------------------------------
# 索引对象
# ----------------------------------------------------------------------
# 用 dataclass 装四样东西：
#   postings    词 → [(doc_id, tf), ...]   （排序后的 postings list）
#   doc_lengths 每个 doc 的 token 数
#   n_docs      文档总数 N
#   avgdl       平均文档长度
# 测试把这个对象当黑盒，只会把它传回给 run_bm25_search。
@dataclass
class BM25Index:
    postings: dict  # term -> list[(doc_id, tf)]
    doc_lengths: list  # doc_id -> length in tokens
    n_docs: int
    avgdl: float


# ----------------------------------------------------------------------
# Lucene 版 IDF
# ----------------------------------------------------------------------
# 跟论文原始公式的区别就是 log 里面多了 +1。这样当 n_t > N/2
# （非常常见的词）时 IDF 不会变负。handout 明确要用这个变种。
def _idf(n_t: int, n_docs: int) -> float:
    return math.log((n_docs - n_t + 0.5) / (n_t + 0.5) + 1)


# ======================================================================
# 建索引
# ======================================================================
def build(docs: List[str]) -> BM25Index:
    """单次遍历 docs 建倒排索引。时间复杂度 O(总 token 数)。"""

    # defaultdict(list) 让我们可以直接 postings[term].append(...)
    postings: dict = defaultdict(list)

    # 用普通 list 存 doc_lengths，下标就是 doc_id
    doc_lengths: list = [0] * len(docs)

    # 一次扫描：遍历每个 doc，算 tf，写入 postings
    for doc_id, text in enumerate(docs):
        # tokenize 用课程提供的，和查询时保持一致（lowercase + 切 a-z0-9）
        tokens = tokenize(text)
        doc_lengths[doc_id] = len(tokens)

        if not tokens:
            # 空文档也是文档——要算入 N 和 avgdl，但没有 posting 写入
            continue

        # Counter 一次统计所有词的频次，比手写快
        for term, tf in Counter(tokens).items():
            postings[term].append((doc_id, tf))

    # postings 里面 doc_id 已经是递增的（我们是按 doc_id 顺序遍历的），
    # 这个性质对 tie-break 很有用：score 相同时保持 doc_id 小的在前

    n_docs = len(docs)
    # avgdl 必须是浮点数，否则一除就被向下取整
    # 空列表的平均值用 0 占位，公式里只是分母中的一个常量
    avgdl = (sum(doc_lengths) / n_docs) if n_docs else 0.0

    # 把 defaultdict 冻成普通 dict，查询时不会意外创建新 key
    return BM25Index(
        postings=dict(postings),
        doc_lengths=doc_lengths,
        n_docs=n_docs,
        avgdl=avgdl,
    )


# ======================================================================
# 查询
# ======================================================================
def search(index: BM25Index, query: str, k: int) -> List[Tuple[int, float]]:
    """返回 top-k (doc_id, score)，按 score 降序、doc_id 升序排序。"""

    # 1) tokenize query。handout 要求：query 跟 doc 用同一个 tokenizer。
    #    set() 去重——重复的 query 词只算一次贡献（测试里有这条）。
    q_terms = set(tokenize(query))

    # 空 query、或 query 里没任何词 → 直接返回空
    if not q_terms:
        return []

    # 2) 累加每个 doc 的得分
    #    用 dict 累加，key = doc_id, value = 累计 score
    #    关键：我们只碰出现在某个 query 词 postings 里的 doc，
    #    不碰任何其他 doc —— 这就是 "quokka" 测试能 < 2ms 的原因
    scores: dict = defaultdict(float)
    avgdl = index.avgdl
    n_docs = index.n_docs
    doc_lens = index.doc_lengths

    for term in q_terms:
        postings = index.postings.get(term)
        if postings is None:
            # 词不在任何文档里：IDF 公式会处理（但 n_t=0 时 IDF 也在变化），
            # 更简单的做法是直接跳过。测试 "zucchini apple" 要求未知词被忽略。
            continue

        n_t = len(postings)
        idf = _idf(n_t, n_docs)

        # 预算一个和 term 无关的常量分母部分：k1 * (1 - b + b * |d|/avgdl)
        # |d| 对每个 doc 不一样，所以这只能在循环里算
        for doc_id, tf in postings:
            length = doc_lens[doc_id]
            # avgdl 为 0（文档全空）时避免除零；此时所有 doc 长度都为 0
            length_norm = (length / avgdl) if avgdl > 0 else 0.0
            denom = tf + K1 * (1 - B + B * length_norm)
            scores[doc_id] += idf * tf * (K1 + 1) / denom

    # 3) 排序：score 降序，doc_id 升序（tie-break）
    #    关键：Python 的 sorted 是稳定排序，但两个字段方向不同，
    #    用 key=(-score, doc_id) 一次搞定
    sorted_results = sorted(scores.items(), key=lambda it: (-it[1], it[0]))

    # 4) top-k 截断
    return [(doc_id, float(score)) for doc_id, score in sorted_results[:k]]

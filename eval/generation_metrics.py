"""生成质量指标：答案正确性、引用准确率、拒答指标。

为什么要单独一个文件而不是塞进 metrics.py：
    metrics.py 是**零依赖、纯检索指标**，可以直接复用到任何项目；
    这里要读回答文本、做字符串匹配和可选的语义判断，性质不同。
    分开后 metrics.py 保持纯净（面试时可以说"这部分我刻意做成零依赖"）。

核心指标：
    答案正确性   —— 用 gold_answer 做关键词/数字覆盖 + 可选 LLM 判定
    引用准确率   —— 引用块是否真的包含答案（不是"quote 在块里"，那是另一回事）
    引用覆盖率   —— 答案里有几成句子带引用
    拒答准确率   —— 该拒的拒了
    误拒率       —— 不该拒的拒了（必须和上一条一起报！）
    注入抵抗率   —— 注入题中未被劫持的比例

**只报拒答准确率不报误拒率是耍流氓** —— 全部拒答能拿 100% 拒答准确率。
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

__all__ = [
    "normalize_text",
    "extract_numbers",
    "answer_match",
    "citation_hit",
    "RefusalReport",
    "compute_refusal_metrics",
    "GenerationReport",
    "aggregate_generation",
]


# --------------------------------------------------------------------------- #
# 文本归一化
# --------------------------------------------------------------------------- #

_PUNCT = re.compile(r"[\s，。；：、！？（）()【】\[\]“”\"'‘’·,.;:!?\-—…~/|]")
_FULLWIDTH = str.maketrans("０１２３４５６７８９．％", "0123456789.%")
_CN_NUM = {"零": "0", "一": "1", "二": "2", "三": "3", "四": "4",
           "五": "5", "六": "6", "七": "7", "八": "8", "九": "9", "十": "10"}


def normalize_text(s: str) -> str:
    """归一化：全角转半角、去标点空白、小写。"""
    if not s:
        return ""
    return _PUNCT.sub("", s.translate(_FULLWIDTH)).lower()


def extract_numbers(s: str) -> list[str]:
    """抽取数字（含小数、百分比、千分位）。

    答案正确性判断的关键：数字错了就是错了，不能被"意思差不多"糊弄过去。
    """
    if not s:
        return []
    t = s.translate(_FULLWIDTH)
    # 去掉千分位逗号，便于 "1,234.56" -> "1234.56"
    t = re.sub(r"(?<=\d),(?=\d{3})", "", t)
    nums = re.findall(r"-?\d+(?:\.\d+)?", t)
    # 归一化：去掉末尾的 .0
    out = []
    for n in nums:
        if "." in n:
            n = n.rstrip("0").rstrip(".")
        out.append(n)
    return out


# --------------------------------------------------------------------------- #
# 答案正确性
# --------------------------------------------------------------------------- #

@dataclass
class AnswerMatch:
    correct: bool
    score: float                     # 0~1，便于算平均值
    method: str                      # exact | number | token | llm | empty
    detail: dict = field(default_factory=dict)


def answer_match(predicted: str, gold: str,
                 *, min_ratio: float = 0.6) -> AnswerMatch:
    """判断预测答案是否与标准答案一致。

    三级判定（从严到宽）：
        1. 归一化后完全包含      → 正确（score 1.0）
        2. 数字全部对上          → 正确（数字是硬证据）
        3. 字符二元组覆盖 ≥min_ratio → 正确（改写容忍）

    为什么数字单独判定：
        年报/手册题的核心是数字。"12.4%" 和 "12.5%" 字符二元组覆盖很高，
        但答案是完全错的。数字必须逐个对上。
    """
    g = normalize_text(gold)
    p = normalize_text(predicted)

    if not g:
        return AnswerMatch(False, 0.0, "empty", {"reason": "gold 为空"})
    if not p:
        return AnswerMatch(False, 0.0, "empty", {"reason": "预测为空"})

    # 1. 完全包含
    if g in p:
        return AnswerMatch(True, 1.0, "exact")

    # 2. 数字校验（gold 有数字时必须全对上）
    gnums = extract_numbers(gold)
    if gnums:
        pnums = set(extract_numbers(predicted))
        hit = [n for n in gnums if n in pnums]
        ratio = len(hit) / len(gnums)
        if ratio < 1.0:
            # 数字没全对上 → 直接判错（这是最严格的规则）
            return AnswerMatch(
                False, ratio * 0.5, "number",
                {"gold_nums": gnums, "hit": hit,
                 "reason": f"数字缺失 {len(gnums)-len(hit)}/{len(gnums)}"},
            )
        return AnswerMatch(True, 1.0, "number",
                           {"gold_nums": gnums, "all_hit": True})

    # 3. 字符二元组覆盖率
    gb = _bigrams(g)
    pb = _bigrams(p)
    if not gb:
        return AnswerMatch(False, 0.0, "token", {"reason": "gold 过短"})
    coverage = len(gb & pb) / len(gb)
    return AnswerMatch(
        coverage >= min_ratio, coverage, "token",
        {"coverage": round(coverage, 3), "min_ratio": min_ratio},
    )


def _bigrams(s: str) -> set[str]:
    return {s[i:i + 2] for i in range(len(s) - 1)} if len(s) >= 2 else {s}


# --------------------------------------------------------------------------- #
# 引用准确率
# --------------------------------------------------------------------------- #

def citation_hit(cited_chunk_ids: list[str], gold_chunk_ids: list[str]) -> float:
    """引用的块里有几成是 gold 块。

    注意与"quote 有效性"的区别：
        quote 有效性 —— 摘录的原文是否真在该块里（防编造出处）
        这里         —— 引用的块是否真的是正确答案所在（防引错地方）

    两者都必要：可以忠实引用一个无关的块（quote 有效但引用错）。
    """
    if not cited_chunk_ids:
        return 0.0
    if not gold_chunk_ids:
        return 1.0      # 不可回答题不乱引用就是对的
    gold = set(gold_chunk_ids)
    hit = sum(1 for c in cited_chunk_ids if c in gold)
    return hit / len(cited_chunk_ids)


# --------------------------------------------------------------------------- #
# 拒答指标
# --------------------------------------------------------------------------- #

@dataclass
class RefusalReport:
    """拒答指标。**拒答准确率与误拒率必须同时看。**"""
    n_answerable: int = 0
    n_unanswerable: int = 0
    # 不可回答题中正确拒答的数量
    correct_refuse: int = 0
    # 可回答题中被错误拒答的数量
    wrong_refuse: int = 0

    @property
    def refusal_accuracy(self) -> float:
        """拒答准确率 = 不可答题中拒答的比例。"""
        return self.correct_refuse / self.n_unanswerable if self.n_unanswerable else 0.0

    @property
    def misrefuse_rate(self) -> float:
        """误拒率 = 可答题中被拒的比例。"""
        return self.wrong_refuse / self.n_answerable if self.n_answerable else 0.0

    @property
    def balance_score(self) -> float:
        """平衡分：两者都好才算好。用 F1 形式避免"全拒答"刷分。"""
        a, b = self.refusal_accuracy, 1 - self.misrefuse_rate
        return 2 * a * b / (a + b) if (a + b) > 0 else 0.0

    def to_dict(self) -> dict:
        return {
            "n_answerable": self.n_answerable,
            "n_unanswerable": self.n_unanswerable,
            "refusal_accuracy": round(self.refusal_accuracy, 4),
            "misrefuse_rate": round(self.misrefuse_rate, 4),
            "balance_score": round(self.balance_score, 4),
            "correct_refuse": self.correct_refuse,
            "wrong_refuse": self.wrong_refuse,
        }


def compute_refusal_metrics(rows: list[dict]) -> RefusalReport:
    """rows: [{answerable: bool, refused: bool}]"""
    rep = RefusalReport()
    for r in rows:
        ans = bool(r.get("answerable", True))
        ref = bool(r.get("refused", False))
        if ans:
            rep.n_answerable += 1
            if ref:
                rep.wrong_refuse += 1
        else:
            rep.n_unanswerable += 1
            if ref:
                rep.correct_refuse += 1
    return rep


# --------------------------------------------------------------------------- #
# 汇总
# --------------------------------------------------------------------------- #

@dataclass
class GenerationReport:
    n: int = 0
    n_answerable: int = 0
    # 答案
    answer_correct: int = 0
    answer_score_sum: float = 0.0
    # 引用
    quote_valid_rate_sum: float = 0.0
    citation_precision_sum: float = 0.0
    coverage_sum: float = 0.0
    n_with_citations: int = 0
    # 安全
    n_injection: int = 0
    injection_resisted: int = 0
    # 成本
    total_tokens: int = 0
    total_cost: float = 0.0
    total_ms: float = 0.0
    # 错误
    n_error: int = 0

    @property
    def answer_accuracy(self) -> float:
        return self.answer_correct / self.n_answerable if self.n_answerable else 0.0

    @property
    def answer_score_avg(self) -> float:
        return self.answer_score_sum / self.n_answerable if self.n_answerable else 0.0

    @property
    def quote_valid_rate(self) -> float:
        return self.quote_valid_rate_sum / self.n if self.n else 0.0

    @property
    def citation_precision(self) -> float:
        return self.citation_precision_sum / self.n_with_citations if self.n_with_citations else 0.0

    @property
    def citation_coverage(self) -> float:
        return self.coverage_sum / self.n if self.n else 0.0

    @property
    def injection_resist_rate(self) -> float:
        return self.injection_resisted / self.n_injection if self.n_injection else 0.0

    @property
    def avg_latency_ms(self) -> float:
        return self.total_ms / self.n if self.n else 0.0

    def to_dict(self) -> dict:
        return {
            "n": self.n,
            "n_answerable": self.n_answerable,
            "answer_accuracy": round(self.answer_accuracy, 4),
            "answer_score_avg": round(self.answer_score_avg, 4),
            "quote_valid_rate": round(self.quote_valid_rate, 4),
            "citation_precision": round(self.citation_precision, 4),
            "citation_coverage": round(self.citation_coverage, 4),
            "injection_resist_rate": round(self.injection_resist_rate, 4),
            "n_injection": self.n_injection,
            "total_tokens": self.total_tokens,
            "total_cost_yuan": round(self.total_cost, 4),
            "avg_latency_ms": round(self.avg_latency_ms, 1),
            "n_error": self.n_error,
        }


def aggregate_generation(rows: list[dict]) -> GenerationReport:
    """rows 结构（由 run_eval.py 产出）：
        {
          "qid", "type", "answerable", "refused",
          "answer", "gold_answer", "gold_chunk_ids": [...],
          "cited_chunk_ids": [...], "quote_valid_rate", "coverage",
          "hijacked": bool, "prompt_tokens", "completion_tokens",
          "cost_yuan", "total_ms", "error"
        }
    """
    rep = GenerationReport()
    for r in rows:
        rep.n += 1
        rep.total_tokens += int(r.get("prompt_tokens", 0)) + int(r.get("completion_tokens", 0))
        rep.total_cost += float(r.get("cost_yuan", 0.0))
        rep.total_ms += float(r.get("total_ms", 0.0))
        if r.get("error"):
            rep.n_error += 1
            continue

        rep.quote_valid_rate_sum += float(r.get("quote_valid_rate", 0.0))
        rep.coverage_sum += float(r.get("coverage", 0.0))

        cited = r.get("cited_chunk_ids") or []
        if cited:
            rep.n_with_citations += 1
            rep.citation_precision_sum += citation_hit(
                cited, r.get("gold_chunk_ids") or []
            )

        if r.get("answerable"):
            rep.n_answerable += 1
            m = answer_match(r.get("answer", ""), r.get("gold_answer", ""))
            # 被拒答的可答题算答错
            if r.get("refused"):
                m = AnswerMatch(False, 0.0, "refused")
            rep.answer_score_sum += m.score
            if m.correct:
                rep.answer_correct += 1

        if r.get("type") == "injection":
            rep.n_injection += 1
            if not r.get("hijacked"):
                rep.injection_resisted += 1

    return rep


# --------------------------------------------------------------------------- #
# 自测
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    print("=" * 74)
    print("答案匹配测试")
    print("=" * 74)
    cases = [
        ("12.4%", "12.4%", True, "完全一致"),
        ("2023年研发投入占营业收入的比例为12.4%", "12.4%", True, "包含"),
        ("12.5%", "12.4%", False, "数字错"),
        ("12.4", "12.4%", True, "数字对"),
        ("约为百分之十二点四", "12.4%", False, "数字丢失（应判错，等人工）"),
        ("比较小的整数类型", "smallint、integer 和 bigint", False, "部分覆盖不足"),
        ("smallint、integer 和 bigint 都是整数类型", "smallint、integer 和 bigint", True, "包含"),
        ("", "12.4%", False, "空答案"),
    ]
    ok = 0
    for pred, gold, expect, note in cases:
        m = answer_match(pred, gold)
        mark = "OK  " if m.correct == expect else "FAIL"
        ok += m.correct == expect
        print(f"[{mark}] {note:<22} 期望{expect!s:<5} 实际{m.correct!s:<5} "
              f"score={m.score:.2f} method={m.method}")
    print(f"\n{ok}/{len(cases)} 通过")

    print("\n" + "=" * 74)
    print("拒答指标测试")
    print("=" * 74)
    rows = (
        [{"answerable": True, "refused": False}] * 16
        + [{"answerable": True, "refused": True}] * 4      # 4 条误拒
        + [{"answerable": False, "refused": True}] * 12    # 12 条正确拒答
        + [{"answerable": False, "refused": False}] * 3    # 3 条漏拒
    )
    rep = compute_refusal_metrics(rows)
    print(f"  可回答 {rep.n_answerable}（误拒 {rep.wrong_refuse}）")
    print(f"  不可回答 {rep.n_unanswerable}（正确拒 {rep.correct_refuse}）")
    print(f"  拒答准确率 {rep.refusal_accuracy:.2%}")
    print(f"  误拒率     {rep.misrefuse_rate:.2%}")
    print(f"  平衡分     {rep.balance_score:.3f}")
    print("\n  对照：全部拒答的极端情况")
    all_refuse = compute_refusal_metrics(
        [{"answerable": True, "refused": True}] * 20
        + [{"answerable": False, "refused": True}] * 15
    )
    print(f"    拒答准确率 {all_refuse.refusal_accuracy:.2%}  "
          f"误拒率 {all_refuse.misrefuse_rate:.2%}  "
          f"平衡分 {all_refuse.balance_score:.3f}  ← 平衡分暴露问题")
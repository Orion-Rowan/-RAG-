"""强制引用：让每个论断都带可验证的出处。

为什么不能让模型自由写"(文档3第5页)"：
    解析会崩、无法校验、模型可以编造页码。
    正确做法是**约束输出结构**：让模型从给定候选里选 chunk_id，并摘出原文片段（quote）。
    quote 是校验的关键 —— 它必须真实存在于该 chunk 中，否则就是编造出处。

两道校验（本模块实现第一道，第二道在 verify.py）：
    ① quote 是否真的在 chunk 文本里（字符串/模糊匹配）→ 防编造
    ② chunk 是否真的支撑该论断（NLI/LLM 判定）→ 防曲解
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

__all__ = [
    "Citation",
    "AnswerWithCitations",
    "parse_answer_json",
    "check_quote_in_chunk",
    "validate_citations",
]


@dataclass
class Citation:
    marker: str          # 答案正文里的标记，如 "c1"
    chunk_id: str
    quote: str = ""      # 模型摘出的原文片段


@dataclass
class AnswerWithCitations:
    answer: str
    citations: list[Citation] = field(default_factory=list)
    refused: bool = False
    raw: str = ""


# --------------------------------------------------------------------------- #
# 解析模型输出
# --------------------------------------------------------------------------- #

_JSON_BLOCK = re.compile(r"\{.*\}", re.S)


def parse_answer_json(raw: str) -> AnswerWithCitations:
    """解析模型返回的 JSON。容错处理常见的格式问题。

    期望格式：
        {"answer": "...[c1]...", "citations": [{"marker":"c1","chunk_id":"...","quote":"..."}],
         "refused": false}
    """
    text = (raw or "").strip()

    # 去掉 markdown 代码围栏
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"\s*```$", "", text).strip()

    obj = None
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        m = _JSON_BLOCK.search(text)
        if m:
            try:
                obj = json.loads(m.group())
            except json.JSONDecodeError:
                obj = None

    if obj is None:
        # 完全解析失败：把原文当答案，无引用（后续会被判为无依据）
        return AnswerWithCitations(answer=text, citations=[], raw=raw)

    cites = []
    for c in obj.get("citations", []) or []:
        if not isinstance(c, dict):
            continue
        cid = str(c.get("chunk_id", "")).strip()
        if not cid:
            continue
        cites.append(Citation(
            marker=str(c.get("marker", "")).strip(),
            chunk_id=cid,
            quote=str(c.get("quote", "")).strip(),
        ))

    return AnswerWithCitations(
        answer=str(obj.get("answer", "")).strip(),
        citations=cites,
        refused=bool(obj.get("refused", False)),
        raw=raw,
    )


# --------------------------------------------------------------------------- #
# 第一道校验：quote 是否真实存在于 chunk
# --------------------------------------------------------------------------- #

def _normalize(s: str) -> str:
    """去掉空白与标点，只留中英文数字，用于宽松比对。"""
    return re.sub(r"[\s，。；：、！？（）()“”\"'‘’·,.;:!?\-—…]", "", s or "")


def check_quote_in_chunk(
    quote: str,
    chunk_text: str,
    *,
    fuzzy_threshold: float = 0.85,
    min_quote_len: int = 6,
) -> tuple[bool, float]:
    """校验 quote 是否出自 chunk。返回 (通过, 相似度)。

    三种情况：
        1. quote 为空 → 视为不通过（模型没给证据）
        2. 归一化后精确包含 → 直接通过
        3. 否则用字符级最长公共子序列比例做模糊判定（模型常会轻微改写）
    """
    if not quote or len(_normalize(quote)) < min_quote_len:
        return False, 0.0

    nq, nc = _normalize(quote), _normalize(chunk_text)
    if not nq or not nc:
        return False, 0.0
    if nq in nc:
        return True, 1.0

    ratio = _lcs_ratio(nq, nc)
    return ratio >= fuzzy_threshold, ratio


def _lcs_ratio(a: str, b: str) -> float:
    """a 相对 b 的最长公共子序列覆盖率。

    用 LCS 而不是简单的 in 判断，是因为模型常把"的"省略或把顿号改逗号；
    用编辑距离又太严格（长 chunk 里定位一小段，编辑距离没有意义）。
    """
    if not a or not b:
        return 0.0
    # 限制规模，避免长文本 O(n*m) 爆炸
    if len(a) > 200:
        a = a[:200]
    if len(b) > 4000:
        # 用 a 的前若干字符做滑动窗口近似
        best = 0.0
        step = max(1, len(b) // 8)
        for i in range(0, max(1, len(b) - len(a)), step):
            best = max(best, _lcs_ratio(a, b[i:i + len(a) * 2]))
        return best

    prev = [0] * (len(b) + 1)
    for ca in a:
        cur = [0] * (len(b) + 1)
        for j, cb in enumerate(b, start=1):
            cur[j] = prev[j - 1] + 1 if ca == cb else max(prev[j], cur[j - 1])
        prev = cur
    return prev[-1] / len(a)


# --------------------------------------------------------------------------- #
# 批量校验
# --------------------------------------------------------------------------- #

def validate_citations(
    parsed: AnswerWithCitations,
    chunks: dict[str, str],
    *,
    fuzzy_threshold: float = 0.85,
) -> dict:
    """校验所有引用，返回统计。

    参数
    ----
    chunks : {chunk_id: chunk_text}，来自本次检索结果

    返回
    ----
    {
        "total": 引用总数,
        "valid": 通过数,
        "invalid": 失败数,
        "invalid_details": [...],
        "quote_valid_rate": 通过率,
        "coverage": 答案中带引用的论断比例,
    }
    """
    total = len(parsed.citations)
    valid = 0
    details = []
    for c in parsed.citations:
        text = chunks.get(c.chunk_id, "")
        if not text:
            details.append({"marker": c.marker, "chunk_id": c.chunk_id,
                            "reason": "chunk_id 不在本次检索结果中（疑似编造出处）"})
            continue
        ok, ratio = check_quote_in_chunk(c.quote, text, fuzzy_threshold=fuzzy_threshold)
        if ok:
            valid += 1
        else:
            details.append({
                "marker": c.marker,
                "chunk_id": c.chunk_id,
                "reason": f"quote 未能在 chunk 中找到（相似度 {ratio:.2f}）",
                "quote": c.quote[:80],
            })

    # 引用覆盖率：答案里有多少句子带 [cX] 标记
    sentences = [s for s in re.split(r"[。！？\n]", parsed.answer) if s.strip()]
    with_cite = sum(1 for s in sentences if re.search(r"\[c\d+\]", s))
    coverage = with_cite / len(sentences) if sentences else 0.0

    return {
        "total": total,
        "valid": valid,
        "invalid": total - valid,
        "invalid_details": details,
        "quote_valid_rate": round(valid / total, 4) if total else 0.0,
        "coverage": round(coverage, 4),
    }


if __name__ == "__main__":
    chunk = "第一条 为规范数据处理活动，保护个人信息权益，制定本规定。个人信息处理者应当取得个人同意。"
    raw = json.dumps({
        "answer": "处理个人信息需要取得个人同意 [c1][c2]。",
        "citations": [
            {"marker": "c1", "chunk_id": "d1#p1#1#c1",
             "quote": "个人信息处理者应当取得个人同意"},
            {"marker": "c2", "chunk_id": "d1#p1#1#c1",
             "quote": "不需要任何授权即可处理"},   # 编造的 quote
        ],
        "refused": False,
    }, ensure_ascii=False)

    parsed = parse_answer_json(raw)
    stats = validate_citations(parsed, {"d1#p1#1#c1": chunk})
    print("引用总数:", stats["total"])
    print("通过:", stats["valid"], " 失败:", stats["invalid"])
    print("quote 有效率:", stats["quote_valid_rate"])
    print("引用覆盖率:", stats["coverage"])
    for d in stats["invalid_details"]:
        print("  失败原因:", d["reason"])

    # 这个自测**故意**混入一条编造的 quote，期望它被拦下。
    # 所以 "失败: 1" 是正确结果 —— 下面给出明确判定，免得看起来像出错。
    print()
    checks = [
        ("真实 quote 应通过", stats["valid"] == 1),
        ("编造 quote 应被拦下", stats["invalid"] == 1),
        ("有效率应为 0.5", abs(stats["quote_valid_rate"] - 0.5) < 1e-6),
        ("覆盖率应为 1.0（两个引用都有标记）", abs(stats["coverage"] - 1.0) < 1e-6),
    ]
    ok = sum(1 for _, v in checks if v)
    for name, v in checks:
        print(f"  [{'OK  ' if v else 'FAIL'}] {name}")
    print(f"\n{ok}/{len(checks)} 通过")
    if ok == len(checks):
        print('（注意：上面「失败 1 条」是预期结果，说明编造的 quote 被正确拦下）')
    raise SystemExit(0 if ok == len(checks) else 1)

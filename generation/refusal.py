"""拒答机制：什么时候该说"不知道"。

核心矛盾（面试必问）：
    拒答率高 → 该答的也不答（误拒，用户体验差）
    拒答率低 → 不该答的也硬编（幻觉，更危险）
    所以**必须同时报拒答准确率和误拒率**，只报一个是耍流氓。

三重信号投票（本模块）：
    信号 1：检索最高分过低          → 语料里可能根本没有相关内容
    信号 2：引用校验全部不通过       → 有内容但都不支撑答案（模型在编）
    信号 3：模型自陈"无法确定"       → 模型自己知道不知道

三者任一强信号即拒；弱信号则需两个同时成立。
阈值必须在 dev 集上校准，不能拍脑袋。
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["RefusalConfig", "RefusalDecision", "decide_refusal", "calibrate_threshold"]


@dataclass
class RefusalConfig:
    """拒答阈值。**必须用 dev 集校准**，不要用 test 集。

    阈值分两档：
        软阈值（min_*）—— 触及后算"一个弱信号"，还需另一个信号配合
        硬阈值（hard_*）—— 触及后单独即拒（这些情况几乎必然是错的）

    **两套分数尺度完全不同，阈值不能混用**（踩过的坑）：
        dense  —— bge-m3 余弦相似度，实测
                  可回答 0.64 / 0.75 / 0.77
                  不可回答 0.575 / 0.576
                  区间窄，差约 0.10
        rerank —— cross-encoder sigmoid 后，实测
                  可回答 0.918 / 0.991 / 0.997
                  数值普遍很高

    曾经把 rerank 阈值按 dense 的量级设成 0.15，
    结果**每一**次检索都"低于阈值"→ 全部误拒。
    所以 rerank 的阈值必须单独标定（0.6 / 0.4 这档）。

    这些数只是实测起点，**必须在 dev 集上重新校准**。
    """
    # ---- 信号 1a：dense 分数（软/硬）----
    min_dense_score: float = 0.62      # 实测：可回答最低 0.64，不可回答最高 0.58
    hard_dense_score: float = 0.55     # 低于此值基本可断定语料里没有
    # ---- 信号 1b：rerank 分数（软/硬），尺度与 dense 不同 ----
    min_rerank_score: float = 0.60     # 实测可回答 ≥0.91
    hard_rerank_score: float = 0.40
    # ---- 信号 2：引用校验（软/硬）----
    min_quote_valid_rate: float = 0.50  # 低于此值算一个弱信号
    hard_quote_valid_rate: float = 0.20  # 低于此值 → 引用几乎全是编的，直接拒
    # ---- 信号 3：模型自陈 ----
    trust_model_refusal: bool = True

    @classmethod
    def from_env(cls) -> "RefusalConfig":
        """从 .env（回退到 os.environ）读取阈值，缺省用上面的实测起点。

        ⚠ 这个方法是有原因的。在此之前 RefusalConfig 只有硬编码默认值，
        `.env` 里的 REFUSAL_* 六个变量**从来没被任何代码读过** ——
        用户按 README 改了阈值，程序照旧用默认值，而且不报错。
        这类"死配置"比没有配置更糟：它让人以为自己调过参了。

        注意本项目**不用 python-dotenv**，`.env` 由 generation.llm._load_env
        解析成 dict，不进 os.environ。所以这里必须用同一个解析器，
        否则读到的永远是 None（我第一次就踩了：以为改 .env 生效了，
        实际跑出来拒答原因还是"阈值 0.6"）。

        参见 reports/refusal_calibration.md「死配置」一节。
        """
        import os

        from generation.llm import _load_env

        env = _load_env()

        def raw(name: str) -> str | None:
            v = env.get(name)
            if v is None:
                v = os.environ.get(name)
            return v

        def f(name: str, default: float) -> float:
            v = raw(name)
            if v is None or not str(v).strip():
                return default
            try:
                return float(v)
            except ValueError:
                # 配错就明确报出来，不要静默用默认值
                raise ValueError(f"{name}={v!r} 不是合法数字") from None

        def b(name: str, default: bool) -> bool:
            v = raw(name)
            if v is None or not str(v).strip():
                return default
            return str(v).strip().lower() in ("1", "true", "yes", "y", "是")

        d = cls()
        return cls(
            min_dense_score=f("REFUSAL_MIN_DENSE_SCORE", d.min_dense_score),
            hard_dense_score=f("REFUSAL_HARD_DENSE_SCORE", d.hard_dense_score),
            min_rerank_score=f("REFUSAL_MIN_RERANK_SCORE", d.min_rerank_score),
            hard_rerank_score=f("REFUSAL_HARD_RERANK_SCORE", d.hard_rerank_score),
            min_quote_valid_rate=f("REFUSAL_MIN_QUOTE_VALID_RATE", d.min_quote_valid_rate),
            hard_quote_valid_rate=f("REFUSAL_HARD_QUOTE_VALID_RATE", d.hard_quote_valid_rate),
            trust_model_refusal=b("REFUSAL_TRUST_MODEL", d.trust_model_refusal),
        )


@dataclass
class RefusalDecision:
    refuse: bool
    reasons: list[str]
    signals: dict


def decide_refusal(
    *,
    config: RefusalConfig,
    top_dense_score: float | None = None,
    top_rerank_score: float | None = None,
    quote_valid_rate: float | None = None,
    model_refused: bool = False,
    has_citations: bool = True,
) -> RefusalDecision:
    """综合多重信号判定是否拒答。

    投票规则（v2，修正了 v1 的漏洞）：
        - 强信号（模型明确说不知道）→ 直接拒
        - 完全没有引用              → 直接拒（必须给证据）
        - **引用有效率极低**         → 直接拒（最危险的场景：模型在编）
        - 信号 1 + 信号 2 同时成立   → 拒
        - 单一弱信号                → 不拒，但标低置信

    v1 的漏洞（自测发现）：
        原来要求"弱信号 ≥ 2"才拒，导致
          · 检索分 0.12（明显无相关内容）→ 作答
          · 引用有效率 0.20（引用全是编的）→ 作答
        后者最危险：模型自信满满地编造并伪造出处，系统却放行。
        修正：引用有效率低于硬阈值时单独即拒。
    """
    reasons: list[str] = []
    signals: dict = {}
    strong = 0

    # ---- 信号 3：模型自陈（最强）----
    if config.trust_model_refusal and model_refused:
        reasons.append("模型明确表示无法从资料中确定答案")
        strong += 1
        signals["model_refused"] = True

    # ---- 信号 1：检索分数 ----
    weak_retrieval = False
    if top_rerank_score is not None:
        signals["top_rerank_score"] = round(top_rerank_score, 4)
        if top_rerank_score < config.min_rerank_score:
            weak_retrieval = True
            reasons.append(
                f"最高重排分 {top_rerank_score:.3f} < 阈值 {config.min_rerank_score}"
            )
    elif top_dense_score is not None:
        signals["top_dense_score"] = round(top_dense_score, 4)
        if top_dense_score < config.min_dense_score:
            weak_retrieval = True
            reasons.append(
                f"最高向量分 {top_dense_score:.3f} < 阈值 {config.min_dense_score}"
            )

    # ---- 信号 2：引用校验 ----
    weak_citation = False
    hard_citation_fail = False
    if quote_valid_rate is not None:
        signals["quote_valid_rate"] = round(quote_valid_rate, 4)
        if quote_valid_rate < config.min_quote_valid_rate:
            weak_citation = True
            reasons.append(
                f"引用有效率 {quote_valid_rate:.2f} < 阈值 {config.min_quote_valid_rate}"
            )
        if quote_valid_rate <= config.hard_quote_valid_rate:
            hard_citation_fail = True

    # ---- 硬规则 1：没有引用 = 没有依据 ----
    if not has_citations:
        reasons.append("答案未提供任何引用出处")
        signals["has_citations"] = False
        return RefusalDecision(refuse=True, reasons=reasons, signals=signals)

    # ---- 硬规则 2：引用几乎全错 = 在编（最危险，单独即拒）----
    if hard_citation_fail:
        reasons.append(
            f"引用有效率 {quote_valid_rate:.2f} 低于硬阈值 "
            f"{config.hard_quote_valid_rate}，判定为编造"
        )
        signals["hard_citation_fail"] = True
        return RefusalDecision(refuse=True, reasons=reasons, signals=signals)

    # ---- 硬规则 3：检索分数极低 = 语料里压根没有 ----
    #
    # 注意：这个判断**必须**基于 hard_* 阈值，不能复用 weak_retrieval。
    # 踩坑：原先写成 `if hard_retrieval_fail and weak_retrieval`，
    # 而 hard_dense(0.55) < min_dense(0.62)，任何低于硬阈值的分数
    # 必然也低于软阈值，于是 weak_retrieval 恒为 True —— 条件退化成
    # `hard_retrieval_fail`，把 0.45 这种"中等相关"也一并拒了（误拒）。
    hard_retrieval_fail = False
    if top_rerank_score is not None:
        hard_retrieval_fail = top_rerank_score <= config.hard_rerank_score
        signals["hard_retrieval_fail"] = hard_retrieval_fail
    elif top_dense_score is not None:
        hard_retrieval_fail = top_dense_score <= config.hard_dense_score
        signals["hard_retrieval_fail"] = hard_retrieval_fail
    if hard_retrieval_fail:
        reasons.append(
            f"检索分数低于硬阈值"
            f"（{'rerank' if top_rerank_score is not None else 'dense'}），"
            f"语料中很可能无相关内容"
        )
        return RefusalDecision(refuse=True, reasons=reasons, signals=signals)

    # ---- 投票 ----
    #
    # 三档处理（v3 修正）：
    #   ① 检索分低于软阈值 → **单独即拒**。
    #      理由：实测表明 dense 分是最可靠的拒答信号（可回答 0.68~0.75，
    #      不可回答 0.575~0.576）。分低于软阈值说明连"字面相关"都勉强，
    #      这时还指望第二个信号来投票是错的 —— 引用校验往往因为
    #      模型拒不拒答而拿不到值（quote_valid_rate=None），
    #      投票永远凑不齐两个信号，导致漏拒。
    #   ② 引用有效率低于软阈值 + 检索分也不高 → 拒
    #   ③ 只有引用异常、检索分很高 → 不拒（可能是格式问题，不是编造）
    weak_count = int(weak_retrieval) + int(weak_citation)
    signals["weak_count"] = weak_count

    if weak_retrieval:
        reasons.append("检索最高分低于软阈值，判定语料中无相关内容")
        return RefusalDecision(refuse=True, reasons=reasons, signals=signals)

    refuse = strong >= 1 or weak_count >= 2
    return RefusalDecision(refuse=refuse, reasons=reasons, signals=signals)


# --------------------------------------------------------------------------- #
# 阈值校准
# --------------------------------------------------------------------------- #

def calibrate_threshold(
    samples: list[dict],
    score_key: str = "top_dense_score",
    *,
    target_misrefuse: float = 0.10,
    grid: int = 40,
) -> dict:
    """在 dev 集上扫阈值，画"拒答率-误拒率"权衡曲线。

    参数
    ----
    samples : [{"answerable": bool, score_key: float}]
    target_misrefuse : 可接受的误拒率上限（先定这个，再选阈值）

    返回
    ----
    {"threshold":..., "refusal_acc":..., "misrefuse_rate":..., "curve":[...]}

    用法：在 dev 集上跑，选一个让误拒率 ≤ 10% 的最低阈值。
    """
    answerable = [s for s in samples if s.get("answerable")]
    unanswerable = [s for s in samples if not s.get("answerable")]
    if not answerable or not unanswerable:
        return {"error": "需要同时包含可回答与不可回答样本"}

    values = sorted({s[score_key] for s in samples if score_key in s})
    if not values:
        return {"error": f"样本中缺少字段 {score_key}"}

    lo, hi = values[0], values[-1]
    curve = []
    best = None
    for i in range(1, grid + 1):
        thr = lo + (hi - lo) * i / (grid + 1)
        # 低于阈值即拒答
        correct_refuse = sum(1 for s in unanswerable if s[score_key] < thr)
        wrong_refuse = sum(1 for s in answerable if s[score_key] < thr)

        refusal_acc = correct_refuse / len(unanswerable)
        misrefuse = wrong_refuse / len(answerable)
        curve.append({
            "threshold": round(thr, 4),
            "refusal_acc": round(refusal_acc, 4),
            "misrefuse_rate": round(misrefuse, 4),
        })

        # 约束：误拒率不超过目标；在此前提下拒答准确率最高
        if misrefuse <= target_misrefuse:
            if best is None or refusal_acc > best["refusal_acc"]:
                best = dict(curve[-1])

    return {
        **(best or {}),
        "target_misrefuse": target_misrefuse,
        "curve": curve,
    }


if __name__ == "__main__":
    cfg = RefusalConfig()

    # (名称, 参数, 期望是否拒答)
    cases = [
        # ---- 应该作答 ----
        ("可回答-高分", dict(top_dense_score=0.82, quote_valid_rate=1.0), False),
        ("可回答-中等", dict(top_dense_score=0.68, quote_valid_rate=0.8), False),
        ("可回答-引用部分无效", dict(top_dense_score=0.75, quote_valid_rate=0.6), False),
        # ---- 应该拒答 ----
        ("不可回答-极低分", dict(top_dense_score=0.12, quote_valid_rate=None), True),
        ("不可回答-实测区间", dict(top_dense_score=0.576, quote_valid_rate=None), True),
        ("模型自陈不知道", dict(top_dense_score=0.40, model_refused=True), True),
        ("无引用", dict(top_dense_score=0.70, has_citations=False), True),
        ("编造出处-全错", dict(top_dense_score=0.65, quote_valid_rate=0.1), True),
        ("低分+引用差", dict(top_dense_score=0.50, quote_valid_rate=0.3), True),
    ]

    print("=" * 74)
    print(f"拒答逻辑（dense 软阈值 {cfg.min_dense_score} / 硬阈值 {cfg.hard_dense_score}）")
    print("=" * 74)
    passed = 0
    for name, kw, expect in cases:
        d = decide_refusal(config=cfg, **kw)
        ok = d.refuse == expect
        passed += ok
        mark = "OK  " if ok else "FAIL"
        want = "拒答" if expect else "作答"
        got = "拒答" if d.refuse else "作答"
        print(f"[{mark}] {name:<20} 期望{want} 实际{got}")
        if d.reasons:
            print(f"        {' ／ '.join(d.reasons)}")

    print(f"\n{passed}/{len(cases)} 通过")

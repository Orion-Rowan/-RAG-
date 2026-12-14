"""检索结果融合：RRF（Reciprocal Rank Fusion）与加权求和对比。

为什么用 RRF 而不是加权求和（面试高频追问）：
    Dense 分数是余弦相似度（~0.3-0.9），BM25 分数是无上界的正数（0-20+），
    两者量纲完全不同。加权求和必须先归一化，而归一化方式本身（min-max / z-score）
    又引入新的超参，且对异常值敏感。
    RRF 只用**排名**不用分数，尺度无关、无需调参、对离群值鲁棒 —— 这是它的核心优势。

    代价：丢弃了分数的绝对信息（比如"第 1 名比第 2 名强很多"这个信息没了）。
    折中方案是加权 RRF，本模块也实现了。
"""

from __future__ import annotations

from collections import defaultdict

__all__ = ["rrf", "weighted_rrf", "linear_fusion", "dedupe_keep_order"]


def rrf(
    rank_lists: list[list[str]],
    k: int = 60,
    top_n: int = 20,
) -> list[tuple[str, float]]:
    """Reciprocal Rank Fusion。

    公式：score(d) = Σ_i 1 / (k + rank_i(d))
        rank_i 是 d 在第 i 个列表中的名次（从 1 开始）。
        k 的作用是**削弱首位优势**：k 越大，排名差异的影响越平缓。
        k=60 是原论文的经验值，实践中 10~100 差异不大。

    参数
    ----
    rank_lists : 每个检索器返回的 chunk_id 有序列表（已按相关性降序）
    k          : 平滑常数，默认 60（原论文推荐值）
    top_n      : 返回前多少个

    返回
    ----
    [(chunk_id, rrf_score)] 按分数降序
    """
    if not rank_lists:
        return []

    scores: dict[str, float] = defaultdict(float)
    for ranks in rank_lists:
        for rank, cid in enumerate(ranks, start=1):
            scores[cid] += 1.0 / (k + rank)

    ranked = sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))
    return ranked[:top_n]


def weighted_rrf(
    rank_lists: list[list[str]],
    weights: list[float],
    k: int = 60,
    top_n: int = 20,
) -> list[tuple[str, float]]:
    """加权 RRF：score = Σ w_i / (k + rank_i)。

    用于"某一路检索更可信"的场景。但注意：权重又多了一个要调的超参，
    在 80 条评测集上很容易过拟合。建议先跑等权 RRF 作为 baseline。
    """
    if len(rank_lists) != len(weights):
        raise ValueError("rank_lists 与 weights 长度必须一致")

    scores: dict[str, float] = defaultdict(float)
    for ranks, w in zip(rank_lists, weights):
        for rank, cid in enumerate(ranks, start=1):
            scores[cid] += w / (k + rank)

    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_n]


def linear_fusion(
    dense: list[tuple[str, float]],
    sparse: list[tuple[str, float]],
    alpha: float = 0.5,
    top_n: int = 20,
) -> list[tuple[str, float]]:
    """线性加权融合（对照组）：score = α·norm(dense) + (1-α)·norm(sparse)。

    提供它就是为了在消融表里跟 RRF 对比 —— 证明你**试过**常规做法，而不是不了解。
    每个列表内部先做 min-max 归一化。
    """
    def norm(pairs: list[tuple[str, float]]) -> dict[str, float]:
        if not pairs:
            return {}
        vals = [s for _, s in pairs]
        lo, hi = min(vals), max(vals)
        span = hi - lo
        if span <= 1e-9:
            return {cid: 1.0 for cid, _ in pairs}
        return {cid: (s - lo) / span for cid, s in pairs}

    dn, sn = norm(dense), norm(sparse)
    scores: dict[str, float] = defaultdict(float)
    for cid, v in dn.items():
        scores[cid] += alpha * v
    for cid, v in sn.items():
        scores[cid] += (1 - alpha) * v

    return sorted(scores.items(), key=lambda kv: (-kv[1], kv[0]))[:top_n]


def dedupe_keep_order(items: list[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for x in items:
        if x not in seen:
            seen.add(x)
            out.append(x)
    return out


# --------------------------------------------------------------------------- #
# 自测
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    # 模拟：dense 和 sparse 各自给出排名，重叠但不相同
    dense = ["c1", "c2", "c3", "c9"]
    sparse = ["c2", "c1", "c4", "c9"]

    print("RRF (k=60):")
    for cid, s in rrf([dense, sparse], k=60):
        print(f"  {cid}  {s:.5f}")

    print("\n加权 RRF (dense 0.6 / sparse 0.4):")
    for cid, s in weighted_rrf([dense, sparse], [0.6, 0.4], k=60):
        print(f"  {cid}  {s:.5f}")

    print("\n线性融合 (alpha=0.5) —— 对照组:")
    d = [(c, 0.90 - i * 0.05) for i, c in enumerate(dense)]
    sp = [(c, 12.0 - i * 2.5) for i, c in enumerate(sparse)]
    for cid, s in linear_fusion(d, sp, alpha=0.5):
        print(f"  {cid}  {s:.4f}")

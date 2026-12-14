"""父子块切分（parent-child chunking）。

设计理由（面试会被问）：
    检索要小 —— 子块 256~384 token，语义聚焦，向量表达准；
    生成要大 —— 父块 1024 token，上下文完整，避免断章取义。
    所以：用子块建索引去检索，命中后返回它所属的父块给 LLM。

核心约束：
    1. 表格不切 —— 整表一个块，附一句表头摘要供检索；
    2. 按结构切（标题/条款/段落），不按固定字符数硬切；
    3. 每个块都带 section_path，才能回答"第几章第几节"；
    4. content_hash 用于增量索引去重。

块 ID 格式：{doc_id}#p{page}#{父块序号}#c{子块序号}
    例：doc07#p12#3#1
表格块：    {doc_id}#p44#t2
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field

__all__ = ["Block", "Chunk", "ParentChildChunker", "tokenize_zh"]


# --------------------------------------------------------------------------- #
# 数据结构
# --------------------------------------------------------------------------- #

@dataclass
class Block:
    """解析器输出的最小结构单元（对应文档里的一个段落/标题/表格）。"""
    doc_id: str
    page: int
    text: str
    block_type: str = "text"          # text | heading | table | list | caption
    level: int = 0                    # 标题层级，非标题为 0
    bbox: tuple[float, ...] | None = None
    section_path: tuple[str, ...] = ()


@dataclass
class Chunk:
    """可检索单元。子块用于索引，父块用于生成。"""
    chunk_id: str
    doc_id: str
    page: int
    text: str                          # 子块内容（建索引用）
    parent_text: str                   # 父块内容（喂 LLM 用）
    block_type: str
    section_path: tuple[str, ...]
    content_hash: str
    meta: dict = field(default_factory=dict)

    def to_payload(self) -> dict:
        """写入向量库的 payload。注意：不存 parent_text 时可另建集合。"""
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "page": self.page,
            "text": self.text,
            "parent_text": self.parent_text,
            "block_type": self.block_type,
            "section_path": "/".join(self.section_path),
            "content_hash": self.content_hash,
            **self.meta,
        }


# --------------------------------------------------------------------------- #
# 中文 token 估算
# --------------------------------------------------------------------------- #

_ZH_RE = re.compile(r"[\u4e00-\u9fff]")
_EN_RE = re.compile(r"[A-Za-z]+")


def tokenize_zh(text: str) -> list[str]:
    """轻量中英混合切分，仅用于**长度估算**，不是检索用的分词。

    中文 1 字≈1 token，英文按词。比 tiktoken 快且无需下载词表。
    """
    zh = _ZH_RE.findall(text)
    en = _EN_RE.findall(text)
    nums = re.findall(r"\d+", text)
    return zh + en + nums


def est_tokens(text: str) -> int:
    return len(tokenize_zh(text))


def _hash(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:16]


# --------------------------------------------------------------------------- #
# 主逻辑
# --------------------------------------------------------------------------- #

class ParentChildChunker:
    """把 Block 序列切成父子块。

    参数
    ----
    child_tokens  子块目标长度（检索粒度），默认 320
    parent_tokens 父块目标长度（生成上下文），默认 1024
    overlap       子块间重叠比例，默认 0.12，防句子被拦腰截断
    """

    # 句子边界：中文句号/问号/感叹号/分号/换行 + 英文 .?! 后接空格
    #
    # 踩坑：旧写法只有 `(?<=[。！？；\n])`，英文学术论文里没有中文标点，
    # 整页英文被当成**一个句子**，`_split_into_children` 无法切分，
    # 结果 tech_01/02/03 的块平均 1021~1508 字符（设计是 ~640），
    # 一个块里混了多个主题，向量表达被稀释。
    # 句子边界：
    #   中文 —— 句号/问号/感叹号/分号/换行之后立刻断
    #   英文 —— . ! ? 后跟空白且下一个词大写（避免切断 e.g. / 3.14 / U.S.）
    #
    # 踩坑：旧写法只有 `(?<=[。！？；\n])`，英文学术论文里没有中文标点，
    # 整页英文被当成**一个句子**，无法继续切分，
    # 结果 tech_01/02/03 块均长 1021~1508 字符（设计 ~640），主题被稀释。
    _SENT_PAT = re.compile(r"[。！？；\n]|[.!?](?=\s+[A-Z(])")

    def __init__(
        self,
        child_tokens: int = 320,
        parent_tokens: int = 1024,
        overlap: float = 0.12,
        doc_titles: dict[str, str] | None = None,
    ) -> None:
        """doc_titles: {doc_id: 文档标题}，用于给表格块补检索上下文。

        表格转 Markdown 后常丢失公司名与年份，导致跨文档/跨年查询召不回。
        补上标题后 "广咨国际 2025 年研发费用" 才能匹配到对应表格。
        """
        if child_tokens >= parent_tokens:
            raise ValueError("child_tokens 必须小于 parent_tokens")
        self.child_tokens = child_tokens
        self.parent_tokens = parent_tokens
        self.overlap = overlap
        self.doc_titles = doc_titles or {}

    # ---------------- 对外接口 ----------------

    def chunk(self, blocks: list[Block]) -> list[Chunk]:
        """主入口：Block 列表 -> Chunk 列表。"""
        out: list[Chunk] = []
        # 按文档分组，每组内维护 section_path 与父块序号
        by_doc: dict[str, list[Block]] = {}
        for b in blocks:
            by_doc.setdefault(b.doc_id, []).append(b)

        for doc_id, doc_blocks in by_doc.items():
            doc_chunks = self._chunk_one_doc(doc_id, doc_blocks)
            # 给每个块盖上文档标题（只进 meta，不进检索文本）。
            # 为什么只进 meta：文本块已有 section_path 提供语境，
            # 若把公司名塞进每个块的检索文本，该词的 IDF 会骤降，
            # 反而降低跨文档区分度。表格块例外，见 _make_table_chunk。
            title = self.doc_titles.get(doc_id, "")
            if title:
                for c in doc_chunks:
                    c.meta.setdefault("doc_title", title)
            out.extend(doc_chunks)
        return out

    # ---------------- 单文档处理 ----------------

    def _chunk_one_doc(self, doc_id: str, blocks: list[Block]) -> list[Chunk]:
        chunks: list[Chunk] = []
        section_stack: list[tuple[int, str]] = []   # (level, title)
        parent_idx = 0
        table_seq = 0                                # 文档内表格全局递增
        buffer: list[Block] = []
        buffer_tok = 0

        def flush() -> None:
            nonlocal parent_idx, buffer, buffer_tok
            if not buffer:
                return
            parent_idx += 1
            chunks.extend(self._split_parent(doc_id, parent_idx, buffer))
            buffer = []
            buffer_tok = 0

        for b in blocks:
            # 标题：更新 section_path，并作为父块边界
            if b.block_type == "heading":
                flush()
                while section_stack and section_stack[-1][0] >= b.level:
                    section_stack.pop()
                section_stack.append((b.level, b.text.strip()))
                b.section_path = tuple(t for _, t in section_stack)
                # 标题本身不单独成块，直接作为下一段的上下文
                buffer.append(b)
                buffer_tok += est_tokens(b.text)
                continue

            b.section_path = tuple(t for _, t in section_stack)

            # 表格：强制独立成块（绝不切开）
            if b.block_type == "table":
                flush()
                table_seq += 1
                chunks.append(self._make_table_chunk(doc_id, b, table_seq))
                continue

            # 普通文本：累积到父块预算
            t = est_tokens(b.text)
            if buffer_tok + t > self.parent_tokens and buffer:
                flush()
            buffer.append(b)
            buffer_tok += t

        flush()
        return chunks

    # ---------------- 父块 -> 子块 ----------------

    # 目录行：`8.1. 数值类型` / `第3章 概述 .... 12` / `1.2.3 xxx`
    _TOC_LINE = re.compile(r"^\s*\d+(\.\d+)*[.、\s]\s*\S")

    @classmethod
    def _is_toc_block(cls, text: str) -> bool:
        """判断是否为目录块。

        问题来源：爬取的规范手册里，章节页顶部会有一大段纯目录
        （"8.1. 数值类型 / 8.1.1. 整数类型 / ..."），被当成正文切块。
        这类块作为**检索定位**有用（关键词密集），但作为
        **给 LLM 的上下文**价值很低 —— 没有实质内容，会挤占预算。

        判据：行数 ≥ 5 且 70% 以上的行是编号目录行，且平均行长较短。
        """
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if len(lines) < 5:
            return False
        numbered = sum(1 for ln in lines if cls._TOC_LINE.match(ln))
        if numbered / len(lines) < 0.7:
            return False
        avg_len = sum(len(ln) for ln in lines) / len(lines)
        return avg_len <= 40      # 目录行通常短

    def _split_parent(self, doc_id: str, parent_idx: int, blocks: list[Block]) -> list[Chunk]:
        parent_text = "\n".join(b.text.strip() for b in blocks if b.text.strip())
        if not parent_text.strip():
            return []

        page = next((b.page for b in blocks if b.block_type != "heading"), blocks[0].page)
        section = blocks[-1].section_path or blocks[0].section_path

        children = self._split_into_children(parent_text)
        is_toc = self._is_toc_block(parent_text)
        out: list[Chunk] = []
        for ci, child in enumerate(children, start=1):
            cid = f"{doc_id}#p{page}#{parent_idx}#c{ci}"
            out.append(Chunk(
                chunk_id=cid,
                doc_id=doc_id,
                page=page,
                text=child,
                parent_text=parent_text,
                block_type="toc" if is_toc else "text",
                section_path=section,
                content_hash=_hash(child),
                # toc 块可参与检索（关键词密集），但生成时降权/不使用
                meta={"is_toc": True} if is_toc else {},
            ))
        return out

    def _split_sentences(self, text: str) -> list[str]:
        """按句子边界切分，保留标点与空格。中英混合都能处理。"""
        out: list[str] = []
        start = 0
        for m in self._SENT_PAT.finditer(text):
            end = m.end()
            seg = text[start:end]
            if seg.strip():
                out.append(seg)
            start = end
        tail = text[start:]
        if tail.strip():
            out.append(tail)
        return out

    def _split_into_children(self, text: str) -> list[str]:
        """按句子边界打包成 ~child_tokens 的子块，带 overlap。"""
        sentences = self._split_sentences(text)
        if not sentences:
            return []

        children: list[str] = []
        cur: list[str] = []
        cur_tok = 0
        step = max(1, int(self.child_tokens * (1 - self.overlap)))

        for sent in sentences:
            st = est_tokens(sent)
            # 单句超长（如无标点的长表格说明）：硬切
            if st > self.child_tokens:
                if cur:
                    children.append("".join(cur))
                    cur, cur_tok = [], 0
                children.extend(self._hard_split(sent))
                continue

            if cur_tok + st > self.child_tokens and cur:
                children.append("".join(cur))
                # overlap：保留尾部若干句
                keep, keep_tok = [], 0
                for s in reversed(cur):
                    ts = est_tokens(s)
                    if keep_tok + ts > self.child_tokens - step:
                        break
                    keep.insert(0, s)
                    keep_tok += ts
                cur, cur_tok = keep, keep_tok

            cur.append(sent)
            cur_tok += st

        if cur:
            children.append("".join(cur))
        return [c.strip() for c in children if c.strip()]

    def _hard_split(self, text: str) -> list[str]:
        n = self.child_tokens
        chars = list(text)
        return ["".join(chars[i:i + n]) for i in range(0, len(chars), n)]

    # ---------------- 表格 ----------------

    def _make_table_chunk(self, doc_id: str, b: Block, seq: int) -> Chunk:
        """表格整块保留，另附表头摘要 + **文档上下文**用于检索。

        seq 必须是**文档内全局递增**的序号。
        踩过的坑：旧实现取 `b.meta_seq`（Block 没有这个字段，恒为 1），
        结果同一页的多个表格都得到 `{doc}#p4#t1` 这样的重复 ID，
        向量库主键冲突、检索结果串味。改用显式传入的递增序号。

        为什么必须补文档上下文（实测发现）：
            表格转成 Markdown 后往往**丢掉列头与公司名**，例如
                | 研发费用 | 37,489,610.40 | 6.39% | 32,535,386.06 | ... |
            这段文本里既没有"广咨国际"也没有"2025 年"，
            于是查询「广咨国际 2025 年研发费用金额」永远召不回它
            （实测排到 15 名之外）。
            所以给它加一个可检索的抬头：
                [广咨国际 2025 年年度报告 · 第17页 · 研发费用]
            这是 contextual retrieval 的最小实现：
            用文档级元数据补齐表格缺失的语境界面。
        """
        cid = f"{doc_id}#p{b.page}#t{seq}"
        summary = self._table_summary(b.text)

        ctx_parts: list[str] = []
        title = self.doc_titles.get(doc_id, "")
        if title:
            ctx_parts.append(title)
        if b.page:
            ctx_parts.append(f"第{b.page}页")
        if b.section_path:
            ctx_parts.append(b.section_path[-1])

        header_line = ""
        if ctx_parts:
            header_line = "【" + " · ".join(ctx_parts) + "】"

        pieces = [p for p in (header_line, summary, b.text) if p]
        indexed = "\n".join(pieces)

        return Chunk(
            chunk_id=cid,
            doc_id=doc_id,
            page=b.page,
            text=indexed,
            parent_text=indexed,
            block_type="table",
            section_path=b.section_path,
            content_hash=_hash(b.text),
            meta={"is_table": True, "table_index": seq,
                  "doc_title": title},
        )

    @staticmethod
    def _table_summary(markdown_table: str) -> str:
        """从 Markdown 表格提取表头，生成一句可检索的摘要。

        表格数字多、语义弱，纯靠表体做向量检索效果很差；
        补一句自然语言摘要能显著提升表格题的召回。

        踩坑：Docling 有时把「数据」放在第一行当表头（如
        `| 研发支出占营业收入的比例 | 1.70% | 1.68% |`），
        直接拼接会得到 "该表格包含字段：研发支出占营业收入的比例、1.70%、1.68%"
        —— 比例数字被当成字段名，语义噪声很大。

        修法：过滤掉纯数字/纯百分比的单元格，只保留像字段名的。
        """
        import re as _re

        lines = [ln for ln in markdown_table.strip().splitlines() if ln.strip()]
        if not lines:
            return ""

        header = lines[0]
        cells = [c.strip() for c in header.strip("|").split("|") if c.strip()]
        if not cells:
            return ""

        # 纯数值/百分比/货币的单元格不是字段名
        numeric = _re.compile(
            r"^[-+±]?[\d,，.．\s]*%?$|^[¥$€]?[\d,，.．\s]+[元万亿美元]*$|^[-—–/]+$"
        )

        def is_field(cell: str) -> bool:
            if not cell or len(cell) < 2:
                return False
            if numeric.fullmatch(cell):
                return False
            # 纯数字占比高的也剔除（如 "37,489,610.40"）
            digits = sum(ch.isdigit() for ch in cell)
            return digits / len(cell) < 0.5

        fields = [c for c in cells if is_field(c)]
        if not fields:
            # 兜底：表头全是数据时，用前 3 个单元格的原文（至少保留可检索性）
            fields = [c for c in cells[:3] if c]

        return "该表格包含字段：" + "、".join(fields) + "。"


# --------------------------------------------------------------------------- #
# 自测
# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    blocks = [
        Block("d1", 1, "第一章 总则", "heading", 1),
        Block("d1", 1, "第一条 为规范数据处理活动，保护个人信息权益，制定本规定。", "text"),
        Block("d1", 1, "第二条 在境内处理自然人个人信息的，适用本规定。" * 8, "text"),
        Block("d1", 2, "第二章 处理规则", "heading", 1),
        Block("d1", 2, "| 年度 | 研发投入 | 营收占比 |\n|---|---|---|\n| 2023 | 1200 | 12.4% |", "table"),
        Block("d1", 3, "第三条 处理个人信息应当取得个人同意。" * 10, "text"),
    ]
    ck = ParentChildChunker(child_tokens=200, parent_tokens=600)
    for c in ck.chunk(blocks):
        print(f"{c.chunk_id:<20} type={c.block_type:<6} tok={est_tokens(c.text):<4} "
              f"parent_tok={est_tokens(c.parent_text):<4} section={c.section_path}")
        print("    ", c.text[:60].replace("\n", " / "))

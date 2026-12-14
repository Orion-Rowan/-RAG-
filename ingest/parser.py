"""PDF -> Block 列表。主后端 Docling，回退 pypdf。

用法：
    python -m ingest.parser corpus/xxx.pdf --out reports/xxx.json
    python -m ingest.parser corpus/*.pdf --out-dir reports/parse/

设计要点（面试要能答）：
    1. 表格必须还原为 Markdown 并单独标记 —— 否则表格题永远做不对；
    2. 页眉页脚/页码必须清掉 —— 否则每页文字都掺噪声，BM25 会被污染；
    3. 保留 page 号与 block 顺序 —— 引用溯源的基础；
    4. 解析失败的文档要**显式报错**，不能静默丢页（这是最常见的坑）。
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ingest.chunker import Block  # noqa: E402

__all__ = ["parse_pdf", "clean_text", "ParserError"]


class ParserError(RuntimeError):
    pass


# --------------------------------------------------------------------------- #
# 清洗
# --------------------------------------------------------------------------- #

# 常见页眉页脚模式
_PAGE_NO_PATTERNS = [
    re.compile(r"^\s*[-—–]?\s*\d{1,4}\s*[-—–]?\s*$"),          # 12 / - 12 -
    re.compile(r"^\s*第\s*\d+\s*页\s*(共\s*\d+\s*页)?\s*$"),      # 第 3 页
    re.compile(r"^\s*\d+\s*/\s*\d+\s*$"),                       # 3/28
    re.compile(r"^\s*Page\s+\d+(\s+of\s+\d+)?\s*$", re.I),
]

# 水印/噪声关键词
_NOISE_RE = re.compile(
    r"(内部资料|仅供内部使用|机密|秘密|严禁外传|"
    r"Confidential|Draft|Watermark)", re.I
)


def is_page_furniture(text: str, *, seen_ratio: float = 1.0) -> bool:
    """判断是否为页眉页脚/页码（按单行内容判断）。"""
    t = text.strip()
    if not t:
        return True
    if len(t) > 60:                    # 页眉页脚一般很短
        return False
    for pat in _PAGE_NO_PATTERNS:
        if pat.match(t):
            return True
    return False


def clean_text(text: str) -> str:
    """清洗单块文本：去多余空白、去零宽字符、保留换行结构。"""
    if not text:
        return ""
    # 零宽字符与软连字符
    text = re.sub(r"[\u200b-\u200d\ufeff\u00ad]", "", text)
    # 全角空格 -> 普通空格
    text = text.replace("\u3000", " ")
    # 连续空白压缩（但保留换行）
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


# 标题识别的强特征（避免把正文短句误判成标题）
_HEADING_NUMBERED = re.compile(
    r"^(第[一二三四五六七八九十百千]+[章节条]|"
    r"[一二三四五六七八九十]+[、.．]|"
    r"\d+(\.\d+)*[、.． ]|"
    r"[（(]\d+[)）]|"
    r"附录|附表|附件)"
)
_HEADING_KEYWORD = re.compile(
    r"(总则|附则|概述|简介|前言|目录|重要提示|释义|公司简介|"
    r"财务摘要|经营情况|治理结构|风险管理|结论|参考文献|摘要)$"
)
_SENTENCE_END = re.compile(r"[。！？；;!?]$")
# 正文常见标志：这些词出现说明是句子而非标题
_PROSE_MARK = re.compile(r"(的|了|是|在|和|与|为|应当|可以|按照|根据|如下|其中)")


def _looks_like_heading(line: str) -> bool:
    """判断一行是否标题。

    旧实现只看"短 + 无句号"，结果年报里 3668 块中 2864 个被判成标题，
    平均块长只有 47 字 —— 标题泛滥会让 section_path 完全失真。

    新规则（满足任一即可）：
      A. 编号开头（第X章 / 一、 / 1.2.3 / (1) / 附录）
      B. 以标题关键词结尾且很短（≤20 字）
      C. 全大写英文或很短且不含虚词
    """
    t = line.strip()
    if not t or len(t) > 40:
        return False
    # 单个符号/勾选框不是标题（年报里大量出现 "√" "□" "○"）
    if len(t) <= 2 and not re.search(r"[\u4e00-\u9fa5A-Za-z0-9]", t):
        return False
    if re.fullmatch(r"[\s√□○●◆■△▲※*★\-—_=+|/\\]+", t):
        return False
    if _SENTENCE_END.search(t):
        return False

    # A. 编号开头 —— 最强信号
    if _HEADING_NUMBERED.match(t):
        return True

    # B. 标题关键词 + 短
    if len(t) <= 20 and _HEADING_KEYWORD.search(t):
        return True

    # C. 很短的英文标题
    if len(t) <= 60 and re.fullmatch(r"[A-Za-z0-9\s\-:,()]+", t) and t.isupper():
        return True

    # D. 短且无虚词、无标点 —— 保守判定
    if len(t) <= 16 and not _PROSE_MARK.search(t) and not re.search(r"[，,：:]", t):
        return True

    return False


def _heading_level(line: str) -> int:
    """按编号层级推断标题级别（最多 3 级）。"""
    t = line.strip()
    m = re.match(r"^(\d+(?:\.\d+)*)", t)
    if m:
        return min(m.group(1).count(".") + 1, 3)
    if re.match(r"^第[一二三四五六七八九十百千]+[章]", t):
        return 1
    if re.match(r"^第[一二三四五六七八九十百千]+[节]", t):
        return 2
    if re.match(r"^[一二三四五六七八九十]+[、.．]", t):
        return 2
    return 1


def strip_repeated_furniture(pages: list[list[str]], threshold: float = 0.6) -> list[list[str]]:
    """跨页重复出现的短行 = 页眉页脚，整篇统一删除。

    比逐页正则更可靠：有些页眉是公司名，正则认不出，但"每页都出现"这个特征很强。
    """
    if len(pages) < 3:
        return pages
    from collections import Counter
    counter: Counter[str] = Counter()
    for lines in pages:
        for ln in {x.strip() for x in lines if x.strip() and len(x.strip()) <= 60}:
            counter[ln] += 1

    freq = {ln for ln, c in counter.items() if c / len(pages) >= threshold}
    if not freq:
        return pages
    return [[ln for ln in lines if ln.strip() not in freq] for lines in pages]


# --------------------------------------------------------------------------- #
# Docling 后端
# --------------------------------------------------------------------------- #

# 本地模型目录（从 ModelScope 下载，无需联网）
#   docling-project--docling-layout-heron/   布局分析（163MB）
#   model_artifacts/tableformer/accurate/    表格结构识别（203MB）
_DOCLING_MODELS = Path(__file__).resolve().parent.parent / "models" / "docling"


def _build_docling_converter():
    """构造 Docling 转换器，优先用本地模型（离线可用）。

    踩坑记录：
        1. docling 默认从 HuggingFace 下载模型，本机 hf-mirror 403、huggingface 超时，
           会**静默卡住**（CPU 不动、无报错），极难排查。
        2. 只放 tableformer 不够，还会找 docling-layout-heron 布局模型，
           报错 `Model 'docling-project/docling-layout-heron' not found in artifacts_path`。
        3. artifacts_path 下的目录名必须匹配 `项目名--模型名` 格式
           （docling-project--docling-layout-heron）。
    """
    from docling.datamodel.base_models import InputFormat
    from docling.datamodel.pipeline_options import PdfPipelineOptions
    from docling.document_converter import DocumentConverter, PdfFormatOption

    opts = PdfPipelineOptions()
    if _DOCLING_MODELS.exists() and any(_DOCLING_MODELS.iterdir()):
        opts.artifacts_path = str(_DOCLING_MODELS)
    opts.do_table_structure = True       # 表格 -> Markdown（表格题的唯一来源）
    opts.do_ocr = False                  # 电子版 PDF 不需要 OCR
    opts.generate_page_images = False    # 不生成图片，省内存
    opts.generate_picture_images = False

    try:
        from docling.datamodel.pipeline_options import TableStructureOptions

        opts.table_structure_options = TableStructureOptions(mode="accurate")
    except Exception:  # noqa: BLE001  老版本无此选项
        pass

    return DocumentConverter(
        format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
    )


def _parse_with_docling(path: Path, page_range: tuple[int, int] | None = None) -> list[Block]:
    """用 Docling 解析。表格导出为 Markdown。"""
    try:
        from docling.document_converter import DocumentConverter  # noqa: F401
    except ImportError as exc:
        raise ParserError(
            "未安装 docling。请执行：pip install docling"
        ) from exc

    converter = _build_docling_converter()
    kwargs = {}
    if page_range:
        kwargs["page_range"] = page_range
    result = converter.convert(str(path), **kwargs)
    doc = result.document

    blocks: list[Block] = []
    doc_id = path.stem

    # Docling 的文档模型：按迭代顺序取 items，带页码
    for item, level in doc.iterate_items():
        try:
            label = str(getattr(item, "label", "")).lower()
            text = ""
            btype = "text"

            if "table" in label:
                # 表格 -> Markdown，整块保留
                try:
                    text = item.export_to_markdown(doc=doc)
                except TypeError:
                    text = item.export_to_markdown()
                btype = "table"
            elif "section_header" in label or "title" in label:
                text = getattr(item, "text", "") or ""
                btype = "heading"
            elif "page_header" in label or "page_footer" in label:
                continue                      # 直接丢弃
            else:
                text = getattr(item, "text", "") or ""

            text = clean_text(text)
            if not text or is_page_furniture(text):
                continue
            if _NOISE_RE.search(text) and len(text) < 30:
                continue

            page = 1
            prov = getattr(item, "prov", None)
            if prov:
                page = getattr(prov[0], "page_no", 1) or 1
            elif getattr(item, "page_no", None):
                page = item.page_no

            blocks.append(Block(
                doc_id=doc_id,
                page=int(page),
                text=text,
                block_type=btype,
                level=int(level) if btype == "heading" and level else 0,
            ))
        except Exception:  # noqa: BLE001  单个 item 失败不应整篇失败
            continue

    if not blocks:
        raise ParserError(f"Docling 未解析出任何内容：{path.name}")
    return blocks


# --------------------------------------------------------------------------- #
# pypdf 回退后端
# --------------------------------------------------------------------------- #

def _parse_with_pypdf(path: Path) -> list[Block]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ParserError("未安装 pypdf。请执行：pip install pypdf") from exc

    reader = PdfReader(str(path))
    raw_pages: list[list[str]] = []
    for page in reader.pages:
        text = page.extract_text() or ""
        raw_pages.append([clean_text(ln) for ln in text.splitlines()])

    raw_pages = strip_repeated_furniture(raw_pages)

    blocks: list[Block] = []
    doc_id = path.stem
    for pno, lines in enumerate(raw_pages, start=1):
        buf: list[str] = []
        for ln in lines:
            if not ln or is_page_furniture(ln):
                if buf:
                    blocks.append(Block(doc_id, pno, "\n".join(buf), "text"))
                    buf = []
                continue
            if _looks_like_heading(ln):
                if buf:
                    blocks.append(Block(doc_id, pno, "\n".join(buf), "text"))
                    buf = []
                blocks.append(Block(doc_id, pno, ln, "heading", _heading_level(ln)))
            else:
                buf.append(ln)
        if buf:
            blocks.append(Block(doc_id, pno, "\n".join(buf), "text"))

    if not blocks:
        raise ParserError(f"pypdf 未解析出任何文本（可能是扫描件，需 OCR）：{path.name}")
    return blocks


# --------------------------------------------------------------------------- #
# 对外入口
# --------------------------------------------------------------------------- #

def parse_pdf(path: str | Path, backend: str = "docling") -> list[Block]:
    """解析单个 PDF。backend: docling | pypdf | auto"""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(p)

    if backend == "auto":
        try:
            return _parse_with_docling(p)
        except Exception as exc:  # noqa: BLE001
            print(f"[warn] Docling 失败（{exc}），回退 pypdf", file=sys.stderr)
            return _parse_with_pypdf(p)

    if backend == "docling":
        return _parse_with_docling(p)
    if backend == "pypdf":
        return _parse_with_pypdf(p)
    raise ValueError(f"未知 backend: {backend}")


def blocks_to_json(blocks: list[Block]) -> str:
    return json.dumps(
        [
            {
                "doc_id": b.doc_id,
                "page": b.page,
                "text": b.text,
                "block_type": b.block_type,
                "level": b.level,
            }
            for b in blocks
        ],
        ensure_ascii=False,
        indent=1,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="PDF -> Block 列表")
    ap.add_argument("pdfs", nargs="+", help="PDF 路径")
    ap.add_argument("-o", "--out", help="单文件输出 JSON")
    ap.add_argument("--out-dir", help="多文件输出目录")
    ap.add_argument("--backend", default="docling", choices=["docling", "pypdf", "auto"])
    args = ap.parse_args()

    rc = 0
    for pdf in args.pdfs:
        try:
            blocks = parse_pdf(pdf, backend=args.backend)
            out_path = None
            if args.out and len(args.pdfs) == 1:
                out_path = Path(args.out)
            elif args.out_dir:
                out_path = Path(args.out_dir) / (Path(pdf).stem + ".blocks.json")

            payload = blocks_to_json(blocks)
            if out_path:
                out_path.parent.mkdir(parents=True, exist_ok=True)
                out_path.write_text(payload, encoding="utf-8")
                n_tab = sum(1 for b in blocks if b.block_type == "table")
                print(f"[ok] {Path(pdf).name}: {len(blocks)} blocks "
                      f"(表格 {n_tab}) -> {out_path}")
            else:
                print(payload)
        except Exception as exc:  # noqa: BLE001
            print(f"[fail] {pdf}: {exc}", file=sys.stderr)
            rc = 1
    return rc


if __name__ == "__main__":
    raise SystemExit(main())

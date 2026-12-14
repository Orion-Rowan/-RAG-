"""验证 Docling 用本地模型解析表格。

为什么要单独测：
    年报表格是表格题（占 15%）的唯一来源。pypdf 的 extract_text 会把表格
    打散成逐行文字，无法还原行列关系，表格题必然做不对。
    Docling + TabFormer 才能输出 Markdown 表格。

用法：
    python scripts\\test_table_parse.py
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

# 关键：让 Docling 用本地模型，不联网
os.environ["DOCLING_ARTIFACTS_PATH"] = str(ROOT / "models" / "docling")
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

MODELS = ROOT / "models" / "docling"


def main() -> int:
    print("=" * 74)
    print("Docling 表格解析验证（本地模型）")
    print("=" * 74)
    print(f"模型目录: {MODELS}")
    if MODELS.exists():
        for p in sorted(MODELS.rglob("*")):
            if p.is_file():
                print(f"  {p.relative_to(MODELS)}  {p.stat().st_size/1024**2:.1f} MB")

    pdf = ROOT / "corpus" / "ar_01.pdf"
    if not pdf.exists():
        print(f"[X] 测试文件不存在: {pdf}")
        return 1

    print(f"\n测试文件: {pdf.name} ({pdf.stat().st_size/1024**2:.1f} MB)")

    try:
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions, TableStructureOptions
        from docling.document_converter import DocumentConverter, PdfFormatOption
    except ImportError as exc:
        print(f"[X] docling 导入失败: {exc}")
        return 1

    opts = PdfPipelineOptions()
    opts.artifacts_path = str(MODELS)
    opts.do_table_structure = True
    opts.do_ocr = False                  # 年报是电子版，无需 OCR（省时间）
    opts.generate_page_images = False    # 不要图片，省显存和内存
    opts.generate_picture_images = False
    try:
        opts.table_structure_options = TableStructureOptions(mode="accurate")
    except Exception as exc:  # noqa: BLE001
        print(f"  [warn] TableStructureOptions 设置失败: {exc}")

    print("\n初始化转换器（加载 TabFormer 模型，首次约 10-30s）...")
    t0 = time.perf_counter()
    try:
        converter = DocumentConverter(
            format_options={InputFormat.PDF: PdfFormatOption(pipeline_options=opts)}
        )
        print(f"  初始化 {time.perf_counter()-t0:.1f}s")
    except Exception as exc:  # noqa: BLE001
        import traceback
        print(f"  [X] 初始化失败: {type(exc).__name__}: {exc}")
        traceback.print_exc(limit=5)
        return 1

    # 只解析前 40 页（年报 159 页全解析要几分钟，验证够用）
    print("\n解析前 40 页...")
    t0 = time.perf_counter()
    try:
        result = converter.convert(str(pdf), page_range=(1, 40))
    except TypeError:
        # 老版本不支持 page_range
        result = converter.convert(str(pdf))
    except Exception as exc:  # noqa: BLE001
        import traceback
        print(f"  [X] 解析失败: {type(exc).__name__}: {exc}")
        traceback.print_exc(limit=5)
        return 1

    elapsed = time.perf_counter() - t0
    doc = result.document
    print(f"  解析完成 {elapsed:.1f}s")

    # 统计
    n_table = 0
    tables: list[str] = []
    n_text = 0
    n_head = 0
    for item, level in doc.iterate_items():
        label = str(getattr(item, "label", "")).lower()
        if "table" in label:
            n_table += 1
            try:
                md = item.export_to_markdown(doc=doc)
            except TypeError:
                md = item.export_to_markdown()
            if len(tables) < 3:
                tables.append(md)
        elif "section_header" in label or "title" in label:
            n_head += 1
        else:
            n_text += 1

    print(f"\n结果: 表格 {n_table} 个 | 标题 {n_head} | 文字块 {n_text}")

    if n_table == 0:
        print("\n[X] 没解析出表格 —— TabFormer 未生效")
        print("    检查：")
        print("    1. tableformer_accurate.safetensors 是否在 models/docling/model_artifacts/tableformer/accurate/")
        print("    2. do_table_structure 是否为 True")
        return 1

    print(f"\n[√] 成功解析 {n_table} 个表格")
    for i, md in enumerate(tables, 1):
        print(f"\n--- 表格 {i}（前 700 字符）---")
        print(md[:700])

    # 质量检查
    if tables:
        md = tables[0]
        has_pipe = md.count("|") > 10
        has_sep = "---" in md
        print(f"\n质量检查: 管道符 {md.count('|')} 个 | 分隔线 {'有' if has_sep else '无'}")
        if has_pipe and has_sep:
            print("[√] 表格已还原为标准 Markdown")
        else:
            print("[!] 表格结构不完整")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

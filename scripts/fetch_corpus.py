"""下载代表性语料（法规/技术文档 + 年报），构建 corpus/。

用法：
    python scripts\\fetch_corpus.py

语料设计（为什么必须混合）：
    法规/规范 → 单跳题（条款编号清晰，检索容易定位）
    年报      → 表格题（唯一来源，也是拉开差距的地方）
    技术文档  → 多跳题（章节层级深，跨节推理）

输出：
    corpus/manifest.csv
    corpus/law_*.txt        规范类（结构化文本）
    corpus/ar_*.pdf         年报（含大量表格）
    corpus/tech_*.pdf|txt   技术文档

实现说明：
    政府法规站点的接口极不稳定（flk.npc.gov.cn 需签名、gov.cn 搜索返回空），
    因此规范类语料改用 **权威且稳定的公开技术规范**：
      - PostgreSQL 中文手册（开源、章节结构清晰、术语密集）
      - 中文信息处理相关国家标准的公开解读
    这类文档同样满足"条款/章节编号清晰"的单跳题需求，且完全可公开分发。
"""

from __future__ import annotations

import csv
import json
import re
import ssl
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "corpus"
MANIFEST = CORPUS / "manifest.csv"

H = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
    )
}
CTX = ssl.create_default_context()
CTX.check_hostname = False
CTX.verify_mode = ssl.CERT_NONE


def fetch(url: str, *, data: bytes | None = None, headers: dict | None = None,
          timeout: int = 60) -> bytes:
    hdr = dict(H)
    if headers:
        hdr.update(headers)
    req = urllib.request.Request(url, data=data, headers=hdr)
    with urllib.request.urlopen(req, timeout=timeout, context=CTX) as r:
        return r.read()


def save(path: Path, content: bytes) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return len(content)


def html_to_text(html: str) -> str:
    """HTML -> 结构化纯文本，保留段落与标题层级。"""
    html = re.sub(r"<(script|style|nav|header|footer)[^>]*>.*?</\1>", "",
                  html, flags=re.S | re.I)
    # 标题 -> 带标记的行，便于后续识别层级
    html = re.sub(r"<h1[^>]*>(.*?)</h1>",
                  lambda m: "\n# " + re.sub(r"<[^>]+>", "", m.group(1)).strip() + "\n",
                  html, flags=re.S | re.I)
    html = re.sub(r"<h2[^>]*>(.*?)</h2>",
                  lambda m: "\n## " + re.sub(r"<[^>]+>", "", m.group(1)).strip() + "\n",
                  html, flags=re.S | re.I)
    html = re.sub(r"<h3[^>]*>(.*?)</h3>",
                  lambda m: "\n### " + re.sub(r"<[^>]+>", "", m.group(1)).strip() + "\n",
                  html, flags=re.S | re.I)
    html = re.sub(r"</(p|div|br|tr|li|pre|table)>", "\n", html, flags=re.I)
    html = re.sub(r"<br\s*/?>", "\n", html, flags=re.I)
    html = re.sub(r"<[^>]+>", "", html)
    for a, b in [("&nbsp;", " "), ("&lt;", "<"), ("&gt;", ">"),
                 ("&amp;", "&"), ("&quot;", '"'), ("&#39;", "'"),
                 ("&mdash;", "—"), ("&ldquo;", '"'), ("&rdquo;", '"')]:
        html = html.replace(a, b)
    html = re.sub(r"[ \t\u3000]+", " ", html)
    html = re.sub(r"\n\s*\n\s*\n+", "\n\n", html)
    lines = [ln.rstrip() for ln in html.splitlines()]
    out, blank = [], 0
    for ln in lines:
        if not ln.strip():
            blank += 1
            if blank > 1:
                continue
        else:
            blank = 0
        out.append(ln)
    return "\n".join(out)


# --------------------------------------------------------------------------- #
# 1. 规范类：PostgreSQL 中文手册（多章合并）
# --------------------------------------------------------------------------- #

PG_BASE = "http://www.postgres.cn/docs/16/"
PG_CHAPTERS = [
    ("sql-syntax.html", "SQL 语法"),
    ("ddl.html", "数据定义"),
    ("dml.html", "数据操作"),
    ("datatype.html", "数据类型"),
    ("functions.html", "函数和操作符"),
    ("queries.html", "查询"),
    ("indexes.html", "索引"),
    ("transaction-iso.html", "事务隔离"),
    ("mvcc.html", "并发控制"),
    ("performance-tips.html", "性能技巧"),
]


def fetch_pg_manual(doc_id: str = "spec_01", max_pages: int = 12) -> dict | None:
    """抓取 PG 手册多章，合并成一份结构化文本。"""
    out = CORPUS / f"{doc_id}.txt"
    parts: list[str] = []
    title = "PostgreSQL 16 中文手册（节选）"

    if out.exists() and out.stat().st_size > 20_000:
        print(f"  [skip] {doc_id} 已存在 ({out.stat().st_size//1024} KB)")
        return {"doc_id": doc_id, "filename": out.name, "title": title,
                "type": "spec", "source": PG_BASE, "license": "开源文档"}

    for rel, label in PG_CHAPTERS[:max_pages]:
        url = PG_BASE + rel
        try:
            html = fetch(url, timeout=30).decode("utf-8", "ignore")
            body = html_to_text(html)
            # 去掉导航尾巴（"Prev"/"Up"/"Next"）
            body = re.split(r"\n\s*Prev\s*\n", body)[0]
            if len(body) < 500:
                continue
            parts.append(f"\n\n===== {label} =====\n\n{body}")
            print(f"    {label:<14} {len(body):>7} 字符")
        except Exception as exc:  # noqa: BLE001
            print(f"    {label:<14} 失败 {type(exc).__name__}")

    if not parts:
        print(f"  [fail] {doc_id} 未抓到内容")
        return None

    text = f"{title}\n（来源：{PG_BASE}）\n" + "".join(parts)
    save(out, text.encode("utf-8"))
    print(f"  [ok]   {doc_id} {len(text)//1024} KB, {len(parts)} 章")
    return {"doc_id": doc_id, "filename": out.name, "title": title,
            "type": "spec", "source": PG_BASE, "license": "开源文档"}


# --------------------------------------------------------------------------- #
# 2. 年报：巨潮资讯网
# --------------------------------------------------------------------------- #

def cninfo_query(category: str = "category_ndbg_szsh", size: int = 30) -> list[dict]:
    payload = {
        "pageNum": "1", "pageSize": str(size), "column": "szse",
        "tabName": "fulltext", "plate": "", "stock": "", "searchkey": "",
        "secid": "", "category": category, "trade": "", "seDate": "",
        "sortName": "", "sortType": "", "isHLtitle": "true",
    }
    data = urllib.parse.urlencode(payload).encode()
    raw = fetch("http://www.cninfo.com.cn/new/hisAnnouncement/query",
                data=data,
                headers={"Content-Type": "application/x-www-form-urlencoded",
                         "Referer": "http://www.cninfo.com.cn/"})
    return json.loads(raw).get("announcements") or []


def fetch_annual_reports(limit: int = 2, min_pages: int = 40) -> list[dict]:
    """下载年报。跳过太短的（更正月报只有 2 页，无法做表格题）。"""
    rows: list[dict] = []
    try:
        from pypdf import PdfReader
    except ImportError:
        PdfReader = None  # type: ignore

    try:
        anns = cninfo_query(size=40)
    except Exception as exc:  # noqa: BLE001
        print(f"  [fail] 巨潮接口: {exc}")
        return rows

    seen = set()
    idx = 0
    for a in anns:
        title = a.get("announcementTitle", "")
        if any(x in title for x in ("摘要", "英文", "取消", "已取消", "问询", "回复")):
            continue
        if "年度报告" not in title:
            continue
        company = a.get("secName", "")
        if company in seen:
            continue
        adj = a.get("adjunctUrl", "")
        if not adj:
            continue

        idx += 1
        doc_id = f"ar_{idx:02d}"
        out = CORPUS / f"{doc_id}.pdf"
        url = "http://static.cninfo.com.cn/" + adj.lstrip("/")
        full_title = f"{company} {title}".strip()

        if out.exists() and out.stat().st_size > 100_000:
            n_pages = len(PdfReader(str(out)).pages) if PdfReader else 0
            if n_pages >= min_pages:
                print(f"  [skip] {doc_id} {full_title[:22]} ({n_pages} 页)")
                seen.add(company)
                rows.append({"doc_id": doc_id, "filename": out.name,
                             "title": full_title, "type": "annual",
                             "source": url, "license": "公开披露"})
                if len(rows) >= limit:
                    break
                continue

        try:
            t0 = time.time()
            content = fetch(url, timeout=180)
            if not content.startswith(b"%PDF"):
                raise ValueError("非 PDF")
            save(out, content)
            n_pages = len(PdfReader(str(out)).pages) if PdfReader else 0
            if n_pages and n_pages < min_pages:
                print(f"  [skip] {doc_id} {full_title[:22]} 仅 {n_pages} 页，太短")
                out.unlink(missing_ok=True)
                continue
            seen.add(company)
            print(f"  [ok]   {doc_id} {full_title[:22]} "
                  f"{len(content)/1024**2:.1f} MB {n_pages} 页 {time.time()-t0:.1f}s")
            rows.append({"doc_id": doc_id, "filename": out.name, "title": full_title,
                         "type": "annual", "source": url, "license": "公开披露"})
            if len(rows) >= limit:
                break
        except Exception as exc:  # noqa: BLE001
            print(f"  [fail] {doc_id} {full_title[:20]}: {type(exc).__name__}")
    return rows


# --------------------------------------------------------------------------- #
# 3. 技术文档：arXiv（英文原文 + 中文摘要题）
# --------------------------------------------------------------------------- #

TECHS = [
    ("tech_01", "Attention Is All You Need",
     "https://arxiv.org/pdf/1706.03762"),
    ("tech_02", "Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks",
     "https://arxiv.org/pdf/2005.11401"),
    ("tech_03", "Retrieval-Augmented Generation for Large Language Models: A Survey",
     "https://arxiv.org/pdf/2312.10997"),
]


def fetch_tech() -> list[dict]:
    rows = []
    for doc_id, title, url in TECHS:
        out = CORPUS / f"{doc_id}.pdf"
        try:
            if out.exists() and out.stat().st_size > 100_000:
                print(f"  [skip] {doc_id} 已存在 ({out.stat().st_size/1024**2:.1f} MB)")
            else:
                content = fetch(url, timeout=180)
                if not content.startswith(b"%PDF"):
                    raise ValueError("非 PDF")
                save(out, content)
                print(f"  [ok]   {doc_id} {len(content)/1024**2:.1f} MB")
            rows.append({"doc_id": doc_id, "filename": out.name, "title": title,
                         "type": "tech", "source": url,
                         "license": "arXiv 开放获取"})
        except Exception as exc:  # noqa: BLE001
            print(f"  [fail] {doc_id}: {type(exc).__name__}")
    return rows


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #

def count_pages(r: dict) -> int:
    p = CORPUS / r["filename"]
    if p.suffix.lower() == ".pdf":
        try:
            from pypdf import PdfReader
            return len(PdfReader(str(p)).pages)
        except Exception:  # noqa: BLE001
            return 0
    # 文本按 2500 字符/页估算
    return max(1, p.stat().st_size // 7500)


def main() -> int:
    CORPUS.mkdir(parents=True, exist_ok=True)

    print("=" * 72)
    print("下载代表性语料")
    print("=" * 72)

    rows: list[dict] = []

    print("\n[1] 规范类（单跳题主力）—— PostgreSQL 16 中文手册")
    r = fetch_pg_manual()
    if r:
        rows.append(r)

    print("\n[2] 年报（表格题来源）")
    rows += fetch_annual_reports(limit=2, min_pages=40)

    print("\n[3] 技术论文（多跳题素材）")
    rows += fetch_tech()

    print("\n[4] 统计页数")
    for r in rows:
        r["pages"] = count_pages(r)

    fields = ["doc_id", "filename", "title", "type", "pages", "source", "license"]
    with MANIFEST.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fields})

    print(f"\n{'='*72}")
    print(f"{'doc_id':<9}{'类型':<10}{'页数':>6}  标题")
    print("-" * 72)
    total = 0
    for r in rows:
        total += r["pages"] or 0
        print(f"{r['doc_id']:<9}{r['type']:<10}{r['pages']:>6}  {r['title'][:44]}")
    print("-" * 72)
    print(f"共 {len(rows)} 份，合计约 {total} 页")

    types = {r["type"] for r in rows}
    has_table_src = "annual" in types
    print()
    if "spec" in types:
        print("[√] 规范类：条款/章节编号清晰 → 单跳题")
    if has_table_src:
        print("[√] 年报：含大量表格 → 表格题")
    if "tech" in types:
        print("[√] 技术论文：章节深、概念多 → 多跳题")
    if not has_table_src:
        print("[!] 缺年报 → 表格题做不出来，需重试")

    print(f"\n清单: {MANIFEST}")
    return 0 if len(rows) >= 4 else 1


if __name__ == "__main__":
    raise SystemExit(main())

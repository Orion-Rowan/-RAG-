"""爬取 PostgreSQL 中文手册正文，合成规范类语料。

为什么要爬子页面：
    postgres.cn/docs/16/ 的章节页（如 sql-syntax.html）只是**目录**，
    正文在子页面（sql-lexical.html、sql-expressions.html ...）。
    单页正文仅 500~2700 字符，必须递归跟随链接才能拿到实质内容。

用法：
    python scripts\\fetch_spec.py
"""

from __future__ import annotations

import re
import ssl
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPUS = ROOT / "corpus"
BASE = "http://www.postgres.cn/docs/16/"

H = {"User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                    "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36")}
CTX = ssl.create_default_context()
CTX.check_hostname = False
CTX.verify_mode = ssl.CERT_NONE

# 入口章节（这些章节页会链接到大量正文子页）
ENTRIES = [
    "sql-syntax.html", "ddl.html", "dml.html", "datatype.html",
    "functions.html", "queries.html", "indexes.html", "mvcc.html",
    "transaction-iso.html", "performance-tips.html",
]

TARGET_CHARS = 260_000       # 目标总字符数（约 100 页）
MAX_PAGES = 220              # 安全上限


def fetch(url: str, timeout: int = 25) -> str:
    req = urllib.request.Request(url, headers=H)
    with urllib.request.urlopen(req, timeout=timeout, context=CTX) as r:
        return r.read().decode("utf-8", "ignore")


def extract_title(html: str) -> str:
    m = re.search(r"<title>(.*?)</title>", html, re.S | re.I)
    if not m:
        return ""
    t = re.sub(r"<[^>]+>", "", m.group(1))
    return t.replace("\n", " ").strip()


def extract_body(html: str) -> str:
    """提取 <body> 内的主文本，保留标题层级。"""
    m = re.search(r"<body[^>]*>(.*?)</body>", html, re.S | re.I)
    body = m.group(1) if m else html

    # 去掉导航/页脚
    body = re.sub(r"<(script|style|table)\b.*?</\1>", "", body, flags=re.S | re.I)

    # 标题层级
    for lvl in (1, 2, 3, 4):
        body = re.sub(
            rf"<h{lvl}[^>]*>(.*?)</h{lvl}>",
            lambda mm, L=lvl: "\n" + "#" * L + " " + re.sub(r"<[^>]+>", "", mm.group(1)).strip() + "\n",
            body, flags=re.S | re.I,
        )
    body = re.sub(r"</(p|div|li|dt|dd|pre|tr)>", "\n", body, flags=re.I)
    body = re.sub(r"<br\s*/?>", "\n", body, flags=re.I)
    body = re.sub(r"<[^>]+>", "", body)

    for a, b in [("&nbsp;", " "), ("&lt;", "<"), ("&gt;", ">"), ("&amp;", "&"),
                 ("&quot;", '"'), ("&#39;", "'"), ("&mdash;", "—"),
                 ("&ldquo;", '"'), ("&rdquo;", '"'), ("&#8217;", "'")]:
        body = body.replace(a, b)

    body = re.sub(r"[ \t\u3000]+", " ", body)
    lines, out, blank = body.splitlines(), [], 0
    for ln in lines:
        s = ln.strip()
        if not s:
            blank += 1
            if blank > 1:
                continue
        else:
            blank = 0
        out.append(s)
    return "\n".join(out).strip()


def extract_links(html: str) -> list[str]:
    """页内指向同文档体系的 html 链接。"""
    links = re.findall(r'<a[^>]+href="([^"#?]+\.html)"', html, re.I)
    out = []
    for ln in links:
        if ln.startswith("http"):
            if "postgres.cn/docs/16/" in ln:
                out.append(ln.rsplit("/", 1)[-1])
        elif "/" not in ln:
            out.append(ln)
    return out


def main() -> int:
    CORPUS.mkdir(parents=True, exist_ok=True)
    out_path = CORPUS / "spec_01.txt"

    seen: set[str] = set()
    queue: list[str] = list(ENTRIES)
    sections: list[tuple[str, str]] = []   # (title, text)
    total_chars = 0
    t0 = time.time()

    while queue and len(seen) < MAX_PAGES and total_chars < TARGET_CHARS:
        page = queue.pop(0)
        if page in seen:
            continue
        seen.add(page)

        try:
            html = fetch(BASE + page)
        except Exception as exc:  # noqa: BLE001
            print(f"  [skip] {page}: {type(exc).__name__}")
            continue

        title = extract_title(html)
        text = extract_body(html)

        # 正文太短的当作目录页，只取其链接
        if len(text) > 800:
            sections.append((title, text))
            total_chars += len(text)
            print(f"  [{len(sections):>3}] {page:<28} {len(text):>7} 字符  累计 {total_chars:>8}")

        for ln in extract_links(html):
            if ln not in seen and ln not in queue:
                queue.append(ln)

    if not sections:
        print("[fail] 未抓到任何正文")
        return 1

    # 合成文档
    header = (
        "PostgreSQL 16 中文手册（节选）\n"
        f"来源：{BASE}\n"
        "许可：PostgreSQL 文档许可（可自由分发）\n"
        f"抓取时间：{time.strftime('%Y-%m-%d')}\n"
    )
    parts = [header]
    for title, text in sections:
        parts.append(f"\n\n========== {title} ==========\n\n{text}")

    content = "".join(parts)
    out_path.write_text(content, encoding="utf-8")

    print()
    print(f"[ok] {out_path.name}: {len(content)} 字符 "
          f"({len(sections)} 节, 约 {len(content)//2500} 页), "
          f"耗时 {time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

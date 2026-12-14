"""下载所需模型到本地 models/ 目录，支持断点续传与镜像回退。

为什么必须本地化：
    bge-m3 和 bge-reranker 各约 2.1GB，Docling 版面/表格模型约 370MB。
    每次启动都从 HuggingFace 拉会：
      ① 被墙/超时搞崩
      ② 慢到无法开发
    所以一次性下到 models/，代码里用本地路径 + HF_HUB_OFFLINE=1。

踩过的坑（都写进代码了）：
    1. ModelScope 的 bge-m3 缺 `1_Pooling/config.json`，
       导致 Pooling.__init__() missing 'embedding_dimension'。
       → 必须补下这个文件（从 HF 单独取）。
    2. Docling 制品目录名是 `docling-project--docling-layout-heron`（双横线），
       不是 `docling-layout-heron`。写错会静默 hang 在加载。
    3. 大文件下载中断后，requests 直接重下会浪费带宽
       → 用 Range 续传。

用法：
    python scripts\\download_models.py            # 下载全部
    python scripts\\download_models.py --only bge-m3
    python scripts\\download_models.py --verify   # 只检查不下载
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"

# 需要下载的模型清单
# (本地目录名, HF 仓库 ID, 必需文件列表)
MODEL_SPECS = [
    (
        "bge-m3",
        "BAAI/bge-m3",
        ["config.json", "pytorch_model.bin", "tokenizer.json",
         "tokenizer_config.json", "sentencepiece.bpe.model",
         "special_tokens_map.json", "1_Pooling/config.json"],
    ),
    (
        "bge-reranker-v2-m3",
        "BAAI/bge-reranker-v2-m3",
        ["config.json", "model.safetensors", "tokenizer.json",
         "tokenizer_config.json", "sentencepiece.bpe.model",
         "special_tokens_map.json"],
    ),
]

DOCLING_ARTIFACTS = [
    # Docling 的制品用双横线命名，这是 HF 仓库名转义规则
    ("docling/docling-project--docling-layout-heron",
     "docling-project/docling-layout-heron",
     ["config.json", "model.safetensors"]),
    ("docling/model_artifacts/tableformer/accurate",
     "ds4sd/docling-models",
     ["tm_config.json", "tableformer_accurate.safetensors"]),
]

# 国内镜像（按可用性排序）
HF_MIRRORS = [
    "https://hf-mirror.com",
    "https://huggingface.co",
]


def human(n: int) -> str:
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f}{unit}"
        n /= 1024
    return f"{n:.1f}TB"


def download_file(url: str, dest: Path, *, retries: int = 4) -> bool:
    """带续传的下载。已有部分文件时从断点继续。"""
    import urllib.error
    import urllib.request

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")

    for attempt in range(1, retries + 1):
        have = tmp.stat().st_size if tmp.exists() else 0
        headers = {"User-Agent": "rag-kb-downloader/1.0"}
        if have:
            headers["Range"] = f"bytes={have}-"

        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=60) as resp:
                total = resp.headers.get("Content-Length")
                total = int(total) + have if total else None
                mode = "ab" if have and resp.status == 206 else "wb"
                if mode == "wb":
                    have = 0
                with tmp.open(mode) as f:
                    while True:
                        chunk = resp.read(1 << 20)
                        if not chunk:
                            break
                        f.write(chunk)
                        have += len(chunk)
                        if total:
                            pct = have / total * 100
                            sys.stdout.write(
                                f"\r    {human(have)}/{human(total)} ({pct:.0f}%)")
                            sys.stdout.flush()
            print()
            if dest.exists():
                dest.unlink()
            tmp.rename(dest)
            return True
        except Exception as exc:  # noqa: BLE001
            print(f"\n    [!] 第 {attempt} 次失败: {type(exc).__name__}: {str(exc)[:100]}")
            if attempt < retries:
                wait = 2 ** attempt
                print(f"    {wait}s 后重试（续传）...")
                time.sleep(wait)
    return False


def fetch_modelscope(repo: str, dest: Path, files: list[str]) -> bool:
    """ModelScope 在国内更快，优先尝试。返回是否全部成功。"""
    base = f"https://modelscope.cn/models/{repo}/resolve/master"
    ok = 0
    for fn in files:
        target = dest / fn
        if target.exists() and target.stat().st_size > 1024:
            ok += 1
            continue
        if download_file(f"{base}/{fn}", target):
            ok += 1
    return ok == len(files)


def fetch_hf(repo: str, dest: Path, files: list[str]) -> bool:
    for base in HF_MIRRORS:
        print(f"  尝试镜像 {base}")
        ok = 0
        for fn in files:
            target = dest / fn
            if target.exists() and target.stat().st_size > 1024:
                ok += 1
                continue
            if download_file(f"{base}/{repo}/resolve/main/{fn}", target):
                ok += 1
        if ok == len(files):
            return True
    return False


def verify_only() -> int:
    print("=" * 70)
    print("模型完整性检查")
    print("=" * 70)

    bad = 0
    for local, repo, files in MODEL_SPECS + DOCLING_ARTIFACTS:
        d = MODELS / local
        print(f"\n[{local}]")
        if not d.exists():
            print(f"  [X] 目录不存在: {d}")
            bad += 1
            continue
        missing = [f for f in files if not (d / f).exists()]
        size = sum(f.stat().st_size for f in d.rglob("*") if f.is_file())
        print(f"  体积 {human(size)}")
        if missing:
            print(f"  [X] 缺文件: {', '.join(missing)}")
            bad += 1
        else:
            print(f"  [OK] {len(files)} 个关键文件齐全")

    # bge-m3 的 1_Pooling 是最容易漏的，单独强调
    pooling = MODELS / "bge-m3" / "1_Pooling" / "config.json"
    print("\n" + "-" * 70)
    if pooling.exists():
        print(f"[OK] 1_Pooling/config.json 存在（易漏文件）")
    else:
        print(f"[X] 缺 {pooling}")
        print("   缺这个文件会报：Pooling.__init__() missing 'embedding_dimension'")
        print("   修复：手动下载 https://hf-mirror.com/BAAI/bge-m3/resolve/main/1_Pooling/config.json")
        bad += 1

    print("\n" + "=" * 70)
    print("全部就绪" if bad == 0 else f"{bad} 项有问题")
    return 0 if bad == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", help="只下载指定模型目录名")
    ap.add_argument("--verify", action="store_true", help="只检查不下载")
    ap.add_argument("--skip-docling", action="store_true")
    args = ap.parse_args()

    if args.verify:
        return verify_only()

    MODELS.mkdir(exist_ok=True)

    specs = MODEL_SPECS if not args.skip_docling else MODEL_SPECS
    if not args.skip_docling:
        specs = MODEL_SPECS + DOCLING_ARTIFACTS
    if args.only:
        specs = [s for s in specs if s[0] == args.only or args.only in s[1]]
        if not specs:
            print(f"[X] 没有匹配 --only {args.only} 的模型")
            return 1

    print("=" * 70)
    print("下载模型（约 4.6GB，支持断点续传）")
    print("=" * 70)

    failed = []
    for local, repo, files in specs:
        dest = MODELS / local
        print(f"\n[{local}]  <- {repo}")
        if dest.exists():
            have = sum(1 for f in files if (dest / f).exists())
            if have == len(files):
                size = sum(f.stat().st_size for f in dest.rglob("*") if f.is_file())
                print(f"  已完整（{human(size)}），跳过")
                continue

        # ModelScope 优先（国内快），失败回退 HF
        if fetch_modelscope(repo, dest, files):
            print(f"  [OK] 来自 ModelScope")
        elif fetch_hf(repo, dest, files):
            print(f"  [OK] 来自 HuggingFace")
        else:
            print(f"  [X] 下载失败")
            failed.append(local)

    print("\n" + "=" * 70)
    if failed:
        print(f"[X] {len(failed)} 个模型失败: {', '.join(failed)}")
        print("    重跑本脚本会从断点继续")
        return 1
    print("[√] 全部完成")
    return verify_only()


if __name__ == "__main__":
    raise SystemExit(main())
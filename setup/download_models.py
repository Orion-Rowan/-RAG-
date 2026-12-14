"""从 ModelScope 下载模型，支持断点续传。

跑法：python setup\\download_models.py

设计理由（踩坑记录）：
    BAAI/bge-m3 在 ModelScope 上只有单个 pytorch_model.bin（2.16GB），没有 safetensors 分片。
    modelscope 的 snapshot_download 在网络抖动时会整体重试，2GB 单文件几乎必失败。
    所以这里自己实现：HTTP Range 断点续传 + 分块写入 + 重试，中断后重跑可续。

    只下载 PyTorch 路径需要的文件，跳过 onnx（另有 2.16GB，完全用不到）。
"""

from __future__ import annotations

import json
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"

ENDPOINT = "https://modelscope.cn/api/v1/models/{repo}/repo"

TARGETS = [
    # (repo_id, 本地目录, 需要下载的文件)
    (
        "BAAI/bge-m3",
        "bge-m3",
        [
            "config.json",
            "config_sentence_transformers.json",
            "sentence_bert_config.json",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "sentencepiece.bpe.model",
            "modules.json",
            "colbert_linear.pt",
            "sparse_linear.pt",
            "pytorch_model.bin",
        ],
    ),
    (
        "BAAI/bge-reranker-v2-m3",
        "bge-reranker-v2-m3",
        [
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "special_tokens_map.json",
            "sentencepiece.bpe.model",
            "pytorch_model.bin",
        ],
    ),
]

CHUNK = 1024 * 512          # 512KB 块
MAX_RETRY = 30


def list_files(repo: str) -> set[str]:
    url = ENDPOINT.format(repo=repo) + "/files?Revision=master&Recursive=True"
    data = json.load(urllib.request.urlopen(url, timeout=30))
    return {f["Path"] for f in data.get("Data", {}).get("Files", [])}


def file_url(repo: str, path: str) -> str:
    return (
        ENDPOINT.format(repo=repo)
        + f"?Revision=master&FilePath={urllib.parse.quote(path)}"
    )


def download_file(url: str, dest: Path, expected: int | None = None) -> bool:
    """带断点续传的下载。中断后重跑会从已有字节继续。"""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")

    have = part.stat().st_size if part.exists() else 0
    if dest.exists():
        return True
    if expected and have >= expected:
        part.replace(dest)
        return True

    for attempt in range(1, MAX_RETRY + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "pip/26.2"})
            if have:
                req.add_header("Range", f"bytes={have}-")

            with urllib.request.urlopen(req, timeout=60) as resp:
                mode = "ab" if have and resp.status == 206 else "wb"
                if mode == "wb":
                    have = 0
                t0 = time.time()
                got = have
                with open(part, mode) as f:
                    while True:
                        buf = resp.read(CHUNK)
                        if not buf:
                            break
                        f.write(buf)
                        got += len(buf)
                        # 每 64MB 报一次进度
                        if got // (64 * 1024**2) != (got - len(buf)) // (64 * 1024**2):
                            el = time.time() - t0 or 1
                            speed = (got - have) / el / 1024
                            pct = (got / expected * 100) if expected else 0
                            print(
                                f"      {got/1024**2:6.0f} MB"
                                f"{f' / {expected/1024**2:.0f} MB ({pct:.0f}%)' if expected else ''}"
                                f"  {speed:6.0f} KB/s"
                            )

            size = part.stat().st_size
            if expected and size != expected:
                raise IOError(f"大小不符: {size} != {expected}")
            part.replace(dest)
            return True

        except Exception as exc:  # noqa: BLE001
            have = part.stat().st_size if part.exists() else 0
            if attempt == MAX_RETRY:
                print(f"      [FAIL] {type(exc).__name__}: {str(exc)[:120]}")
                return False
            print(f"      [retry {attempt}/{MAX_RETRY}] 已有 {have/1024**2:.0f} MB — {type(exc).__name__}")
            time.sleep(min(2 * attempt, 10))

    return False


def main() -> int:
    import urllib.parse  # noqa: F401  (file_url 使用)

    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    for repo, local_name, wanted in TARGETS:
        target = MODELS_DIR / local_name
        print(f"\n{'='*66}")
        print(f"{repo}  ->  models/{local_name}")
        print("=" * 66)

        try:
            available = list_files(repo)
        except Exception as exc:  # noqa: BLE001
            print(f"  [X] 无法获取文件列表: {exc}")
            return 1

        todo = [p for p in wanted if p in available]
        missing = [p for p in wanted if p not in available]
        if missing:
            print(f"  [i] 仓库中不存在（跳过）: {missing}")

        for path in todo:
            dest = target / path
            if dest.exists():
                print(f"  [skip] {path} ({dest.stat().st_size/1024**2:.1f} MB)")
                continue
            print(f"  [get ] {path}")
            ok = download_file(file_url(repo, path), dest)
            if not ok:
                return 1
            print(f"         -> {dest.stat().st_size/1024**2:.1f} MB")

    print(f"\n{'='*66}")
    for p in sorted(MODELS_DIR.iterdir()):
        if p.is_dir() and not p.name.startswith("."):
            size = sum(f.stat().st_size for f in p.rglob("*") if f.is_file()) / 1024**2
            weights = list(p.glob("*.bin")) + list(p.glob("*.safetensors"))
            print(f"  {p.name:<26} {size:>8.0f} MB   权重 {len(weights)} 个")
    print("\n[√] 模型下载完成")
    return 0


if __name__ == "__main__":
    import urllib.parse  # noqa: F401

    raise SystemExit(main())

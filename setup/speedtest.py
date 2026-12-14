"""测各 PyTorch 源的下载速度（下载前 3MB 测速，不保存）。"""

import time
import urllib.request

TESTS = [
    ("pytorch cu126",
     "https://download.pytorch.org/whl/cu126/torch-2.14.1%2Bcu126-cp311-cp311-win_amd64.whl"),
    ("aliyun cu124",
     "https://mirrors.aliyun.com/pytorch-wheels/cu124/torch-2.6.0%2Bcu124-cp311-cp311-win_amd64.whl"),
]

CHUNK = 1024 * 256
MAX_BYTES = 3 * 1024 * 1024


def speed(url: str, timeout: int = 12) -> float:
    req = urllib.request.Request(url, headers={"User-Agent": "pip/26.2"})
    start = time.time()
    got = 0
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            while got < MAX_BYTES:
                buf = resp.read(CHUNK)
                if not buf:
                    break
                got += len(buf)
                if time.time() - start > timeout:
                    break
    except Exception as exc:  # noqa: BLE001
        return -1.0 if got == 0 else got / (time.time() - start) / 1024
    elapsed = time.time() - start
    return got / elapsed / 1024 if elapsed > 0 else 0.0


for name, url in TESTS:
    kbps = speed(url)
    if kbps < 0:
        print("%-14s 不可达" % name)
    else:
        print("%-14s %8.1f KB/s  (约 %.0f 分钟装完 2.5GB)" % (name, kbps, 2.5 * 1024 * 1024 / kbps / 60))

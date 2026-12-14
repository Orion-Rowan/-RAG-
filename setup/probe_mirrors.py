"""探测可用的 PyTorch 下载源（含国内镜像）。用法：python setup/probe_mirrors.py"""

import re
import urllib.request

TESTS = [
    ("pytorch cu126", "https://download.pytorch.org/whl/cu126/torch/", r"torch-(2\.14\.1)%2Bcu126-cp311-cp311-win_amd64"),
    ("aliyun cu126", "https://mirrors.aliyun.com/pytorch-wheels/cu126/", r"torch-2\.14\.1[^\"#]*cp311[^\"#]*win_amd64"),
    ("aliyun cu124", "https://mirrors.aliyun.com/pytorch-wheels/cu124/", r"cp311[^\"#]*win_amd64"),
    ("tuna pypi", "https://pypi.tuna.tsinghua.edu.cn/simple/torch/", r"cp311[^\"#]*win_amd64"),
    ("ustc pypi", "https://mirrors.ustc.edu.cn/pypi/simple/torch/", r"cp311[^\"#]*win_amd64"),
]

for name, url, pat in TESTS:
    try:
        html = urllib.request.urlopen(url, timeout=20).read().decode("utf8", "ignore")
        hits = re.findall(pat, html)
        print("%-14s OK  命中 %d 条" % (name, len(hits)))
    except Exception as exc:  # noqa: BLE001
        print("%-14s ERR %s: %s" % (name, type(exc).__name__, exc))

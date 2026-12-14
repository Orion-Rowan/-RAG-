# 容器化部署 — Docker 构建实测记录

> 日期：2026-12-14
> 环境：Windows 11 Home China / Docker Desktop 4.102.0 / WSL 3.0.5（内核 6.18.58）
> 结论：镜像构建通过，`/health` 正常响应。以下所有数字均为本机实测。

---

## 1. 镜像规格

```
REPOSITORY   TAG      IMAGE ID      DISK USAGE   CONTENT SIZE
rag-kb       latest   b196eb6c1fbf      3.85GB         923MB
```

| 项目 | 值 |
|---|---|
| 基础镜像 | `python:3.11-slim`（189MB / 47.8MB） |
| 镜像体积 | **3.85GB 占用 / 923MB 压缩后** |
| Python | 3.11.18 |
| torch | **2.15.0+cpu**（`cuda.is_available() == False`） |
| transformers | 5.27.1 |
| fastapi | 0.168.0 |

### 为什么 torch 装 CPU 版

依赖层里最大的两块：

| 层 | 体积 |
|---|---|
| `pip install -r requirements.txt` | 1.47GB |
| `pip install torch --index-url .../whl/cpu` | 约 200MB |

如果让 `requirements.txt` 里的 `torch>=2.4` 走默认 PyPI，会装 CUDA 版并拖入
`nvidia-cublas` / `nvidia-cudnn-cu13` / `triton` 等约 20 个包（实测 dry-run 解析出
`nvidia-cublas-13.4.1.3`、`nvidia-cudnn-cu13-9.26.0.51`、`triton-3.9.0` 等），
镜像会多 2GB 以上。

本服务推理用的是 transformers / onnx，CPU 足够，所以先单独装 CPU 版 torch，
再装 requirements —— 此时 `torch>=2.4` 已被满足，pip 不会替换成 CUDA 版。
**已验证**：镜像内 `torch.__version__ == '2.15.0+cpu'`。

---

## 2. 安装路径（D 盘）

| 内容 | 路径 | 大小 |
|---|---|---|
| 程序主体 | `D:\Docker` | 3,298 MB |
| 镜像 / 容器数据 | `D:\DockerData\disk\docker_data.vhdx` | 10.70 GB（含构建缓存） |
| WSL 主发行版 | `D:\DockerData\main\ext4.vhdx` | 96 MB |
| ⚠ CLI 插件 | `C:\Program Files\Docker\cli-plugins` | **681 MB** |

安装命令：

```powershell
"Docker Desktop Installer.exe" install --quiet --accept-license `
    --backend=wsl-2 `
    --installation-dir=D:\Docker `
    --wsl-default-data-root=D:\DockerData `
    --always-run-service
```

### 两个踩过的坑

**① 数据目录不能放在安装目录里面。** 第一次写的是
`--wsl-default-data-root=D:\Docker\data`，安装器直接拒绝：

```
ArgumentException: The data root 'D:\Docker\data' is inside the installation
directory 'D:\Docker', which is replaced on every update.
Updating would delete all Docker data stored there.
```

这个设计是对的——安装目录在升级时会被整个替换，数据放里面必然丢。必须用平级目录。

**② `D:\` 盘根目录禁止普通用户创建目录。** Docker 的 WSL 引擎以受限身份执行
`mkdir D:\DockerData`，直接 `Access is denied`，Docker Desktop 启动即崩：

```
starting engine: engine linux/wsl failed to start:
installing main distribution: creating distribution destination dir:
mkdir D:\DockerData: Access is denied.
```

修复：用管理员预建目录并授权（`Users` / `SYSTEM` / `Administrators` 全控制）：

```powershell
New-Item -ItemType Directory -Path D:\DockerData
icacls D:\DockerData /grant "Users:(OI)(CI)F" /T
icacls D:\DockerData /grant "SYSTEM:(OI)(CI)F" /T
```

做完后 Docker Desktop **15 秒**引擎就绪。

### 681MB 无法搬到 D 盘

`--installation-dir` 已生效（注册表 `InstallLocation=D:\Docker`），但 Docker Desktop
把 CLI 插件硬编码在 `C:\Program Files\Docker\cli-plugins`（`docker-scout.exe` 200MB、
`docker-agent.exe` 132MB、`docker-buildx.exe` 67MB 等），且与
`D:\Docker\resources\cli-plugins` 是**重复的两份**。这是它的固定行为，无参数可改。

---

## 3. 网络：镜像源必须配置

本机实测（2026-12-14）：

| 目标 | 结果 |
|---|---|
| `registry-1.docker.io` / `auth.docker.io` / `hub.docker.com` | ❌ 全部超时 |
| `desktop.docker.com`（安装包 CDN） | ❌ TLS 握手失败（SNI 阻断） |
| `docker.mirrors.ustc.edu.cn` | ❌ 域名已停用（2024 年关闭） |
| `hub-mirror.c.163.com` | ❌ 域名已停用 |
| **`docker.m.daocloud.io`** | ✅ 200 |
| `pypi.org` | ❌ 超时 |
| **`pypi.tuna.tsinghua.edu.cn`** | ✅ 200 |

`~/.docker/daemon.json`：

```json
{
  "registry-mirrors": ["https://docker.m.daocloud.io"],
  "features": { "buildkit": true }
}
```

`docker info` 已确认 `RegistryConfig.Mirrors` 生效，`hello-world` 10 秒拉取成功。

**安装包不要直接 curl `desktop.docker.com`**（会 TLS 失败）。用 winget 的下载通道，
它走不同的路径，48 秒下完 577MB 且自动校验哈希：

```powershell
winget download --id Docker.DockerDesktop --download-directory D:\某可写目录
```

---

## 4. 构建过程中踩的三个 pip 问题

Dockerfile 语法检查 `docker build --check` 一直是 `no warnings found`，
但真实构建连续失败三次，**三个错误原因各不相同**：

| # | 现象 | 原因 |
|---|---|---|
| 1 | `Segmentation fault (core dumped)`，exit 139 | torch + requirements 塞在同一个 `RUN` 里，pip 解析约 150 个包的整棵依赖树时内存峰值过高 |
| 2 | `AttributeError: 'Version' object has no attribute '_dev'` | pip 24.0 → 26.3.1 升级后偶发；重试可通过 |
| 3 | `UnboundLocalError: cannot access local variable 'c'` | **pip 24.0（基础镜像自带）解析这棵树时的确定 bug** |

对照实验（都用 `python:3.11-slim`，挂载同一份 requirements.txt）：

| pip 版本 | 源 | 完整依赖解析 |
|---|---|---|
| 24.0 | 默认 | ❌ `UnboundLocalError` |
| 26.3.1 | 默认 | ⚠️ 偶发 `AttributeError`，重试后 ✅ |
| 26.3.1 | 清华 | ✅ 稳定通过 |
| — | 默认 PyPI | ❌ **哈希不匹配**（下载内容损坏） |

据此定下两条规则：

```dockerfile
ARG PIP_VERSION=26.3.1
RUN pip install --retries 10 --timeout 120 "pip==${PIP_VERSION}" && \
    pip install --retries 10 --timeout 120 torch --index-url https://download.pytorch.org/whl/cpu
RUN pip install --retries 10 --timeout 120 -r requirements.txt
```

- **pip 版本必须钉死**。不钉的话下次构建漂到别的版本，又是一个看不懂的错。
- **torch 与 requirements 必须分层**。失败可以单独重试，不用白装一次 torch。

### 还要修的一处：pip 源

原 Dockerfile 直接 `pip install`，走默认 PyPI，在国内构建必然卡死（实测超时 + 哈希损坏）。
已改为可覆盖参数：

```dockerfile
ARG PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
ARG PIP_TRUSTED_HOST=pypi.tuna.tsinghua.edu.cn
ENV PIP_INDEX_URL=${PIP_INDEX_URL} PIP_TRUSTED_HOST=${PIP_TRUSTED_HOST}
```

海外用户：`docker build --build-arg PIP_INDEX_URL=https://pypi.org/simple .`

---

## 5. 运行验证

```console
$ docker run --rm rag-kb:latest python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
2.15.0+cpu False

$ docker run --rm rag-kb:latest python -c "from app.api import app; print([r.path for r in app.routes])"
['/openapi.json', '/docs', '/docs/oauth2-redirect', '/redoc', '/health', '/ask', '/ask/stream', '/documents']

$ docker run -d -p 18000:8000 rag-kb:latest
$ curl localhost:18000/health
HTTP 200
{"ready":false,"load_seconds":0.0,
 "load_error":"FileNotFoundError: [Errno 2] No such file or directory: '/app/data/bm25.pkl'"}
```

`ready:false` 是**设计如此**：索引产物（`data/qdrant/`、`data/*.pkl`、`data/chunks.jsonl`）
被 `.dockerignore` 排除，不进镜像。

这样处理有两个理由：索引约 26MB 且完全可由语料重建；镜像里塞一份静态索引，
语料一更新就过期，反而更容易出错。

`/health` 报告 `ready:false` 并给出**具体缺失文件名**，而不是笼统的 503 或假报成功——
这是刻意的：容器编排能据此判断是「还没挂载索引」而非「服务挂了」。

### 正确用法

```bash
# 1. 构建镜像
docker build -t rag-kb:latest .

# 2. 把宿主机索引挂进去（首次需先跑一次 build_index.py）
docker run --rm -v "$PWD/data:/app/data" -v "$PWD/models:/models" rag-kb:latest

# 3. 起服务
docker run -d --name rag-kb -p 8000:8000 \
    -v "$PWD/data:/app/data" \
    -v "$PWD/models:/models" \
    --env-file .env \
    rag-kb:latest
```

模型权重（4.6GB）同样不入镜像，挂载 `models/` 或让它首次启动自动下载。

---

## 6. 已知限制

| 限制 | 影响 | 处理 |
|---|---|---|
| 索引不随镜像分发 | 容器首次启动 `ready:false` | 必须挂载 `data/`，或启动前跑 `build_index.py` |
| 模型不随镜像分发 | 首次拉取需下载 4.6GB | 挂载 `models/`，或配 `HF_ENDPOINT` 镜像 |
| 无 GPU 支持 | 推理走 CPU，比本机慢 | 本机 RTX 4060 才需要 GPU；镜像定位是可复现的验证环境，不是生产推理 |
| CLI 插件 681MB 在 C 盘 | 无法迁移 | Docker Desktop 固定行为 |
| 镜像 3.85GB | 传输慢 | 923MB 压缩后；可进一步拆多阶段构建，但依赖树本身就大 |

---

## 7. 一句话总结

Dockerfile **能构建、能运行、能自检**，镜像 3.85GB（压缩 923MB），torch 正确锁在 CPU 版。
真正的问题不在 Dockerfile 本身——语法检查从头到尾都是零警告——而在
**pip 版本漂移、国内源不通、Windows 盘根目录权限**这三个环境因素上。
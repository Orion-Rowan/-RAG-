# 企业知识库 RAG 服务
#
# 注意：这个镜像**不含模型权重**（约 4.6GB，见 .dockerignore）。
# bge-m3 + bge-reranker-v2-m3 会在首次启动时从 HuggingFace 下载。
# 若要离线部署，在构建前把 models/ 放好并去掉 .dockerignore 里的 models 行。
#
# 构建：
#   docker build -t rag-kb:latest .
# 运行（CPU）：
#   docker run --rm -p 8000:8000 --env-file .env rag-kb:latest
# 运行（GPU，需要 nvidia-container-toolkit）：
#   docker run --rm --gpus all -p 8000:8000 --env-file .env rag-kb:latest
#
# Qdrant 用本地文件模式（path=），**同一时刻只能被一个进程打开**。
# 所以 API 和 Streamlit 不能都挂同一个 data/qdrant 卷 ——
# 要么只跑 API，要么让 Streamlit 走 HTTP 调 API（推荐，见 docker-compose.yml）。

FROM python:3.11-slim

# 中文文档解析需要的中文字体（Docling 渲染表格时会用到）
RUN apt-get update && apt-get install -y --no-install-recommends \
        libgl1 libglib2.0-0 fonts-noto-cjk curl \
    && rm -rf /var/lib/apt/lists/*

# pip 源必须可配置：pypi.org 在部分网络环境下直连超时（实测国内会卡住构建）。
# 默认走清华镜像，海外用户可覆盖：
#   docker build --build-arg PIP_INDEX_URL=https://pypi.org/simple -t rag-kb .
ARG PIP_INDEX_URL=https://pypi.tuna.tsinghua.edu.cn/simple
ARG PIP_TRUSTED_HOST=pypi.tuna.tsinghua.edu.cn

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_INDEX_URL=${PIP_INDEX_URL} \
    PIP_TRUSTED_HOST=${PIP_TRUSTED_HOST} \
    HF_HOME=/models/hf \
    TRANSFORMERS_CACHE=/models/hf

WORKDIR /app

# 先装依赖，利用镜像层缓存（requirements.txt 单独 COPY，改代码不会触发重装）
COPY requirements.txt .

# pip 版本必须钉死。实测这棵依赖树（约 150 个包）对 pip 很挑：
#   pip 24.0（基础镜像自带）→ UnboundLocalError: cannot access local variable 'c'
#   pip 26.3.1              → 正常解析（偶发过一次 'Version' object has no attribute '_dev'，
#                             重试即可，故加 --retries）
# 不钉版本的话，下次构建可能又漂到别的 pip 上、又报一个看不懂的错。
ARG PIP_VERSION=26.3.1

# torch 单独一层：默认 Pytorch 源体积大（CUDA 版 2.5GB+），
# 本服务推理用 onnx/transformers，CPU 版足够，镜像能小 2GB。
# 拆成独立 RUN：torch + requirements 挤在一起时 pip 解析整棵树内存峰值过高，
# 触发过一次 Segmentation fault（exit 139）。
RUN pip install --retries 10 --timeout 120 "pip==${PIP_VERSION}" && \
    pip install --retries 10 --timeout 120 torch \
        --index-url https://download.pytorch.org/whl/cpu

RUN pip install --retries 10 --timeout 120 -r requirements.txt

COPY . .

# 索引产物不入镜像（体积大且可重建）：首次启动前跑一次
#   docker run --rm -v "$PWD/data:/app/data" rag-kb:latest \
#       python scripts/build_index.py
RUN mkdir -p data reports

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD curl -fsS http://127.0.0.1:8000/health || exit 1

CMD ["python", "-m", "uvicorn", "app.api:app", "--host", "0.0.0.0", "--port", "8000"]
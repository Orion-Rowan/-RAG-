# 企业知识库 RAG 服务 — 常用命令
#
# Windows + PowerShell 5.1
# 每个 target 都用完整 python 路径，避免 conda activate 失效的问题
#
# 用法：
#   make setup           # 建环境
#   make corpus          # 下载语料
#   make models          # 下载模型
#   make index           # 建索引（约 15 分钟）
#   make test            # 跑全部测试
#   make api             # 启动 API
#   make ui              # 启动前端
#   make eval            # 跑评测

# 默认用 PATH 里的 python；本机 Anaconda 需要绝对路径时用环境变量覆盖：
#   make index PY="C:\path\to\envs\ragkb\python.exe"
# 不写死绝对路径，别人拉下来 make setup 就能直接用。
PY      ?= python
PIP     := $(PY) -m pip
ENV_NAME := ragkb

.PHONY: help setup corpus models index dense test api ui eval eval-dry verify clean

help:
	@echo "企业知识库 RAG 服务"
	@echo ""
	@echo "  make setup     建 conda 环境并装依赖"
	@echo "  make corpus    下载 6 份语料（年报 + 论文 + 手册）"
	@echo "  make models    下载 bge-m3 / bge-reranker / Docling 模型"
	@echo "  make index     全量建索引（Docling 解析约 15 分钟）"
	@echo "  make dense     只重建向量索引（复用 chunks.jsonl，约 90 秒）"
	@echo "  make test      跑单元测试 + 环境检查 + 各模块自测"
	@echo "  make verify    端到端测试（MockLLM，不花钱）"
	@echo "  make api       启动 FastAPI 服务（:8000）"
	@echo "  make ui        启动 Streamlit 前端（:8501）"
	@echo "  make eval-dry  只跑检索评测（不调 LLM，免费）"
	@echo "  make eval      跑全部 6 组消融（会花钱，约 6 元）"
	@echo "  make clean     清理索引产物（保留语料与模型）"

# ---------------- 环境 ----------------
setup:
	conda create -n $(ENV_NAME) python=3.11 -y
	$(PIP) install torch --index-url https://download.pytorch.org/whl/cu126
	$(PIP) install -r requirements.txt
	@echo ""
	@echo "完成。注意：pip 偶发 IncompleteRead，失败就单个包重试："
	@echo "  $(PIP) install <包名> --retries 10 --timeout 90"

# ---------------- 语料 ----------------
corpus:
	$(PY) scripts\fetch_corpus.py
	$(PY) scripts\fetch_spec.py
	@echo "语料完成，检查 corpus\manifest.csv"

# ---------------- 模型 ----------------
models:
	$(PY) scripts\download_models.py
	@echo "模型完成，检查 models\ 目录（bge-m3 约 2.1GB）"

# ---------------- 索引 ----------------
index:
	$(PY) scripts\build_index.py --max-pages 60

dense:
	$(PY) scripts\build_dense_only.py --batch-size 16

# ---------------- 测试 ----------------
test:
	@echo "=== 单元测试 ==="
	$(PY) tests\test_core.py
	@echo ""
	@echo "=== 环境检查 ==="
	$(PY) setup\verify_all.py
	@echo ""
	@echo "=== 各模块自测 ==="
	$(PY) generation\refusal.py
	$(PY) security\guard.py
	$(PY) generation\citation.py
	$(PY) eval\generation_metrics.py

verify:
	$(PY) scripts\test_e2e.py --mock

# ---------------- 服务 ----------------
api:
	$(PY) -m uvicorn app.api:app --host 0.0.0.0 --port 8000 --reload

ui:
	$(PY) -m streamlit run app\streamlit_app.py --server.port 8501

# ---------------- 评测 ----------------
eval-dry:
	$(PY) -m eval.run_eval --gold eval\eval_set_seed.csv --config retrieval_probe
	$(PY) scripts\show_misses.py eval\runs\retrieval_probe.jsonl

eval:
	$(PY) -m eval.run_eval --gold eval\eval_set.csv --all-configs

# ---------------- 清理 ----------------
clean:
	@echo "将删除 data\qdrant、data\*.pkl、data\chunks.jsonl"
	@echo "语料与模型保留。确认后取消注释执行："
	@echo "  Remove-Item data\qdrant -Recurse -Force"
	@echo "  Remove-Item data\bm25.pkl, data\chunks.jsonl -Force"
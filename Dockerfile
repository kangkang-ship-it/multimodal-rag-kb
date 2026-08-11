# ============================================================
# 多模态 RAG 知识库问答系统 — Dockerfile
# ============================================================

FROM python:3.12-slim

LABEL org.opencontainers.image.title="multimodal-rag-kb"
LABEL org.opencontainers.image.description="多模态 RAG 知识库问答系统"

# 系统依赖
RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# 工作目录
WORKDIR /app

# 先安装依赖（利用 Docker 缓存层）
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    # Windows 包在 Linux 上不需要
    && pip uninstall -y uvloop 2>/dev/null || true

# 复制源码
COPY config/ ./config/
COPY core/    ./core/
COPY api/     ./api/
COPY ui/      ./ui/
COPY eval.py  .
COPY tests/   ./tests/

# 创建存储目录
RUN mkdir -p storage/chroma_data storage/bm25_index storage/uploaded_docs storage/logs

EXPOSE 8000 8501

# 默认启动后端（通过 docker-compose 覆盖启动前端）
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]

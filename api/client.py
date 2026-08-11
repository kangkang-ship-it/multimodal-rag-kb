"""
Streamlit 调用 FastAPI 后端的 HTTP 客户端。

切换模式：在 .env 中设置 RAG_API_MODE=api（默认）或 direct。
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

import requests
from loguru import logger

from config.settings import settings


class APIClient:
    """FastAPI 后端的 HTTP 客户端，接口与 RAGPipeline 对齐。"""

    def __init__(self, base_url: str = "http://127.0.0.1:8000"):
        self.base_url = base_url.rstrip("/")

    # ── 系统 ──────────────────────────────────────────────

    def health(self) -> dict:
        try:
            r = requests.get(f"{self.base_url}/api/v1/health", timeout=5)
            return r.json()
        except Exception as e:
            return {"status": "error", "message": str(e)}

    # ── 知识库 ────────────────────────────────────────────

    def list_knowledge_bases(self) -> list[dict]:
        try:
            r = requests.get(f"{self.base_url}/api/v1/knowledge-bases", timeout=5)
            return r.json()
        except Exception:
            return [{"name": "default", "vector_count": 0, "bm25_count": 0}]

    def get_kb_stats(self, kb_name: str) -> dict:
        try:
            r = requests.get(f"{self.base_url}/api/v1/knowledge-bases/{kb_name}", timeout=5)
            return r.json()
        except Exception:
            return {"vector_count": 0, "bm25_count": 0}

    # ── 文档上传 ──────────────────────────────────────────

    def index_file(self, file_path: str, kb_name: str) -> dict:
        t0 = time.time()
        fname = os.path.basename(file_path)
        try:
            with open(file_path, "rb") as f:
                r = requests.post(
                    f"{self.base_url}/api/v1/knowledge-bases/{kb_name}/upload",
                    files={"file": (fname, f, "application/octet-stream")},
                    timeout=120,
                )
            data = r.json()
            data.setdefault("timing", {})
            data["timing"]["total_ms"] = (time.time() - t0) * 1000
            return data
        except Exception as e:
            return {"status": "error", "message": str(e), "filename": fname, "chunks": 0, "timing": {}}

    # ── 聊天 ──────────────────────────────────────────────

    def query(
        self,
        question: str,
        kb_names: list[str] | None = None,
        session_id: str = "",
        provider: str = "deepseek",
        top_k: int = 5,
        enable_rewrite: bool = True,
        enable_rerank: bool = True,
        enable_web_search: bool = False,
    ) -> dict:
        try:
            r = requests.post(
                f"{self.base_url}/api/v1/chat",
                json={
                    "question": question,
                    "kb_names": kb_names or ["default"],
                    "session_id": session_id,
                    "provider": provider,
                    "top_k": top_k,
                    "enable_rewrite": enable_rewrite,
                    "enable_rerank": enable_rerank,
                    "enable_web_search": enable_web_search,
                },
                timeout=600,
            )
            return r.json()
        except Exception as e:
            return {"answer": f"后端不可用: {e}", "sources": [], "timing": {}}

    # ── 搜索 ──────────────────────────────────────────────

    def search(
        self,
        query: str,
        kb_names: list[str] | None = None,
        top_k: int = 10,
        enable_rerank: bool = True,
    ) -> dict:
        try:
            r = requests.post(
                f"{self.base_url}/api/v1/search",
                json={
                    "query": query,
                    "kb_names": kb_names or ["default"],
                    "top_k": top_k,
                    "enable_rerank": enable_rerank,
                },
                timeout=300,
            )
            return r.json()
        except Exception as e:
            return {"query": query, "results": [], "total": 0, "timing": {}}

    # ── 缓存（只有 direct 模式支持） ─────────────────────

    def get_embedding_cache_stats(self) -> dict:
        return {"total_entries": 0}

    def clear_embedding_cache(self) -> None:
        pass


# ================================================================
# 模式检测
# ================================================================

def get_pipeline():
    """
    根据配置返回 RAGPipeline（direct 模式）或 APIClient（api 模式）。
    可通过环境变量 RAG_API_MODE 控制，默认 api。
    """
    from config.settings import settings

    mode = os.getenv("RAG_API_MODE", "api").lower()

    if mode == "direct":
        settings.ensure_dirs()
        from core.pipeline import RAGPipeline
        logger.info("RAG 模式: direct（直接调用管线）")
        return RAGPipeline()

    # API 模式：尝试连接后端
    client = APIClient(f"http://{settings.api_host}:{settings.api_port}")
    st = client.health()
    if st.get("status") == "ok":
        logger.info(f"RAG 模式: api（{settings.api_host}:{settings.api_port}）")
        return client

    # 后端不可用，降级到 direct
    logger.warning("后端 API 不可用，降级为 direct 模式")
    settings.ensure_dirs()
    from core.pipeline import RAGPipeline
    return RAGPipeline()

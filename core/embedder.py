"""
Embedding 向量化模块 — 支持云端 API (DashScope/Zhipu) 和本地模型 (BGE)。
内置 Embedding 缓存，通过内容哈希避免重复向量化，大幅加速增量索引。
"""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from langchain_core.embeddings import Embeddings
from loguru import logger

from config.settings import settings
from sentence_transformers import SentenceTransformer


# ================================================================
# Embedding 缓存 — 基于 SQLite，按内容哈希去重
# ================================================================

class EmbeddingCache:
    """基于 SQLite 的 Embedding 缓存。

    以文本内容的 SHA-256 哈希为 key，缓存向量结果。
    增量索引时，未变动的 chunk 直接命中缓存，无需重复调用 API。
    """

    def __init__(self, cache_path: str | None = None):
        self.cache_path = cache_path or str(
            Path(settings.chroma_persist_dir) / "embedding_cache.db"
        )
        self._init_db()

    def _init_db(self):
        os.makedirs(os.path.dirname(self.cache_path), exist_ok=True)
        self._conn = sqlite3.connect(self.cache_path, check_same_thread=False)
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS cache ("
            "  text_hash TEXT PRIMARY KEY,"
            "  embedding_json TEXT NOT NULL,"
            "  model_name TEXT NOT NULL,"
            "  created_at REAL NOT NULL"
            ")"
        )
        self._conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_model ON cache(model_name)"
        )
        self._conn.commit()

    def _hash(self, text: str) -> str:
        return hashlib.sha256(text.encode("utf-8")).hexdigest()

    def get(self, text: str, model_name: str) -> list[float] | None:
        h = self._hash(text)
        row = self._conn.execute(
            "SELECT embedding_json FROM cache WHERE text_hash = ? AND model_name = ?",
            (h, model_name),
        ).fetchone()
        if row:
            return json.loads(row[0])
        return None

    def put(self, text: str, model_name: str, embedding: list[float]):
        h = self._hash(text)
        self._conn.execute(
            "INSERT OR REPLACE INTO cache VALUES (?, ?, ?, ?)",
            (h, json.dumps(embedding), model_name, time.time()),
        )
        self._conn.commit()

    def put_batch(self, texts: list[str], model_name: str, embeddings: list[list[float]]):
        data = [
            (self._hash(t), json.dumps(e), model_name, time.time())
            for t, e in zip(texts, embeddings)
        ]
        self._conn.executemany(
            "INSERT OR REPLACE INTO cache VALUES (?, ?, ?, ?)", data
        )
        self._conn.commit()

    def stats(self) -> dict[str, Any]:
        count = self._conn.execute("SELECT COUNT(*) FROM cache").fetchone()[0]
        return {"total_entries": count, "cache_path": self.cache_path}

    def clear(self):
        self._conn.execute("DELETE FROM cache")
        self._conn.commit()
        logger.info("Embedding 缓存已清空")

    def close(self):
        self._conn.close()


# ================================================================
# Embedder 基类
# ================================================================

class BaseEmbedder(ABC):
    """Embedding 抽象基类，实现 LangChain Embeddings 接口。"""

    model_name: str = ""

    @abstractmethod
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        ...

    @abstractmethod
    def embed_query(self, text: str) -> list[float]:
        ...

    @property
    @abstractmethod
    def dimension(self) -> int:
        ...


# ================================================================
# DashScope Embedder — 阿里百炼 text-embedding-v3 (OpenAI 兼容)
# ================================================================

class DashScopeEmbedder(BaseEmbedder):
    """阿里百炼 Embedding，使用 OpenAI 兼容接口。

    API: https://dashscope.aliyuncs.com/compatible-mode/v1/embeddings
    模型: text-embedding-v3 (1024维)
    """

    model_name: str = "text-embedding-v3"

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
        batch_size: int = 25,
        max_retries: int = 3,
        cache: EmbeddingCache | None = None,
    ):
        from openai import OpenAI

        self.model_name = model or settings.embedding_model
        self.batch_size = batch_size
        self.max_retries = max_retries

        self._client = OpenAI(
            api_key=api_key or settings.dashscope_api_key,
            base_url=base_url or settings.dashscope_base_url,
        )
        self._cache = cache or EmbeddingCache()
        self._dimension: int | None = None

    @property
    def dimension(self) -> int:
        if self._dimension is None:
            # 探测一次获取维度
            result = self._embed_batch(["test"])
            self._dimension = len(result[0])
        return self._dimension

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._embed_with_cache(texts)

    def embed_query(self, text: str) -> list[float]:
        # 查询文本也走缓存
        results = self._embed_with_cache([text])
        return results[0]

    def _embed_with_cache(self, texts: list[str]) -> list[list[float]]:
        """批量 Embedding，带缓存和重试。"""
        embeddings: list[list[float] | None] = [None] * len(texts)
        uncached_indices: list[int] = []
        uncached_texts: list[str] = []

        # 1. 查询缓存
        for i, text in enumerate(texts):
            cached = self._cache.get(text, self.model_name)
            if cached is not None:
                embeddings[i] = cached
            else:
                uncached_indices.append(i)
                uncached_texts.append(text)

        cache_hits = len(texts) - len(uncached_texts)
        if cache_hits > 0:
            logger.debug(f"Embedding 缓存命中: {cache_hits}/{len(texts)}")

        # 2. 批量调用 API
        if uncached_texts:
            for batch_start in range(0, len(uncached_texts), self.batch_size):
                batch = uncached_texts[batch_start : batch_start + self.batch_size]
                batch_embeddings = self._embed_batch(batch)
                for j, emb in enumerate(batch_embeddings):
                    idx = uncached_indices[batch_start + j]
                    embeddings[idx] = emb
                # 写入缓存
                self._cache.put_batch(batch, self.model_name, batch_embeddings)

        return [e for e in embeddings if e is not None]  # type: ignore

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        """调用 API 并带重试逻辑。"""
        import openai

        for attempt in range(self.max_retries):
            try:
                response = self._client.embeddings.create(
                    model=self.model_name,
                    input=texts,
                )
                # 按 index 排序以确保顺序
                sorted_data = sorted(response.data, key=lambda x: x.index)
                return [d.embedding for d in sorted_data]
            except openai.RateLimitError as e:
                wait = 2 ** attempt
                logger.warning(f"Embedding API 限流，等待 {wait}s 后重试 (attempt {attempt+1}/{self.max_retries})")
                if attempt < self.max_retries - 1:
                    time.sleep(wait)
                else:
                    raise RuntimeError(f"Embedding API 达到最大重试次数: {e}")
            except Exception as e:
                if attempt < self.max_retries - 1:
                    logger.warning(f"Embedding API 错误: {e}，重试中 ({attempt+1}/{self.max_retries})")
                    time.sleep(1)
                else:
                    raise


# ================================================================
# 本地 Embedder — sentence-transformers (BGE 系列)
# ================================================================

class LocalEmbedder(BaseEmbedder):
    """本地 Embedding 模型，使用 sentence-transformers。

    默认: BAAI/bge-small-zh-v1.5 (512维，CPU友好)
    可选: BAAI/bge-large-zh-v1.5 (1024维，精度更高)
    """

    model_name: str = "BAAI/bge-small-zh-v1.5"

    def __init__(
        self,
        model_name: str | None = None,
        device: str = "cpu",
        batch_size: int = 32,
        cache: EmbeddingCache | None = None,
    ):

        self.model_name = model_name or settings.local_embedding_model
        self.batch_size = batch_size

        # 设置 HuggingFace 下载超时，避免网络不可达时无限挂起
        if "HF_HUB_DOWNLOAD_TIMEOUT" not in os.environ:
            os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "15"  # 15 秒超时

        try:
            self._model = SentenceTransformer(self.model_name, device=device)
        except (OSError, RuntimeError) as e:
            raise RuntimeError(
                f"无法加载本地 Embedding 模型 '{self.model_name}'。\n"
                f"可能原因：\n"
                f"  1. 网络不可达 HuggingFace（请检查网络/VPN）\n"
                f"  2. 首次使用需下载模型（~400MB，请确保网络通畅）\n"
                f"  3. 可设置 HF_ENDPOINT=https://hf-mirror.com 使用镜像\n"
                f"原始错误: {e}"
            ) from e

        self._dimension = self._model.get_sentence_embedding_dimension()
        self._cache = cache or EmbeddingCache()

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return self._embed_with_cache(texts)

    def embed_query(self, text: str) -> list[float]:
        results = self._embed_with_cache([text])
        return results[0]

    def _embed_with_cache(self, texts: list[str]) -> list[list[float]]:
        embeddings: list[list[float] | None] = [None] * len(texts)
        uncached_texts: list[str] = []
        uncached_indices: list[int] = []

        for i, text in enumerate(texts):
            cached = self._cache.get(text, self.model_name)
            if cached is not None:
                embeddings[i] = cached
            else:
                uncached_indices.append(i)
                uncached_texts.append(text)

        if uncached_texts:
            batch_embeddings = self._model.encode(
                uncached_texts,
                batch_size=self.batch_size,
                show_progress_bar=False,
                normalize_embeddings=True,
            ).tolist()
            for j, emb in enumerate(batch_embeddings):
                idx = uncached_indices[j]
                embeddings[idx] = emb
            self._cache.put_batch(uncached_texts, self.model_name, batch_embeddings)

        return [e for e in embeddings if e is not None]  # type: ignore


# ================================================================
# Embedder 工厂 — 按配置自动选择
# ================================================================

class EmbedderFactory:
    """Embedding 工厂，根据配置自动创建合适的 Embedder。"""

    _instance: BaseEmbedder | None = None
    _cache: EmbeddingCache | None = None

    @classmethod
    def get_cache(cls) -> EmbeddingCache:
        if cls._cache is None:
            cls._cache = EmbeddingCache()
        return cls._cache

    @classmethod
    def create(cls, provider: str | None = None, use_cache: bool = True) -> BaseEmbedder:
        """创建 Embedder 实例。

        Args:
            provider: "dashscope", "zhipu", "local"。默认使用 settings 中的配置。
            use_cache: 是否启用 Embedding 缓存。

        Returns:
            BaseEmbedder 实例。
        """
        provider = provider or settings.embedding_provider
        cache = cls.get_cache() if use_cache else None

        if provider == "dashscope":
            if not settings.dashscope_api_key:
                logger.warning("DashScope API Key 未配置，回退到本地 Embedding")
                return LocalEmbedder(cache=cache)
            return DashScopeEmbedder(cache=cache)

        elif provider == "zhipu":
            logger.warning("智谱 Embedding 暂未实现，回退到本地 Embedding")
            return LocalEmbedder(cache=cache)

        elif provider == "local":
            return LocalEmbedder(cache=cache)

        else:
            logger.warning(f"未知 Embedding 提供商: {provider}，使用本地 Embedding")
            return LocalEmbedder(cache=cache)

    @classmethod
    def get_default(cls) -> BaseEmbedder:
        """获取默认 Embedder（单例模式）。"""
        if cls._instance is None:
            cls._instance = cls.create()
        return cls._instance

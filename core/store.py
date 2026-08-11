"""
向量存储与索引 — ChromaDB (稠密向量) + BM25 (稀疏检索) 双索引。
支持元数据过滤、按知识库隔离、增量更新（基于文件哈希去重）。
"""

from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import Any

import chromadb
from chromadb.config import Settings as ChromaSettings
from langchain_core.documents import Document
from loguru import logger

from config.settings import settings


# ================================================================
# ChromaDB 向量存储
# ================================================================

class ChromaStore:
    """ChromaDB 向量存储封装。

    管理多个 collection（按知识库名称隔离），支持增删查和元数据过滤。
    """

    def __init__(self, persist_dir: str | None = None):
        self.persist_dir = persist_dir or settings.chroma_persist_dir
        os.makedirs(self.persist_dir, exist_ok=True)

        self._client = chromadb.PersistentClient(
            path=self.persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )

    # ---- Collection 管理 ----

    def _get_collection(self, kb_name: str):
        """获取或创建 chromadb collection（原生 client，无隐式 embedding）。"""
        collection_name = self._sanitize_collection_name(kb_name)
        try:
            return self._client.get_collection(collection_name)
        except Exception:
            return self._client.create_collection(
                name=collection_name,
                metadata={"hnsw:space": "cosine"},
            )

    def list_collections(self) -> list[str]:
        """列出所有知识库名称。"""
        return [c.name for c in self._client.list_collections()]

    def delete_collection(self, kb_name: str) -> bool:
        """删除知识库对应的 collection。"""
        collection_name = self._sanitize_collection_name(kb_name)
        try:
            self._client.delete_collection(collection_name)
            logger.info(f"已删除 collection: {collection_name}")
            return True
        except Exception as e:
            logger.error(f"删除 collection 失败: {e}")
            return False

    # ---- 文档操作 ----

    def add_documents(
        self,
        kb_name: str,
        documents: list[Document],
        embeddings: list[list[float]],
    ) -> list[str]:
        """批量添加文档和向量（直接使用 chromadb 原生 API）。"""
        if not documents:
            return []

        collection = self._get_collection(kb_name)
        ids = [doc.metadata.get("chunk_id", f"doc_{i}") for i, doc in enumerate(documents)]

        # 幂等更新：先删后加
        try:
            existing = collection.get(ids=ids)
            if existing["ids"]:
                collection.delete(ids=existing["ids"])
        except Exception:
            pass

        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=[doc.page_content for doc in documents],
            metadatas=[doc.metadata for doc in documents],
        )
        logger.debug(f"ChromaDB 添加 {len(documents)} 条记录到 '{kb_name}'")
        return ids

    def search(
        self,
        kb_name: str,
        query_embedding: list[float],
        k: int = 20,
        filter_metadata: dict[str, Any] | None = None,
    ) -> list[tuple[Document, float]]:
        """向量相似度搜索（直接使用 chromadb 原生 API）。"""
        collection = self._get_collection(kb_name)
        where = self._build_filter(filter_metadata) if filter_metadata else None

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        docs: list[tuple[Document, float]] = []
        if results["ids"] and results["ids"][0]:
            for i, doc_id in enumerate(results["ids"][0]):
                doc = Document(
                    page_content=results["documents"][0][i],
                    metadata=results["metadatas"][0][i],
                )
                distance = results["distances"][0][i]
                # 将余弦距离转为相似度分数 (1 - distance)
                score = 1.0 - distance
                docs.append((doc, score))
        return docs

    def search_multi_kb(
        self,
        kb_names: list[str],
        query_embedding: list[float],
        k: int = 20,
    ) -> list[tuple[Document, float]]:
        """跨多个知识库搜索。"""
        all_results: list[tuple[Document, float]] = []
        per_kb = max(k // len(kb_names), 5) if kb_names else k
        for kb_name in kb_names:
            results = self.search(kb_name, query_embedding, k=per_kb)
            all_results.extend(results)
        # 按分数排序
        all_results.sort(key=lambda x: x[1], reverse=True)
        return all_results[:k]

    def delete_by_source(self, kb_name: str, source: str) -> int:
        """按源文件删除所有相关 chunks。"""
        collection = self._get_collection(kb_name)
        results = collection.get(where={"source": source})
        if results["ids"]:
            collection.delete(ids=results["ids"])
            logger.info(f"已删除 '{source}' 的 {len(results['ids'])} 个 chunks")
            return len(results["ids"])
        return 0

    def count(self, kb_name: str) -> int:
        """返回知识库中的文档数量。"""
        try:
            collection = self._get_collection(kb_name)
            return collection.count()
        except Exception:
            return 0

    # ---- 辅助方法 ----

    @staticmethod
    def _sanitize_collection_name(name: str) -> str:
        """ChromaDB collection 名只允许字母数字和连字符。"""
        import re
        sanitized = re.sub(r"[^a-zA-Z0-9_-]", "_", name)
        return sanitized[:63]  # ChromaDB 名称长度限制

    @staticmethod
    def _build_filter(metadata: dict[str, Any]) -> dict[str, Any]:
        """构建 ChromaDB 元数据过滤条件。"""
        if not metadata:
            return None
        if len(metadata) == 1:
            key, value = next(iter(metadata.items()))
            return {key: value}
        return {"$and": [{k: v} for k, v in metadata.items()]}


# ================================================================
# BM25 稀疏索引
# ================================================================

class BM25Index:
    """BM25 稀疏检索索引 — 基于 rank_bm25 + jieba 分词。

    适用于中文关键词精确匹配。在个人规模（<100K 文档）下表现良好。
    支持 pickle 持久化和增量更新。
    """

    def __init__(self, index_dir: str | None = None):
        self.index_dir = index_dir or settings.bm25_index_dir
        os.makedirs(self.index_dir, exist_ok=True)
        self._indices: dict[str, dict[str, Any]] = {}  # kb_name → {tokenized, documents, bm25}

    # ---- 索引构建 ----

    def index(self, kb_name: str, documents: list[Document]) -> None:
        """为知识库构建 BM25 索引。"""
        from rank_bm25 import BM25Okapi

        tokenized = [self._tokenize(doc.page_content) for doc in documents]
        if not tokenized:
            logger.warning(f"知识库 '{kb_name}' 无有效文档，跳过 BM25 索引")
            return

        bm25 = BM25Okapi(tokenized)
        self._indices[kb_name] = {
            "tokenized": tokenized,
            "documents": documents,
            "bm25": bm25,
        }
        self._save(kb_name)
        logger.info(f"BM25 索引构建完成: '{kb_name}' ({len(documents)} 文档)")

    def update_document(self, kb_name: str, document: Document) -> None:
        """增量添加单个文档到索引。"""
        self.add_documents(kb_name, [document])

    def add_documents(self, kb_name: str, documents: list[Document]) -> None:
        """批量添加文档到索引（仅重建一次 BM25Okapi）。"""
        if not documents:
            return
        if kb_name not in self._indices:
            self._load(kb_name)

        if kb_name in self._indices:
            idx_data = self._indices[kb_name]
            idx_data["tokenized"].extend(
                self._tokenize(doc.page_content) for doc in documents
            )
            idx_data["documents"].extend(documents)
            from rank_bm25 import BM25Okapi
            idx_data["bm25"] = BM25Okapi(idx_data["tokenized"])
        else:
            self.index(kb_name, documents)
        self._save(kb_name)

    def remove_by_source(self, kb_name: str, source: str) -> int:
        """按源文件从 BM25 索引中移除文档。"""
        if kb_name not in self._indices:
            self._load(kb_name)
        if kb_name not in self._indices:
            return 0

        idx_data = self._indices[kb_name]
        keep_indices = [
            i for i, doc in enumerate(idx_data["documents"])
            if doc.metadata.get("source") != source
        ]
        removed = len(idx_data["documents"]) - len(keep_indices)
        if removed > 0:
            idx_data["tokenized"] = [idx_data["tokenized"][i] for i in keep_indices]
            idx_data["documents"] = [idx_data["documents"][i] for i in keep_indices]
            from rank_bm25 import BM25Okapi
            idx_data["bm25"] = BM25Okapi(idx_data["tokenized"])
            self._save(kb_name)
        return removed

    # ---- 检索 ----

    def search(self, kb_name: str, query: str, k: int = 20) -> list[tuple[Document, float]]:
        """BM25 搜索，返回 (文档, 分数) 列表。"""
        if kb_name not in self._indices:
            self._load(kb_name)
        if kb_name not in self._indices:
            return []

        idx_data = self._indices[kb_name]
        bm25 = idx_data["bm25"]
        tokenized_query = self._tokenize(query)

        scores = bm25.get_scores(tokenized_query)
        # 按分数排序取 top-k
        indexed_scores = list(enumerate(scores))
        indexed_scores.sort(key=lambda x: x[1], reverse=True)
        top_k = indexed_scores[:k]

        results: list[tuple[Document, float]] = []
        for idx, score in top_k:
            if score > 0:
                results.append((idx_data["documents"][idx], float(score)))
        return results

    def search_multi_kb(
        self, kb_names: list[str], query: str, k: int = 20
    ) -> list[tuple[Document, float]]:
        """跨多个知识库的 BM25 搜索。"""
        all_results: list[tuple[Document, float]] = []
        per_kb = max(k // len(kb_names), 5) if kb_names else k
        for kb_name in kb_names:
            results = self.search(kb_name, query, k=per_kb)
            all_results.extend(results)
        all_results.sort(key=lambda x: x[1], reverse=True)
        return all_results[:k]

    def count(self, kb_name: str) -> int:
        """返回知识库中的文档数量。"""
        if kb_name not in self._indices:
            self._load(kb_name)
        if kb_name not in self._indices:
            return 0
        return len(self._indices[kb_name]["documents"])

    # ---- 持久化 ----

    def _save(self, kb_name: str) -> None:
        """保存 BM25 索引到磁盘。"""
        if kb_name not in self._indices:
            return
        path = Path(self.index_dir) / f"{kb_name}.bm25.pkl"
        save_data = {
            "tokenized": self._indices[kb_name]["tokenized"],
            "documents": self._indices[kb_name]["documents"],
        }
        with open(path, "wb") as f:
            pickle.dump(save_data, f)

    def _load(self, kb_name: str) -> bool:
        """从磁盘加载 BM25 索引。"""
        path = Path(self.index_dir) / f"{kb_name}.bm25.pkl"
        if not path.exists():
            return False
        try:
            with open(path, "rb") as f:
                data = pickle.load(f)
            from rank_bm25 import BM25Okapi
            self._indices[kb_name] = {
                "tokenized": data["tokenized"],
                "documents": data["documents"],
                "bm25": BM25Okapi(data["tokenized"]),
            }
            logger.debug(f"BM25 索引加载: '{kb_name}' ({len(data['documents'])} 文档)")
            return True
        except Exception as e:
            logger.warning(f"BM25 索引加载失败 '{kb_name}': {e}")
            return False

    def delete_index(self, kb_name: str) -> None:
        """删除知识库的 BM25 索引。"""
        self._indices.pop(kb_name, None)
        path = Path(self.index_dir) / f"{kb_name}.bm25.pkl"
        if path.exists():
            path.unlink()

    # ---- 分词 ----

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """中文分词 (jieba) + 空格分词 (英文)。"""
        import jieba
        # jieba 分词
        words = jieba.lcut(text)
        # 过滤纯空格和过短的词
        return [w.strip() for w in words if w.strip() and len(w.strip()) > 1]


# ================================================================
# 统一存储接口 — 协调 ChromaDB + BM25
# ================================================================

class KnowledgeBaseStore:
    """统一的知识库存储接口。

    协调 ChromaDB (稠密向量) 和 BM25 (稀疏检索) 双索引，
    提供 CRUD、增量更新、跨知识库操作等统一入口。
    """

    def __init__(
        self,
        vector_store: ChromaStore | None = None,
        bm25_index: BM25Index | None = None,
    ):
        self.vector = vector_store or ChromaStore()
        self.bm25 = bm25_index or BM25Index()

    # ---- 写入 ----

    def add_documents(
        self,
        kb_name: str,
        documents: list[Document],
        embeddings: list[list[float]],
    ) -> int:
        """添加文档到双索引（批量操作，BM25 仅重建一次）。"""
        if not documents:
            return 0
        # 向量索引
        self.vector.add_documents(kb_name, documents, embeddings)
        # BM25 索引（批量添加，一次重建）
        self.bm25.add_documents(kb_name, documents)
        logger.info(f"已入库: {len(documents)} chunks → '{kb_name}'")
        return len(documents)

    def delete_source(self, kb_name: str, source: str) -> int:
        """按源文件删除（双索引同步）。"""
        vector_removed = self.vector.delete_by_source(kb_name, source)
        bm25_removed = self.bm25.remove_by_source(kb_name, source)
        logger.info(f"已删除 '{source}': 向量={vector_removed}, BM25={bm25_removed}")
        return max(vector_removed, bm25_removed)

    def delete_kb(self, kb_name: str) -> bool:
        """删除整个知识库。"""
        ok_vector = self.vector.delete_collection(kb_name)
        self.bm25.delete_index(kb_name)
        return ok_vector

    # ---- 查询 ----

    def search_vector(
        self,
        kb_names: list[str],
        query_embedding: list[float],
        k: int = 20,
    ) -> list[tuple[Document, float]]:
        """纯向量搜索。"""
        return self.vector.search_multi_kb(kb_names, query_embedding, k=k)

    def search_bm25(
        self,
        kb_names: list[str],
        query: str,
        k: int = 20,
    ) -> list[tuple[Document, float]]:
        """纯 BM25 搜索。"""
        return self.bm25.search_multi_kb(kb_names, query, k=k)

    # ---- 信息 ----

    def list_knowledge_bases(self) -> list[dict[str, Any]]:
        """列出所有知识库及其统计信息。"""
        kbs = []
        for col_name in self.vector.list_collections():
            kbs.append({
                "name": col_name,
                "vector_count": self.vector.count(col_name),
                "bm25_count": self.bm25.count(col_name),
            })
        return kbs

    def get_kb_stats(self, kb_name: str) -> dict[str, Any]:
        """获取知识库统计信息。"""
        return {
            "name": kb_name,
            "vector_count": self.vector.count(kb_name),
            "bm25_count": self.bm25.count(kb_name),
        }

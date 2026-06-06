"""
端到端 RAG 管线 — 连接离线索引和在线检索的全部环节。

离线索引: 文档加载 → 分块 → Embedding → 双索引写入
在线问答: 查询重写 → 混合检索 → 重排序 → 上下文生成
"""

from __future__ import annotations

import os
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Iterator

from langchain_core.documents import Document
from loguru import logger

from config.settings import settings


class RAGPipeline:
    """端到端 RAG 管线 — 整个系统的核心编排器。

    用法:
        pipeline = RAGPipeline()
        # 离线: 索引文档
        pipeline.index_file("/path/to/doc.pdf", kb_name="my_kb")
        # 在线: 问答
        result = pipeline.query("什么是RAG?", kb_names=["my_kb"])
    """

    def __init__(self):
        # 延迟导入避免循环依赖
        from .loader import LoaderRegistry
        from .chunker import ChunkingPipeline
        from .embedder import EmbedderFactory
        from .store import KnowledgeBaseStore
        from .retriever import RetrievalPipeline
        from .generator import RAGGenerator
        from .memory import ConversationMemory

        self.loader_registry = LoaderRegistry
        self.chunker = ChunkingPipeline()
        self.embedder = EmbedderFactory.get_default()
        self.store = KnowledgeBaseStore()
        self.memory = ConversationMemory(
            persist_dir=str(Path(settings.chroma_persist_dir) / "sessions")
        )

        # 延迟构建（需要 LLM）
        self._retrieval_pipeline: RetrievalPipeline | None = None
        self._generator: RAGGenerator | None = None

    @property
    def retrieval_pipeline(self):
        if self._retrieval_pipeline is None:
            from .retriever import RetrievalPipeline, QueryRewriter, HybridRetriever, ReRanker
            from .generator import GeneratorFactory

            llm = GeneratorFactory.create_default()
            self._retrieval_pipeline = RetrievalPipeline(
                rewriter=QueryRewriter(llm=llm),
                retriever=HybridRetriever(
                    vector_store=self.store,
                    embedder=self.embedder,
                ),
                reranker=ReRanker(),
                llm=llm,
            )
        return self._retrieval_pipeline

    @property
    def generator(self):
        if self._generator is None:
            from .generator import RAGGenerator
            self._generator = RAGGenerator()
        return self._generator

    # ================================================================
    # 离线索引
    # ================================================================

    def index_file(
        self,
        file_path: str | Path,
        kb_name: str = "default",
        chunk_strategy: str | None = None,
    ) -> dict[str, Any]:
        """索引单个文件: 加载 → 分块 → Embedding → 入库。

        Args:
            file_path: 文件路径。
            kb_name: 目标知识库名称。
            chunk_strategy: 分块策略覆盖（默认自动选择）。

        Returns:
            {"file": ..., "kb_name": ..., "chunks": ..., "status": "ok"|"error"}
        """
        import time
        t0 = time.time()

        file_path = Path(file_path)
        timing: dict[str, float] = {}

        try:
            # 1. 检查文件哈希（增量索引去重）
            from .loader import BaseLoader
            file_hash = BaseLoader.compute_file_hash(file_path)

            # 2. 加载
            t_load = time.time()
            loaded_docs = self.loader_registry.load(file_path)
            timing["load_ms"] = (time.time() - t_load) * 1000

            if not loaded_docs:
                return {"file": str(file_path), "kb_name": kb_name, "chunks": 0, "status": "warning", "message": "无可提取文本"}

            # 3. 转为 LangChain Document
            lc_docs = [doc.to_langchain() for doc in loaded_docs]

            # 4. 分块
            t_chunk = time.time()
            source_type = loaded_docs[0].source_type if loaded_docs else "text"
            chunks = self.chunker.chunk(lc_docs, source_type=chunk_strategy or source_type)
            timing["chunk_ms"] = (time.time() - t_chunk) * 1000

            # 5. Embedding
            t_embed = time.time()
            texts = [chunk.page_content for chunk in chunks]
            embeddings = self.embedder.embed_documents(texts)
            timing["embed_ms"] = (time.time() - t_embed) * 1000

            # 6. 入库
            t_store = time.time()
            self.store.add_documents(kb_name, chunks, embeddings)
            timing["store_ms"] = (time.time() - t_store) * 1000

            timing["total_ms"] = (time.time() - t0) * 1000

            logger.info(
                f"文件索引完成: {file_path.name} → '{kb_name}' "
                f"({len(chunks)} chunks, {timing['total_ms']:.0f}ms)"
            )

            return {
                "file": str(file_path),
                "file_hash": file_hash,
                "kb_name": kb_name,
                "source_type": source_type,
                "chunks": len(chunks),
                "status": "ok",
                "timing": timing,
            }

        except Exception as e:
            logger.error(f"文件索引失败 '{file_path}': {e}")
            return {"file": str(file_path), "kb_name": kb_name, "chunks": 0, "status": "error", "message": str(e)}

    def index_directory(
        self,
        directory: str | Path,
        kb_name: str = "default",
        recursive: bool = True,
        file_extensions: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        """批量索引目录中的所有支持文件。

        Args:
            directory: 目录路径。
            kb_name: 目标知识库名称。
            recursive: 是否递归子目录。
            file_extensions: 限定文件扩展名列表（如 ["pdf", "md", "docx"]）。

        Returns:
            每个文件的索引结果列表。
        """
        directory = Path(directory)
        if not directory.is_dir():
            raise ValueError(f"不是有效目录: {directory}")

        supported_exts = self.loader_registry.get_supported_extensions()
        if file_extensions:
            supported_exts = supported_exts & set(e.lower().lstrip(".") for e in file_extensions)

        pattern = "**/*" if recursive else "*"
        results = []

        for file_path in directory.glob(pattern):
            if file_path.is_file() and file_path.suffix.lower().lstrip(".") in supported_exts:
                result = self.index_file(file_path, kb_name=kb_name)
                results.append(result)

        succeeded = sum(1 for r in results if r["status"] == "ok")
        logger.info(f"目录索引完成: {directory} → {succeeded}/{len(results)} 文件成功")
        return results

    def delete_file(self, kb_name: str, file_path: str) -> int:
        """从知识库中删除指定文件的所有 chunks。"""
        return self.store.delete_source(kb_name, file_path)

    def delete_knowledge_base(self, kb_name: str) -> bool:
        """删除整个知识库。"""
        return self.store.delete_kb(kb_name)

    # ================================================================
    # 在线问答
    # ================================================================

    def query(
        self,
        question: str,
        kb_names: list[str] | None = None,
        session_id: str | None = None,
        provider: str | None = None,
        top_k: int | None = None,
        enable_rewrite: bool = True,
        enable_rerank: bool = True,
        enable_web_search: bool = False,
    ) -> dict[str, Any]:
        """同步问答 — 完整 RAG 管线。

        Args:
            question: 用户问题。
            kb_names: 目标知识库列表，默认为 ["default"]。
            session_id: 会话 ID（用于多轮对话记忆）。不传则自动生成。
            provider: LLM 提供商覆盖。
            top_k: 最终返回的参考文档数。
            enable_rewrite: 是否启用查询重写。
            enable_rerank: 是否启用重排序。
            enable_web_search: 是否启用 Web 搜索增强。

        Returns:
            {
                "answer": str,
                "sources": [...],
                "session_id": str,
                "timing": {...},
                "query_variants": [...],
            }
        """
        import time
        t_total = time.time()

        kb_names = kb_names or ["default"]
        session_id = session_id or str(uuid.uuid4())[:8]

        timing: dict[str, Any] = {}

        # 1. 检索
        retrieval_result = self.retrieval_pipeline.search(
            query=question,
            kb_names=kb_names,
            top_k=top_k,
            enable_rewrite=enable_rewrite,
            enable_rerank=enable_rerank,
        )
        documents = retrieval_result["documents"]
        timing.update(retrieval_result["timing"])

        # 2. Web 搜索（可选）
        web_results = None
        if enable_web_search:
            t_web = time.time()
            web_results = self._web_search(question)
            timing["web_search_ms"] = (time.time() - t_web) * 1000

        # 3. 获取对话历史
        chat_history = self.memory.get_history(session_id)

        # 4. LLM 生成
        t_gen = time.time()

        if web_results:
            gen_result = self.generator.generate_with_web_search(
                question=question,
                documents=documents,
                web_results=web_results,
                chat_history=chat_history,
            )
        else:
            gen_result = self.generator.generate(
                question=question,
                documents=documents,
                chat_history=chat_history,
                provider=provider,
            )
        timing["generation_ms"] = (time.time() - t_gen) * 1000
        timing["total_ms"] = (time.time() - t_total) * 1000

        # 5. 更新对话记忆
        self.memory.add_turn(session_id, question, gen_result["answer"])

        return {
            "answer": gen_result["answer"],
            "sources": gen_result["sources"],
            "session_id": session_id,
            "timing": timing,
            "query_variants": retrieval_result["query_variants"],
            "tokens_used": gen_result.get("tokens_used", 0),
        }

    def query_stream(
        self,
        question: str,
        kb_names: list[str] | None = None,
        session_id: str | None = None,
        provider: str | None = None,
        enable_rewrite: bool = True,
        enable_rerank: bool = True,
    ) -> Iterator[str]:
        """流式问答 — 通过 SSE 逐步返回生成内容。

        Yields:
            增量文本片段。
        """
        kb_names = kb_names or ["default"]
        session_id = session_id or str(uuid.uuid4())[:8]

        # 检索（复用同步管线）
        retrieval_result = self.retrieval_pipeline.search(
            query=question,
            kb_names=kb_names,
            enable_rewrite=enable_rewrite,
            enable_rerank=enable_rerank,
        )
        documents = retrieval_result["documents"]

        # 获取对话历史
        chat_history = self.memory.get_history(session_id)

        # 流式生成
        full_answer = ""
        for token in self.generator.generate_stream(
            question=question,
            documents=documents,
            chat_history=chat_history,
            provider=provider,
        ):
            full_answer += token
            yield token

        # 更新对话记忆
        self.memory.add_turn(session_id, question, full_answer)

    # ================================================================
    # 知识库管理
    # ================================================================

    def list_knowledge_bases(self) -> list[dict[str, Any]]:
        """列出所有知识库。"""
        return self.store.list_knowledge_bases()

    def get_kb_stats(self, kb_name: str) -> dict[str, Any]:
        """获取知识库统计信息。"""
        return self.store.get_kb_stats(kb_name)

    # ================================================================
    # 辅助功能
    # ================================================================

    def _web_search(self, query: str, max_results: int = 5) -> list[dict[str, str]]:
        """通过 Tavily API 执行 Web 搜索。"""
        if not settings.tavily_api_key:
            logger.warning("Tavily API Key 未配置，跳过 Web 搜索")
            return []

        try:
            from tavily import TavilyClient
            client = TavilyClient(api_key=settings.tavily_api_key)
            response = client.search(query, max_results=max_results)
            results = response.get("results", [])
            logger.debug(f"Web 搜索: '{query}' → {len(results)} 结果")
            return [
                {
                    "title": r.get("title", ""),
                    "content": r.get("content", ""),
                    "url": r.get("url", ""),
                }
                for r in results
            ]
        except Exception as e:
            logger.warning(f"Web 搜索失败: {e}")
            return []

    def get_embedding_cache_stats(self) -> dict[str, Any]:
        """获取 Embedding 缓存统计信息。"""
        from .embedder import EmbedderFactory
        cache = EmbedderFactory.get_cache()
        return cache.stats()

    def clear_embedding_cache(self) -> None:
        """清空 Embedding 缓存。"""
        from .embedder import EmbedderFactory
        cache = EmbedderFactory.get_cache()
        cache.clear()

"""
混合检索与重排序 — 在线检索阶段的核心模块。

管线: 查询重写(HyDE) → 多路召回(向量+BM25 RRF融合) → 精排(BGE Reranker)
每个环节都可独立配置和评估。
"""

from __future__ import annotations

import os
from typing import Any

from langchain_core.documents import Document
from loguru import logger

from config.settings import settings


# ================================================================
# 查询重写 — HyDE + 多查询扩展
# ================================================================

class QueryRewriter:
    """查询重写器 — 通过 LLM 生成查询变体以提升召回率。

    策略:
    1. HyDE (Hypothetical Document Embedding): 先让 LLM 生成"假设性答案"，
       用该答案的 Embedding 去检索，而非直接用问题 Embedding。
    2. 多查询扩展: 生成 2-3 个同义改写版本。
    """

    def __init__(self, llm=None):
        """初始化。

        Args:
            llm: LangChain BaseChatModel 实例。如不传，回退到原始查询。
        """
        self._llm = llm

    def rewrite(self, query: str, strategy: str = "hyde") -> list[str]:
        """生成查询变体列表。

        Args:
            query: 原始用户查询。
            strategy: "hyde" | "multi_query" | "combined"

        Returns:
            查询变体列表。第一个元素始终是原始查询。
        """
        variants = [query]  # 原始查询始终包含

        if strategy == "hyde":
            hyde_text = self._generate_hyde(query)
            if hyde_text:
                variants.append(hyde_text)

        elif strategy == "multi_query":
            variants.extend(self._generate_variants(query))

        elif strategy == "combined":
            hyde_text = self._generate_hyde(query)
            if hyde_text:
                variants.append(hyde_text)
            variants.extend(self._generate_variants(query))

        return variants

    def _generate_hyde(self, query: str) -> str | None:
        """生成假设性回答。"""
        if self._llm is None:
            return None
        from .generator import HYDE_PROMPT
        try:
            prompt = HYDE_PROMPT.format(question=query)
            response = self._llm.invoke(prompt)
            return response.content if hasattr(response, 'content') else str(response)
        except Exception as e:
            logger.warning(f"HyDE 生成失败: {e}")
            return None

    def _generate_variants(self, query: str) -> list[str]:
        """生成查询的同义改写版本。"""
        if self._llm is None:
            return []
        from .generator import QUERY_REWRITE_PROMPT
        try:
            prompt = QUERY_REWRITE_PROMPT.format(question=query)
            response = self._llm.invoke(prompt)
            text = response.content if hasattr(response, 'content') else str(response)
            # 解析 LLM 返回的多个查询变体（每行一个）
            variants = [line.strip().lstrip("0123456789. -)") for line in text.split("\n") if line.strip()]
            return variants[:3]  # 最多保留 3 个变体
        except Exception as e:
            logger.warning(f"多查询扩展失败: {e}")
            return []


# ================================================================
# 混合检索 — Reciprocal Rank Fusion (RRF)
# ================================================================

class HybridRetriever:
    """混合检索器 — 融合向量检索和 BM25 检索结果。

    使用 Reciprocal Rank Fusion (RRF) 算法合并两种检索结果，
    相比单纯的线性加权，RRF 对分数尺度差异不敏感，更鲁棒。
    """

    def __init__(
        self,
        vector_store=None,   # KnowledgeBaseStore
        embedder=None,       # BaseEmbedder
        vector_weight: float | None = None,
        top_k: int | None = None,
    ):
        self._store = vector_store
        self._embedder = embedder
        self.vector_weight = vector_weight if vector_weight is not None else settings.hybrid_vector_weight
        self.top_k = top_k or settings.retrieval_top_k

    @property
    def store(self):
        if self._store is None:
            from .store import KnowledgeBaseStore
            self._store = KnowledgeBaseStore()
        return self._store

    @property
    def embedder(self):
        if self._embedder is None:
            from .embedder import EmbedderFactory
            self._embedder = EmbedderFactory.get_default()
        return self._embedder

    def retrieve(
        self,
        kb_names: list[str],
        query_variants: list[str],
        query_embedding: list[float] | None = None,
        top_k: int | None = None,
    ) -> list[tuple[Document, float]]:
        """执行混合检索。

        Args:
            kb_names: 目标知识库名称列表。
            query_variants: 查询变体列表（原始查询 + 扩展版本）。
            query_embedding: 查询向量。如不提供，自动计算。
            top_k: 最终返回数量。

        Returns:
            (Document, score) 列表，按 RRF 融合分数降序排列。
        """
        k = top_k or self.top_k

        # 对每个查询变体执行向量检索
        all_vector_results: list[tuple[Document, float]] = []
        if query_embedding is None:
            query_embedding = self.embedder.embed_query(query_variants[0])

        for variant_embedding in self._get_variant_embeddings(query_variants):
            results = self.store.search_vector(kb_names, variant_embedding, k=k * 2)
            all_vector_results.extend(results)

        # 对每个查询变体执行 BM25 检索
        all_bm25_results: list[tuple[Document, float]] = []
        for variant_text in query_variants:
            results = self.store.search_bm25(kb_names, variant_text, k=k * 2)
            all_bm25_results.extend(results)

        # RRF 融合
        merged = self._reciprocal_rank_fusion(
            all_vector_results,
            all_bm25_results,
            k=k,
            vector_weight=self.vector_weight,
        )

        logger.debug(
            f"混合检索: {len(query_variants)} 查询变体 → "
            f"{len(all_vector_results)} 向量结果 + {len(all_bm25_results)} BM25结果 "
            f"→ RRF 融合 {len(merged)} 条"
        )
        return merged[:k]

    def _get_variant_embeddings(self, variants: list[str]) -> list[list[float]]:
        """获取所有查询变体的 Embedding。"""
        embeddings = []
        for variant in variants:
            try:
                emb = self.embedder.embed_query(variant)
                embeddings.append(emb)
            except Exception as e:
                logger.warning(f"查询 Embedding 失败 '{variant[:30]}...': {e}")
        return embeddings

    @staticmethod
    def _reciprocal_rank_fusion(
        vector_results: list[tuple[Document, float]],
        bm25_results: list[tuple[Document, float]],
        k: int = 60,
        vector_weight: float = 0.7,
    ) -> list[tuple[Document, float]]:
        """Reciprocal Rank Fusion 算法。

        RRF 分数 = Σ 1/(k + rank)  （对不同来源的结果分别计算 rank 后求和）

        Args:
            vector_results: 向量检索结果。
            bm25_results: BM25 检索结果。
            k: RRF 平滑参数（通常 60）。
            vector_weight: 向量来源的权重 (0-1)，BM25 权重 = 1 - vector_weight。
        """
        scores: dict[str, tuple[Document, float]] = {}

        # 向量结果按相似度分数排序
        vector_sorted = sorted(vector_results, key=lambda x: x[1], reverse=True)

        for rank, (doc, _) in enumerate(vector_sorted, 1):
            doc_id = doc.metadata.get("chunk_id", doc.page_content[:100])
            rrf_score = vector_weight / (k + rank)
            if doc_id in scores:
                scores[doc_id] = (doc, scores[doc_id][1] + rrf_score)
            else:
                scores[doc_id] = (doc, rrf_score)

        # BM25 结果按分数排序
        bm25_sorted = sorted(bm25_results, key=lambda x: x[1], reverse=True)
        bm25_weight = 1.0 - vector_weight

        for rank, (doc, _) in enumerate(bm25_sorted, 1):
            doc_id = doc.metadata.get("chunk_id", doc.page_content[:100])
            rrf_score = bm25_weight / (k + rank)
            if doc_id in scores:
                scores[doc_id] = (doc, scores[doc_id][1] + rrf_score)
            else:
                scores[doc_id] = (doc, rrf_score)

        # 按 RRF 分数排序
        merged = sorted(scores.values(), key=lambda x: x[1], reverse=True)
        return merged


# ================================================================
# 重排序 — BGE Cross-Encoder
# ================================================================

class ReRanker:
    """重排序器 — 使用 BGE-Reranker (Cross-Encoder) 对候选文档精排。

    采用两阶段检索策略:
    - 第一阶段 (粗排): 混合检索返回 top-K 候选 (如 K=20)
    - 第二阶段 (精排): Cross-Encoder 重排序，返回 top-N (如 N=5)

    相比只用向量相似度，Cross-Encoder 能更好理解 query-document 的语义匹配度。
    """

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        device: str = "cpu",
        top_n: int | None = None,
    ):
        self.model_name = model_name
        self.device = device
        self.top_n = top_n or settings.rerank_top_k
        self._model = None
        self._use_fallback = False

    @property
    def model(self):
        """延迟加载模型（首次使用时加载）。"""
        if self._model is None:
            try:
                # 设置 HuggingFace 下载超时
                if "HF_HUB_DOWNLOAD_TIMEOUT" not in os.environ:
                    os.environ["HF_HUB_DOWNLOAD_TIMEOUT"] = "15"

                from FlagEmbedding import FlagReranker
                self._model = FlagReranker(
                    self.model_name,
                    use_fp16=self.device != "cpu",
                    device=self.device,
                )
                logger.info(f"BGE Reranker 已加载: {self.model_name}")
            except ImportError:
                logger.warning(
                    "FlagEmbedding 未安装，使用简单相似度回退。"
                    "安装: pip install FlagEmbedding"
                )
                self._use_fallback = True
            except (OSError, RuntimeError) as e:
                logger.warning(
                    f"BGE Reranker 模型加载失败（网络不可达？）: {e}\n"
                    "使用简单相似度回退。可设置 HF_ENDPOINT=https://hf-mirror.com 使用镜像。"
                )
                self._use_fallback = True
        return self._model

    def rerank(
        self,
        query: str,
        candidates: list[tuple[Document, float]],
        top_n: int | None = None,
    ) -> list[tuple[Document, float]]:
        """对候选文档重排序。

        Args:
            query: 用户原始查询。
            candidates: 候选 (文档, 粗排分数) 列表。
            top_n: 最终保留数量。

        Returns:
            重排序后的 (文档, 精排分数) 列表。
        """
        n = top_n or self.top_n
        if not candidates:
            return []

        if len(candidates) <= n:
            return candidates

        model = self.model

        if self._use_fallback or model is None:
            # 回退：保持原排序
            return candidates[:n]

        # 构建 query-document 对
        pairs = [[query, doc.page_content] for doc, _ in candidates]
        scores = model.compute_score(pairs, normalize=True)

        # 处理单结果情况
        if isinstance(scores, float):
            scores = [scores]

        # 按精排分数重新排序
        reranked = list(zip([doc for doc, _ in candidates], scores))
        reranked.sort(key=lambda x: x[1], reverse=True)

        # 去重
        seen_ids = set()
        unique = []
        for doc, score in reranked:
            doc_id = doc.metadata.get("chunk_id", doc.page_content[:100])
            if doc_id not in seen_ids:
                seen_ids.add(doc_id)
                unique.append((doc, score))
                if len(unique) >= n:
                    break

        logger.debug(f"重排序: {len(candidates)} → {len(unique)} (top {n})")
        return unique


# ================================================================
# 完整检索管线
# ================================================================

class RetrievalPipeline:
    """在线检索的完整管线 — 查询重写 → 混合检索 → 重排序。

    所有环节可独立配置、开启或关闭，方便 A/B 测试和效果评估。
    """

    def __init__(
        self,
        rewriter: QueryRewriter | None = None,
        retriever: HybridRetriever | None = None,
        reranker: ReRanker | None = None,
        llm=None,
    ):
        self.rewriter = rewriter or QueryRewriter(llm=llm)
        self.retriever = retriever or HybridRetriever()
        self.reranker = reranker or ReRanker()

    def search(
        self,
        query: str,
        kb_names: list[str],
        top_k: int | None = None,
        enable_rewrite: bool = True,
        enable_rerank: bool = True,
    ) -> dict[str, Any]:
        """执行完整检索流程，返回结构化结果。

        Args:
            query: 用户查询。
            kb_names: 目标知识库列表。
            top_k: 最终返回文档数。
            enable_rewrite: 是否启用查询重写。
            enable_rerank: 是否启用重排序。

        Returns:
            {
                "documents": [(Document, score), ...],
                "query_variants": [...],   # 使用的查询变体
                "timing": {...},           # 各阶段耗时
            }
        """
        import time
        timing: dict[str, float] = {}

        # Phase 1: 查询重写
        t0 = time.time()
        query_variants = [query]
        if enable_rewrite:
            query_variants = self.rewriter.rewrite(query, strategy="combined")
        timing["rewrite_ms"] = (time.time() - t0) * 1000

        # Phase 2: 混合检索
        t0 = time.time()
        query_embedding = self.retriever.embedder.embed_query(query)
        candidates = self.retriever.retrieve(
            kb_names=kb_names,
            query_variants=query_variants,
            query_embedding=query_embedding,
            top_k=settings.retrieval_top_k,
        )
        timing["retrieval_ms"] = (time.time() - t0) * 1000

        # Phase 3: 重排序
        t0 = time.time()
        if enable_rerank and candidates:
            final_docs = self.reranker.rerank(query, candidates, top_n=top_k or settings.rerank_top_k)
        else:
            final_docs = candidates[:top_k or settings.rerank_top_k]
        timing["rerank_ms"] = (time.time() - t0) * 1000

        timing["total_ms"] = timing["rewrite_ms"] + timing["retrieval_ms"] + timing["rerank_ms"]

        return {
            "documents": final_docs,
            "query_variants": query_variants,
            "timing": timing,
        }

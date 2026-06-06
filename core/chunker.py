"""
智能分块策略 — 递归分块、语义分块、代码分块的统一入口。
针对中文文本优化分隔符顺序，保留 chunk 元数据以支持来源追溯。
"""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter,
    Language,
)
from langchain_core.documents import Document
from loguru import logger

from config.settings import settings


# ================================================================
# 分块器基类
# ================================================================

class BaseChunker(ABC):
    """分块器抽象基类。"""

    @abstractmethod
    def split(self, documents: list[Document]) -> list[Document]:
        """将文档列表切分为更小的 chunk。"""
        ...


# ================================================================
# 递归分块 — 通用文本主力
# ================================================================

class RecursiveChunker(BaseChunker):
    """递归字符分块器，中文优化分隔符顺序。

    分隔符优先级: 段落 → 句子 → 中文句号 → 英文句号 → 逗号 → 空格 → 字符
    这是 RAG 中最常用、最稳定的分块策略。
    """

    def __init__(
        self,
        chunk_size: int | None = None,
        chunk_overlap: int | None = None,
    ):
        self.chunk_size = chunk_size or settings.chunk_size
        self.chunk_overlap = chunk_overlap or settings.chunk_overlap

        # 中文优化的分隔符顺序
        self._separators = [
            "\n\n",     # 段落（Markdown / 纯文本）
            "\n",       # 换行
            "。",       # 中文句号
            "！",       # 中文感叹号
            "？",       # 中文问号
            "；",       # 中文分号
            "，",       # 中文逗号
            ". ",       # 英文句号+空格
            "! ",       # 英文感叹号+空格
            "? ",       # 英文问号+空格
            "; ",       # 英文分号+空格
            ", ",       # 英文逗号+空格
            " ",        # 空格
            "",         # 字符级回退
        ]

        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.chunk_size,
            chunk_overlap=self.chunk_overlap,
            separators=self._separators,
            keep_separator=True,
            length_function=len,
        )

    def split(self, documents: list[Document]) -> list[Document]:
        chunks = self._splitter.split_documents(documents)
        self._enrich_metadata(chunks)
        logger.debug(f"递归分块: {len(documents)} 文档 → {len(chunks)} chunks")
        return chunks

    def _enrich_metadata(self, chunks: list[Document]) -> None:
        """为每个 chunk 添加序号和唯一 ID。"""
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = i
            chunk.metadata["chunk_total"] = len(chunks)
            chunk.metadata["chunk_id"] = f"{chunk.metadata.get('source', 'unknown')}_chunk_{i}"
            chunk.metadata["chunk_strategy"] = "recursive"


# ================================================================
# 语义分块 — 适用于长篇文章、书籍等连续文本
# ================================================================

class SemanticChunker(BaseChunker):
    """基于嵌入相似度的语义分块器。

    原理：滑动窗口计算相邻句子的嵌入余弦相似度，
    在相似度陡降处（主题切换点）切分。
    """

    def __init__(
        self,
        chunk_size: int | None = None,
        similarity_threshold: float = 0.65,
        buffer_size: int = 1,
    ):
        self.chunk_size = chunk_size or settings.chunk_size
        self.similarity_threshold = similarity_threshold
        self.buffer_size = buffer_size or settings.semantic_chunk_buffer
        self._embedder = None

    def _get_embedder(self):
        if self._embedder is None:
            from .embedder import LocalEmbedder
            self._embedder = LocalEmbedder()
        return self._embedder

    def split(self, documents: list[Document]) -> list[Document]:
        """将文档按语义边界切分。"""
        embedder = self._get_embedder()
        all_sentences: list[tuple[str, dict[str, Any]]] = []

        # 1. 按句子拆分，保留元数据
        for doc in documents:
            sentences = self._split_sentences(doc.page_content)
            for sent in sentences:
                if sent.strip():
                    all_sentences.append((sent.strip(), {**doc.metadata}))

        if len(all_sentences) <= 1:
            # 太短的文档使用递归分块回退
            return RecursiveChunker().split(documents)

        # 2. 计算相邻句子相似度
        texts = [s[0] for s in all_sentences]
        embeddings = embedder.embed_documents(texts)

        # 3. 找到断点（相似度低于阈值的位置）
        breakpoints: list[int] = [0]
        for i in range(1, len(embeddings)):
            similarity = self._cosine_similarity(embeddings[i - 1], embeddings[i])
            if similarity < self.similarity_threshold:
                breakpoints.append(i)

        if breakpoints[-1] != len(texts):
            breakpoints.append(len(texts))

        # 4. 合并相邻断点之间的句子为 chunks
        chunks: list[Document] = []
        for j in range(len(breakpoints) - 1):
            start, end = breakpoints[j], breakpoints[j + 1]
            chunk_text = "".join(texts[start:end])
            if len(chunk_text) > self.chunk_size * 2:
                # 这个段太大，递归再切一次
                sub_docs = [Document(page_content=chunk_text, metadata=all_sentences[start][1])]
                chunks.extend(RecursiveChunker().split(sub_docs))
            elif chunk_text.strip():
                meta = all_sentences[start][1].copy()
                chunks.append(Document(page_content=chunk_text, metadata=meta))

        self._enrich_metadata(chunks)
        logger.debug(f"语义分块: {len(documents)} 文档 → {len(chunks)} chunks ({len(breakpoints)-1} 段)")
        return chunks

    def _enrich_metadata(self, chunks: list[Document]) -> None:
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = i
            chunk.metadata["chunk_total"] = len(chunks)
            chunk.metadata["chunk_id"] = f"{chunk.metadata.get('source', 'unknown')}_semchunk_{i}"
            chunk.metadata["chunk_strategy"] = "semantic"

    @staticmethod
    def _split_sentences(text: str) -> list[str]:
        """中文句子切分。"""
        # 在句末标点后切分，包含标点符号
        pattern = r'(?<=[。！？.!?\n])\s*'
        parts = re.split(pattern, text)
        return [p for p in parts if p.strip()]

    @staticmethod
    def _cosine_similarity(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        norm_a = sum(x * x for x in a) ** 0.5
        norm_b = sum(x * x for x in b) ** 0.5
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)


# ================================================================
# 代码分块 — AST 感知切分
# ================================================================

class CodeChunker(BaseChunker):
    """代码感知分块器 — 在函数/类边界处切分。

    支持 Python、JavaScript、TypeScript、Java 等常见语言。
    使用 LangChain 内置的语言感知分块器。
    """

    # 扩展名 → Language 映射
    EXT_TO_LANG: dict[str, Language] = {
        ".py": Language.PYTHON,
        ".js": Language.JS,
        ".ts": Language.TS,
        ".java": Language.JAVA,
        ".cpp": Language.CPP,
        ".c": Language.C,
        ".go": Language.GO,
        ".rs": Language.RUST,
        ".rb": Language.RUBY,
        ".php": Language.PHP,
        ".cs": Language.CSHARP,
        ".scala": Language.SCALA,
        ".swift": Language.SWIFT,
    }

    def __init__(self, chunk_size: int | None = None, chunk_overlap: int = 0):
        self.chunk_size = chunk_size or settings.code_chunk_size
        self.chunk_overlap = chunk_overlap  # 代码分块通常不需要 overlap

    def split(self, documents: list[Document]) -> list[Document]:
        all_chunks: list[Document] = []
        for doc in documents:
            ext = Path(doc.metadata.get("source", "")).suffix if doc.metadata.get("source") else ""
            lang = self.EXT_TO_LANG.get(ext.lower())

            if lang:
                splitter = RecursiveCharacterTextSplitter.from_language(
                    language=lang,
                    chunk_size=self.chunk_size,
                    chunk_overlap=self.chunk_overlap,
                )
            else:
                # 未知语言，使用通用分隔符
                splitter = RecursiveCharacterTextSplitter(
                    chunk_size=self.chunk_size,
                    chunk_overlap=self.chunk_overlap,
                    separators=["\n\n", "\n", " ", ""],
                )

            chunks = splitter.split_documents([doc])
            all_chunks.extend(chunks)

        self._enrich_metadata(all_chunks)
        return all_chunks

    def _enrich_metadata(self, chunks: list[Document]) -> None:
        for i, chunk in enumerate(chunks):
            chunk.metadata["chunk_index"] = i
            chunk.metadata["chunk_total"] = len(chunks)
            chunk.metadata["chunk_id"] = f"{chunk.metadata.get('source', 'unknown')}_code_{i}"
            chunk.metadata["chunk_strategy"] = "code"


# ================================================================
# 分块管线 — 根据文档类型自动选择策略
# ================================================================


class ChunkingPipeline:
    """根据文档类型自动选择分块策略的统一入口。"""

    def __init__(
        self,
        recursive: RecursiveChunker | None = None,
        semantic: SemanticChunker | None = None,
        code: CodeChunker | None = None,
    ):
        self.recursive = recursive or RecursiveChunker()
        self.semantic = semantic or SemanticChunker()
        self.code = code or CodeChunker()

        # 策略选择规则
        self._strategy_map: dict[str, BaseChunker] = {
            "text": self.recursive,
            "markdown": self.recursive,
            "pdf": self.recursive,
            "docx": self.recursive,
            "pptx": self.recursive,
            "xlsx": self.recursive,
            "csv": self.recursive,
            "json": self.recursive,
            "code": self.code,
            "article": self.semantic,  # 手动指定为长文章
        }

    def chunk(self, documents: list[Document], source_type: str | None = None) -> list[Document]:
        """对文档列表执行分块。

        Args:
            documents: 待分块的文档列表。
            source_type: 文档类型提示。如不提供，从 metadata 自动推断。

        Returns:
            分块后的文档列表，每个 chunk 保留原始元数据。
        """
        if not documents:
            return []

        # 按文档类型分组，应用不同策略
        grouped: dict[str, list[Document]] = {}
        for doc in documents:
            st = source_type or doc.metadata.get("source_type", "text")
            grouped.setdefault(st, []).append(doc)

        all_chunks: list[Document] = []
        for st, docs in grouped.items():
            chunker = self._strategy_map.get(st, self.recursive)
            chunks = chunker.split(docs)
            all_chunks.extend(chunks)

        # 去重（根据 chunk_id）
        seen_ids = set()
        unique_chunks = []
        for chunk in all_chunks:
            cid = chunk.metadata.get("chunk_id", "")
            if cid not in seen_ids:
                seen_ids.add(cid)
                unique_chunks.append(chunk)

        logger.info(
            f"分块完成: {len(documents)} 文档 → {len(unique_chunks)} chunks "
            f"(平均 {len(unique_chunks) // max(len(documents), 1)} chunks/文档)"
        )
        return unique_chunks

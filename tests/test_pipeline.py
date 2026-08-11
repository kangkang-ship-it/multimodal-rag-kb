"""
RAG 管线集成测试。
"""

import os
import sys
import tempfile
from pathlib import Path

import pytest

# 确保项目根目录在 path 中
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


class TestDocumentLoader:
    """文档加载器测试。"""

    def test_text_loader(self):
        from core.loader import TextLoader
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f:
            f.write("这是一篇测试文档。\n\n第二段内容。")
            tmp_path = f.name

        try:
            loader = TextLoader(tmp_path)
            docs = loader.load()
            assert len(docs) == 1
            assert "测试文档" in docs[0].page_content
            assert docs[0].source_type == "text"
        finally:
            os.unlink(tmp_path)

    def test_markdown_loader(self):
        from core.loader import TextLoader
        with tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False, encoding="utf-8") as f:
            f.write("# 标题\n\n这是 Markdown 内容。")
            tmp_path = f.name

        try:
            loader = TextLoader(tmp_path)
            docs = loader.load()
            assert len(docs) == 1
            assert docs[0].source_type == "markdown"
        finally:
            os.unlink(tmp_path)

    def test_loader_registry(self):
        from core.loader import LoaderRegistry
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False, encoding="utf-8") as f:
            f.write("test")
            tmp_path = f.name

        try:
            loader = LoaderRegistry.get_loader(tmp_path)
            assert loader is not None
            docs = loader.load()
            assert len(docs) > 0
        finally:
            os.unlink(tmp_path)

    def test_unsupported_format(self):
        from core.loader import LoaderRegistry
        loader = LoaderRegistry.get_loader("test.xyz")
        assert loader is None


class TestChunker:
    """分块策略测试。"""

    def test_recursive_chunker(self):
        from core.chunker import RecursiveChunker
        from langchain_core.documents import Document

        chunker = RecursiveChunker(chunk_size=100, chunk_overlap=20)
        doc = Document(
            page_content="第一段。" * 50 + "\n\n" + "第二段。" * 50,
            metadata={"source": "test.txt"},
        )

        chunks = chunker.split([doc])
        assert len(chunks) > 1
        assert all("chunk_id" in c.metadata for c in chunks)
        assert all("chunk_index" in c.metadata for c in chunks)

    def test_chunking_pipeline(self):
        from core.chunker import ChunkingPipeline
        from langchain_core.documents import Document

        pipeline = ChunkingPipeline()
        documents = [
            Document(page_content="测试 " * 200, metadata={"source": "test.txt", "source_type": "text"}),
        ]

        chunks = pipeline.chunk(documents)
        assert len(chunks) > 0
        assert all("chunk_id" in c.metadata for c in chunks)


class TestEmbedder:
    """Embedding 模块测试。"""

    @pytest.fixture
    def embedder_or_skip(self):
        """尝试加载本地 Embedder，网络不可用时跳过。"""
        from core.embedder import LocalEmbedder
        try:
            return LocalEmbedder()
        except (OSError, RuntimeError) as e:
            pytest.skip(f"无法加载本地 Embedding 模型（可能需要网络下载）: {e}")

    def test_local_embedder(self, embedder_or_skip):
        embedder = embedder_or_skip
        embeddings = embedder.embed_documents(["你好世界", "Hello World"])
        assert len(embeddings) == 2
        assert len(embeddings[0]) == embedder.dimension
        assert embedder.dimension > 0

    def test_embedding_cache(self, embedder_or_skip):
        from core.embedder import EmbeddingCache

        cache = EmbeddingCache()
        embedder = embedder_or_skip
        # 替换 embedder 的缓存
        embedder._cache = cache

        text = "缓存测试文本"
        emb1 = embedder.embed_query(text)
        emb2 = embedder.embed_query(text)

        assert emb1 == emb2  # 缓存命中
        stats = cache.stats()
        assert stats["total_entries"] >= 1


class TestBM25Index:
    """BM25 索引测试。"""

    def test_bm25_index_and_search(self):
        from core.store import BM25Index
        from langchain_core.documents import Document

        index = BM25Index()
        docs = [
            Document(page_content="Python 是一门编程语言", metadata={"source": "doc1.txt"}),
            Document(page_content="Java 也是一门编程语言", metadata={"source": "doc2.txt"}),
            Document(page_content="今天天气很好", metadata={"source": "doc3.txt"}),
        ]
        index.index("test", docs)

        results = index.search("test", "Python 编程")
        assert len(results) > 0
        assert "Python" in results[0][0].page_content


class TestRetriever:
    """检索模块测试。"""

    def test_reciprocal_rank_fusion(self):
        from core.retriever import HybridRetriever
        from langchain_core.documents import Document

        doc_a = Document(page_content="A", metadata={"chunk_id": "a"})
        doc_b = Document(page_content="B", metadata={"chunk_id": "b"})

        vector_results = [(doc_a, 0.9), (doc_b, 0.5)]
        bm25_results = [(doc_b, 2.5), (doc_a, 1.0)]

        merged = HybridRetriever._reciprocal_rank_fusion(
            vector_results, bm25_results, k=60, vector_weight=0.7
        )
        assert len(merged) == 2


class TestConversationMemory:
    """对话记忆测试。"""

    def test_add_and_get(self):
        from core.memory import ConversationMemory

        memory = ConversationMemory(max_turns=10)
        memory.add_turn("session_1", "你好", "你好！有什么可以帮助你的？")

        history = memory.get_history("session_1")
        assert len(history) == 2
        assert history[0]["role"] == "user"
        assert history[0]["content"] == "你好"
        assert history[1]["role"] == "assistant"

    def test_window_limit(self):
        from core.memory import ConversationMemory

        memory = ConversationMemory(max_turns=2)
        for i in range(5):
            memory.add_turn("s1", f"Q{i}", f"A{i}")

        history = memory.get_history("s1")
        # 最多保留 2 轮 = 4 条消息
        assert len(history) <= 4


class TestEmbedderFactory:
    """Embedder 工厂逻辑测试（Mock 模型下载）。"""

    @pytest.fixture(autouse=True)
    def mock_sentence_transformer(self, monkeypatch):
        """避免实际下载模型。"""
        import core.embedder
        from unittest.mock import MagicMock
        mock_st = MagicMock()
        mock_st.get_sentence_embedding_dimension.return_value = 512
        mock_st.encode.return_value = MagicMock(tolist=lambda: [[0.1] * 512])
        monkeypatch.setattr(core.embedder, "SentenceTransformer", lambda *a, **kw: mock_st)

    def test_local_returned(self):
        from core.embedder import EmbedderFactory, LocalEmbedder
        embedder = EmbedderFactory.create("local", use_cache=False)
        assert isinstance(embedder, LocalEmbedder)
        assert embedder.dimension == 512

    def test_zhipu_falls_back_to_local(self):
        from core.embedder import EmbedderFactory, LocalEmbedder
        embedder = EmbedderFactory.create("zhipu", use_cache=False)
        assert isinstance(embedder, LocalEmbedder)

    def test_unknown_falls_back_to_local(self):
        from core.embedder import EmbedderFactory, LocalEmbedder
        embedder = EmbedderFactory.create("unknown_provider", use_cache=False)
        assert isinstance(embedder, LocalEmbedder)

    def test_dashscope_without_key_falls_back(self):
        """未配置 DashScope Key 时自动回退到本地。"""
        from core.embedder import EmbedderFactory, LocalEmbedder
        from config.settings import settings
        old_key = settings.dashscope_api_key
        settings.dashscope_api_key = ""
        try:
            embedder = EmbedderFactory.create("dashscope", use_cache=False)
            assert isinstance(embedder, LocalEmbedder)
        finally:
            settings.dashscope_api_key = old_key


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

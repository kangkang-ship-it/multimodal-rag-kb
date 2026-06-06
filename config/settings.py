"""
中央配置管理 — 使用 Pydantic BaseSettings 从 .env 加载所有配置项。
整个项目的单一配置来源。
"""

import os
from pathlib import Path
from typing import Literal, Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """全局配置，从 .env 文件自动加载。"""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ================================================================
    # API Keys
    # ================================================================
    deepseek_api_key: str = Field(default="", alias="DEEPSEEK_API_KEY")
    deepseek_base_url: str = Field(
        default="https://api.deepseek.com",
        alias="DEEPSEEK_BASE_URL",
    )

    dashscope_api_key: str = Field(default="", alias="DASHSCOPE_API_KEY")
    dashscope_base_url: str = Field(
        default="https://dashscope.aliyuncs.com/compatible-mode/v1",
        alias="DASHSCOPE_BASE_URL",
    )

    zhipu_api_key: str = Field(default="", alias="ZHIPU_API_KEY")
    zhipu_base_url: str = Field(
        default="https://open.bigmodel.cn/api/paas/v4/",
        alias="ZHIPU_BASE_URL",
    )

    tavily_api_key: str = Field(default="", alias="TAVILY_API_KEY")

    # 阿里云 OSS（可选）
    oss_access_key_id: str = Field(default="", alias="OSS_ACCESS_KEY_ID")
    oss_access_key_secret: str = Field(default="", alias="OSS_ACCESS_KEY_SECRET")
    oss_bucket: str = Field(default="", alias="OSS_BUCKET")

    # LangSmith（可选）
    langsmith_api_key: str = Field(default="", alias="LANGSMITH_API_KEY")
    langsmith_tracing: bool = Field(default=False, alias="LANGSMITH_TRACING")
    langsmith_project: str = Field(default="rag-kb", alias="LANGSMITH_PROJECT")

    # ================================================================
    # 默认模型配置
    # ================================================================
    default_llm_provider: Literal["deepseek", "zhipu", "dashscope"] = "deepseek"
    deepseek_model: str = "deepseek-chat"
    zhipu_model: str = "glm-4-flash"
    dashscope_model: str = "qwen-plus"

    embedding_provider: Literal["dashscope", "zhipu", "local"] = "dashscope"
    embedding_model: str = "text-embedding-v3"
    local_embedding_model: str = "BAAI/bge-small-zh-v1.5"

    # ================================================================
    # 向量存储
    # ================================================================
    chroma_persist_dir: str = str(PROJECT_ROOT / "storage" / "chroma_data")
    chroma_collection_name: str = "knowledge_base"
    bm25_index_dir: str = str(PROJECT_ROOT / "storage" / "bm25_index")

    # ================================================================
    # 分块参数
    # ================================================================
    chunk_size: int = 1000
    chunk_overlap: int = 200
    code_chunk_size: int = 1500
    semantic_chunk_buffer: int = 1

    # ================================================================
    # 检索参数
    # ================================================================
    retrieval_top_k: int = 20  # 初检返回数
    rerank_top_k: int = 5      # 重排序后保留数
    hybrid_vector_weight: float = 0.7  # 向量权重 (BM25 = 1 - this)
    similarity_threshold: float = 0.65  # 最低相似度阈值

    # ================================================================
    # 生成参数
    # ================================================================
    llm_temperature: float = 0.1
    llm_max_tokens: int = 2048
    llm_timeout: int = 60  # 秒

    # ================================================================
    # 存储
    # ================================================================
    upload_dir: str = str(PROJECT_ROOT / "storage" / "uploaded_docs")
    max_upload_size_mb: int = 50

    # ================================================================
    # 服务
    # ================================================================
    api_host: str = "127.0.0.1"
    api_port: int = 8000
    streamlit_port: int = 8501
    debug: bool = False

    # ================================================================
    # 便捷属性
    # ================================================================
    @property
    def is_oss_configured(self) -> bool:
        return bool(self.oss_access_key_id and self.oss_access_key_secret and self.oss_bucket)

    @property
    def available_llm_providers(self) -> list[str]:
        """返回已配置API Key的LLM提供商列表。"""
        providers = []
        if self.deepseek_api_key:
            providers.append("deepseek")
        if self.zhipu_api_key:
            providers.append("zhipu")
        if self.dashscope_api_key:
            providers.append("dashscope")
        return providers

    @property
    def available_embedding_providers(self) -> list[str]:
        """返回可用的 Embedding 提供商列表。"""
        providers = ["local"]  # 本地始终可用
        if self.dashscope_api_key:
            providers.append("dashscope")
        if self.zhipu_api_key:
            providers.append("zhipu")
        return providers

    def ensure_dirs(self) -> None:
        """确保所有必要的目录存在。"""
        for dir_path in [
            self.chroma_persist_dir,
            self.bm25_index_dir,
            self.upload_dir,
            str(PROJECT_ROOT / "storage" / "thumbnails"),
            str(PROJECT_ROOT / "storage" / "logs"),
        ]:
            os.makedirs(dir_path, exist_ok=True)


# 全局单例
settings = Settings()

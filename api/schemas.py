"""API 数据模型 — Pydantic 请求/响应 Schema。"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


# ================================================================
# 知识库
# ================================================================

class KBCreateRequest(BaseModel):
    name: str = Field(..., min_length=1, max_length=64, description="知识库名称")
    description: str = Field(default="", max_length=500, description="知识库描述")


class KBInfo(BaseModel):
    name: str
    vector_count: int = 0
    bm25_count: int = 0


class KBStats(BaseModel):
    name: str
    vector_count: int
    bm25_count: int


# ================================================================
# 文档
# ================================================================

class DocumentInfo(BaseModel):
    id: str
    file_name: str
    source_type: str
    kb_name: str
    chunks: int
    status: str  # "processing" | "ok" | "error"
    uploaded_at: str = ""
    error_message: str = ""


class IndexResult(BaseModel):
    file: str
    kb_name: str
    chunks: int
    status: str
    message: str = ""
    timing: dict[str, float] = Field(default_factory=dict)


class DeleteResult(BaseModel):
    kb_name: str
    removed_count: int
    status: str


# ================================================================
# 聊天
# ================================================================

class SourceCitation(BaseModel):
    content: str
    source_name: str
    source_type: str
    page_number: int | None = None
    score: float = 0.0
    chunk_id: str = ""
    url: str | None = None


class ChatRequest(BaseModel):
    kb_names: list[str] = Field(default=["default"], description="目标知识库列表")
    question: str = Field(..., min_length=1, max_length=5000, description="用户问题")
    session_id: str | None = Field(default=None, description="会话ID，不传则自动创建")
    provider: Literal["deepseek", "zhipu", "dashscope"] | None = Field(default=None, description="LLM提供商")
    temperature: float = Field(default=0.1, ge=0.0, le=2.0, description="生成温度")
    top_k: int = Field(default=5, ge=1, le=20, description="返回参考文档数量")
    enable_rewrite: bool = Field(default=True, description="是否启用查询重写")
    enable_rerank: bool = Field(default=True, description="是否启用重排序")
    enable_web_search: bool = Field(default=False, description="是否启用Web搜索")


class ChatResponse(BaseModel):
    answer: str
    sources: list[SourceCitation] = Field(default_factory=list)
    session_id: str
    tokens_used: int = 0
    timing: dict[str, float] = Field(default_factory=dict)
    query_variants: list[str] = Field(default_factory=list)


# ================================================================
# 搜索
# ================================================================

class SearchRequest(BaseModel):
    kb_names: list[str] = Field(default=["default"])
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=10, ge=1, le=50)
    enable_rerank: bool = Field(default=True)


class SearchResult(BaseModel):
    content: str
    source_name: str
    source_type: str
    page_number: int | None = None
    score: float
    chunk_id: str = ""


class SearchResponse(BaseModel):
    query: str
    results: list[SearchResult]
    total: int
    timing: dict[str, float] = Field(default_factory=dict)


# ================================================================
# 系统
# ================================================================

class SystemStatus(BaseModel):
    status: str  # "ok" | "degraded" | "error"
    version: str = "0.1.0"
    available_llm_providers: list[str] = Field(default_factory=list)
    available_embedding_providers: list[str] = Field(default_factory=list)
    knowledge_bases: int = 0
    cache_entries: int = 0


class ModelInfo(BaseModel):
    provider: str
    provider_display: str
    models: list[dict[str, Any]] = Field(default_factory=list)


class ErrorResponse(BaseModel):
    error: bool = True
    message: str
    code: str = "INTERNAL_ERROR"
    detail: str | None = None

"""API 路由 — 知识库、文档、聊天、搜索、系统管理。"""

from __future__ import annotations

import os
import uuid
from pathlib import Path
from typing import Any

from fastapi import APIRouter, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from loguru import logger

from api.schemas import (
    ChatRequest,
    ChatResponse,
    DeleteResult,
    ErrorResponse,
    IndexResult,
    KBInfo,
    KBCreateRequest,
    KBStats,
    SearchRequest,
    SearchResponse,
    SearchResult,
    SystemStatus,
)
from config.settings import settings

router = APIRouter(prefix="/api/v1")


# ================================================================
# 全局依赖（延迟初始化）
# ================================================================

_pipeline = None


def get_pipeline():
    global _pipeline
    if _pipeline is None:
        from core.pipeline import RAGPipeline
        _pipeline = RAGPipeline()
        settings.ensure_dirs()
    return _pipeline


# ================================================================
# 系统
# ================================================================

@router.get("/health", response_model=SystemStatus)
async def health_check():
    """健康检查。"""
    try:
        pipeline = get_pipeline()
        kbs = pipeline.list_knowledge_bases()
        cache_stats = pipeline.get_embedding_cache_stats()
        return SystemStatus(
            status="ok",
            available_llm_providers=settings.available_llm_providers,
            available_embedding_providers=settings.available_embedding_providers,
            knowledge_bases=len(kbs),
            cache_entries=cache_stats.get("total_entries", 0),
        )
    except Exception as e:
        logger.error(f"健康检查失败: {e}")
        return SystemStatus(status="error")


@router.get("/system/models")
async def list_models():
    """列出可用模型。"""
    from config.model_registry import ModelRegistry
    providers = {}
    for llm in ModelRegistry.LLM_MODELS:
        if llm.provider not in providers:
            providers[llm.provider] = {
                "provider": llm.provider,
                "provider_display": ModelRegistry.get_provider_display_name(llm.provider),
                "models": [],
            }
        providers[llm.provider]["models"].append({
            "model_name": llm.model_name,
            "display_name": llm.display_name,
            "description": llm.description,
            "max_context_tokens": llm.max_context_tokens,
            "supports_vision": llm.supports_vision,
        })
    return list(providers.values())


# ================================================================
# 知识库管理
# ================================================================

@router.get("/knowledge-bases", response_model=list[KBInfo])
async def list_knowledge_bases():
    """列出所有知识库。"""
    pipeline = get_pipeline()
    kbs = pipeline.list_knowledge_bases()
    return [KBInfo(**kb) for kb in kbs]


@router.post("/knowledge-bases", response_model=KBInfo)
async def create_knowledge_base(req: KBCreateRequest):
    """创建知识库。知识库在首次索引文件时自动创建，此接口用于预注册。"""
    pipeline = get_pipeline()
    # ChromaDB 在首次 add_documents 时自动创建 collection
    return KBInfo(name=req.name, vector_count=0, bm25_count=0)


@router.get("/knowledge-bases/{kb_name}", response_model=KBStats)
async def get_kb_stats(kb_name: str):
    """获取知识库统计。"""
    pipeline = get_pipeline()
    stats = pipeline.get_kb_stats(kb_name)
    return KBStats(**stats)


@router.delete("/knowledge-bases/{kb_name}")
async def delete_knowledge_base(kb_name: str):
    """删除知识库。"""
    pipeline = get_pipeline()
    success = pipeline.delete_knowledge_base(kb_name)
    if not success:
        raise HTTPException(status_code=404, detail="知识库不存在")
    return {"status": "deleted", "kb_name": kb_name}


# ================================================================
# 文档管理
# ================================================================

@router.post("/knowledge-bases/{kb_name}/upload", response_model=IndexResult)
async def upload_document(
    kb_name: str,
    file: UploadFile = File(...),
):
    """上传文档到知识库。"""
    if not file.filename:
        raise HTTPException(status_code=400, detail="文件名为空")

    # 保存文件
    upload_dir = Path(settings.upload_dir) / kb_name
    upload_dir.mkdir(parents=True, exist_ok=True)

    safe_name = f"{uuid.uuid4().hex[:8]}_{file.filename}"
    file_path = upload_dir / safe_name

    try:
        content = await file.read()
        with open(file_path, "wb") as f:
            f.write(content)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"文件保存失败: {e}")

    # 索引
    pipeline = get_pipeline()
    result = pipeline.index_file(str(file_path), kb_name=kb_name)

    if result["status"] == "error":
        raise HTTPException(status_code=500, detail=result.get("message", "索引失败"))

    return IndexResult(**result)


@router.post("/knowledge-bases/{kb_name}/upload-multi", response_model=list[IndexResult])
async def upload_documents(
    kb_name: str,
    files: list[UploadFile] = File(...),
):
    """批量上传文档。"""
    results = []
    for file in files:
        if not file.filename:
            continue
        upload_dir = Path(settings.upload_dir) / kb_name
        upload_dir.mkdir(parents=True, exist_ok=True)
        safe_name = f"{uuid.uuid4().hex[:8]}_{file.filename}"
        file_path = upload_dir / safe_name

        content = await file.read()
        with open(file_path, "wb") as f:
            f.write(content)

        pipeline = get_pipeline()
        result = pipeline.index_file(str(file_path), kb_name=kb_name)
        results.append(IndexResult(**result))

    return results


@router.post("/knowledge-bases/{kb_name}/index-directory")
async def index_directory(kb_name: str, directory: str, recursive: bool = True):
    """索引目录下所有支持的文件。"""
    path = Path(directory)
    if not path.is_dir():
        raise HTTPException(status_code=400, detail="无效目录")

    pipeline = get_pipeline()
    results = pipeline.index_directory(str(path), kb_name=kb_name, recursive=recursive)
    return {"results": [IndexResult(**r) for r in results]}


@router.delete("/knowledge-bases/{kb_name}/documents/{source:path}")
async def delete_document(kb_name: str, source: str):
    """按文件路径删除文档。"""
    pipeline = get_pipeline()
    removed = pipeline.delete_file(kb_name, source)
    return DeleteResult(kb_name=kb_name, removed_count=removed, status="deleted")


# ================================================================
# 聊天
# ================================================================

@router.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    """同步问答接口。"""
    pipeline = get_pipeline()
    try:
        result = pipeline.query(
            question=req.question,
            kb_names=req.kb_names,
            session_id=req.session_id,
            provider=req.provider,
            top_k=req.top_k,
            enable_rewrite=req.enable_rewrite,
            enable_rerank=req.enable_rerank,
            enable_web_search=req.enable_web_search,
        )
        return ChatResponse(**result)
    except Exception as e:
        logger.error(f"聊天错误: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@router.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    """流式问答接口 (SSE)。"""
    pipeline = get_pipeline()
    import json

    async def generate():
        try:
            full_answer = ""
            for token in pipeline.query_stream(
                question=req.question,
                kb_names=req.kb_names,
                session_id=req.session_id,
                provider=req.provider,
                enable_rewrite=req.enable_rewrite,
                enable_rerank=req.enable_rerank,
            ):
                full_answer += token
                yield f"data: {json.dumps({'type': 'token', 'content': token}, ensure_ascii=False)}\n\n"

            # 发送完成信号
            yield f"data: {json.dumps({'type': 'done', 'session_id': req.session_id or ''}, ensure_ascii=False)}\n\n"
        except Exception as e:
            logger.error(f"流式聊天错误: {e}")
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        generate(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )


# ================================================================
# 搜索
# ================================================================

@router.post("/search", response_model=SearchResponse)
async def search(req: SearchRequest):
    """纯检索接口（不含 LLM 生成）。"""
    import time

    pipeline = get_pipeline()
    t0 = time.time()

    retrieval_result = pipeline.retrieval_pipeline.search(
        query=req.query,
        kb_names=req.kb_names,
        top_k=req.top_k,
        enable_rewrite=False,
        enable_rerank=req.enable_rerank,
    )

    results = []
    for doc, score in retrieval_result["documents"]:
        source = doc.metadata.get("source", "未知")
        results.append(SearchResult(
            content=doc.page_content[:500],
            source_name=source.split("/")[-1].split("\\")[-1],
            source_type=doc.metadata.get("source_type", "unknown"),
            page_number=doc.metadata.get("page_number"),
            score=round(score, 4),
            chunk_id=doc.metadata.get("chunk_id", ""),
        ))

    return SearchResponse(
        query=req.query,
        results=results,
        total=len(results),
        timing={"total_ms": (time.time() - t0) * 1000},
    )

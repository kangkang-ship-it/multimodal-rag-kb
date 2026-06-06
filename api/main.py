"""
FastAPI 入口 — 多模态 RAG 知识库问答系统后端。

启动: uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
文档: http://127.0.0.1:8000/docs
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from loguru import logger

from api.routes import router
from config.settings import settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    """应用生命周期管理。"""
    # 启动时
    logger.info("=" * 50)
    logger.info("多模态 RAG 知识库问答系统 启动中...")
    settings.ensure_dirs()
    logger.info(f"LLM 提供商: {settings.available_llm_providers}")
    logger.info(f"Embedding 提供商: {settings.available_embedding_providers}")
    logger.info(f"ChromaDB 路径: {settings.chroma_persist_dir}")
    logger.info("=" * 50)
    yield
    # 关闭时
    logger.info("系统关闭")


app = FastAPI(
    title="多模态 RAG 知识库问答系统",
    description="面向个人的多模态 RAG 知识库问答系统 — 支持 PDF、Markdown、图片等多种格式",
    version="0.1.0",
    lifespan=lifespan,
)

# CORS — 面向个人的本地系统，限制为本地来源
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8501",
        "http://127.0.0.1:8501",
        "http://localhost:8000",
        "http://127.0.0.1:8000",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 注册路由
app.include_router(router)


# 全局异常处理
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """全局异常处理，将未捕获的异常转为结构化 JSON 响应。"""
    logger.error(f"未处理异常 [{request.method} {request.url.path}]: {exc}")
    return JSONResponse(
        status_code=500,
        content={
            "error": True,
            "message": str(exc),
            "code": "INTERNAL_ERROR",
        },
    )


# 仅在直接运行时启动服务
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug,
    )

"""
多模态 RAG 知识库问答系统 — Streamlit 前端。

启动: streamlit run ui/app.py --server.port 8501
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
import uuid
from pathlib import Path

# 确保项目根目录在 sys.path 中
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
from loguru import logger

from config.settings import settings
from config.model_registry import ModelRegistry


# ================================================================
# 页面配置
# ================================================================

st.set_page_config(
    page_title="多模态 RAG 知识库",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ================================================================
# 初始化
# ================================================================

@st.cache_resource
def init_pipeline():
    """初始化 RAG 管线（缓存，只初始化一次）。"""
    settings.ensure_dirs()
    from core.pipeline import RAGPipeline
    return RAGPipeline()


def init_session_state():
    """初始化 session state。"""
    defaults = {
        "session_id": str(uuid.uuid4())[:8],
        "chat_history": [],  # [(role, content), ...]
        "selected_kb": "default",
        "selected_provider": settings.default_llm_provider,
        "top_k": settings.rerank_top_k,
        "enable_rewrite": True,
        "enable_rerank": True,
        "enable_web_search": False,
        "pipeline": None,
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


init_session_state()

# 确保 pipeline 初始化为 session 级别
if "pipeline_initialized" not in st.session_state:
    st.session_state.pipeline = init_pipeline()
    st.session_state.pipeline_initialized = True

pipeline = st.session_state.pipeline


# ================================================================
# 侧边栏 — 配置 & 知识库管理
# ================================================================

with st.sidebar:
    st.title("📚 知识库管理")

    # ---- 知识库选择 ----
    try:
        kbs = pipeline.list_knowledge_bases()
        kb_names = [kb["name"] for kb in kbs] if kbs else ["default"]
        if "default" not in kb_names:
            kb_names.insert(0, "default")
    except Exception:
        kb_names = ["default"]

    selected_kb = st.selectbox(
        "选择知识库",
        kb_names,
        index=kb_names.index(st.session_state.selected_kb) if st.session_state.selected_kb in kb_names else 0,
    )
    st.session_state.selected_kb = selected_kb

    # 知识库统计
    try:
        stats = pipeline.get_kb_stats(selected_kb)
        if stats:
            col1, col2 = st.columns(2)
            col1.metric("向量数", stats.get("vector_count", 0))
            col2.metric("BM25数", stats.get("bm25_count", 0))
    except Exception:
        pass

    st.divider()

    # ---- 模型选择 ----
    st.subheader("🤖 模型设置")

    available_providers = settings.available_llm_providers
    if not available_providers:
        available_providers = ["deepseek"]

    provider = st.selectbox(
        "LLM 提供商",
        available_providers,
        index=available_providers.index(st.session_state.selected_provider)
        if st.session_state.selected_provider in available_providers
        else 0,
        format_func=lambda p: ModelRegistry.get_provider_display_name(p),
    )
    st.session_state.selected_provider = provider

    # 模型选择
    models = ModelRegistry.get_llm_models(provider)
    model_options = {m.display_name: m.model_name for m in models}
    selected_model_display = st.selectbox("模型", list(model_options.keys()), index=0)
    selected_model = model_options[selected_model_display]

    st.divider()

    # ---- 检索设置 ----
    st.subheader("🔍 检索设置")

    st.session_state.top_k = st.slider("返回文档数", 1, 20, st.session_state.top_k)
    st.session_state.enable_rewrite = st.checkbox("查询重写 (HyDE)", st.session_state.enable_rewrite)
    st.session_state.enable_rerank = st.checkbox("重排序 (BGE Reranker)", st.session_state.enable_rerank)
    st.session_state.enable_web_search = st.checkbox("网页搜索 (Tavily)", st.session_state.enable_web_search)

    st.divider()

    # ---- 操作 ----
    st.subheader("⚙️ 操作")

    if st.button("🆕 新对话", use_container_width=True):
        st.session_state.session_id = str(uuid.uuid4())[:8]
        st.session_state.chat_history = []
        st.rerun()

    if st.button("🗑️ 清空缓存", use_container_width=True):
        pipeline.clear_embedding_cache()
        st.success("Embedding 缓存已清空")

    # 系统状态
    cache_stats = pipeline.get_embedding_cache_stats()
    st.caption(f"缓存: {cache_stats.get('total_entries', 0)} 条 | 会话: {st.session_state.session_id}")


# ================================================================
# 主界面 — 标签页
# ================================================================

tab1, tab2, tab3 = st.tabs(["💬 智能问答", "📄 文档上传", "🔍 知识检索"])


# ================================================================
# Tab 1: 智能问答
# ================================================================

with tab1:
    st.header("💬 智能问答")

    # 聊天历史显示
    chat_container = st.container()

    with chat_container:
        for role, content in st.session_state.chat_history:
            with st.chat_message(role):
                st.markdown(content)

    # 输入框
    if prompt := st.chat_input("输入你的问题...", key="chat_input"):
        # 添加用户消息
        st.session_state.chat_history.append(("user", prompt))

        with st.chat_message("user"):
            st.markdown(prompt)

        # 调用 RAG 管线
        with st.chat_message("assistant"):
            with st.spinner("思考中..."):
                try:
                    result = pipeline.query(
                        question=prompt,
                        kb_names=[st.session_state.selected_kb],
                        session_id=st.session_state.session_id,
                        provider=st.session_state.selected_provider,
                        top_k=st.session_state.top_k,
                        enable_rewrite=st.session_state.enable_rewrite,
                        enable_rerank=st.session_state.enable_rerank,
                        enable_web_search=st.session_state.enable_web_search,
                    )

                    answer = result["answer"]
                    sources = result["sources"]
                    timing = result.get("timing", {})

                    st.markdown(answer)

                    # 显示来源
                    if sources:
                        with st.expander(f"📎 参考来源 ({len(sources)} 条) — {timing.get('total_ms', 0):.0f}ms"):
                            for i, src in enumerate(sources, 1):
                                source_label = src.get("source_name", "未知")
                                page = src.get("page_number")
                                page_str = f" 第{page}页" if page else ""
                                score = src.get("score", 0)

                                st.markdown(f"**{i}. {source_label}{page_str}** (相关度: {score:.2f})")
                                st.text(src.get("content", "")[:300])
                                if i < len(sources):
                                    st.divider()

                    st.session_state.chat_history.append(("assistant", answer))

                except Exception as e:
                    error_msg = f"❌ 出错了: {str(e)}"
                    st.error(error_msg)
                    st.session_state.chat_history.append(("assistant", error_msg))


# ================================================================
# Tab 2: 文档上传
# ================================================================

with tab2:
    st.header("📄 文档上传")

    kb_for_upload = st.text_input("目标知识库", value=st.session_state.selected_kb)

    uploaded_files = st.file_uploader(
        "拖拽或选择文件上传",
        type=["pdf", "docx", "pptx", "xlsx", "txt", "md", "csv", "json", "py", "js", "html", "css"],
        accept_multiple_files=True,
        help="支持 PDF、Word、PPT、Excel、Markdown、TXT、代码文件等",
    )

    if uploaded_files:
        if st.button("🚀 开始索引", type="primary", use_container_width=True):
            progress = st.progress(0)
            status_text = st.empty()

            results = []
            total = len(uploaded_files)

            for i, uploaded_file in enumerate(uploaded_files):
                status_text.text(f"处理中 ({i+1}/{total}): {uploaded_file.name}")

                # 保存到临时文件
                with tempfile.NamedTemporaryFile(
                    delete=False, suffix=Path(uploaded_file.name).suffix
                ) as tmp:
                    tmp.write(uploaded_file.getvalue())
                    tmp_path = tmp.name

                try:
                    result = pipeline.index_file(tmp_path, kb_name=kb_for_upload)
                    results.append(result)

                    if result["status"] == "ok":
                        st.success(f"✅ {uploaded_file.name} — {result['chunks']} chunks ({result['timing'].get('total_ms', 0):.0f}ms)")
                    else:
                        st.warning(f"⚠️ {uploaded_file.name} — {result.get('message', '未知错误')}")
                except Exception as e:
                    import traceback
                    st.error(f"❌ {uploaded_file.name} — {str(e)}")
                    with st.expander("详细错误信息"):
                        st.code(traceback.format_exc())
                finally:
                    os.unlink(tmp_path)

                progress.progress((i + 1) / total)

            status_text.text(f"完成！{sum(1 for r in results if r['status'] == 'ok')}/{total} 文件索引成功")
            st.rerun()


# ================================================================
# Tab 3: 知识检索
# ================================================================

with tab3:
    st.header("🔍 知识检索（不含 LLM 生成）")

    search_query = st.text_input("搜索关键词", placeholder="输入检索内容...")

    col1, col2 = st.columns(2)
    with col1:
        search_kb = st.text_input("知识库", value=st.session_state.selected_kb)
    with col2:
        search_top_k = st.number_input("返回数量", 1, 50, 10)

    if st.button("🔍 搜索", type="primary") and search_query:
        with st.spinner("检索中..."):
            try:
                retrieval_result = pipeline.retrieval_pipeline.search(
                    query=search_query,
                    kb_names=[search_kb],
                    top_k=search_top_k,
                    enable_rewrite=False,
                    enable_rerank=True,
                )

                docs = retrieval_result["documents"]
                timing = retrieval_result.get("timing", {})

                st.info(f"共找到 {len(docs)} 条结果 ({timing.get('total_ms', 0):.0f}ms)")

                for i, (doc, score) in enumerate(docs, 1):
                    source = doc.metadata.get("source", "未知")
                    source_name = source.split("/")[-1].split("\\")[-1] if source else "未知"
                    page = doc.metadata.get("page_number")

                    with st.container(border=True):
                        title = f"**{i}. {source_name}**"
                        if page:
                            title += f" — 第{page}页"
                        title += f" (相关度: {score:.4f})"
                        st.markdown(title)
                        st.text(doc.page_content[:500])

            except Exception as e:
                st.error(f"检索失败: {str(e)}")

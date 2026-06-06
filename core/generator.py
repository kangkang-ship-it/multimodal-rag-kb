"""
LLM 生成器 — 多模型支持（DeepSeek/Zhipu/DashScope）+ Prompt 模板。
支持同步和流式 (SSE) 两种生成模式。
"""

from __future__ import annotations

from typing import Any, Iterator

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI
from loguru import logger

from config.settings import settings


# ================================================================
# Prompt 模板 — 中文优化
# ================================================================

QA_SYSTEM_PROMPT = """你是一个专业的个人知识库问答助手。你的任务是基于提供的知识库内容回答用户问题。

## 回答规则
1. **基于知识库**: 严格基于下方「参考内容」回答问题，不要编造未在参考内容中出现的信息。
2. **引用来源**: 回答中标注信息来源，格式为 [来源: 文件名 第X页] 或 [来源: 文件名]。
3. **承认不知**: 如果参考内容不足以回答问题，请明确告知用户，不要猜测。
4. **结构化**: 使用清晰的结构组织回答（要点、步骤、表格等，视情况而定）。
5. **语言风格**: 使用与用户提问相同的语言，保持专业、准确、简洁。

## 参考内容
{context}

## 对话历史
{chat_history}

请基于以上参考内容回答用户问题。"""

CONDENSE_QUESTION_PROMPT = """结合对话历史，将用户的跟进问题重新表述为一个独立的、完整的问题。

对话历史:
{chat_history}

跟进问题: {question}
独立问题:"""

HYDE_PROMPT = """你是一个知识库助手。请根据以下问题，写一段假设性的回答（即使你不确定答案，也请写一个看起来合理的回答段落）。

问题: {question}

假设性回答（一段文字即可）:"""

QUERY_REWRITE_PROMPT = """将以下问题改写为 2-3 个不同角度的查询，用于在知识库中检索相关信息。每行一个查询，不要编号。

原始问题: {question}

改写查询:"""


# ================================================================
# LLM 工厂 — 按提供商创建模型实例
# ================================================================

class GeneratorFactory:
    """LLM 生成器工厂，根据配置创建对应的模型实例。"""

    @staticmethod
    def create(
        provider: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout: int | None = None,
        streaming: bool = False,
    ) -> BaseChatModel:
        """创建 LLM 实例。

        Args:
            provider: "deepseek" | "zhipu" | "dashscope"
            model: 模型名称。不传则使用默认模型。
            temperature: 温度参数。
            max_tokens: 最大输出 token 数。
            timeout: 超时时间（秒）。
            streaming: 是否启用流式输出。

        Returns:
            LangChain BaseChatModel 实例。
        """
        provider = provider or settings.default_llm_provider
        temperature = temperature if temperature is not None else settings.llm_temperature
        max_tokens = max_tokens or settings.llm_max_tokens
        timeout = timeout or settings.llm_timeout

        if provider == "deepseek":
            return ChatOpenAI(
                model=model or settings.deepseek_model,
                api_key=settings.deepseek_api_key,
                base_url=settings.deepseek_base_url,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout,
                streaming=streaming,
            )

        elif provider == "zhipu":
            try:
                from langchain_zhipuai import ChatZhipuAI
                return ChatZhipuAI(
                    model=model or settings.zhipu_model,
                    api_key=settings.zhipu_api_key,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=timeout,
                    streaming=streaming,
                )
            except ImportError:
                logger.warning("langchain-zhipuai 未安装，使用 OpenAI 兼容模式")
                return ChatOpenAI(
                    model=model or settings.zhipu_model,
                    api_key=settings.zhipu_api_key,
                    base_url=settings.zhipu_base_url,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    timeout=timeout,
                    streaming=streaming,
                )

        elif provider == "dashscope":
            return ChatOpenAI(
                model=model or settings.dashscope_model,
                api_key=settings.dashscope_api_key,
                base_url=settings.dashscope_base_url,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout,
                streaming=streaming,
            )

        else:
            raise ValueError(f"不支持的 LLM 提供商: {provider}")

    @staticmethod
    def create_default(streaming: bool = False) -> BaseChatModel:
        """使用默认配置创建 LLM。"""
        return GeneratorFactory.create(streaming=streaming)


# ================================================================
# RAG 生成器 — 上下文组装 + LLM 调用
# ================================================================

class RAGGenerator:
    """RAG 生成器 — 将检索到的文档上下文注入 Prompt，调用 LLM 生成回答。

    支持:
    - 同步生成 (generate)
    - 流式生成 (generate_stream)
    - 多模型切换
    - 自动 Token 预算管理（上下文过长时截断）
    """

    def __init__(
        self,
        llm: BaseChatModel | None = None,
        provider: str | None = None,
    ):
        self._llm = llm or GeneratorFactory.create(provider=provider, streaming=False)
        self._streaming_llm: BaseChatModel | None = None
        self._provider = provider

    @property
    def llm(self) -> BaseChatModel:
        return self._llm

    @property
    def streaming_llm(self) -> BaseChatModel:
        if self._streaming_llm is None:
            self._streaming_llm = GeneratorFactory.create(
                provider=self._provider, streaming=True
            )
        return self._streaming_llm

    def generate(
        self,
        question: str,
        documents: list[tuple[Any, float]],
        chat_history: list[dict[str, str]] | None = None,
        provider: str | None = None,
    ) -> dict[str, Any]:
        """同步生成回答。

        Args:
            question: 用户问题。
            documents: 检索到的 (Document, score) 列表。
            chat_history: 对话历史 [{"role": "user/assistant", "content": "..."}]
            provider: 模型提供商覆盖。

        Returns:
            {"answer": str, "sources": [...], "tokens_used": int}
        """
        llm = GeneratorFactory.create(provider=provider) if provider else self.llm
        context = self._build_context(documents)
        history = self._format_history(chat_history or [])

        # 对话压缩：有历史时将跟进问题转为独立问题
        standalone_question = question
        if chat_history:
            standalone_question = self._condense_question(question, chat_history, llm)

        prompt = QA_SYSTEM_PROMPT.format(
            context=context,
            chat_history=history,
        )

        messages = [SystemMessage(content=prompt), HumanMessage(content=standalone_question)]
        response = llm.invoke(messages)
        answer = response.content if hasattr(response, "content") else str(response)

        sources = self._extract_sources(documents)

        return {
            "answer": answer,
            "sources": sources,
            "tokens_used": getattr(response, "usage_metadata", {}).get("total_tokens", 0),
        }

    def generate_stream(
        self,
        question: str,
        documents: list[tuple[Any, float]],
        chat_history: list[dict[str, str]] | None = None,
        provider: str | None = None,
    ) -> Iterator[str]:
        """流式生成回答（用于 SSE）。

        Yields:
            增量文本片段。
        """
        llm = (
            GeneratorFactory.create(provider=provider, streaming=True)
            if provider
            else self.streaming_llm
        )
        context = self._build_context(documents)
        history = self._format_history(chat_history or [])

        # 对话压缩：有历史时将跟进问题转为独立问题
        sync_llm = GeneratorFactory.create(provider=provider) if provider else self.llm
        standalone_question = (
            self._condense_question(question, chat_history, sync_llm)
            if chat_history else question
        )

        prompt = QA_SYSTEM_PROMPT.format(
            context=context,
            chat_history=history,
        )

        messages = [SystemMessage(content=prompt), HumanMessage(content=standalone_question)]

        for chunk in llm.stream(messages):
            content = chunk.content if hasattr(chunk, "content") else str(chunk)
            if content:
                yield content

    def generate_with_web_search(
        self,
        question: str,
        documents: list[tuple[Any, float]],
        web_results: list[dict[str, str]] | None = None,
        chat_history: list[dict[str, str]] | None = None,
    ) -> dict[str, Any]:
        """结合知识库和 Web 搜索结果生成回答。

        Args:
            question: 用户问题。
            documents: 本地知识库检索结果。
            web_results: Tavily Web 搜索结果 [{"title": ..., "content": ..., "url": ...}].
            chat_history: 对话历史。

        Returns:
            同 generate()。
        """
        context_parts = ["## 本地知识库\n" + self._build_context(documents)]

        if web_results:
            web_context = "## 网络搜索结果\n\n"
            for i, r in enumerate(web_results, 1):
                web_context += f"**{i}. {r.get('title', '无标题')}**\n{r.get('content', '')}\n来源: {r.get('url', '')}\n\n"
            context_parts.append(web_context)

        # 临时修改 Prompt 使其包含网络来源
        prompt_with_web = QA_SYSTEM_PROMPT.replace(
            "## 参考内容\n{context}",
            "## 参考内容\n{context}\n\n注意: 参考内容可能包含网络搜索结果，请区分来源。",
        )

        history = self._format_history(chat_history or [])
        prompt = prompt_with_web.format(
            context="\n\n".join(context_parts),
            chat_history=history,
        )

        messages = [SystemMessage(content=prompt), HumanMessage(content=question)]
        response = self.llm.invoke(messages)
        answer = response.content if hasattr(response, "content") else str(response)

        sources = self._extract_sources(documents)
        if web_results:
            for r in web_results:
                sources.append({
                    "content": r.get("content", "")[:200],
                    "source_name": r.get("title", "网页"),
                    "source_type": "web",
                    "url": r.get("url", ""),
                    "score": 0,
                })

        return {
            "answer": answer,
            "sources": sources,
            "tokens_used": getattr(response, "usage_metadata", {}).get("total_tokens", 0),
        }

    # ---- 辅助方法 ----

    @staticmethod
    def _condense_question(
        question: str,
        chat_history: list[dict[str, str]],
        llm: BaseChatModel,
    ) -> str:
        """将多轮对话中的跟进问题压缩为独立问题。"""
        if not chat_history:
            return question
        try:
            history_text = "\n".join(
                f"{'用户' if t['role'] == 'user' else '助手'}: {t['content']}"
                for t in chat_history[-6:]
            )
            prompt = CONDENSE_QUESTION_PROMPT.format(
                chat_history=history_text,
                question=question,
            )
            response = llm.invoke(prompt)
            condensed = response.content if hasattr(response, "content") else str(response)
            return condensed.strip() or question
        except Exception:
            return question

    @staticmethod
    def _build_context(documents: list[tuple[Any, float]], max_chars: int = 8000) -> str:
        """构建上下文文本，按分数排序并截断到合理长度。

        Args:
            documents: (Document, score) 列表。
            max_chars: 最大字符数（防止超过 LLM 上下文窗口）。
        """
        parts: list[str] = []
        total_chars = 0

        for i, (doc, score) in enumerate(documents, 1):
            source = doc.metadata.get("source", "未知来源")
            source_name = source.split("/")[-1].split("\\")[-1] if source else "未知"
            page = doc.metadata.get("page_number", "")

            header = f"### 参考片段 {i} (相关度: {score:.2f})"
            if page:
                header += f" — {source_name} 第{page}页"
            else:
                header += f" — {source_name}"

            chunk_text = doc.page_content
            header_len = len(header) + 4

            if total_chars + header_len + len(chunk_text) > max_chars:
                remaining = max_chars - total_chars - header_len - 20
                if remaining > 100:
                    chunk_text = chunk_text[:remaining] + "..."
                else:
                    break

            parts.append(f"{header}\n{chunk_text}\n")
            total_chars += len(parts[-1])

        return "\n".join(parts) if parts else "（无参考内容）"

    @staticmethod
    def _format_history(chat_history: list[dict[str, str]], max_turns: int = 6) -> str:
        """格式化对话历史为文本。"""
        if not chat_history:
            return "（无对话历史）"

        recent = chat_history[-max_turns:]
        lines = []
        for turn in recent:
            role = "用户" if turn.get("role") == "user" else "助手"
            content = turn.get("content", "")
            # 截断过长消息
            if len(content) > 500:
                content = content[:500] + "..."
            lines.append(f"**{role}**: {content}")
        return "\n".join(lines)

    @staticmethod
    def _extract_sources(documents: list[tuple[Any, float]]) -> list[dict[str, Any]]:
        """从检索文档中提取来源信息。"""
        sources = []
        seen = set()
        for doc, score in documents:
            source_name = doc.metadata.get("source", "未知")
            source_name = source_name.split("/")[-1].split("\\")[-1]
            source_key = f"{source_name}:{doc.metadata.get('page_number', '')}"
            if source_key not in seen:
                seen.add(source_key)
                sources.append({
                    "content": doc.page_content[:300] + ("..." if len(doc.page_content) > 300 else ""),
                    "source_name": source_name,
                    "source_type": doc.metadata.get("source_type", "unknown"),
                    "page_number": doc.metadata.get("page_number"),
                    "score": round(score, 4),
                    "chunk_id": doc.metadata.get("chunk_id", ""),
                })
        return sources

"""
模型注册表 — 管理所有可用的 LLM 和 Embedding 模型及其能力。
UI 可从此处动态生成模型选择下拉列表。
"""

from dataclasses import dataclass, field
from typing import Literal


@dataclass
class LLMModel:
    """LLM 模型描述。"""
    provider: str
    model_name: str
    display_name: str
    description: str
    max_context_tokens: int
    supports_vision: bool = False
    supports_function_calling: bool = False
    is_default: bool = False


@dataclass
class EmbeddingModel:
    """Embedding 模型描述。"""
    provider: str
    model_name: str
    display_name: str
    description: str
    dimension: int
    is_default: bool = False


class ModelRegistry:
    """所有可用模型的中央注册表。"""

    # ================================================================
    # LLM 模型
    # ================================================================
    LLM_MODELS: list[LLMModel] = [
        LLMModel(
            provider="deepseek",
            model_name="deepseek-chat",
            display_name="DeepSeek V3",
            description="DeepSeek 最新对话模型，64K 上下文，高性价比",
            max_context_tokens=64000,
            is_default=True,
        ),
        LLMModel(
            provider="zhipu",
            model_name="glm-4-flash",
            display_name="智谱 GLM-4-Flash",
            description="智谱免费快速模型，128K 上下文，支持视觉和工具调用",
            max_context_tokens=128000,
            supports_vision=True,
            supports_function_calling=True,
        ),
        LLMModel(
            provider="zhipu",
            model_name="glm-4-plus",
            display_name="智谱 GLM-4-Plus",
            description="智谱旗舰模型，128K 上下文，最强推理能力",
            max_context_tokens=128000,
            supports_vision=True,
            supports_function_calling=True,
        ),
        LLMModel(
            provider="dashscope",
            model_name="qwen-plus",
            display_name="通义千问 Plus",
            description="阿里云中档模型，131K 上下文，中文优化",
            max_context_tokens=131072,
            supports_function_calling=True,
        ),
        LLMModel(
            provider="dashscope",
            model_name="qwen-max",
            display_name="通义千问 Max",
            description="阿里云旗舰模型，33K 上下文，最强复杂推理",
            max_context_tokens=32768,
            supports_function_calling=True,
        ),
    ]

    # ================================================================
    # Embedding 模型
    # ================================================================
    EMBEDDING_MODELS: list[EmbeddingModel] = [
        EmbeddingModel(
            provider="dashscope",
            model_name="text-embedding-v3",
            display_name="通义文本向量 V3",
            description="阿里云 Embedding，1024维，中文优化",
            dimension=1024,
            is_default=True,
        ),
        EmbeddingModel(
            provider="zhipu",
            model_name="embedding-2",
            display_name="智谱 Embedding-2",
            description="智谱 Embedding，1024维",
            dimension=1024,
        ),
        EmbeddingModel(
            provider="local",
            model_name="BAAI/bge-small-zh-v1.5",
            display_name="BGE-Small-ZH (本地)",
            description="本地运行，512维，无需API，CPU友好",
            dimension=512,
        ),
        EmbeddingModel(
            provider="local",
            model_name="BAAI/bge-large-zh-v1.5",
            display_name="BGE-Large-ZH (本地)",
            description="本地运行，1024维，精度更高，需更多内存",
            dimension=1024,
        ),
    ]

    # ================================================================
    # 查询方法
    # ================================================================
    @classmethod
    def get_llm_models(cls, provider: str | None = None) -> list[LLMModel]:
        """获取 LLM 模型列表，可按提供商过滤。"""
        if provider:
            return [m for m in cls.LLM_MODELS if m.provider == provider]
        return cls.LLM_MODELS

    @classmethod
    def get_embedding_models(cls, provider: str | None = None) -> list[EmbeddingModel]:
        """获取 Embedding 模型列表，可按提供商过滤。"""
        if provider:
            return [m for m in cls.EMBEDDING_MODELS if m.provider == provider]
        return cls.EMBEDDING_MODELS

    @classmethod
    def get_llm_model(cls, provider: str, model_name: str) -> LLMModel | None:
        """按提供商和模型名查找 LLM 模型。"""
        for m in cls.LLM_MODELS:
            if m.provider == provider and m.model_name == model_name:
                return m
        return None

    @classmethod
    def get_embedding_model(cls, provider: str, model_name: str) -> EmbeddingModel | None:
        """按提供商和模型名查找 Embedding 模型。"""
        for m in cls.EMBEDDING_MODELS:
            if m.provider == provider and m.model_name == model_name:
                return m
        return None

    @classmethod
    def get_default_llm(cls) -> LLMModel:
        """获取默认 LLM 模型。"""
        for m in cls.LLM_MODELS:
            if m.is_default:
                return m
        return cls.LLM_MODELS[0]

    @classmethod
    def get_default_embedding(cls) -> EmbeddingModel:
        """获取默认 Embedding 模型。"""
        for m in cls.EMBEDDING_MODELS:
            if m.is_default:
                return m
        return cls.EMBEDDING_MODELS[0]

    @classmethod
    def get_provider_display_name(cls, provider: str) -> str:
        """获取提供商的中文显示名。"""
        names = {
            "deepseek": "DeepSeek",
            "zhipu": "智谱 AI",
            "dashscope": "阿里百炼",
            "local": "本地模型",
        }
        return names.get(provider, provider)

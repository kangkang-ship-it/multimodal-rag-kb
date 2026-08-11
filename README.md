# 📚 多模态 RAG 知识库问答系统

面向个人的 RAG（Retrieval-Augmented Generation）知识库问答系统，支持 PDF、Word、PPT、Excel、Markdown、TXT、CSV、JSON、代码等文档格式的智能检索与问答。

## 1. 项目解决什么问题

- 📄 **文档太多，找不到信息** — 将自己的文档上传到知识库，用自然语言提问即可精准定位答案
- 🔍 **关键词搜索不够智能** — 基于语义的混合检索，理解你的问题含义而非机械匹配关键词
- 📎 **AI 回答无据可查** — 每个答案都附带引用来源（文件名、相关度分数），可追溯到原始文档
- 🔒 **数据隐私** — 所有数据存储在本地，无需上传到第三方云服务
- 🚀 **一键部署** — 支持 Docker 一键启动，也支持手动启动，零外部数据库依赖

## ✨ 主要功能

| 模块 | 说明 |
|------|------|
| 📄 **文档解析** | 支持 PDF、Word(.docx)、PPT(.pptx)、Excel(.xlsx)、Markdown、TXT、CSV、JSON、代码文件等 |
| 🔍 **混合检索** | 向量检索 (ChromaDB) + BM25 稀疏检索 + RRF 融合 |
| 🎯 **重排序** | BGE Reranker Cross-Encoder 精排，提升检索精度 |
| 🧠 **查询重写** | HyDE（假设性文档嵌入）+ 多查询扩展，提升召回率 |
| 💬 **多轮对话** | 基于会话的对话记忆，支持长期上下文 |
| 🌐 **网页搜索增强** | 可选 Tavily Web 搜索，联网补充知识 |
| 🚀 **流式输出** | SSE 流式生成，实时返回答案 |
| 🏷️ **来源追溯** | 自动标注引用来源（文件名、页码、相关度） |
| ⚡ **Embedding 缓存** | 基于内容哈希的 SQLite 缓存，增量索引去重 |
| 🔌 **多模型支持** | DeepSeek / 智谱 GLM / 阿里百炼（千问）可切换 |

## 🏗️ 系统架构

```
┌─────────────────────────────────────────────────────┐
│                    Streamlit UI                     │
│               (问答 / 上传 / 检索)                     │
└──────────────────────┬──────────────────────────────┘
                       │
┌──────────────────────┴──────────────────────────────┐
│                  FastAPI 后端                         │
│            (REST API / SSE 流式 / 管理)                │
└──────────────────────┬──────────────────────────────┘
                       │
┌──────────────────────┴──────────────────────────────┐
│                  RAG 核心管线                          │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐           │
│  │ 查询重写  │→│ 混合检索  │→│ 重排序    │→ LLM 生成  │
│  │ HyDE     │  │向量+BM25 │  │BGE Rerank│           │
│  └──────────┘  └──────────┘  └──────────┘           │
└──────────────────────┬──────────────────────────────┘
                       │
┌──────────────────────┴──────────────────────────────┐
│                  存储层                               │
│  ┌────────────┐  ┌──────────┐  ┌────────────────┐   │
│  │ ChromaDB   │  │ BM25 索引 │  │ Embedding 缓存  │   │
│  │ (稠密向量)  │  │ (稀疏检索) │  │ (SQLite)       │   │
│  └────────────┘  └──────────┘  └────────────────┘   │
└─────────────────────────────────────────────────────┘
```

## 🚀 快速开始

### 环境要求

- Python 3.11+
- Windows / macOS / Linux

### 安装

```bash
# 克隆仓库
git clone https://github.com/kangkang-ship-it/multimodal-rag-kb.git
cd multimodal-rag-kb

# 创建虚拟环境（推荐）
python -m venv venv
source venv/bin/activate  # Linux/macOS
# 或
venv\Scripts\activate     # Windows

# 安装依赖
pip install -r requirements.txt
```

### 配置 API Key

```bash
# 复制环境变量模板
cp .env.example .env

# 编辑 .env，填入你的 API Key
# 至少配置一个 LLM 提供商（如 DeepSeek）
# Embedding 可选：不配置则自动使用本地 BGE 模型
```

支持的服务商：

| 服务商 | 需要配置的变量 | 获取地址 |
|--------|--------------|---------|
| DeepSeek | `DEEPSEEK_API_KEY` | https://platform.deepseek.com |
| 智谱 AI | `ZHIPU_API_KEY` | https://open.bigmodel.cn |
| 阿里百炼 | `DASHSCOPE_API_KEY` | https://dashscope.aliyun.com |
| Tavily (Web搜索) | `TAVILY_API_KEY` | https://tavily.com |

### 启动

**方式一：Docker 一键启动（推荐）**

```bash
# 确保已配置 .env 文件中的 API Key
docker compose up -d
```

打开浏览器访问 **http://localhost:8501**。

**方式二：手动启动**

```bash
# 终端 1 — 后端 API
uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload

# 终端 2 — 前端 UI
streamlit run ui/app.py --server.port 8501
```

打开浏览器访问 **http://127.0.0.1:8501**。

> 💡 国内用户可在 `.env` 中设置 `HF_ENDPOINT=https://hf-mirror.com` 加速 HuggingFace 模型下载。

## 📖 使用指南

### 1. 上传文档

进入「📄 文档上传」标签页，选择或拖拽文件上传，点击「开始索引」。

支持的格式：PDF、Word(.docx)、PPT(.pptx)、Excel(.xlsx)、Markdown(.md)、TXT、CSV、JSON、代码文件(.py/.js/.java/.cpp 等)

### 2. 智能问答

进入「💬 智能问答」标签页，输入问题即可基于知识库内容获得回答。

### 3. 知识检索

进入「🔍 知识检索」标签页，纯检索模式（不含 LLM 生成），查看相关文档片段。

## 📊 输入输出示例

### 5.1 文档上传 & 问答

**上传文档**：`test_doc.md`（Python 编程指南）

**提问**：*Python 由谁创建的？*

**响应**：
```json
{
  "answer": "Python 是由 Guido van Rossum 在 1991 年创建的。",
  "sources": [
    {
      "source_name": "test_doc.md",
      "content": "# Python 编程指南\n\n## Python 简介\nPython 是一种解释型...由 Guido van Rossum 于 1991 年首次发布...",
      "score": 0.92
    }
  ],
  "timing": {
    "retrieval_ms": 320,
    "generation_ms": 1500,
    "total_ms": 1820
  }
}
```

### 5.2 知识检索（不含 LLM）

**请求**：
```
POST /api/v1/search
{
  "query": "Python 常用库有哪些",
  "kb_names": ["default"],
  "top_k": 5
}
```

**响应**：
```json
{
  "query": "Python 常用库有哪些",
  "results": [
    {
      "content": "## 常用库\n- NumPy：科学计算基础库\n- Pandas：数据分析和处理...",
      "source_name": "test_doc.md",
      "source_type": "markdown",
      "score": 0.87
    }
  ],
  "total": 1,
  "timing": {"total_ms": 45}
}
```

### 5.3 健康检查

**请求**：`GET /api/v1/health`

**响应**：
```json
{
  "status": "ok",
  "version": "0.1.0",
  "available_llm_providers": ["deepseek", "dashscope"],
  "available_embedding_providers": ["local", "dashscope"],
  "knowledge_bases": 1,
  "cache_entries": 15
}
```

### 5.4 多轮对话示例

| 轮次 | 用户 | AI 助手 |
|------|------|---------|
| 1 | Python 有哪些常用库？ | Python 常用库包括 NumPy（科学计算）、Pandas（数据分析）、Matplotlib（可视化）、Scikit-learn（机器学习）等。 |
| 2 | 第二个是做什么用的？ | Pandas 用于数据分析和处理，提供 DataFrame 等数据结构，方便进行数据清洗、转换和统计分析。 |

> 系统通过对话记忆实现了多轮上下文理解，第二轮无需重复指定"Python 常用库"的上下文。

## 📁 项目结构

```
├── api/                  # FastAPI 后端
│   ├── main.py           # 应用入口、生命周期
│   ├── routes.py         # REST API 路由
│   ├── schemas.py        # Pydantic 请求/响应模型
│   └── client.py         # Streamlit 调用后端的 HTTP 客户端
├── config/               # 配置管理
│   ├── settings.py       # 全局配置（.env 加载）
│   └── model_registry.py # 模型注册表
├── core/                 # RAG 核心模块
│   ├── pipeline.py       # 端到端管线编排
│   ├── loader.py         # 文档加载器（PDF/Office/Text）
│   ├── chunker.py        # 智能分块策略
│   ├── embedder.py       # Embedding 向量化（云端+本地）
│   ├── store.py          # 向量存储 + BM25 索引
│   ├── retriever.py      # 混合检索 + 重排序
│   ├── generator.py      # LLM 生成器 + Prompt
│   └── memory.py         # 对话记忆管理
├── ui/                   # 前端界面
│   └── app.py            # Streamlit 应用
├── tests/                # 单元测试 + API 测试
├── eval.py               # RAG 效果测评
├── storage/              # 本地数据存储
├── Dockerfile            # Docker 镜像构建
├── docker-compose.yml    # Docker 一键编排
├── .dockerignore         # Docker 构建排除
├── requirements.txt      # 依赖清单
└── .env.example          # 环境变量模板
```

## 🧪 测试

```bash
pytest tests/ -v
```

## 📊 测评

```bash
# 从知识库自动生成测试集
python eval.py --kb default --generate 20 --output test_set.json

# 运行测评
python eval.py --test-set test_set.json --kb default --output report.md
```

## 📄 License

MIT License

## ⚠️ 安全提醒

- **不要将 `.env` 文件提交到 Git**（已在 `.gitignore` 中排除）
- API Key 是敏感信息，泄露可能导致费用损失
- 建议生产环境限制 CORS 来源

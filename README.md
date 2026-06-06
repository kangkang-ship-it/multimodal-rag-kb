# 📚 多模态 RAG 知识库问答系统

面向个人的多模态 RAG（Retrieval-Augmented Generation）知识库问答系统，支持 PDF、Word、PPT、Excel、Markdown、图片、代码等多种格式文档的智能检索与问答。

## ✨ 功能特性

| 模块 | 说明 |
|------|------|
| 📄 **多模态文档解析** | 支持 PDF、Word(.docx)、PPT(.pptx)、Excel(.xlsx)、Markdown、TXT、代码文件等 |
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
git clone https://github.com/your-username/multimodal-rag-kb.git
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
# 至少配置一个 LLM 提供商和一个 Embedding 提供商
```

支持的服务商：

| 服务商 | 需要配置的变量 | 获取地址 |
|--------|--------------|---------|
| DeepSeek | `DEEPSEEK_API_KEY` | https://platform.deepseek.com |
| 智谱 AI | `ZHIPU_API_KEY` | https://open.bigmodel.cn |
| 阿里百炼 | `DASHSCOPE_API_KEY` | https://dashscope.aliyun.com |
| Tavily (Web搜索) | `TAVILY_API_KEY` | https://tavily.com |

### 启动

```bash
# 终端 1 — 后端 API
uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload

# 终端 2 — 前端 UI
streamlit run ui/app.py --server.port 8501
```

打开浏览器访问 **http://127.0.0.1:8501**

## 📖 使用指南

### 1. 上传文档

进入「📄 文档上传」标签页，选择或拖拽文件上传，点击「开始索引」。

支持的格式：PDF、Word(.docx)、PPT(.pptx)、Excel(.xlsx)、Markdown(.md)、TXT、CSV、JSON、代码文件(.py/.js/.java/.cpp 等)

### 2. 智能问答

进入「💬 智能问答」标签页，输入问题即可基于知识库内容获得回答。

### 3. 知识检索

进入「🔍 知识检索」标签页，纯检索模式（不含 LLM 生成），查看相关文档片段。

## 📁 项目结构

```
├── api/                  # FastAPI 后端
│   ├── main.py           # 应用入口、生命周期
│   ├── routes.py         # REST API 路由
│   └── schemas.py        # Pydantic 请求/响应模型
├── config/               # 配置管理
│   ├── settings.py       # 全局配置（.env 加载）
│   └── model_registry.py # 模型注册表
├── core/                 # RAG 核心模块
│   ├── pipeline.py       # 端到端管线编排
│   ├── loader.py         # 多模态文档加载器
│   ├── chunker.py        # 智能分块策略
│   ├── embedder.py       # Embedding 向量化
│   ├── store.py          # 向量存储 + BM25 索引
│   ├── retriever.py      # 混合检索 + 重排序
│   ├── generator.py      # LLM 生成器 + Prompt
│   └── memory.py         # 对话记忆管理
├── ui/                   # 前端界面
│   └── app.py            # Streamlit 应用
├── eval.py               # RAG 效果测评
├── tests/                # 单元测试
├── storage/              # 本地数据存储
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

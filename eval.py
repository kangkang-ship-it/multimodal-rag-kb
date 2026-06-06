"""
RAG 效果测评模块 — 覆盖检索质量和生成质量两个维度。

检索指标: Recall@K, MRR, NDCG@K
生成指标: Faithfulness (忠实度), AnswerRelevancy (答案相关性),
         ContextPrecision (上下文精度), ContextRecall (上下文召回)

使用 RAGAS 框架进行计算（如已安装），否则使用简化实现。
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger


# ================================================================
# 数据结构
# ================================================================

@dataclass
class EvalSample:
    """单条测评样本。"""
    question: str
    ground_truth: str  # 参考答案
    contexts: list[str] = field(default_factory=list)  # 检索到的上下文
    answer: str = ""  # 系统生成的回答
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class RetrievalMetrics:
    """检索质量指标。"""
    recall_at_k: dict[int, float] = field(default_factory=dict)  # {k: score}
    mrr: float = 0.0
    ndcg_at_k: dict[int, float] = field(default_factory=dict)
    precision_at_k: dict[int, float] = field(default_factory=dict)


@dataclass
class GenerationMetrics:
    """生成质量指标。"""
    faithfulness: float = 0.0  # 忠实度：回答是否基于上下文
    answer_relevancy: float = 0.0  # 答案相关性
    context_precision: float = 0.0  # 上下文精度
    context_recall: float = 0.0  # 上下文召回


@dataclass
class EvalResult:
    """完整测评结果。"""
    retrieval: RetrievalMetrics = field(default_factory=RetrievalMetrics)
    generation: GenerationMetrics = field(default_factory=GenerationMetrics)
    avg_latency_ms: float = 0.0
    num_samples: int = 0
    details: list[dict[str, Any]] = field(default_factory=list)


# ================================================================
# 检索测评
# ================================================================

class RetrievalEvaluator:
    """检索质量评估器。

    评估指标:
    - Recall@K: Top-K 结果中包含正确答案的比例
    - MRR (Mean Reciprocal Rank): 第一个相关文档排名的倒数均值
    - NDCG@K: 归一化折损累积增益
    - Precision@K: Top-K 结果中相关文档的比例
    """

    def __init__(self, ks: list[int] | None = None):
        self.ks = ks or [1, 3, 5, 10]

    def evaluate(
        self,
        samples: list[EvalSample],
        relevance_fn=None,
    ) -> RetrievalMetrics:
        """评估检索质量。

        Args:
            samples: 测评样本列表。
            relevance_fn: 判断文档是否相关的函数 (context, ground_truth) -> bool。
                          默认使用简单的关键词重叠判断。

        Returns:
            RetrievalMetrics。
        """
        if not samples:
            return RetrievalMetrics()

        relevance = relevance_fn or self._default_relevance

        max_k = max(self.ks)
        recalls: dict[int, list[float]] = {k: [] for k in self.ks}
        precisions: dict[int, list[float]] = {k: [] for k in self.ks}
        ndcgs: dict[int, list[float]] = {k: [] for k in self.ks}
        reciprocal_ranks: list[float] = []

        for sample in samples:
            if not sample.contexts:
                continue

            # 计算每个上下文的相关性
            rel_scores = [
                1.0 if relevance(ctx, sample.ground_truth) else 0.0
                for ctx in sample.contexts
            ]

            # Recall@K & Precision@K
            total_relevant = 1.0  # 假设至少有一个相关（ground_truth本身）
            for k in self.ks:
                top_k_rel = sum(rel_scores[:k])
                recalls[k].append(min(top_k_rel / total_relevant, 1.0))
                precisions[k].append(top_k_rel / min(k, len(rel_scores)))

            # MRR
            rr = 0.0
            for i, rel in enumerate(rel_scores, 1):
                if rel > 0:
                    rr = 1.0 / i
                    break
            reciprocal_ranks.append(rr)

            # NDCG@K
            for k in self.ks:
                dcg = sum(
                    rel_scores[i] / math.log2(i + 2)
                    for i in range(min(k, len(rel_scores)))
                )
                # 理想 DCG（假设所有相关文档排名第一）
                idcg = sum(
                    1.0 / math.log2(i + 2)
                    for i in range(min(k, max(1, int(total_relevant))))
                )
                ndcgs[k].append(dcg / idcg if idcg > 0 else 0.0)

        return RetrievalMetrics(
            recall_at_k={k: self._mean(v) for k, v in recalls.items()},
            mrr=self._mean(reciprocal_ranks),
            ndcg_at_k={k: self._mean(v) for k, v in ndcgs.items()},
            precision_at_k={k: self._mean(v) for k, v in precisions.items()},
        )

    @staticmethod
    def _default_relevance(context: str, ground_truth: str) -> bool:
        """默认相关性判断：基于关键词重叠。"""
        gt_words = set(ground_truth.lower().split())
        ctx_words = set(context.lower().split())
        if not gt_words:
            return False
        overlap = len(gt_words & ctx_words) / len(gt_words)
        return overlap > 0.3

    @staticmethod
    def _mean(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0


# ================================================================
# 生成测评
# ================================================================

class GenerationEvaluator:
    """生成质量评估器。

    使用 RAGAS 框架评估:
    - Faithfulness: 回答中的陈述是否都能在上下文中找到依据
    - Answer Relevancy: 回答是否与问题相关
    - Context Precision: 检索到的上下文是否精确
    - Context Recall: 是否检索到了回答所需的所有信息
    """

    def __init__(self, llm=None, embedder=None):
        """初始化。

        Args:
            llm: LangChain LLM 实例（用于 RAGAS 评估）。
            embedder: LangChain Embeddings 实例。
        """
        self._llm = llm
        self._embedder = embedder

    def evaluate(self, samples: list[EvalSample]) -> GenerationMetrics:
        """评估生成质量。"""
        if not samples:
            return GenerationMetrics()

        try:
            return self._evaluate_with_ragas(samples)
        except ImportError:
            logger.warning("RAGAS 未安装，使用简化评估。安装: pip install ragas")
            return self._evaluate_simple(samples)

    def _evaluate_with_ragas(self, samples: list[EvalSample]) -> GenerationMetrics:
        """使用 RAGAS 框架评估。"""
        from ragas import evaluate
        from ragas.metrics import (
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        )
        from datasets import Dataset

        if self._llm is None:
            from core.generator import GeneratorFactory
            self._llm = GeneratorFactory.create_default()

        if self._embedder is None:
            from core.embedder import EmbedderFactory
            self._embedder = EmbedderFactory.get_default()

        # 构建 RAGAS 数据集
        data = {
            "question": [s.question for s in samples],
            "answer": [s.answer for s in samples],
            "contexts": [s.contexts for s in samples],
            "ground_truth": [s.ground_truth for s in samples],
        }
        dataset = Dataset.from_dict(data)

        # 评估
        result = evaluate(
            dataset,
            metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
            llm=self._llm,
            embeddings=self._embedder,
        )

        metrics = GenerationMetrics(
            faithfulness=float(result.get("faithfulness", 0) or 0),
            answer_relevancy=float(result.get("answer_relevancy", 0) or 0),
            context_precision=float(result.get("context_precision", 0) or 0),
            context_recall=float(result.get("context_recall", 0) or 0),
        )
        return metrics

    def _evaluate_simple(self, samples: list[EvalSample]) -> GenerationMetrics:
        """简化评估（不使用 RAGAS 时的回退方案）。

        使用词汇重叠和基本启发式方法。
        """
        faith_scores = []
        relevancy_scores = []
        ctx_precision_scores = []

        for sample in samples:
            if not sample.answer:
                continue

            # Faithfulness: 回答中多少内容可以在上下文中找到
            answer_words = set(sample.answer.lower().split())
            ctx_words = set()
            for ctx in sample.contexts:
                ctx_words.update(ctx.lower().split())

            if answer_words:
                faith = len(answer_words & ctx_words) / len(answer_words)
                faith_scores.append(faith)

            # Answer Relevancy: 与 ground_truth 的重叠
            gt_words = set(sample.ground_truth.lower().split())
            if answer_words and gt_words:
                relevancy = len(answer_words & gt_words) / len(answer_words | gt_words)
                relevancy_scores.append(relevancy)

            # Context Precision: 上下文中多少对于答案是相关的
            if ctx_words and answer_words:
                ctx_prec = len(ctx_words & answer_words) / len(ctx_words)
                ctx_precision_scores.append(ctx_prec)

        return GenerationMetrics(
            faithfulness=self._mean(faith_scores),
            answer_relevancy=self._mean(relevancy_scores),
            context_precision=self._mean(ctx_precision_scores),
            context_recall=self._mean(ctx_precision_scores),  # 简化：用相同值
        )

    @staticmethod
    def _mean(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0


# ================================================================
# 端到端测评管线
# ================================================================

class RAGEvaluator:
    """RAG 系统端到端测评器。

    用法:
        evaluator = RAGEvaluator(pipeline)
        samples = evaluator.load_test_set("test_questions.json")
        result = evaluator.run(samples, ks=[1, 3, 5])
        print(evaluator.report(result))
    """

    def __init__(self, pipeline=None):
        from core.pipeline import RAGPipeline
        self.pipeline = pipeline or RAGPipeline()
        self.retrieval_eval = RetrievalEvaluator()
        self.generation_eval = GenerationEvaluator()

    def load_test_set(self, path: str | Path) -> list[EvalSample]:
        """从 JSON 文件加载测试集。

        文件格式:
        [
            {
                "question": "什么是 RAG?",
                "ground_truth": "RAG 是 Retrieval-Augmented Generation...",
                "kb_names": ["default"]
            },
            ...
        ]
        """
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return [
            EvalSample(
                question=item["question"],
                ground_truth=item["ground_truth"],
                metadata={"kb_names": item.get("kb_names", ["default"])},
            )
            for item in data
        ]

    def save_test_set(self, samples: list[EvalSample], path: str | Path) -> None:
        """保存测试集到 JSON 文件。"""
        data = [
            {
                "question": s.question,
                "ground_truth": s.ground_truth,
                "kb_names": s.metadata.get("kb_names", ["default"]),
            }
            for s in samples
        ]
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def run(
        self,
        samples: list[EvalSample],
        ks: list[int] | None = None,
        provider: str | None = None,
    ) -> EvalResult:
        """运行完整的端到端测评。

        Args:
            samples: 测评样本列表。
            ks: 检索指标中的 K 值列表。
            provider: LLM 提供商覆盖。

        Returns:
            EvalResult — 包含所有指标和详细结果。
        """
        ks = ks or [1, 3, 5, 10]
        self.retrieval_eval = RetrievalEvaluator(ks)
        latencies: list[float] = []
        details: list[dict[str, Any]] = []

        logger.info(f"开始测评: {len(samples)} 个样本")

        for i, sample in enumerate(samples):
            kb_names = sample.metadata.get("kb_names", ["default"])
            t0 = time.time()

            try:
                # 检索
                retrieval_result = self.pipeline.retrieval_pipeline.search(
                    query=sample.question,
                    kb_names=kb_names,
                    enable_rewrite=True,
                    enable_rerank=True,
                )

                sample.contexts = [
                    doc.page_content for doc, _ in retrieval_result["documents"]
                ]

                # 生成
                gen_result = self.pipeline.generator.generate(
                    question=sample.question,
                    documents=retrieval_result["documents"],
                    provider=provider,
                )
                sample.answer = gen_result["answer"]

            except Exception as e:
                logger.error(f"样本 {i+1} 测评失败: {e}")
                sample.answer = f"[ERROR: {e}]"

            latencies.append((time.time() - t0) * 1000)

            # 单条详情
            details.append({
                "question": sample.question,
                "ground_truth": sample.ground_truth[:200],
                "answer": sample.answer[:300],
                "num_contexts": len(sample.contexts),
                "latency_ms": latencies[-1],
            })

            if (i + 1) % 5 == 0:
                logger.info(f"  进度: {i+1}/{len(samples)}")

        # 计算指标
        retrieval_metrics = self.retrieval_eval.evaluate(samples)
        generation_metrics = self.generation_eval.evaluate(samples)

        logger.info("测评完成")

        return EvalResult(
            retrieval=retrieval_metrics,
            generation=generation_metrics,
            avg_latency_ms=sum(latencies) / len(latencies) if latencies else 0,
            num_samples=len(samples),
            details=details,
        )

    @staticmethod
    def report(result: EvalResult) -> str:
        """生成测评报告（Markdown 格式）。"""
        lines = [
            "# RAG 系统测评报告",
            "",
            f"**样本数**: {result.num_samples}",
            f"**平均延时**: {result.avg_latency_ms:.0f}ms",
            "",
            "## 检索指标",
            "",
            f"| 指标 | 值 |",
            f"|------|-----|",
        ]

        rm = result.retrieval
        for k, v in sorted(rm.recall_at_k.items()):
            lines.append(f"| Recall@{k} | {v:.4f} |")
        lines.append(f"| MRR | {rm.mrr:.4f} |")
        for k, v in sorted(rm.ndcg_at_k.items()):
            lines.append(f"| NDCG@{k} | {v:.4f} |")

        lines += [
            "",
            "## 生成指标",
            "",
            f"| 指标 | 值 |",
            f"|------|-----|",
        ]

        gm = result.generation
        lines.append(f"| Faithfulness (忠实度) | {gm.faithfulness:.4f} |")
        lines.append(f"| Answer Relevancy (答案相关性) | {gm.answer_relevancy:.4f} |")
        lines.append(f"| Context Precision (上下文精度) | {gm.context_precision:.4f} |")
        lines.append(f"| Context Recall (上下文召回) | {gm.context_recall:.4f} |")

        return "\n".join(lines)


# ================================================================
# 测试集生成工具
# ================================================================

class TestSetGenerator:
    """从知识库文档自动生成测评问题。

    通过 LLM 从检索到的文档片段自动生成 (问题, 参考答案) 对。
    """

    def __init__(self, pipeline=None, llm=None):
        from core.pipeline import RAGPipeline
        self.pipeline = pipeline or RAGPipeline()
        self._llm = llm

    def generate_from_docs(
        self,
        kb_names: list[str],
        num_questions: int = 20,
    ) -> list[EvalSample]:
        """从知识库中自动生成测评样本。

        Args:
            kb_names: 源知识库列表。
            num_questions: 生成的问题数量。

        Returns:
            EvalSample 列表。
        """
        if self._llm is None:
            from core.generator import GeneratorFactory
            self._llm = GeneratorFactory.create_default()

        samples: list[EvalSample] = []

        for kb_name in kb_names:
            kb_samples = self._generate_for_kb(kb_name, num_questions // len(kb_names))
            samples.extend(kb_samples)

        return samples[:num_questions]

    def _generate_for_kb(self, kb_name: str, num: int) -> list[EvalSample]:
        """为单个知识库生成问题。"""
        # 从知识库随机抽取文档片段
        try:
            store = self.pipeline.store
            docs = store.search_vector([kb_name], [0.0] * 512, k=50)
        except Exception:
            logger.warning(f"无法从 '{kb_name}' 检索文档，跳过测试集生成")
            return []

        if not docs:
            return []

        samples = []
        chunks_text = [doc.page_content[:1000] for doc, _ in docs[:num * 3]]

        prompt_template = """基于以下文档片段，生成一个可以通过该片段回答的问题，并提供参考答案。

文档片段:
{context}

请生成:
问题: <一个问题>
答案: <基于片段的参考答案>

要求:
- 问题应该是可以基于该片段直接回答的
- 问题应该明确具体
- 答案应该直接引用片段中的信息"""

        for chunk in chunks_text[:num]:
            try:
                prompt = prompt_template.format(context=chunk)
                response = self._llm.invoke(prompt)
                text = response.content if hasattr(response, 'content') else str(response)

                # 解析问题与答案
                q_start = text.find("问题:")
                a_start = text.find("答案:")
                if q_start >= 0 and a_start >= 0:
                    question = text[q_start + 3:a_start].strip().lstrip(":")
                    answer = text[a_start + 3:].strip().lstrip(":")
                    samples.append(EvalSample(
                        question=question,
                        ground_truth=answer,
                        metadata={"kb_names": [kb_name]},
                    ))
            except Exception as e:
                logger.warning(f"问题生成失败: {e}")

        logger.info(f"从 '{kb_name}' 生成了 {len(samples)} 个问题")
        return samples


# ================================================================
# 命令行入口
# ================================================================

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="RAG 系统测评工具")
    parser.add_argument("--test-set", type=str, help="测试集 JSON 文件路径")
    parser.add_argument("--kb", type=str, default="default", help="目标知识库")
    parser.add_argument("--generate", type=int, default=0, help="自动生成 N 个问题")
    parser.add_argument("--output", type=str, help="输出报告路径")
    args = parser.parse_args()

    evaluator = RAGEvaluator()

    if args.generate > 0:
        logger.info(f"从 '{args.kb}' 自动生成 {args.generate} 个测评问题...")
        generator = TestSetGenerator(evaluator.pipeline)
        samples = generator.generate_from_docs([args.kb], args.generate)
        if args.output:
            evaluator.save_test_set(samples, args.output)
            logger.info(f"测试集已保存到 {args.output}")
    elif args.test_set:
        samples = evaluator.load_test_set(args.test_set)
        result = evaluator.run(samples)
        report = evaluator.report(result)
        print(report)
        if args.output:
            with open(args.output, "w", encoding="utf-8") as f:
                f.write(report)
    else:
        parser.print_help()

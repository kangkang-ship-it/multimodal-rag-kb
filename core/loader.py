"""
多模态文档加载器 — 支持 PDF、Word、PPT、Excel、Markdown、TXT、图片等格式。
统一接口：所有加载器返回 LoadedDocument 列表。
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from loguru import logger


# ================================================================
# 统一文档结构
# ================================================================

@dataclass
class LoadedDocument:
    """加载器返回的统一文档结构，与 LangChain Document 兼容。"""

    page_content: str
    metadata: dict[str, Any] = field(default_factory=dict)
    source: str = ""
    source_type: str = "text"
    page_number: int | None = None
    chunk_index: int = 0

    def __post_init__(self):
        if self.source:
            self.metadata["source"] = self.source
        self.metadata["source_type"] = self.source_type
        if self.page_number is not None:
            self.metadata["page_number"] = self.page_number

    def to_langchain(self):
        from langchain_core.documents import Document
        return Document(page_content=self.page_content, metadata={**self.metadata})


# ================================================================
# 加载器基类
# ================================================================

class BaseLoader(ABC):
    """所有文档加载器的抽象基类。"""

    supported_extensions: list[str] = []

    def __init__(self, file_path: str | Path):
        self.file_path = Path(file_path)
        if not self.file_path.exists():
            raise FileNotFoundError(f"文件不存在: {self.file_path}")

    @abstractmethod
    def load(self) -> list[LoadedDocument]:
        ...

    def can_handle(self, extension: str) -> bool:
        ext = extension.lower().lstrip(".")
        return ext in [e.lower().lstrip(".") for e in self.supported_extensions]

    @staticmethod
    def detect_encoding(file_path: Path, sample_size: int = 4096) -> str:
        import chardet
        with open(file_path, "rb") as f:
            raw = f.read(sample_size)
        result = chardet.detect(raw)
        encoding = result.get("encoding", "utf-8") or "utf-8"
        for enc in [encoding, "utf-8", "gbk", "gb2312", "latin-1"]:
            try:
                raw.decode(enc)
                return enc
            except (UnicodeDecodeError, LookupError):
                continue
        return "utf-8"

    @staticmethod
    def compute_file_hash(file_path: Path) -> str:
        """计算文件 SHA-256 哈希，用于增量索引去重。"""
        sha = hashlib.sha256()
        with open(file_path, "rb") as f:
            for chunk in iter(lambda: f.read(65536), b""):
                sha.update(chunk)
        return sha.hexdigest()


# ================================================================
# 文本加载器 (.txt, .md, .csv, .json, 代码文件等)
# ================================================================

class TextLoader(BaseLoader):
    """加载纯文本文件，自动检测编码。"""

    supported_extensions = [
        "txt", "md", "csv", "json", "log", "xml", "yaml", "yml",
        "py", "js", "ts", "html", "css", "java", "cpp", "c", "go", "rs", "rb", "php",
    ]

    def __init__(self, file_path: str | Path, encoding: str | None = None):
        super().__init__(file_path)
        self.encoding = encoding

    def load(self) -> list[LoadedDocument]:
        encoding = self.encoding or self.detect_encoding(self.file_path)
        with open(self.file_path, "r", encoding=encoding, errors="replace") as f:
            content = f.read()
        if not content.strip():
            return []
        return [LoadedDocument(
            page_content=content,
            source=str(self.file_path),
            source_type=self._infer_type(),
            metadata={
                "source": str(self.file_path),
                "source_type": self._infer_type(),
                "file_name": self.file_path.name,
                "file_extension": self.file_path.suffix.lower(),
                "encoding": encoding,
                "char_count": len(content),
                "file_hash": self.compute_file_hash(self.file_path),
            },
        )]

    def _infer_type(self) -> str:
        ext = self.file_path.suffix.lower()
        if ext in {".py", ".js", ".ts", ".java", ".cpp", ".c", ".go", ".rs", ".rb", ".php"}:
            return "code"
        if ext == ".md": return "markdown"
        if ext == ".csv": return "csv"
        if ext == ".json": return "json"
        return "text"


# ================================================================
# PDF 加载器
# ================================================================

class PDFLoader(BaseLoader):
    """加载 PDF 文件，逐页提取文本。使用 PyMuPDF (fitz)。"""

    supported_extensions = ["pdf"]

    def __init__(self, file_path: str | Path, max_pages: int | None = None):
        super().__init__(file_path)
        self.max_pages = max_pages

    def load(self) -> list[LoadedDocument]:
        import fitz
        docs: list[LoadedDocument] = []
        try:
            doc = fitz.open(str(self.file_path))
            if doc.is_encrypted:
                logger.warning(f"PDF 已加密: {self.file_path.name}")
                doc.close()
                return docs
            total = doc.page_count
            pages = min(total, self.max_pages or total)
            for pn in range(pages):
                try:
                    page = doc.load_page(pn)
                    text = page.get_text("text")
                    if not text.strip():
                        blocks = page.get_text("blocks")
                        if blocks and isinstance(blocks, list):
                            text = "\n".join(
                                b[4] if isinstance(b, (tuple, list)) and len(b) > 4 else str(b)
                                for b in blocks
                            )
                    if text.strip():
                        docs.append(LoadedDocument(
                            page_content=text.strip(),
                            source=str(self.file_path),
                            source_type="pdf",
                            page_number=pn + 1,
                            metadata={
                                "source": str(self.file_path),
                                "source_type": "pdf",
                                "file_name": self.file_path.name,
                                "page_number": pn + 1,
                                "total_pages": total,
                                "file_hash": self.compute_file_hash(self.file_path),
                            },
                        ))
                except Exception as e:
                    logger.warning(f"PDF 第{pn+1}页处理失败: {e}")
            doc.close()
        except Exception as e:
            logger.error(f"PDF 加载失败: {e}")
            raise
        return docs


# ================================================================
# Office 加载器 (Word, PPT, Excel)
# ================================================================

class OfficeLoader(BaseLoader):
    """加载 Office 文档，根据扩展名自动选择解析引擎。"""

    supported_extensions = ["docx", "pptx", "xlsx"]

    def load(self) -> list[LoadedDocument]:
        ext = self.file_path.suffix.lower()
        if ext == ".docx":
            return self._load_docx()
        elif ext == ".pptx":
            return self._load_pptx()
        elif ext == ".xlsx":
            return self._load_xlsx()
        raise ValueError(f"不支持的 Office 格式: {ext}")

    def _base_meta(self, source_type: str) -> dict:
        return {
            "source": str(self.file_path),
            "source_type": source_type,
            "file_name": self.file_path.name,
            "file_hash": self.compute_file_hash(self.file_path),
        }

    def _load_docx(self) -> list[LoadedDocument]:
        from docx import Document as DocxDocument
        doc = DocxDocument(str(self.file_path))
        parts = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                row_text = "\t".join(c.text for c in row.cells)
                if row_text.strip():
                    parts.append(row_text)
        content = "\n\n".join(parts)
        if not content.strip():
            return []
        meta = {**self._base_meta("docx"), "paragraph_count": len(doc.paragraphs), "table_count": len(doc.tables)}
        return [LoadedDocument(page_content=content, source=str(self.file_path), source_type="docx", metadata=meta)]

    def _load_pptx(self) -> list[LoadedDocument]:
        from pptx import Presentation
        prs = Presentation(str(self.file_path))
        docs: list[LoadedDocument] = []
        for sn, slide in enumerate(prs.slides, 1):
            parts = []
            for shape in slide.shapes:
                if shape.has_text_frame:
                    for p in shape.text_frame.paragraphs:
                        if p.text.strip():
                            parts.append(p.text)
                if shape.has_table:
                    for row in shape.table.rows:
                        t = "\t".join(c.text for c in row.cells)
                        if t.strip():
                            parts.append(t)
            if parts:
                meta = {**self._base_meta("pptx"), "slide_number": sn, "total_slides": len(prs.slides)}
                docs.append(LoadedDocument(page_content="\n\n".join(parts), source=str(self.file_path), source_type="pptx", page_number=sn, metadata=meta))
        return docs

    def _load_xlsx(self) -> list[LoadedDocument]:
        from openpyxl import load_workbook
        wb = load_workbook(str(self.file_path), read_only=True, data_only=True)
        docs: list[LoadedDocument] = []
        for sheet_name in wb.sheetnames:
            ws = wb[sheet_name]
            rows = ["\t".join(str(c) if c is not None else "" for c in row) for row in ws.iter_rows(values_only=True)]
            rows = [r for r in rows if any(v.strip() for v in r.split("\t"))]
            if rows:
                meta = {**self._base_meta("xlsx"), "sheet_name": sheet_name, "total_sheets": len(wb.sheetnames), "row_count": len(rows)}
                docs.append(LoadedDocument(page_content="\n".join(rows), source=str(self.file_path), source_type="xlsx", metadata=meta))
        wb.close()
        return docs


# ================================================================
# 加载器注册表 — 按扩展名自动分发
# ================================================================

class LoaderRegistry:
    """根据文件扩展名自动选择正确的加载器。"""

    _loaders: list[type[BaseLoader]] = [TextLoader, PDFLoader, OfficeLoader]

    @classmethod
    def get_loader(cls, file_path: str | Path) -> BaseLoader | None:
        """根据文件扩展名获取对应的加载器实例。"""
        ext = Path(file_path).suffix.lower().lstrip(".")
        for loader_cls in cls._loaders:
            if ext in [e.lower().lstrip(".") for e in loader_cls.supported_extensions]:
                return loader_cls(file_path)
        return None

    @classmethod
    def load(cls, file_path: str | Path) -> list[LoadedDocument]:
        """自动选择加载器并加载文件。"""
        loader = cls.get_loader(file_path)
        if loader is None:
            ext = Path(file_path).suffix.lower()
            raise ValueError(f"不支持的文件格式: {ext}")
        return loader.load()

    @classmethod
    def get_supported_extensions(cls) -> set[str]:
        """返回所有支持的扩展名集合。"""
        exts: set[str] = set()
        for loader_cls in cls._loaders:
            exts.update(e.lower().lstrip(".") for e in loader_cls.supported_extensions)
        return exts

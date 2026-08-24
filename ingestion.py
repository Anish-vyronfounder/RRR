"""
RRR Document Ingestion Pipeline

Loads, cleans, chunks, and prepares documents for embedding.
Supports: JSON, TXT, Markdown, CSV
"""
import json
import csv
import hashlib
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, field

logger = logging.getLogger(__name__)


@dataclass
class Document:
    """A single knowledge chunk ready for embedding."""
    id: str
    content: str
    metadata: Dict[str, Any] = field(default_factory=dict)
    source_file: str = ""
    chunk_index: int = 0

    def content_hash(self) -> str:
        return hashlib.sha256(self.content.encode()).hexdigest()[:16]


class DocumentIngestion:
    """
    Multi-format document ingestion with chunking and metadata preservation.
    """

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 100):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_directory(self, directory: Path) -> List[Document]:
        """Recursively load all supported documents from a directory."""
        documents = []
        directory = Path(directory)
        if not directory.exists():
            logger.warning(f"Knowledge base directory not found: {directory}")
            return documents

        for path in sorted(directory.rglob("*")):
            if path.is_file():
                docs = self.load_file(path)
                documents.extend(docs)
                if docs:
                    logger.info(f"Loaded {len(docs)} chunks from {path.name}")

        logger.info(f"Total chunks loaded: {len(documents)}")
        return documents

    def load_file(self, path: Path) -> List[Document]:
        """Load a single file into Document chunks."""
        path = Path(path)
        suffix = path.suffix.lower()

        try:
            if suffix == ".json":
                return self._load_json(path)
            elif suffix in (".txt", ".md", ".markdown"):
                return self._load_text(path)
            elif suffix == ".csv":
                return self._load_csv(path)
            else:
                logger.debug(f"Skipping unsupported file type: {path}")
                return []
        except Exception as e:
            logger.error(f"Error loading {path}: {e}")
            return []

    # ------------------------------------------------------------------
    # Loaders
    # ------------------------------------------------------------------

    def _load_json(self, path: Path) -> List[Document]:
        """Load JSON file. Supports list-of-objects or single object."""
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)

        if not isinstance(data, list):
            data = [data]

        documents = []
        for i, item in enumerate(data):
            if not isinstance(item, dict):
                continue

            content = self._json_to_text(item)
            content = self._clean_text(content)

            if not content.strip():
                continue

            metadata = self._extract_metadata(item, path)
            doc_id = item.get("id", f"{path.stem}_{i}")

            # Split into chunks if the content is long
            chunks = self._split_text(content)
            for j, chunk in enumerate(chunks):
                documents.append(Document(
                    id=f"{doc_id}_chunk{j}" if len(chunks) > 1 else doc_id,
                    content=chunk,
                    metadata=metadata,
                    source_file=str(path),
                    chunk_index=j,
                ))

        return documents

    def _load_text(self, path: Path) -> List[Document]:
        """Load plain text or markdown file."""
        with open(path, "r", encoding="utf-8") as f:
            raw = f.read()

        content = self._clean_text(raw)
        if not content.strip():
            return []

        category = self._infer_category_from_path(path)
        chunks = self._split_text(content)
        documents = []
        for i, chunk in enumerate(chunks):
            documents.append(Document(
                id=f"{path.stem}_chunk{i}",
                content=chunk,
                metadata={"category": category, "source_file": path.name},
                source_file=str(path),
                chunk_index=i,
            ))
        return documents

    def _load_csv(self, path: Path) -> List[Document]:
        """Load CSV file - each row becomes a document."""
        documents = []
        category = self._infer_category_from_path(path)

        with open(path, "r", encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader):
                content = self._dict_to_text(row)
                content = self._clean_text(content)
                if content.strip():
                    documents.append(Document(
                        id=f"{path.stem}_row{i}",
                        content=content,
                        metadata={"category": category, **{k: v for k, v in row.items() if k and v}},
                        source_file=str(path),
                        chunk_index=i,
                    ))
        return documents

    # ------------------------------------------------------------------
    # Text processing
    # ------------------------------------------------------------------

    def _json_to_text(self, item: Dict[str, Any], depth: int = 0) -> str:
        """Recursively convert a JSON object to readable text."""
        parts = []
        for key, value in item.items():
            if key in ("id", "confidence", "source"):
                continue  # these go to metadata only
            label = key.replace("_", " ").title()
            if isinstance(value, str):
                parts.append(f"{label}: {value}")
            elif isinstance(value, list):
                if all(isinstance(v, str) for v in value):
                    parts.append(f"{label}: {'; '.join(value)}")
                else:
                    for sub in value:
                        if isinstance(sub, dict):
                            parts.append(f"{label}:\n" + self._json_to_text(sub, depth + 1))
                        else:
                            parts.append(f"{label}: {sub}")
            elif isinstance(value, dict):
                sub_text = self._json_to_text(value, depth + 1)
                parts.append(f"{label}:\n{sub_text}")
            elif value is not None:
                parts.append(f"{label}: {value}")
        return "\n".join(parts)

    def _dict_to_text(self, row: Dict[str, str]) -> str:
        return "\n".join(f"{k}: {v}" for k, v in row.items() if k and v)

    def _clean_text(self, text: str) -> str:
        """Basic text cleaning."""
        import re
        # Remove excessive whitespace
        text = re.sub(r"\n{3,}", "\n\n", text)
        text = re.sub(r"[ \t]+", " ", text)
        text = text.strip()
        return text

    def _split_text(self, text: str) -> List[str]:
        """Split text into chunks of chunk_size with overlap.

        Fix: split_at must always be strictly greater than start to guarantee
        forward progress and avoid infinite loops.
        """
        if len(text) <= self.chunk_size:
            return [text]

        chunks = []
        start = 0
        while start < len(text):
            end = start + self.chunk_size
            if end >= len(text):
                chunks.append(text[start:])
                break

            # Try to split on paragraph boundary (must be > start)
            split_at = text.rfind("\n\n", start + 1, end)
            if split_at <= start:
                split_at = text.rfind(". ", start + 1, end)
            # Final fallback: hard cut at end
            if split_at <= start:
                split_at = end

            chunks.append(text[start:split_at].strip())

            # Advance with overlap, but ALWAYS past split_at to guarantee progress
            next_start = split_at - self.chunk_overlap
            # Safety: next start must be strictly greater than current start
            if next_start <= start:
                next_start = split_at
            start = next_start

        return [c for c in chunks if c.strip()]

    # ------------------------------------------------------------------
    # Metadata helpers
    # ------------------------------------------------------------------

    def _extract_metadata(self, item: Dict[str, Any], path: Path) -> Dict[str, Any]:
        """Pull structured metadata from a JSON knowledge item."""
        meta_keys = [
            "id", "category", "object", "material", "component",
            "failure_type", "symptom", "cause", "repair_method",
            "reuse_type", "recyclability", "hazard_type",
            "difficulty", "safety_level", "confidence", "source",
            "tags", "professional_required", "severity"
        ]
        metadata = {}
        for k in meta_keys:
            if k in item:
                val = item[k]
                if isinstance(val, list) and all(isinstance(v, str) for v in val):
                    metadata[k] = ", ".join(val)
                elif isinstance(val, (str, int, float, bool)):
                    metadata[k] = str(val)
        metadata["source_file"] = path.name
        metadata["category"] = metadata.get("category", self._infer_category_from_path(path))
        return metadata

    def _infer_category_from_path(self, path: Path) -> str:
        """Guess category from folder name."""
        parts = [p.lower() for p in path.parts]
        for cat in ("repair", "reuse", "rebuild", "recycling", "safety"):
            if cat in parts:
                return cat
        return "general"

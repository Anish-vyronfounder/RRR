"""
RRR Vector Store

Primary: ChromaDB (persistent, metadata filtering)
Fallback: FAISS (in-memory, fast)
"""
import logging
import json
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple
import numpy as np

from .ingestion import Document

logger = logging.getLogger(__name__)


class RetrievedChunk:
    """A retrieved document chunk with similarity score."""

    def __init__(self, document: Document, similarity: float):
        self.document = document
        self.similarity = similarity

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.document.id,
            "content": self.document.content,
            "metadata": self.document.metadata,
            "source_file": self.document.source_file,
            "similarity": round(self.similarity, 4),
        }


class ChromaVectorStore:
    """
    ChromaDB-backed persistent vector store.
    Supports metadata filtering and similarity search.
    """

    COLLECTION_NAME = "rrr_knowledge"

    def __init__(self, persist_dir: Path, embedding_dimension: int = 384):
        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)
        self.embedding_dimension = embedding_dimension
        self._client = None
        self._collection = None

    def _get_client(self):
        if self._client is None:
            import chromadb
            self._client = chromadb.PersistentClient(path=str(self.persist_dir))
            self._collection = self._client.get_or_create_collection(
                name=self.COLLECTION_NAME,
                metadata={"hnsw:space": "cosine"},
            )
        return self._client, self._collection

    def _collection_(self):
        _, col = self._get_client()
        return col

    def add_documents(self, documents: List[Document], embeddings: np.ndarray):
        """Add documents and their embeddings to the store."""
        if len(documents) == 0:
            return

        col = self._collection_()
        ids = [d.id for d in documents]
        contents = [d.content for d in documents]
        metadatas = [d.metadata or {} for d in documents]
        embedding_list = embeddings.tolist()

        # Remove any existing docs with same IDs (for re-indexing)
        try:
            existing = col.get(ids=ids)
            if existing["ids"]:
                col.delete(ids=existing["ids"])
        except Exception:
            pass

        col.add(
            ids=ids,
            documents=contents,
            embeddings=embedding_list,
            metadatas=metadatas,
        )
        logger.info(f"Added {len(documents)} documents to ChromaDB")

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        threshold: float = 0.35,
        filter_metadata: Optional[Dict[str, str]] = None,
    ) -> List[RetrievedChunk]:
        """
        Semantic similarity search.
        Returns chunks above threshold, sorted by similarity.
        """
        col = self._collection_()
        count = col.count()
        if count == 0:
            logger.warning("Vector store is empty - no documents indexed")
            return []

        where = filter_metadata if filter_metadata else None

        results = col.query(
            query_embeddings=[query_embedding.tolist()],
            n_results=min(top_k, count),
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        chunks = []
        for i, doc_id in enumerate(results["ids"][0]):
            # Chroma returns cosine distance [0, 2]; convert to similarity [0, 1]
            distance = results["distances"][0][i]
            similarity = 1.0 - (distance / 2.0)

            if similarity < threshold:
                continue

            content = results["documents"][0][i]
            metadata = results["metadatas"][0][i] if results["metadatas"] else {}
            doc = Document(
                id=doc_id,
                content=content,
                metadata=metadata,
                source_file=metadata.get("source_file", ""),
            )
            chunks.append(RetrievedChunk(doc, similarity))

        chunks.sort(key=lambda x: x.similarity, reverse=True)
        return chunks

    def count(self) -> int:
        try:
            return self._collection_().count()
        except Exception:
            return 0

    def clear(self):
        """Delete the collection and recreate it."""
        client, _ = self._get_client()
        try:
            client.delete_collection(self.COLLECTION_NAME)
        except Exception:
            pass
        self._collection = client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )
        logger.info("Vector store cleared")

    def stats(self) -> Dict[str, Any]:
        return {
            "type": "chroma",
            "persist_dir": str(self.persist_dir),
            "document_count": self.count(),
            "collection": self.COLLECTION_NAME,
        }


class FAISSVectorStore:
    """
    In-memory FAISS vector store.
    Used as fallback when ChromaDB is unavailable.
    """

    def __init__(self, embedding_dimension: int = 384):
        self.embedding_dimension = embedding_dimension
        self._index = None
        self._documents: List[Document] = []
        self._embeddings: Optional[np.ndarray] = None

    def _get_index(self):
        if self._index is None:
            import faiss
            self._index = faiss.IndexFlatIP(self.embedding_dimension)  # Inner product = cosine for normalized
        return self._index

    def add_documents(self, documents: List[Document], embeddings: np.ndarray):
        """
        Add documents to the FAISS index.
        APPENDS to existing documents so that ingest_text() calls accumulate
        correctly. The FAISS index and self._documents list always stay in sync.
        """
        import faiss
        if len(documents) == 0 or embeddings.size == 0:
            return

        # Infer actual dimension from data (handles TF-IDF variable dim)
        actual_dim = embeddings.shape[1]
        if self._index is None or actual_dim != self.embedding_dimension:
            # First call or dimension change — (re)create the index.
            # If dimension changed we must rebuild; log a warning.
            if self._index is not None and actual_dim != self.embedding_dimension:
                logger.warning(
                    f"FAISS dimension changed {self.embedding_dimension}→{actual_dim}; "
                    "rebuilding index."
                )
                self._documents = []
            self.embedding_dimension = actual_dim
            self._index = faiss.IndexFlatIP(actual_dim)

        # Normalise for cosine similarity (already done by TF-IDF, no-op if so)
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        normalized = (embeddings / norms).astype(np.float32)

        self._index.add(normalized)
        self._documents.extend(list(documents))  # APPEND, not replace
        logger.info(
            f"FAISS: Added {len(documents)} documents (dim={actual_dim}, "
            f"total={len(self._documents)})"
        )

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        threshold: float = 0.35,
        filter_metadata: Optional[Dict[str, str]] = None,
    ) -> List[RetrievedChunk]:
        index = self._get_index()
        if index.ntotal == 0:
            return []

        # Normalize query
        norm = np.linalg.norm(query_embedding)
        if norm > 0:
            query_norm = query_embedding / norm
        else:
            query_norm = query_embedding

        k = min(top_k, index.ntotal)
        scores, indices = index.search(
            query_norm.reshape(1, -1).astype(np.float32), k
        )

        chunks = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < 0:
                continue
            similarity = float(score)
            if similarity < threshold:
                continue
            # Apply metadata filter
            doc = self._documents[idx]
            if filter_metadata:
                if not all(doc.metadata.get(k) == v for k, v in filter_metadata.items()):
                    continue
            chunks.append(RetrievedChunk(doc, similarity))

        return chunks

    def count(self) -> int:
        if self._index is None:
            return 0
        return self._index.ntotal

    def clear(self):
        self._index = None
        self._documents = []
        self._embeddings = None
        self.embedding_dimension = 384  # reset to default; will be inferred on next add

    def stats(self) -> Dict[str, Any]:
        return {
            "type": "faiss",
            "document_count": self.count(),
        }


def create_vector_store(
    store_type: str,
    persist_dir: Path,
    embedding_dimension: int = 384,
):
    """Factory function for vector store creation."""
    if store_type.lower() == "chroma":
        try:
            import chromadb
            return ChromaVectorStore(persist_dir, embedding_dimension)
        except ImportError:
            logger.warning("ChromaDB not available, falling back to FAISS")

    return FAISSVectorStore(embedding_dimension)

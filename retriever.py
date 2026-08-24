"""
RRR Retriever

Builds structured queries from user input and CV results,
retrieves relevant knowledge chunks, applies threshold filtering.
"""
import logging
from typing import List, Dict, Any, Optional

from .embeddings import EmbeddingEngine
from .vector_store import RetrievedChunk

logger = logging.getLogger(__name__)


class QueryBuilder:
    """Builds a rich text query from structured input."""

    def build(
        self,
        obj: str = "",
        material: str = "",
        condition: str = "",
        components: Optional[List[str]] = None,
        damage: Optional[List[str]] = None,
        question: str = "",
    ) -> str:
        """
        Combine structured fields into a rich natural-language query.
        """
        parts = []

        if obj:
            parts.append(f"Object: {obj}")
        if material:
            parts.append(f"Material: {material}")
        if condition:
            parts.append(f"Condition: {condition}")
        if components:
            parts.append(f"Components: {', '.join(components)}")
        if damage:
            parts.append(f"Damage: {', '.join(damage)}")
        if question:
            parts.append(f"Question: {question}")

        if not parts:
            return "general repair reuse recycling recommendation"

        return ". ".join(parts)

    def from_cv_result(self, cv_result: Dict[str, Any]) -> str:
        """Build a query from Computer Vision output."""
        return self.build(
            obj=cv_result.get("object", cv_result.get("label", "")),
            material=cv_result.get("material", ""),
            condition=cv_result.get("condition", ""),
            components=cv_result.get("components", []),
            damage=cv_result.get("damage", []),
        )


class Retriever:
    """
    Semantic retriever that embeds queries and fetches relevant chunks.
    """

    def __init__(
        self,
        embedding_engine: EmbeddingEngine,
        vector_store,
        top_k: int = 5,
        threshold: float = 0.35,
    ):
        self.embedding_engine = embedding_engine
        self.vector_store = vector_store
        self.query_builder = QueryBuilder()
        self.top_k = top_k
        self.threshold = threshold

    def retrieve(
        self,
        query: str,
        top_k: Optional[int] = None,
        threshold: Optional[float] = None,
        filter_category: Optional[str] = None,
    ) -> List[RetrievedChunk]:
        """
        Embed the query and return the top-k relevant chunks above threshold.
        """
        k = top_k or self.top_k
        t = threshold if threshold is not None else self.threshold

        if not query.strip():
            logger.warning("Empty query received")
            return []

        # Embed the query
        try:
            query_embedding = self.embedding_engine.embed_single(query)
        except Exception as e:
            logger.error(f"Embedding failed: {e}")
            raise

        # Apply optional category filter
        filter_metadata = None
        if filter_category:
            filter_metadata = {"category": filter_category}

        # Search vector store
        try:
            chunks = self.vector_store.search(
                query_embedding=query_embedding,
                top_k=k,
                threshold=t,
                filter_metadata=filter_metadata,
            )
        except Exception as e:
            logger.error(f"Vector search failed: {e}")
            raise

        logger.info(
            f"Retrieved {len(chunks)} chunks for query "
            f"(top_k={k}, threshold={t}, filter={filter_category})"
        )
        return chunks

    def retrieve_from_input(
        self,
        obj: str = "",
        material: str = "",
        condition: str = "",
        components: Optional[List[str]] = None,
        damage: Optional[List[str]] = None,
        question: str = "",
        top_k: Optional[int] = None,
        threshold: Optional[float] = None,
    ) -> List[RetrievedChunk]:
        """
        Build query from structured input and retrieve.
        """
        query = self.query_builder.build(
            obj=obj,
            material=material,
            condition=condition,
            components=components,
            damage=damage,
            question=question,
        )
        return self.retrieve(query, top_k=top_k, threshold=threshold)

    def retrieve_from_cv(
        self, cv_result: Dict[str, Any]
    ) -> List[RetrievedChunk]:
        """
        Build query from CV output and retrieve.
        """
        query = self.query_builder.from_cv_result(cv_result)
        return self.retrieve(query)

    def has_sufficient_context(self, chunks: List[RetrievedChunk], min_score: float = 0.45) -> bool:
        """True if at least one high-confidence chunk was retrieved."""
        return any(c.similarity >= min_score for c in chunks)

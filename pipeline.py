"""
RRR RAG Pipeline

Orchestrates: ingestion → embedding → vector store → retrieval → generation.
This is the single entry point for the RAG system.
"""
import logging
from pathlib import Path
from typing import List, Dict, Any, Optional

from .ingestion import DocumentIngestion, Document
from .embeddings import EmbeddingEngine
from .vector_store import create_vector_store, RetrievedChunk
from .retriever import Retriever
from .generator import LLMGenerator

logger = logging.getLogger(__name__)


class RRRPipeline:
    """
    Complete RAG pipeline for the RRR system.
    Thread-safe for read operations (retrieval).
    """

    def __init__(
        self,
        knowledge_base_path: Path,
        vector_store_path: Path,
        embedding_model: str = "all-MiniLM-L6-v2",
        vector_db_type: str = "chroma",
        llm_api_key: Optional[str] = None,
        llm_model: str = "claude-sonnet-4-6",
        top_k: int = 5,
        threshold: float = 0.35,
        demo_mode: bool = False,
    ):
        self.knowledge_base_path = Path(knowledge_base_path)
        self.vector_store_path = Path(vector_store_path)
        self.top_k = top_k
        self.threshold = threshold
        self.demo_mode = demo_mode

        # Initialize components
        self.ingestion = DocumentIngestion()
        self.embedding_engine = EmbeddingEngine(embedding_model)
        self.vector_store = create_vector_store(
            vector_db_type, vector_store_path
        )
        self.retriever = Retriever(
            embedding_engine=self.embedding_engine,
            vector_store=self.vector_store,
            top_k=top_k,
            threshold=threshold,
        )
        self.generator = LLMGenerator(
            api_key=llm_api_key,
            model=llm_model,
            demo_mode=demo_mode,
        )

        self._indexed = False
        self._index_count = 0

    # ------------------------------------------------------------------
    # Ingestion
    # ------------------------------------------------------------------

    def ingest(self, force_reindex: bool = False) -> Dict[str, Any]:
        """
        Load all knowledge documents and index them.
        If already indexed and force_reindex=False, skips.
        """
        doc_count = self.vector_store.count()

        if doc_count > 0 and not force_reindex:
            logger.info(f"Vector store has {doc_count} docs. Skipping re-index (use force_reindex=True to rebuild)")
            self._indexed = True
            self._index_count = doc_count
            return {"status": "skipped", "existing_count": doc_count}

        if force_reindex:
            self.vector_store.clear()

        logger.info(f"Loading documents from {self.knowledge_base_path}")
        documents = self.ingestion.load_directory(self.knowledge_base_path)

        if not documents:
            logger.warning("No documents found in knowledge base directory")
            return {"status": "empty", "count": 0}

        logger.info(f"Generating embeddings for {len(documents)} documents")
        contents = [d.content for d in documents]
        # Pass full corpus so TF-IDF backend can fit its vocabulary
        embeddings = self.embedding_engine.embed(contents, fit_corpus=contents)

        logger.info("Storing in vector database")
        self.vector_store.add_documents(documents, embeddings)

        self._indexed = True
        self._index_count = len(documents)
        count = self.vector_store.count()

        logger.info(f"Ingestion complete. {count} documents indexed.")
        return {
            "status": "success",
            "documents_loaded": len(documents),
            "documents_indexed": count,
        }

    def ingest_text(self, content: str, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """
        Ingest a single document programmatically.
        Ensures TF-IDF backend is fitted before embedding.
        """
        from .ingestion import Document
        import hashlib

        doc_id = "manual_" + hashlib.sha256(content.encode()).hexdigest()[:8]
        chunks = self.ingestion._split_text(content)
        documents = [
            Document(id=f"{doc_id}_chunk{i}", content=c, metadata=metadata, chunk_index=i)
            for i, c in enumerate(chunks)
        ]
        contents_to_embed = [d.content for d in documents]

        # If TF-IDF backend is not yet fitted (no prior ingest), fit on this text
        if not self.embedding_engine.is_loaded():
            embeddings = self.embedding_engine.embed(contents_to_embed, fit_corpus=contents_to_embed)
        else:
            # Backend already fitted — transform only (no re-fitting)
            if self.embedding_engine._backend == "tfidf":
                embeddings = self.embedding_engine._tfidf.transform(contents_to_embed)
            else:
                embeddings = self.embedding_engine.embed(contents_to_embed)

        self.vector_store.add_documents(documents, embeddings)
        return {"status": "success", "chunks_added": len(documents)}

    # ------------------------------------------------------------------
    # Query
    # ------------------------------------------------------------------

    def query(
        self,
        obj: str = "",
        material: str = "",
        condition: str = "",
        components: Optional[List[str]] = None,
        damage: Optional[List[str]] = None,
        question: str = "",
        top_k: Optional[int] = None,
        threshold: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Main RAG query: retrieve + generate.
        Returns a structured recommendation with source attribution.
        """
        if not self._is_ready():
            self.ingest()

        # 0. Short-circuit on completely empty query.
        #    TF-IDF produces near-zero vectors for empty input that can
        #    spuriously align with in-vocabulary KB docs above threshold.
        meaningful_input = any([
            obj.strip(), material.strip(), condition.strip(), question.strip(),
            components, damage,
        ])
        if not meaningful_input:
            empty_result = self.generator._insufficient_response(
                obj="", material="", condition="", sources=[],
                reason=(
                    "[KB] No object, material, condition, or question was provided. "
                    "[Inferred] A query must describe something specific before a "
                    "recommendation can be made."
                ),
            )
            empty_result["retrieval_stats"] = {
                "chunks_retrieved": 0,
                "top_similarity": 0.0,
                "threshold_used": threshold or self.threshold,
                "sufficient_context": False,
            }
            empty_result["professional_required"] = False
            return empty_result

        # 1. Retrieve relevant chunks
        chunks = self.retriever.retrieve_from_input(
            obj=obj,
            material=material,
            condition=condition,
            components=components,
            damage=damage,
            question=question,
            top_k=top_k,
            threshold=threshold,
        )

        # 2. Generate grounded recommendation
        result = self.generator.generate(
            chunks=chunks,
            obj=obj,
            material=material,
            condition=condition,
            question=question,
        )

        # 3. Attach retrieval metadata
        result["retrieval_stats"] = {
            "chunks_retrieved": len(chunks),
            "top_similarity": chunks[0].similarity if chunks else 0.0,
            "threshold_used": threshold or self.threshold,
            "sufficient_context": self.retriever.has_sufficient_context(chunks),
        }

        return result

    def query_with_cv(self, cv_result: Dict[str, Any]) -> Dict[str, Any]:
        """
        Query using Computer Vision output.
        CV result should contain: object, material, condition, components, damage
        """
        return self.query(
            obj=cv_result.get("object", cv_result.get("label", "")),
            material=cv_result.get("material", ""),
            condition=cv_result.get("condition", ""),
            components=cv_result.get("components", []),
            damage=cv_result.get("damage", []),
            question=cv_result.get("question", ""),
        )

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    def _is_ready(self) -> bool:
        return self.vector_store.count() > 0

    def health(self) -> Dict[str, Any]:
        """Return pipeline health status."""
        try:
            doc_count = self.vector_store.count()
        except Exception as e:
            return {"status": "error", "error": str(e)}

        return {
            "status": "healthy" if doc_count > 0 else "empty",
            "embedding_model": self.embedding_engine.model_name,
            "embedding_loaded": self.embedding_engine.is_loaded(),
            "vector_store": self.vector_store.stats(),
            "knowledge_base_path": str(self.knowledge_base_path),
            "top_k": self.top_k,
            "threshold": self.threshold,
            "demo_mode": self.demo_mode,
            "llm_available": self.generator.api_key is not None and not self.demo_mode,
        }

    def stats(self) -> Dict[str, Any]:
        return {
            "vector_store": self.vector_store.stats(),
            "embedding_model": self.embedding_engine.model_info(),
            "knowledge_base_path": str(self.knowledge_base_path),
        }

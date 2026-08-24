"""
RRR Embedding Engine

Primary: Sentence Transformers (all-MiniLM-L6-v2) — requires HuggingFace access.
Fallback: TF-IDF with SVD (offline, no network required, sklearn only).

The engine auto-detects which backend is available and falls back gracefully.
Both backends produce L2-normalised vectors that work with cosine similarity.
"""
import logging
import pickle
from pathlib import Path
from typing import List, Optional
import numpy as np

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# TF-IDF + SVD fallback backend (fully offline)
# ---------------------------------------------------------------------------

class TfidfEmbeddingBackend:
    """
    Offline embedding using TF-IDF vectorisation + Truncated SVD (LSA).
    Produces dense, L2-normalised vectors suitable for cosine similarity.
    Vocabulary is fit on the corpus at index time and reused for queries.
    """
    TFIDF_DIM = 256  # SVD output dimension — good balance of quality vs speed

    def __init__(self, cache_path: Optional[Path] = None):
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import TruncatedSVD
        from sklearn.pipeline import Pipeline

        self.cache_path = cache_path
        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            sublinear_tf=True,
            strip_accents="unicode",
            analyzer="word",
        )
        self._svd = TruncatedSVD(n_components=self.TFIDF_DIM, random_state=42)
        self._fitted = False
        self._dimension = self.TFIDF_DIM

    def fit(self, texts: List[str]):
        """Fit the vectoriser + SVD on the full corpus."""
        logger.info(f"Fitting TF-IDF on {len(texts)} texts …")
        X = self._vectorizer.fit_transform(texts)
        actual_dim = min(self.TFIDF_DIM, X.shape[1] - 1)
        self._svd.n_components = actual_dim
        self._dimension = actual_dim
        self._svd.fit(X)
        self._fitted = True
        logger.info(f"TF-IDF fitted. Vocab size={len(self._vectorizer.vocabulary_)}, SVD dim={actual_dim}")

    def transform(self, texts: List[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("TfidfEmbeddingBackend: call fit() before transform()")
        X = self._vectorizer.transform(texts)
        dense = self._svd.transform(X).astype(np.float32)
        # L2 normalise
        norms = np.linalg.norm(dense, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1.0, norms)
        return dense / norms

    def save(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"vectorizer": self._vectorizer, "svd": self._svd,
                         "fitted": self._fitted, "dimension": self._dimension}, f)
        logger.info(f"TF-IDF backend saved to {path}")

    def load(self, path: Path):
        with open(path, "rb") as f:
            state = pickle.load(f)
        self._vectorizer = state["vectorizer"]
        self._svd = state["svd"]
        self._fitted = state["fitted"]
        self._dimension = state["dimension"]
        logger.info(f"TF-IDF backend loaded from {path}")

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def name(self) -> str:
        return "tfidf-svd-offline"


# ---------------------------------------------------------------------------
# Main EmbeddingEngine (tries sentence-transformers, falls back to TF-IDF)
# ---------------------------------------------------------------------------

class EmbeddingEngine:
    """
    Unified embedding engine with automatic backend selection.

    Priority:
      1. Sentence Transformers (best semantic quality, needs HuggingFace)
      2. TF-IDF + SVD (offline, good keyword/phrase matching)

    Both backends produce L2-normalised numpy float32 arrays.
    """

    def __init__(
        self,
        model_name: str = "all-MiniLM-L6-v2",
        tfidf_cache_path: Optional[Path] = None,
    ):
        self.model_name = model_name
        self.tfidf_cache_path = tfidf_cache_path
        self._st_model = None          # sentence-transformers model
        self._tfidf: Optional[TfidfEmbeddingBackend] = None
        self._backend: str = "unloaded"
        self._dimension: Optional[int] = None

    # ------------------------------------------------------------------
    # Backend selection
    # ------------------------------------------------------------------

    def _try_load_sentence_transformers(self) -> bool:
        """Attempt to load a sentence-transformers model. Returns True on success."""
        try:
            from sentence_transformers import SentenceTransformer
            logger.info(f"Trying to load sentence-transformers model: {self.model_name}")
            model = SentenceTransformer(self.model_name)
            test = model.encode(["test"], show_progress_bar=False)
            self._st_model = model
            self._dimension = test.shape[1]
            self._backend = "sentence_transformers"
            logger.info(f"Sentence-transformers loaded. dim={self._dimension}")
            return True
        except Exception as e:
            logger.warning(f"Sentence-transformers not available ({e}). Using TF-IDF fallback.")
            return False

    def _ensure_loaded(self, corpus: Optional[List[str]] = None):
        """Ensure a backend is loaded. If TF-IDF, requires corpus to fit."""
        if self._backend != "unloaded":
            return

        # Try sentence-transformers first
        if self._try_load_sentence_transformers():
            return

        # Fall back to TF-IDF
        self._tfidf = TfidfEmbeddingBackend(self.tfidf_cache_path)

        # Try loading cached TF-IDF
        if self.tfidf_cache_path and self.tfidf_cache_path.exists():
            try:
                self._tfidf.load(self.tfidf_cache_path)
                self._dimension = self._tfidf.dimension
                self._backend = "tfidf"
                return
            except Exception as e:
                logger.warning(f"TF-IDF cache load failed: {e}")

        if corpus:
            self._tfidf.fit(corpus)
            self._dimension = self._tfidf.dimension
            self._backend = "tfidf"
            if self.tfidf_cache_path:
                try:
                    self._tfidf.save(self.tfidf_cache_path)
                except Exception as e:
                    logger.warning(f"TF-IDF cache save failed: {e}")
        else:
            # Defer — will be fitted on first embed() call with a corpus
            self._backend = "tfidf_deferred"

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit_offline(self, corpus: List[str]):
        """
        Explicitly fit the TF-IDF backend on a corpus.
        Must be called before embed() when using the offline backend.
        Called automatically by embed() if corpus is provided there.
        """
        if self._tfidf is None:
            self._tfidf = TfidfEmbeddingBackend(self.tfidf_cache_path)
        self._tfidf.fit(corpus)
        self._dimension = self._tfidf.dimension
        self._backend = "tfidf"
        if self.tfidf_cache_path:
            try:
                self._tfidf.save(self.tfidf_cache_path)
            except Exception:
                pass

    def embed(
        self,
        texts: List[str],
        batch_size: int = 64,
        fit_corpus: Optional[List[str]] = None,
    ) -> np.ndarray:
        """
        Embed a list of texts. Returns (n, dimension) float32 array.

        fit_corpus: if provided and backend is TF-IDF, fit the vectoriser on
                    this corpus first (pass all KB texts at index time).
        """
        if not texts:
            return np.zeros((0, self._dimension or 256), dtype=np.float32)

        self._ensure_loaded(corpus=fit_corpus or texts if self._backend == "unloaded" else None)

        if self._backend == "sentence_transformers":
            embs = self._st_model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=False,
                normalize_embeddings=True,
            )
            return embs.astype(np.float32)

        elif self._backend in ("tfidf", "tfidf_deferred"):
            if self._backend == "tfidf_deferred":
                # First call — fit on the provided texts
                self._tfidf.fit(texts)
                self._dimension = self._tfidf.dimension
                self._backend = "tfidf"
            return self._tfidf.transform(texts)

        else:
            raise RuntimeError(f"Unknown embedding backend: {self._backend}")

    def embed_single(self, text: str) -> np.ndarray:
        """Embed a single string. Returns 1D float32 array."""
        result = self.embed([text])
        return result[0]

    # ------------------------------------------------------------------
    # Metadata
    # ------------------------------------------------------------------

    def is_loaded(self) -> bool:
        return self._backend not in ("unloaded", "tfidf_deferred")

    @property
    def dimension(self) -> int:
        return self._dimension or 256

    def model_info(self) -> dict:
        return {
            "model_name": self.model_name,
            "backend": self._backend,
            "dimension": self._dimension,
            "loaded": self.is_loaded(),
        }

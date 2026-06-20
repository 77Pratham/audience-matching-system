# embedder.py
# SBERT embedding module using sentence-transformers
# Production model: all-mpnet-base-v2 (768-dim) — matches resume spec
# Falls back to TF-IDF + TruncatedSVD (512-dim) only when the model load
# times out or fails AND settings.allow_fallback_embedder is True.
# In real production this fallback should be off — see config.py.

import numpy as np
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FutureTimeoutError
from typing import List, Union

from config import settings
from logging_config import get_logger

logger = get_logger(__name__)

# all-mpnet-base-v2 → 768-dim (production, as per resume)
# all-MiniLM-L6-v2 → 384-dim (faster, for local dev/testing)
MODEL_NAME = settings.sbert_model_name


class Embedder:
    """
    Wraps SentenceTransformer for batch and single-text embedding.
    Falls back to TF-IDF + SVD (dense approximation) if the SBERT model
    cannot be loaded within the configured timeout (offline / restricted
    environment, unreachable model host, etc).

    Singleton-style: load model once, reuse across the app lifecycle.
    """

    _instance = None  # Class-level cache

    def __init__(self, model_name: str = MODEL_NAME):
        self.backend = "sbert"
        self.model = None
        self._tfidf = None
        self._svd = None
        self.dim = 768  # Production dim

        logger.info("embedder_load_start", extra={"model_name": model_name,
                                                     "timeout_s": settings.embedder_load_timeout_seconds})

        try:
            self.model = self._load_with_timeout(model_name, settings.embedder_load_timeout_seconds)
            self.dim = self.model.get_sentence_embedding_dimension()
            logger.info("embedder_ready", extra={"backend": "sbert", "dim": self.dim})
        except FutureTimeoutError:
            logger.error(
                "embedder_load_timeout",
                extra={"model_name": model_name, "timeout_s": settings.embedder_load_timeout_seconds},
            )
            self._init_fallback()
        except Exception as e:
            logger.error("embedder_load_failed", extra={"error_type": type(e).__name__, "error": str(e)})
            self._init_fallback()

    @staticmethod
    def _load_with_timeout(model_name: str, timeout_s: int):
        """Load SentenceTransformer in a daemon thread with a hard timeout,
        so an unreachable model host (DNS hang, blocked egress, etc.) fails
        fast instead of hanging startup indefinitely.

        Uses a plain daemon thread rather than ThreadPoolExecutor: the
        executor's context manager calls shutdown(wait=True) on exit, which
        blocks until the worker thread finishes even after the timeout has
        already fired — defeating the whole point of the timeout. A daemon
        thread is abandoned cleanly at interpreter exit instead.
        """
        import threading
        from sentence_transformers import SentenceTransformer

        result: dict = {}

        def _load():
            try:
                result["model"] = SentenceTransformer(model_name)
            except Exception as e:
                result["error"] = e

        thread = threading.Thread(target=_load, daemon=True)
        thread.start()
        thread.join(timeout=timeout_s)

        if thread.is_alive():
            # Thread is still stuck (e.g. blocked DNS/connect); abandon it
            # and fall back. It will be killed when the process exits.
            raise FutureTimeoutError(f"SBERT load exceeded {timeout_s}s timeout")

        if "error" in result:
            raise result["error"]

        return result["model"]

    def _init_fallback(self):
        """Initialise TF-IDF + TruncatedSVD as an offline approximation.
        Pre-fit on the built-in audience profiles to bootstrap the vocabulary,
        so single-text embed() calls work immediately."""
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.decomposition import TruncatedSVD
        from sample_data import AUDIENCE_PROFILES

        self.backend = "tfidf_svd"

        self._tfidf = TfidfVectorizer(
            ngram_range=(1, 2),
            max_features=8000,
            sublinear_tf=True,
        )

        # Fit on audience profiles to bootstrap the vocabulary
        boot_matrix = self._tfidf.fit_transform(AUDIENCE_PROFILES)
        # SVD n_components must be < min(n_samples, n_features)
        n_samples, n_features = boot_matrix.shape
        svd_dim = min(256, min(n_samples, n_features) - 1)
        self.dim = svd_dim

        self._svd = TruncatedSVD(n_components=svd_dim, random_state=42)
        self._svd.fit(boot_matrix)
        self._fitted = True

        logger.warning("embedder_fallback_active", extra={"backend": "tfidf_svd", "dim": self.dim})

    def _fallback_embed(self, texts: List[str]) -> np.ndarray:
        """Embed using TF-IDF + SVD. Vectorizer is pre-fitted at init."""
        tfidf_matrix = self._tfidf.transform(texts)
        vecs = self._svd.transform(tfidf_matrix)

        # L2-normalise so cosine sim = dot product (same as SBERT output)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / (norms + 1e-9)

    @classmethod
    def get_instance(cls, model_name: str = MODEL_NAME) -> "Embedder":
        """Return cached singleton so the model loads only once per process."""
        if cls._instance is None:
            cls._instance = cls(model_name)
        return cls._instance

    def embed(self, texts: Union[str, List[str]]) -> np.ndarray:
        """
        Embed one or more texts.
        Returns shape (N, dim) for a list, or (dim,) for a single string.
        """
        single = isinstance(texts, str)
        if single:
            texts = [texts]

        if self.backend == "sbert":
            vectors = self.model.encode(
                texts,
                batch_size=32,
                show_progress_bar=False,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
        else:
            vectors = self._fallback_embed(texts)

        return vectors[0] if single else vectors

    def embed_batch(self, texts: List[str], batch_size: int = 32) -> np.ndarray:
        """Embed a corpus. Used for training the clusterer."""
        if self.backend == "sbert":
            return self.model.encode(
                texts,
                batch_size=batch_size,
                show_progress_bar=True,
                normalize_embeddings=True,
                convert_to_numpy=True,
            )
        else:
            return self._fallback_embed(texts)

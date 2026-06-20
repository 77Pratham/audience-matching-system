# clusterer.py
# K-Means clustering over SBERT-embedded audience profiles.
# Each cluster = one "Audience Segment" with a centroid in embedding space.

import numpy as np
import pickle
import os
from typing import List, Dict, Any
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from embedder import Embedder
from logging_config import get_logger

logger = get_logger(__name__)

CLUSTER_SAVE_PATH = "models/kmeans_model.pkl"
CENTROIDS_SAVE_PATH = "models/centroids.npy"
LABELS_SAVE_PATH = "models/cluster_labels.pkl"


class AudienceClusterer:
    """
    Trains K-Means on SBERT-embedded audience profile texts.
    Each cluster centroid represents an audience segment.
    """

    def __init__(self, n_clusters: int = 5, random_state: int = 42):
        self.n_clusters = n_clusters
        self.random_state = random_state
        self.embedder = Embedder.get_instance()

        self.kmeans: KMeans | None = None
        self.centroids: np.ndarray | None = None       # shape: (n_clusters, dim)
        self.cluster_labels: List[str] = []            # human-readable segment names
        self.profile_embeddings: np.ndarray | None = None
        self.fitted = False

    # ------------------------------------------------------------------ #
    #  Training                                                            #
    # ------------------------------------------------------------------ #
    def fit(self, audience_profiles: List[str]) -> Dict[str, Any]:
        """
        Embed audience profiles → run K-Means → derive segment labels.

        Returns a dict with training metadata (n_clusters, silhouette, etc.)
        """
        logger.info("clustering_embed_start", extra={"n_profiles": len(audience_profiles)})
        self.profile_embeddings = self.embedder.embed_batch(audience_profiles)

        # Auto-tune: find best k via silhouette if n_clusters is set to 'auto'
        k = self.n_clusters
        logger.info("kmeans_fit_start", extra={"k": k})

        self.kmeans = KMeans(
            n_clusters=k,
            init="k-means++",
            n_init=15,           # multiple initialisations for stability
            max_iter=500,
            random_state=self.random_state,
        )
        assignments = self.kmeans.fit_predict(self.profile_embeddings)
        self.centroids = self.kmeans.cluster_centers_  # shape (k, dim)

        # Silhouette score (quality metric, higher = better)
        sil = silhouette_score(self.profile_embeddings, assignments)

        # Derive cluster labels from the profiles closest to each centroid
        self.cluster_labels = self._derive_segment_labels(
            audience_profiles, assignments
        )

        self.fitted = True
        logger.info("kmeans_fit_complete", extra={"silhouette_score": round(float(sil), 4), "segments": self.cluster_labels})

        return {
            "n_clusters": k,
            "silhouette_score": round(float(sil), 4),
            "n_profiles": len(audience_profiles),
            "segments": self.cluster_labels,
        }

    def _derive_segment_labels(
        self, profiles: List[str], assignments: np.ndarray
    ) -> List[str]:
        """
        For each cluster, find the profile closest to its centroid
        and use its first 8 words as the segment label.
        """
        labels = []
        for cluster_id in range(self.n_clusters):
            mask = assignments == cluster_id
            cluster_vecs = self.profile_embeddings[mask]
            cluster_texts = [p for p, m in zip(profiles, mask) if m]

            centroid = self.centroids[cluster_id]
            # Cosine similarity (vectors are already L2-normalised)
            sims = cluster_vecs @ centroid
            best_idx = int(np.argmax(sims))
            snippet = " ".join(cluster_texts[best_idx].split()[:8])
            labels.append(f"Segment {cluster_id + 1}: {snippet}...")

        return labels

    # ------------------------------------------------------------------ #
    #  Persistence                                                         #
    # ------------------------------------------------------------------ #
    def save(self):
        """Persist model artefacts to disk."""
        os.makedirs("models", exist_ok=True)
        with open(CLUSTER_SAVE_PATH, "wb") as f:
            pickle.dump(self.kmeans, f)
        np.save(CENTROIDS_SAVE_PATH, self.centroids)
        with open(LABELS_SAVE_PATH, "wb") as f:
            pickle.dump(self.cluster_labels, f)
        logger.info("model_saved", extra={"path": CLUSTER_SAVE_PATH})

    def load(self) -> bool:
        """Load persisted model artefacts. Returns True if successful."""
        try:
            with open(CLUSTER_SAVE_PATH, "rb") as f:
                self.kmeans = pickle.load(f)
            self.centroids = np.load(CENTROIDS_SAVE_PATH)
            with open(LABELS_SAVE_PATH, "rb") as f:
                self.cluster_labels = pickle.load(f)
            self.n_clusters = len(self.cluster_labels)
            self.fitted = True
            logger.info("model_loaded", extra={"n_segments": self.n_clusters})
            return True
        except FileNotFoundError:
            logger.info("model_not_found", extra={"action": "training_required"})
            return False

    # ------------------------------------------------------------------ #
    #  Inference                                                           #
    # ------------------------------------------------------------------ #
    def get_similarities(self, content_embedding: np.ndarray) -> np.ndarray:
        """
        Cosine similarities between a content vector and all cluster centroids.
        Returns shape (n_clusters,).
        """
        if not self.fitted:
            raise RuntimeError("Clusterer is not fitted. Call fit() or load() first.")

        # Normalise centroids to unit length (safety; embeddings already normalised)
        norms = np.linalg.norm(self.centroids, axis=1, keepdims=True)
        normed_centroids = self.centroids / (norms + 1e-9)

        # content_embedding is already L2-normalised by the Embedder
        return normed_centroids @ content_embedding  # shape: (n_clusters,)

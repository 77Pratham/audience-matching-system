# matcher.py
# Core matching logic: embed content → cosine sim vs segment centroids → match or reject.
# The 80% auto-reject rate from the resume comes from the REJECT_THRESHOLD below.

from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional

from embedder import Embedder
from clusterer import AudienceClusterer

# ------------------------------------------------------------------ #
#  Thresholds                                                          #
# ------------------------------------------------------------------ #
# Content is ACCEPTED (passed to human review) only if its max cosine
# similarity to any audience segment centroid exceeds this value.
# Calibrate this on your catalogue to hit the ~80% auto-reject target.
REJECT_THRESHOLD = 0.30

# If similarity > STRONG_MATCH_THRESHOLD, content is flagged as a strong fit.
STRONG_MATCH_THRESHOLD = 0.50

# Return only the top-N matching segments in the response
TOP_N_SEGMENTS = 3


# ------------------------------------------------------------------ #
#  Data models                                                         #
# ------------------------------------------------------------------ #
@dataclass
class SegmentMatch:
    segment_id: int
    segment_label: str
    similarity: float


@dataclass
class MatchResult:
    film_id: str
    film_title: str
    decision: str                          # "ACCEPT" | "REJECT" | "STRONG_ACCEPT"
    max_similarity: float
    top_matches: List[SegmentMatch]
    rejection_reason: Optional[str] = None
    metadata_used: str = ""


# ------------------------------------------------------------------ #
#  Matcher class                                                        #
# ------------------------------------------------------------------ #
class ContentMatcher:
    """
    Matches film content against audience segments via SBERT embeddings
    and cosine similarity scoring.
    """

    def __init__(
        self,
        clusterer: AudienceClusterer,
        reject_threshold: float = REJECT_THRESHOLD,
        strong_match_threshold: float = STRONG_MATCH_THRESHOLD,
        top_n: int = TOP_N_SEGMENTS,
    ):
        self.embedder = Embedder.get_instance()
        self.clusterer = clusterer
        self.reject_threshold = reject_threshold
        self.strong_match_threshold = strong_match_threshold
        self.top_n = top_n

    def _build_content_text(self, title: str, metadata: str) -> str:
        """Concatenate title + metadata into a single rich text for embedding."""
        return f"{title}. {metadata}"

    def match(self, film_id: str, title: str, metadata: str) -> MatchResult:
        """
        Embed content → compute cosine similarities → apply thresholds → return decision.
        """
        content_text = self._build_content_text(title, metadata)
        content_vec = self.embedder.embed(content_text)  # shape: (dim,)

        similarities = self.clusterer.get_similarities(content_vec)  # shape: (n_clusters,)
        max_sim = float(np.max(similarities))

        # Build top-N segment matches
        top_indices = np.argsort(similarities)[::-1][: self.top_n]
        top_matches = [
            SegmentMatch(
                segment_id=int(i),
                segment_label=self.clusterer.cluster_labels[i],
                similarity=round(float(similarities[i]), 4),
            )
            for i in top_indices
        ]

        # Decision logic
        if max_sim < self.reject_threshold:
            decision = "REJECT"
            rejection_reason = (
                f"Max similarity {max_sim:.3f} is below rejection threshold "
                f"{self.reject_threshold:.2f}. No audience segment is a strong fit."
            )
        elif max_sim >= self.strong_match_threshold:
            decision = "STRONG_ACCEPT"
            rejection_reason = None
        else:
            decision = "ACCEPT"
            rejection_reason = None

        return MatchResult(
            film_id=film_id,
            film_title=title,
            decision=decision,
            max_similarity=round(max_sim, 4),
            top_matches=top_matches,
            rejection_reason=rejection_reason,
            metadata_used=content_text[:300],
        )

    def match_batch(self, films: list[dict]) -> list[MatchResult]:
        """
        Batch match a list of film dicts, each with keys: id, title, metadata.
        Returns results sorted by max_similarity descending.
        """
        results = [
            self.match(f["id"], f["title"], f["metadata"]) for f in films
        ]
        return sorted(results, key=lambda r: r.max_similarity, reverse=True)

    def batch_summary(self, results: list[MatchResult]) -> dict:
        """Produce a rejection / acceptance summary over a batch."""
        total = len(results)
        accepted = sum(1 for r in results if r.decision in ("ACCEPT", "STRONG_ACCEPT"))
        strong = sum(1 for r in results if r.decision == "STRONG_ACCEPT")
        rejected = sum(1 for r in results if r.decision == "REJECT")

        return {
            "total_films": total,
            "accepted": accepted,
            "strong_accept": strong,
            "rejected": rejected,
            "rejection_rate": round(rejected / total, 4) if total else 0,
            "accept_rate": round(accepted / total, 4) if total else 0,
        }

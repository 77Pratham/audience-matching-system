# main.py
# FastAPI application for the Audience Matching & Embedding System
# Endpoints: /health, /train, /match, /match/batch, /match/demo, /segments

import time
import uuid
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException, Depends, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional
import uvicorn

from config import settings
from logging_config import configure_logging, get_logger
from auth import verify_api_key
from embedder import Embedder
from clusterer import AudienceClusterer
from matcher import ContentMatcher
from sample_data import AUDIENCE_PROFILES, SAMPLE_FILMS

configure_logging()
logger = get_logger(__name__)

# ------------------------------------------------------------------ #
#  Global state (loaded once on startup)                               #
# ------------------------------------------------------------------ #
clusterer: AudienceClusterer | None = None
matcher: ContentMatcher | None = None


# ------------------------------------------------------------------ #
#  Startup / Shutdown                                                   #
# ------------------------------------------------------------------ #
@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load or train the model on startup. Fails loudly if the embedder can't load."""
    global clusterer, matcher

    logger.info("startup_begin", extra={"environment": settings.environment})

    if settings.require_auth and settings.api_key == "dev-only-change-me":
        logger.warning(
            "insecure_default_api_key",
            extra={"hint": "Set API_KEY env var before deploying to production."},
        )

    try:
        Embedder.get_instance(settings.sbert_model_name)
    except Exception:
        # Fail loudly rather than silently degrading model quality in production.
        logger.exception("embedder_load_failed")
        raise

    clusterer = AudienceClusterer(n_clusters=settings.n_clusters)

    if not clusterer.load():
        logger.info("training_fresh_model", extra={"n_profiles": len(AUDIENCE_PROFILES)})
        train_meta = clusterer.fit(AUDIENCE_PROFILES)
        clusterer.save()
        logger.info("training_complete", extra=train_meta)

    matcher = ContentMatcher(
        clusterer=clusterer,
        reject_threshold=settings.reject_threshold,
        strong_match_threshold=settings.strong_match_threshold,
    )
    logger.info("startup_complete", extra={"n_segments": clusterer.n_clusters})
    yield
    logger.info("shutdown")


# ------------------------------------------------------------------ #
#  FastAPI app                                                          #
# ------------------------------------------------------------------ #
app = FastAPI(
    title="Audience Matching & Embedding System",
    description=(
        "SBERT + K-Means pipeline to match film content against audience segments. "
        "Auto-rejects content that doesn't fit any segment, reducing manual review load."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — lock this down to known origins in real production.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] if settings.environment != "production" else [],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    """Attach a request ID to every request and log timing + outcome."""
    request_id = str(uuid.uuid4())[:8]
    start = time.perf_counter()

    logger.info(
        "request_started",
        extra={"request_id": request_id, "method": request.method, "path": request.url.path},
    )

    try:
        response = await call_next(request)
    except Exception:
        logger.exception("request_failed", extra={"request_id": request_id})
        raise

    duration_ms = round((time.perf_counter() - start) * 1000, 2)
    logger.info(
        "request_finished",
        extra={
            "request_id": request_id,
            "status_code": response.status_code,
            "duration_ms": duration_ms,
        },
    )
    response.headers["X-Request-ID"] = request_id
    return response


# ------------------------------------------------------------------ #
#  Pydantic schemas                                                     #
# ------------------------------------------------------------------ #
class FilmInput(BaseModel):
    id: str = Field(..., min_length=1, max_length=64, example="F001")
    title: str = Field(..., min_length=1, max_length=300, example="Iron Fist Rising")
    metadata: str = Field(
        ...,
        min_length=1,
        max_length=5000,
        example="Martial arts action. An underground fighter seeks revenge. Intense combat.",
    )


class BatchFilmInput(BaseModel):
    films: List[FilmInput] = Field(..., min_length=1, max_length=200)


class TrainRequest(BaseModel):
    audience_profiles: Optional[List[str]] = Field(
        default=None,
        description="Custom audience profiles. Defaults to built-in profiles if empty.",
    )
    n_clusters: int = Field(default=5, ge=2, le=20)
    reject_threshold: float = Field(default=0.30, ge=0.0, le=1.0)
    strong_match_threshold: float = Field(default=0.50, ge=0.0, le=1.0)


# ------------------------------------------------------------------ #
#  Endpoints                                                            #
# ------------------------------------------------------------------ #
@app.get("/health", tags=["System"])
def health():
    """Check system status. Used for container liveness/readiness probes."""
    ready = clusterer is not None and clusterer.fitted
    return {
        "status": "ok" if ready else "not_ready",
        "model_loaded": ready,
        "n_segments": clusterer.n_clusters if clusterer else None,
        "environment": settings.environment,
    }


@app.get("/segments", tags=["Segments"])
def list_segments():
    """List all trained audience segments and their labels."""
    if not clusterer or not clusterer.fitted:
        raise HTTPException(status_code=503, detail="Model not trained yet.")
    return {
        "n_segments": clusterer.n_clusters,
        "segments": [
            {"id": i, "label": label}
            for i, label in enumerate(clusterer.cluster_labels)
        ],
    }


@app.post("/train", tags=["Training"], dependencies=[Depends(verify_api_key)])
def train(req: TrainRequest):
    """
    (Re)train the K-Means audience segmentation model.
    Requires X-API-Key header. Pass custom audience_profiles or leave empty
    to use built-in data.
    """
    global clusterer, matcher

    profiles = req.audience_profiles or AUDIENCE_PROFILES
    if len(profiles) < req.n_clusters:
        raise HTTPException(
            status_code=400,
            detail=f"Need at least {req.n_clusters} profiles to form {req.n_clusters} clusters.",
        )

    logger.info("retrain_requested", extra={"n_profiles": len(profiles), "n_clusters": req.n_clusters})

    new_clusterer = AudienceClusterer(n_clusters=req.n_clusters)
    train_meta = new_clusterer.fit(profiles)
    new_clusterer.save()

    # Swap pointers only after successful training so a failed retrain
    # never leaves the service without a usable model.
    clusterer = new_clusterer
    matcher = ContentMatcher(
        clusterer=clusterer,
        reject_threshold=req.reject_threshold,
        strong_match_threshold=req.strong_match_threshold,
    )

    logger.info("retrain_complete", extra=train_meta)
    return {"message": "Training complete.", "training_metadata": train_meta}


@app.post("/match", tags=["Matching"], dependencies=[Depends(verify_api_key)])
def match_film(film: FilmInput):
    """Match a single film against audience segments. Requires X-API-Key header."""
    if not matcher:
        raise HTTPException(status_code=503, detail="Matcher not initialised.")

    result = matcher.match(film.id, film.title, film.metadata)

    logger.info(
        "film_matched",
        extra={"film_id": result.film_id, "decision": result.decision, "max_similarity": result.max_similarity},
    )

    return {
        "film_id": result.film_id,
        "film_title": result.film_title,
        "decision": result.decision,
        "max_similarity": result.max_similarity,
        "rejection_reason": result.rejection_reason,
        "top_matching_segments": [
            {
                "segment_id": m.segment_id,
                "segment_label": m.segment_label,
                "similarity": m.similarity,
            }
            for m in result.top_matches
        ],
    }


@app.post("/match/batch", tags=["Matching"], dependencies=[Depends(verify_api_key)])
def match_batch(req: BatchFilmInput):
    """Match a batch of films (max 200 per request). Requires X-API-Key header."""
    if not matcher:
        raise HTTPException(status_code=503, detail="Matcher not initialised.")

    films = [{"id": f.id, "title": f.title, "metadata": f.metadata} for f in req.films]
    results = matcher.match_batch(films)
    summary = matcher.batch_summary(results)

    logger.info("batch_matched", extra=summary)

    return {
        "summary": summary,
        "results": [
            {
                "film_id": r.film_id,
                "film_title": r.film_title,
                "decision": r.decision,
                "max_similarity": r.max_similarity,
                "rejection_reason": r.rejection_reason,
                "top_segment": {
                    "segment_id": r.top_matches[0].segment_id,
                    "segment_label": r.top_matches[0].segment_label,
                    "similarity": r.top_matches[0].similarity,
                }
                if r.top_matches
                else None,
            }
            for r in results
        ],
    }


@app.post("/match/demo", tags=["Matching"])
def demo_match():
    """Run the full matching pipeline on built-in sample films. No auth required (demo only)."""
    if not matcher:
        raise HTTPException(status_code=503, detail="Matcher not initialised.")

    results = matcher.match_batch(SAMPLE_FILMS)
    summary = matcher.batch_summary(results)

    return {
        "summary": summary,
        "results": [
            {
                "film_id": r.film_id,
                "film_title": r.film_title,
                "decision": r.decision,
                "max_similarity": r.max_similarity,
                "rejection_reason": r.rejection_reason,
            }
            for r in results
        ],
    }


# ------------------------------------------------------------------ #
#  Entry point                                                          #
# ------------------------------------------------------------------ #
if __name__ == "__main__":
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=(settings.environment == "development"))

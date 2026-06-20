# auth.py
# Simple API key authentication via X-API-Key header.
# Not OAuth/JWT — deliberately minimal for a small internal service.
# Swap for proper JWT/OAuth2 if this ever sits behind a public gateway with
# multiple clients/users needing different permission scopes.

from fastapi import Header, HTTPException, status
from typing import Optional
import secrets

from config import settings
from logging_config import get_logger

logger = get_logger(__name__)


async def verify_api_key(x_api_key: Optional[str] = Header(default=None)):
    """
    FastAPI dependency. Add to any route with:
        @app.post("/train", dependencies=[Depends(verify_api_key)])

    Compares against settings.api_key using constant-time comparison
    to avoid timing attacks. Disabled entirely if settings.require_auth=False
    (local dev convenience only — never disable in production).
    """
    if not settings.require_auth:
        return True

    if x_api_key is None:
        logger.warning("auth_failed", extra={"reason": "missing_header"})
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing X-API-Key header.",
        )

    if not secrets.compare_digest(x_api_key, settings.api_key):
        logger.warning("auth_failed", extra={"reason": "invalid_key"})
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key.",
        )

    return True

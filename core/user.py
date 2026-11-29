"""Password hashing, HS256 JWT tokens, and FastAPI current-user dependency."""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import time
from typing import Any

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerifyMismatchError
from dotenv import load_dotenv
from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel
from sqlalchemy.orm import Session

from core.db import get_db
from src.models.db_models import User

load_dotenv()

logger = logging.getLogger(__name__)
bearer = HTTPBearer()
_password_hasher = PasswordHasher()
_DEFAULT_DEV_SECRET = "dev-insecure-jwt-secret-set-JWT_SECRET_KEY-in-env"
_warned_default_secret = False

JWT_EXPIRE_MINUTES = int(os.getenv("JWT_EXPIRE_MINUTES", "1440"))


class UserDetail(BaseModel):
    user_id: str
    username: str
    role: str = "user"
    organization_name: str


def _jwt_secret() -> bytes:
    global _warned_default_secret
    secret = os.getenv("JWT_SECRET_KEY", "").strip()
    if not secret:
        if not _warned_default_secret:
            logger.warning("JWT_SECRET_KEY not set in environment; using development fallback secret.")
            _warned_default_secret = True
        secret = _DEFAULT_DEV_SECRET
    return secret.encode("utf-8")


def _b64url_encode(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _b64url_decode(segment: str) -> bytes:
    padding = "=" * (-len(segment) % 4)
    return base64.urlsafe_b64decode(segment + padding)


def hash_password(password: str) -> str:
    """Hash a plaintext password using Argon2id."""
    return _password_hasher.hash(password)


def verify_password(plain_password: str, password_hash: str) -> bool:
    """Verify a plaintext password against an Argon2id hash."""
    try:
        return _password_hasher.verify(password_hash, plain_password)
    except (VerifyMismatchError, InvalidHashError):
        return False


def create_access_token(
    user: User | UserDetail,
    *,
    expires_minutes: int | None = None,
) -> str:
    """Sign a standard HS256 JWT access token for a user."""
    ttl = (expires_minutes if expires_minutes is not None else JWT_EXPIRE_MINUTES) * 60
    now = int(time.time())
    header = {"alg": "HS256", "typ": "JWT"}
    payload = {
        "sub": user.user_id,
        "username": user.username,
        "role": user.role,
        "organization_name": user.organization_name,
        "iat": now,
        "exp": now + ttl,
    }
    signing_input = ".".join(
        [
            _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8")),
            _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8")),
        ]
    )
    signature = hmac.new(
        _jwt_secret(), signing_input.encode("ascii"), hashlib.sha256
    ).digest()
    return f"{signing_input}.{_b64url_encode(signature)}"


def decode_access_token(token: str) -> dict[str, Any]:
    """Validate HS256 signature and expiration and return JWT claims."""
    parts = token.split(".")
    if len(parts) != 3:
        raise ValueError("Malformed JWT")
    header_b64, payload_b64, sig_b64 = parts

    try:
        header = json.loads(_b64url_decode(header_b64))
        payload = json.loads(_b64url_decode(payload_b64))
        provided_sig = _b64url_decode(sig_b64)
    except Exception as exc:
        raise ValueError("Invalid JWT encoding") from exc

    if not isinstance(header, dict) or header.get("alg") != "HS256":
        raise ValueError("Unsupported JWT algorithm")
    if not isinstance(payload, dict):
        raise ValueError("Invalid JWT payload")

    expected_sig = hmac.new(
        _jwt_secret(), f"{header_b64}.{payload_b64}".encode("ascii"), hashlib.sha256
    ).digest()
    if not hmac.compare_digest(provided_sig, expected_sig):
        raise ValueError("Invalid JWT signature")

    exp = payload.get("exp")
    if not isinstance(exp, (int, float)) or time.time() >= exp:
        raise ValueError("JWT expired")

    if not isinstance(payload.get("sub"), str) or not payload["sub"]:
        raise ValueError("Missing subject claim")

    return payload


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(bearer),
    db: Session = Depends(get_db),
) -> UserDetail:
    """Authenticate Bearer JWT and resolve the backing PostgreSQL user."""
    unauthorized = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Invalid or expired token",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        claims = decode_access_token(credentials.credentials)
    except ValueError:
        raise unauthorized

    user = db.query(User).filter_by(user_id=claims["sub"]).first()
    if not user:
        raise unauthorized

    return UserDetail(
        user_id=user.user_id,
        username=user.username,
        role=user.role,
        organization_name=user.organization_name,
    )

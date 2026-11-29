import os
from datetime import timedelta
from functools import lru_cache
from io import BytesIO

from dotenv import load_dotenv
from minio import Minio

load_dotenv()

BUCKET = os.getenv("MINIO_BUCKET", "pdf-documents")
_ENDPOINT = os.getenv("MINIO_ENDPOINT", "localhost:9000")
_PUBLIC_ENDPOINT = os.getenv("MINIO_PUBLIC_ENDPOINT", _ENDPOINT)
_REGION = os.getenv("MINIO_REGION", "us-east-1")


@lru_cache
def _client() -> Minio:
    return Minio(
        _ENDPOINT,
        access_key=os.getenv("MINIO_ACCESS_KEY", "minioadmin"),
        secret_key=os.getenv("MINIO_SECRET_KEY", "minioadmin"),
        secure=False,
    )


@lru_cache
def _presign_client() -> Minio:
    return Minio(
        _PUBLIC_ENDPOINT,
        access_key=os.getenv("MINIO_ACCESS_KEY", "minioadmin"),
        secret_key=os.getenv("MINIO_SECRET_KEY", "minioadmin"),
        secure=False,
        region=_REGION,
    )


def ensure_bucket() -> None:
    """Call once at startup (in lifespan), not per request."""
    client = _client()
    if not client.bucket_exists(BUCKET):
        client.make_bucket(BUCKET)


def make_object_key(user_id: str, file_name: str, *, edited: bool = False) -> str:
    folder = "edited" if edited else "uploads"
    return f"{user_id}/{folder}/{file_name}"


def upload_bytes(data: bytes, key: str, content_type: str = "application/pdf") -> str:
    _client().put_object(
        BUCKET,
        key,
        BytesIO(data),
        length=len(data),
        content_type=content_type,
    )
    return key


def download_bytes(key: str) -> bytes:
    response = _client().get_object(BUCKET, key)
    try:
        return response.read()
    finally:
        response.close()
        response.release_conn()


def get_presigned_url(key: str, expires_in: int = 3600) -> str:
    return _presign_client().presigned_get_object(
        BUCKET,
        key,
        expires=timedelta(seconds=expires_in),
    )


def delete_object(key: str) -> None:
    _client().remove_object(BUCKET, key)

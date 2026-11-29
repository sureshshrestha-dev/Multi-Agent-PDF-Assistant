from __future__ import annotations

import importlib.util
import os
from collections.abc import Sequence
from datetime import datetime, timezone
from functools import lru_cache
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_postgres import PGVector
from sqlalchemy import delete as sa_delete, select as sa_select

from core.db import engine
from core.pii import mask_pii, should_mask_pii
from core.user import UserDetail

DEFAULT_COLLECTION_NAME = "pdf_documents"
DEFAULT_GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_OLLAMA_EMBEDDING_MODEL = "nomic-embed-text"
DEFAULT_FASTEMBED_MODEL = "BAAI/bge-small-en-v1.5"


class PGVectorStore:
    def __init__(
        self,
        embeddings: Embeddings,
        collection_name: str = DEFAULT_COLLECTION_NAME,
        *,
        current_user: UserDetail,
        embedding_length: int | None = None,
    ) -> None:
        self.collection_name = collection_name
        self.current_user = current_user
        self.store = PGVector(
            embeddings=embeddings,
            connection=engine,
            collection_name=collection_name,
            embedding_length=embedding_length,
            use_jsonb=True,
            create_extension=True,
        )

    def add_documents(
        self,
        documents: Sequence[Document],
        file_name: str,
        ids: list[str] | None = None,
        original_name: str | None = None,
        redact_pii: bool | None = None,
    ) -> list[str]:
        should_redact = should_mask_pii() if redact_pii is None else redact_pii
        payload = {
            "file_name": file_name,
            "original_name": original_name or file_name,
            "user_id": self.current_user.user_id,
            "organization_name": self.current_user.organization_name,
            "uploaded_at": datetime.now(timezone.utc).isoformat(),
            "is_latest": True,
        }

        enriched = [
            Document(
                id=doc.id,
                page_content=mask_pii(doc.page_content) if should_redact else doc.page_content,
                metadata={**(doc.metadata or {}), **payload},
            )
            for doc in documents
        ]
        return self.store.add_documents(enriched, ids=ids)

    def similarity_search(
        self,
        query: str,
        k: int = 4,
        filter: dict[str, Any] | None = None,
    ) -> list[Document]:
        filters: list[dict[str, Any]] = [
            {"user_id": self.current_user.user_id},
            {"organization_name": self.current_user.organization_name},
            {"$or": [{"is_latest": True}, {"is_latest": {"$exists": False}}]},
        ]
        if filter:
            filters.append(filter)
        return self.store.similarity_search(query, k=k, filter={"$and": filters})

    def delete_file(self, file_name: str) -> int:
        with self.store._make_sync_session() as session:
            collection = self.store.get_collection(session)
            if not collection:
                return 0

            filter_clause = self.store._create_filter_clause(
                {
                    "file_name": file_name,
                    "user_id": self.current_user.user_id,
                    "organization_name": self.current_user.organization_name,
                }
            )
            stmt = (
                sa_delete(self.store.EmbeddingStore)
                .where(self.store.EmbeddingStore.collection_id == collection.uuid)
                .where(filter_clause)
            )
            result = session.execute(stmt)
            session.commit()
            return result.rowcount or 0

    def mark_outdated(self, file_name: str) -> int:
        """Mark all vector chunks for `file_name` as outdated (`is_latest=False`)."""
        with self.store._make_sync_session() as session:
            collection = self.store.get_collection(session)
            if not collection:
                return 0

            filter_clause = self.store._create_filter_clause(
                {
                    "file_name": file_name,
                    "user_id": self.current_user.user_id,
                    "organization_name": self.current_user.organization_name,
                }
            )
            stmt = (
                sa_select(self.store.EmbeddingStore)
                .where(self.store.EmbeddingStore.collection_id == collection.uuid)
                .where(filter_clause)
            )
            rows = session.execute(stmt).scalars().all()
            for row in rows:
                row.cmetadata = {**(row.cmetadata or {}), "is_latest": False}
            if rows:
                session.commit()
            return len(rows)

    def list_embedded_files(self) -> set[str]:
        """Return distinct latest file_name values stored in PGVector for the current user."""
        with self.store._make_sync_session() as session:
            collection = self.store.get_collection(session)
            if not collection:
                return set()

            filter_clause = self.store._create_filter_clause(
                {
                    "user_id": self.current_user.user_id,
                    "organization_name": self.current_user.organization_name,
                }
            )
            stmt = (
                sa_select(self.store.EmbeddingStore.cmetadata)
                .where(self.store.EmbeddingStore.collection_id == collection.uuid)
                .where(filter_clause)
            )
            rows = session.execute(stmt).scalars().all()
            return {
                meta["file_name"]
                for meta in rows
                if isinstance(meta, dict)
                and meta.get("file_name")
                and meta.get("is_latest", True) is not False
            }


def _gemini_embedding_key() -> str | None:
    return (
        os.getenv("GEMINI_EMBEDDING_KEY")
        or os.getenv("GOOGLE_API_KEY")
        or os.getenv("GEMINI_API_KEY")
        or ""
    ).strip() or None


def _openai_embedding_key() -> str | None:
    return (
        os.getenv("EMBEDDING_API_KEY")
        or os.getenv("OPENAI_API_KEY")
        or ""
    ).strip() or None


def _resolve_embedding_model(specific_env: str, default_model: str) -> str:
    env_model = os.getenv("EMBEDDING_MODEL", "").strip()
    non_gemini_env = (
        env_model
        if env_model and env_model != DEFAULT_GEMINI_EMBEDDING_MODEL
        else ""
    )
    return os.getenv(specific_env, "").strip() or non_gemini_env or default_model


class LocalFastEmbedEmbeddings(Embeddings):
    """Local in-process embeddings powered by FastEmbed ONNX models."""

    def __init__(
        self,
        model_name: str = DEFAULT_FASTEMBED_MODEL,
        cache_dir: str | None = None,
    ) -> None:
        from fastembed import TextEmbedding

        self.model_name = model_name
        self.cache_dir = cache_dir
        self._model = TextEmbedding(model_name=model_name, cache_dir=cache_dir)

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        return [vec.tolist() for vec in self._model.embed(texts)]

    def embed_query(self, text: str) -> list[float]:
        return next(iter(self._model.query_embed(text))).tolist()


@lru_cache(maxsize=4)
def _cached_fastembed(model_name: str, cache_dir: str) -> Embeddings:
    return LocalFastEmbedEmbeddings(model_name=model_name, cache_dir=cache_dir)


def get_embeddings() -> Embeddings:
    provider = (os.getenv("EMBEDDING_PROVIDER", "auto").strip().lower() or "auto")

    if provider == "auto":
        if _gemini_embedding_key():
            provider = "gemini"
        elif _openai_embedding_key() or os.getenv("EMBEDDING_BASE_URL", "").strip():
            provider = "openai"
        elif (
            os.getenv("OLLAMA_EMBEDDING_MODEL", "").strip()
            or os.getenv("OLLAMA_BASE_URL", "").strip()
        ):
            provider = "ollama"
        elif importlib.util.find_spec("fastembed") is not None:
            provider = "fastembed"
        else:
            raise RuntimeError(
                "No embedding provider configured. Groq does not provide an embeddings API; "
                "configure local embeddings (EMBEDDING_PROVIDER=local with fastembed installed), "
                "Gemini (GEMINI_EMBEDDING_KEY / GOOGLE_API_KEY / GEMINI_API_KEY), "
                "OpenAI-compatible (EMBEDDING_PROVIDER=openai + OPENAI_API_KEY / EMBEDDING_API_KEY), "
                "or local Ollama (EMBEDDING_PROVIDER=ollama)."
            )

    if provider in ("local", "fastembed"):
        model = _resolve_embedding_model("FASTEMBED_MODEL", DEFAULT_FASTEMBED_MODEL)
        cache_dir = (
            os.getenv("FASTEMBED_CACHE_DIR")
            or os.getenv("FASTEMBED_CACHE_PATH")
            or ""
        ).strip() or os.path.expanduser("~/.cache/fastembed")
        return _cached_fastembed(model, cache_dir)

    if provider == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings

        api_key = _gemini_embedding_key()
        if not api_key:
            raise RuntimeError(
                "Gemini API key not configured. "
                "Set GEMINI_EMBEDDING_KEY (or GOOGLE_API_KEY / GEMINI_API_KEY)."
            )
        model = (
            os.getenv("GEMINI_EMBEDDING_MODEL", "").strip()
            or os.getenv("EMBEDDING_MODEL", "").strip()
            or DEFAULT_GEMINI_EMBEDDING_MODEL
        )
        return GoogleGenerativeAIEmbeddings(model=model, google_api_key=api_key)

    if provider == "openai":
        from langchain_openai import OpenAIEmbeddings

        base_url = (
            os.getenv("EMBEDDING_BASE_URL")
            or os.getenv("OPENAI_BASE_URL")
            or ""
        ).strip() or None
        api_key = _openai_embedding_key()
        if not api_key and not base_url:
            raise RuntimeError(
                "OpenAI embedding API key not configured. "
                "Set EMBEDDING_API_KEY or OPENAI_API_KEY "
                "(or EMBEDDING_BASE_URL for local OpenAI-compatible endpoints)."
            )
        model = _resolve_embedding_model(
            "OPENAI_EMBEDDING_MODEL", DEFAULT_OPENAI_EMBEDDING_MODEL
        )
        kwargs: dict[str, Any] = {
            "model": model,
            "api_key": api_key or "local",
        }
        if base_url:
            kwargs["base_url"] = base_url
        dims = os.getenv("EMBEDDING_DIMENSIONS", "").strip()
        if dims:
            kwargs["dimensions"] = int(dims)
        return OpenAIEmbeddings(**kwargs)

    if provider == "ollama":
        from langchain_ollama import OllamaEmbeddings

        model = _resolve_embedding_model(
            "OLLAMA_EMBEDDING_MODEL", DEFAULT_OLLAMA_EMBEDDING_MODEL
        )
        base_url = os.getenv("OLLAMA_BASE_URL", "").strip() or "http://localhost:11434"
        return OllamaEmbeddings(model=model, base_url=base_url)

    raise ValueError(
        f"Unsupported EMBEDDING_PROVIDER: {provider!r}. "
        "Expected 'auto', 'local', 'fastembed', 'gemini', 'openai', or 'ollama'."
    )


def get_vector_store(
    current_user: UserDetail,
    collection_name: str | None = None,
) -> PGVectorStore:
    resolved_collection = (
        collection_name
        or os.getenv("PGVECTOR_COLLECTION", "").strip()
        or DEFAULT_COLLECTION_NAME
    )
    return PGVectorStore(
        embeddings=get_embeddings(),
        collection_name=resolved_collection,
        current_user=current_user,
    )

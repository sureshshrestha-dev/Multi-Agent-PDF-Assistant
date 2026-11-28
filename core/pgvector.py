from __future__ import annotations

import os
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_postgres import PGVector
from sqlalchemy import delete as sa_delete

from core.db import engine
from core.user import UserDetail

DEFAULT_COLLECTION_NAME = "pdf_documents"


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
    ) -> list[str]:
        payload = {
            "file_name": file_name,
            "original_name": original_name or file_name,
            "user_id": self.current_user.user_id,
            "organization_name": self.current_user.organization_name,
            "uploaded_at": datetime.now(timezone.utc).isoformat(),
        }

        enriched = [
            Document(
                id=doc.id,
                page_content=doc.page_content,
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


def get_embeddings() -> Embeddings:
    from langchain_google_genai import GoogleGenerativeAIEmbeddings

    api_key = (
        os.getenv("GEMINI_EMBEDDING_KEY")
        or os.getenv("GOOGLE_API_KEY")
        or os.getenv("GEMINI_API_KEY")
    )
    if not api_key:
        raise RuntimeError(
            "Gemini API key not configured. "
            "Set GEMINI_EMBEDDING_KEY (or GOOGLE_API_KEY / GEMINI_API_KEY)."
        )

    model = os.getenv("EMBEDDING_MODEL", "").strip() or "gemini-embedding-001"
    return GoogleGenerativeAIEmbeddings(model=model, google_api_key=api_key)


def get_vector_store(
    current_user: UserDetail,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> PGVectorStore:
    return PGVectorStore(
        embeddings=get_embeddings(),
        collection_name=collection_name,
        current_user=current_user,
    )

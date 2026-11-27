from __future__ import annotations

from collections.abc import Sequence
from typing import Any, Optional

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.vectorstores import VectorStoreRetriever
from langchain_postgres import PGVector

from core.db import engine


DEFAULT_COLLECTION_NAME = "pdf_documents"


class PGVectorStore:
    def __init__(self,embeddings: Embeddings,collection_name: str = DEFAULT_COLLECTION_NAME,*,
    embedding_length: Optional[int] = None,use_jsonb: bool = True,) -> None:
        self.collection_name = collection_name
        self.store = PGVector(
            embeddings=embeddings,
            connection=engine,
            collection_name=collection_name,
            embedding_length=embedding_length,
            use_jsonb=use_jsonb,
            create_extension=True,
        )

    def add_documents(self,documents: Sequence[Document],ids: Optional[list[str]] = None,) -> list[str]:
        return self.store.add_documents(list(documents), ids=ids)

    def similarity_search(self,query: str,k: int = 4,filter: Optional[ Any] = None,) -> list[Document]:
        return self.store.similarity_search(query, k=k, filter=filter)

    def similarity_search_with_score(self,query: str,k: int = 4,filter: Optional[dict[str, Any]] = None,
    ) -> list[tuple[Document, float]]:
        return self.store.similarity_search_with_score(query, k=k, filter=filter)

    def as_retriever(self, **kwargs: Any) -> VectorStoreRetriever:
        return self.store.as_retriever(**kwargs)

    def delete(self, ids: Optional[list[str]] = None) -> None:
        self.store.delete(ids=ids)


def get_vector_store(
    embeddings: Embeddings,
    collection_name: str = DEFAULT_COLLECTION_NAME,
) -> PGVector:
    return PGVector(
        embeddings=embeddings,
        connection=engine,
        collection_name=collection_name,
        use_jsonb=True,
        create_extension=True,
    )
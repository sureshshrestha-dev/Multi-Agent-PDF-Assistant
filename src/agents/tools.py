from typing import Any, Optional

from core.pgvector import get_vector_store
from core.user import UserDetail

def search_database(
    query: str,
    current_user: UserDetail,
    pdf_name: Optional[str] = None,
) -> list[dict[str, Any]]:
    store = get_vector_store(current_user=current_user)
    doc_filter = (
        {"$or": [{"file_name": pdf_name}, {"original_name": pdf_name}]}
        if pdf_name
        else None
    )
    docs = store.similarity_search(query, k=4, filter=doc_filter)

    return [
        {
            "file_name": d.metadata.get("file_name", pdf_name or "unknown"),
            "original_name": d.metadata.get(
                "original_name", d.metadata.get("file_name", pdf_name or "unknown")
            ),
            "page": d.metadata.get("page", "?"),
            "text": d.page_content,
        }
        for d in docs
    ]


def edit_pdf(
    action: str,
    pdf_name: str,
    find_text: Optional[str] = None,
    replace_with: Optional[str] = None,
    pages: Optional[list[int]] = None,
) -> str:
    raise NotImplementedError(
        "PDF editing is not implemented yet; original file was not modified."
    )



SEARCH_DATABASE_SCHEMA = {
    "name": "search_database",
    "description": (
        "Semantic search over the user's indexed PDFs. "
        "Returns matching chunks with file name and page number."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query"},
            "pdf_name": {
                "type": "string",
                "description": "Optional PDF file name to narrow search",
            },
        },
        "required": ["query"],
    },
}

EDIT_PDF_SCHEMA = {
    "name": "edit_pdf",
    "description": "Edit a PDF: replace text, add content, or remove content.",
    "parameters": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["replace_text", "add_content", "remove_content"],
                "description": "Edit operation to perform",
            },
            "pdf_name": {"type": "string", "description": "Name of the PDF to edit"},
            "find_text": {
                "type": "string",
                "description": "Text to find or remove (for replace_text / remove_content)",
            },
            "replace_with": {
                "type": "string",
                "description": "Replacement text or new content to add",
            },
            "pages": {
                "type": "array",
                "items": {"type": "integer"},
                "description": "Optional 1-based page numbers to target",
            },
        },
        "required": ["action", "pdf_name"],
    },
}

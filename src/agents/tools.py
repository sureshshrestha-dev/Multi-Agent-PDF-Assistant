from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import pymupdf
from sqlalchemy import or_

from core.db import SessionLocal
from core.minio import (
    delete_object,
    download_bytes,
    get_presigned_url,
    make_object_key,
    upload_bytes,
)
from core.pgvector import get_vector_store
from core.user import UserDetail
from src.agents.pdf_parser import load_pdf_documents
from src.models.db_models import UploadedFile

_VERSION_TS_SUFFIX_RE = re.compile(r"_v\d+_\d{8}_\d{6}(?:_\d{6})?$")
_ORIGINAL_VERSION_SUFFIX_RE = re.compile(r"_v\d+$")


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


def list_pdfs(
    current_user: Optional[UserDetail] = None,
    name_filter: Optional[str] = None,
    include_download_links: bool = False,
) -> list[dict[str, Any]]:
    """List the user's uploaded and edited PDFs (optionally with download links)."""
    if current_user is None:
        raise ValueError("User context is required to list PDFs.")

    needle = (name_filter or "").strip().lower()
    with SessionLocal() as db:
        rows = (
            db.query(UploadedFile)
            .filter_by(uploaded_by=current_user.user_id)
            .order_by(UploadedFile.uploaded_at.desc(), UploadedFile.id.desc())
            .all()
        )

    results: list[dict[str, Any]] = []
    for row in rows:
        if needle and needle not in row.file_name.lower() and needle not in row.original_name.lower():
            continue
        item: dict[str, Any] = {
            "file_name": row.file_name,
            "original_name": row.original_name,
            "status": row.status,
            "chunks_stored": row.chunks_stored,
            "uploaded_at": row.uploaded_at.isoformat() if row.uploaded_at else None,
        }
        if include_download_links:
            item["download_url"] = get_presigned_url(row.object_key)
        results.append(item)
    return results


def apply_edit(
    pdf: bytes,
    operation: str,
    find: Optional[str] = None,
    replace_with: Optional[str] = None,
    pages: Optional[list[int]] = None,
) -> tuple[bytes, str]:
    """Apply a PDF edit operation in memory and return `(edited_bytes, summary)`."""
    doc = pymupdf.open(stream=pdf, filetype="pdf")
    try:
        sorted_pages = sorted(set(pages or []))
        if sorted_pages:
            bad = [p for p in sorted_pages if not 1 <= p <= len(doc)]
            if bad:
                raise ValueError(
                    f"Pages {bad} are out of range; the PDF has {len(doc)} pages."
                )

        if operation == "remove_content" and sorted_pages and not find:
            if len(sorted_pages) >= len(doc):
                raise ValueError("Can't remove every page.")
            doc.delete_pages([p - 1 for p in sorted_pages])
            summary = f"Removed page(s) {sorted_pages}."

        elif operation in ("replace_text", "remove_content"):
            if not find:
                raise ValueError("Tell me which text to find.")
            if operation == "replace_text" and replace_with is None:
                raise ValueError("Tell me what the text should be replaced with.")

            target_pages = [doc[p - 1] for p in sorted_pages] if sorted_pages else doc
            replacement_text = replace_with if operation == "replace_text" else ""
            count = 0
            for page in target_pages:
                rects = page.search_for(find)
                for rect in rects:
                    page.add_redact_annot(
                        rect,
                        text=replacement_text,
                        fontsize=max(6, rect.height * 0.75),
                    )
                if rects:
                    page.apply_redactions()
                count += len(rects)
            if not count:
                has_text = any(page.get_text().strip() for page in target_pages)
                if not has_text:
                    raise ValueError(
                        f"Couldn't find '{find}' because the targeted page(s) have no searchable text (likely a scanned PDF)."
                    )
                raise ValueError(f"Couldn't find '{find}' in the PDF text.")
            verb = "Replaced" if operation == "replace_text" else "Removed"
            summary = f"{verb} {count} occurrence(s) of '{find}'."

        elif operation == "add_content":
            if not replace_with:
                raise ValueError("Tell me what content to add.")
            page = doc.new_page()
            page.insert_textbox(pymupdf.Rect(50, 50, 545, 792), replace_with, fontsize=11)
            summary = "Added a new page at the end."

        else:
            raise ValueError(f"Unknown operation '{operation}'.")

        edited = doc.tobytes(garbage=3, deflate=True)
        return edited, summary
    finally:
        doc.close()


def _next_edited_names(
    db,
    user_id: str,
    file_name: str,
    original_name: str,
) -> tuple[str, str]:
    """Generate `<base>_v<N>_<timestamp>.pdf` and `<orig_base>_v<N>.pdf`."""
    p = Path(file_name)
    base_stem = _VERSION_TS_SUFFIX_RE.sub("", p.stem or "document")
    suffix = p.suffix or ".pdf"

    pattern = re.compile(rf"^{re.escape(base_stem)}_v(\d+)_")
    existing = (
        db.query(UploadedFile.file_name)
        .filter(
            UploadedFile.uploaded_by == user_id,
            UploadedFile.file_name.like(f"{base_stem}_v%"),
        )
        .all()
    )
    max_version = 0
    for (existing_name,) in existing:
        match = pattern.match(existing_name)
        if match:
            max_version = max(max_version, int(match.group(1)))

    next_version = max_version + 1
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    new_name = f"{base_stem}_v{next_version}_{ts}{suffix}"

    orig_p = Path(original_name)
    orig_stem = _ORIGINAL_VERSION_SUFFIX_RE.sub("", orig_p.stem or "document")
    orig_suffix = orig_p.suffix or ".pdf"
    new_original_name = f"{orig_stem}_v{next_version}{orig_suffix}"
    return new_name, new_original_name


def _resolve_latest_version(
    db, user_id: str, target_name: str
) -> tuple[UploadedFile, list[str]]:
    """Find the latest version in the matched file's family and all prior file_names."""
    matched = (
        db.query(UploadedFile)
        .filter(
            UploadedFile.uploaded_by == user_id,
            or_(
                UploadedFile.file_name == target_name,
                UploadedFile.original_name == target_name,
            ),
        )
        .order_by(UploadedFile.uploaded_at.desc(), UploadedFile.id.desc())
        .first()
    )
    if not matched:
        raise ValueError(f"File '{target_name}' not found.")

    p = Path(matched.file_name)
    base_stem = _VERSION_TS_SUFFIX_RE.sub("", p.stem or "document")
    suffix = p.suffix or ".pdf"
    family = (
        db.query(UploadedFile)
        .filter(
            UploadedFile.uploaded_by == user_id,
            or_(
                UploadedFile.file_name == f"{base_stem}{suffix}",
                UploadedFile.file_name.like(f"{base_stem}_v%{suffix}"),
            ),
        )
        .order_by(UploadedFile.uploaded_at.desc(), UploadedFile.id.desc())
        .all()
    )
    latest = family[0] if family else matched
    prior_names = [row.file_name for row in family] or [matched.file_name]
    return latest, prior_names


def edit_pdf(
    action: str,
    pdf_name: Optional[str] = None,
    find_text: Optional[str] = None,
    replace_with: Optional[str] = None,
    pages: Optional[list[int]] = None,
    *,
    current_user: Optional[UserDetail] = None,
    default_pdf_name: Optional[str] = None,
) -> str:
    """Edit a copy of an uploaded PDF, store & index it, and return a download link."""
    if current_user is None:
        raise ValueError("User context is required to edit a PDF.")

    target_name = (pdf_name or default_pdf_name or "").strip()
    if not target_name:
        raise ValueError("Tell me which PDF file to edit.")

    with SessionLocal() as db:
        original, prior_file_names = _resolve_latest_version(
            db, current_user.user_id, target_name
        )

        edited, summary = apply_edit(
            download_bytes(original.object_key),
            action,
            find=find_text,
            replace_with=replace_with,
            pages=pages,
        )

        new_name, new_original_name = _next_edited_names(
            db, current_user.user_id, original.file_name, original.original_name
        )
        key = make_object_key(current_user.user_id, new_name, edited=True)
        upload_bytes(edited, key)

        store = None
        embedded = False
        chunks_stored = 0
        try:
            chunks = load_pdf_documents(edited, new_name)
            if chunks:
                store = get_vector_store(current_user)
                store.add_documents(chunks, new_name, original_name=new_original_name)
                embedded = True
                chunks_stored = len(chunks)
                for old_name in prior_file_names:
                    store.mark_outdated(old_name)

            db.add(
                UploadedFile(
                    file_name=new_name,
                    original_name=new_original_name,
                    object_key=key,
                    uploaded_by=current_user.user_id,
                    conversation_id=original.conversation_id,
                    status="ready",
                    chunks_stored=chunks_stored,
                    error_message=None,
                )
            )
            db.commit()
        except Exception:
            db.rollback()
            if embedded and store is not None:
                try:
                    store.delete_file(new_name)
                except Exception:
                    pass
            try:
                delete_object(key)
            except Exception:
                pass
            raise

    return f"{summary} Saved as '{new_name}'. Download: {get_presigned_url(key)}"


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

LIST_PDFS_SCHEMA = {
    "name": "list_pdfs",
    "description": (
        "List the user's uploaded and edited PDFs (including versioned names and status). "
        "Set include_download_links=true when the user asks to download a file or choose a version."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "name_filter": {
                "type": "string",
                "description": "Optional substring to filter by file name or original name",
            },
            "include_download_links": {
                "type": "boolean",
                "description": "Whether to include presigned download URLs for each version",
            },
        },
        "required": [],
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

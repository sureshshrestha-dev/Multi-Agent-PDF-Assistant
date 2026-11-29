from io import BytesIO

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

from core.pii import mask_pii, should_mask_pii


def load_pdf_documents(
    file_bytes: bytes,
    file_name: str,
    *,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
    redact_pii: bool | None = None,
) -> list[Document]:
    reader = PdfReader(BytesIO(file_bytes))
    should_redact = should_mask_pii() if redact_pii is None else redact_pii
    page_docs = []
    for page_number, page in enumerate(reader.pages, start=1):
        page_text = (page.extract_text() or "").strip()
        if not page_text:
            continue
        if should_redact:
            page_text = mask_pii(page_text)
        page_docs.append(
            Document(
                page_content=page_text,
                metadata={"page": page_number, "source": file_name},
            )
        )

    if not page_docs:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(page_docs)

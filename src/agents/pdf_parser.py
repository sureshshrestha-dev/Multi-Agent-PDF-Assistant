from io import BytesIO

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
def load_pdf_documents(
    file_bytes: bytes,
    file_name: str,
    *,
    chunk_size: int = 1000,
    chunk_overlap: int = 200,
) -> list[Document]:
    reader = PdfReader(BytesIO(file_bytes))
    page_docs = [
        Document(
            page_content=page_text,
            metadata={"page": page_number, "source": file_name},
        )
        for page_number, page in enumerate(reader.pages, start=1)
        if (page_text := (page.extract_text() or "").strip())
    ]

    if not page_docs:
        return []

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    return splitter.split_documents(page_docs)

search_database_schema = {
    "name": "search_database",
    "description": "Semantic search over the user's indexed PDFs. Returns matching chunks with file name and page number.",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {"type": "string", "description": "Search query"},
            "pdf_name": {"type": "string", "description": "Name of the PDF to search"},
        },
        "required": ["query"],
    },
}

upload_pdf_schema = {
    "name": "upload_pdf",
    "description": " uploaded pdf to the database.",
    "parameters": {
        "type": "object",
        "properties": {
            "pdf_name": {"type": "string", "description": "File name of the uploaded pdf"},
            "pdf_content": {"type": "string", "description": "Content of the pdf"},
        },
        "required": ["pdf_name"],
    },
}

edit_pdf_schema = {
    "name": "edit_pdf",
    "description": "Edit a pdf as user request",
    "parameters": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["replace_text", "add_content", "remove_content"],
                "description": "Edit operation to perform",
            },
            "pdf_name": {"type": "string", "description": "Name of the PDF to edit"},
            "find_text": {"type": "string", "description": "Text to replace or redact"},
            "replace_with": {"type": "string", "description": "Replacement text (replace_text only)"},
            "pages": {
                "type": "array",
                "items": {"type": "integer"},
                "description": "1-based page numbers to remove (remove_pages only)",
            },
        },
        "required": ["action", "pdf_name"],
    },
}
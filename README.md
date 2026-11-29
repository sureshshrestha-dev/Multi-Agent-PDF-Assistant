# Multi-Agent PDF Assistant

An agentic PDF assistant built with FastAPI, LangGraph, PostgreSQL (with `pgvector`), MinIO, and Streamlit. Users can upload PDF documents, ask questions grounded in document contents with page citations, and request natural-language PDF edits while preserving original files.

## Architecture Overview

The system is split into four layers:

1. **Streamlit UI (`streamlit_app.py`)**: Multi-page interface (`Chat` and `Files & Upload`) for authentication, conversation management, background PDF upload monitoring, embedded-only PDF scope selection, citation inspection, agent/tool execution traces, and downloading original or edited PDFs.
2. **FastAPI Backend (`main.py`, `src/auth/`, `src/KB/`, `src/chat/`)**: Handles JWT authentication, conversation CRUD, asynchronous background PDF ingestion, asynchronous background chat execution, and presigned MinIO download links.
3. **LangGraph Multi-Agent Orchestrator (`src/agents/`)**: Coordinates specialized agents over a shared `AgentState` with a maximum limit of 3 agent/tool rounds per turn (`MAX_AGENT_CALLS = 3`, `max_tool_rounds = 3`).
4. **Persistence & Storage (`core/db.py`, `core/pgvector.py`, `core/minio.py`)**:
   - **PostgreSQL**: Stores users, conversations, chat messages, per-step agent/tool execution traces, and uploaded file metadata/status.
   - **pgvector**: Stores chunk embeddings and metadata (`user_id`, `organization_name`, `file_name`, `original_name`, `page`) for user-scoped similarity search.
   - **MinIO**: Stores raw uploaded PDFs and versioned edited PDFs.

## End-to-End Flow

### 1. Authentication & Isolation
- Users register or log in via `/auth/register` or `/auth/login` and receive a JWT bearer token.
- All database queries, vector searches, MinIO keys, and file downloads are scoped to `current_user.user_id` (and `organization_name` for vector metadata).

### 2. PDF Upload & Background Ingestion (`POST /files/upload`)
1. The API validates the PDF extension, non-empty payload, and 10 MB size limit (`MAX_PDF_BYTES`), then uploads the raw bytes to MinIO.
2. An `UploadedFile` row is created immediately with `status="pending"` and a timestamped `file_name`.
3. A FastAPI background task (`process_pdf_background`) transitions the status to `processing`, parses text page-by-page using PyPDF (`src/agents/pdf_parser.py`), masks PII (emails and phone numbers) when `MASK_PII_ON_EMBED=true`, generates embeddings (`core/pgvector.py`), and stores chunks in PostgreSQL `pgvector`.
4. On success, status becomes `ready` with `chunks_stored` recorded; on failure, partial vectors are cleaned up and status becomes `failed` with `error_message`.

### 3. Multi-Agent Chat Flow (`POST /chat`)
1. When called with `background=true` (used by the Streamlit UI), `POST /chat` immediately persists the user's query in PostgreSQL (`ai_response=""`) and returns `202 Accepted` so queries survive page switches or reloads while the assistant is working. When `background=false` (default), it waits for the response and returns `200 OK`.
2. In the background, the LangGraph graph (`src/agents/graph.py`) runs:
   - **`supervisor`**: Inspects the user query, conversation history, and active PDF scope (`All uploaded PDFs` or a specific embedded PDF). Produces up to 3 worker tasks (`TaskPlan`).
   - **`dispatch`**: Fans out tasks in parallel to `rag_agent` and/or `file_edit_agent`, or routes directly to `synthesizer` for general conversation.
   - **`rag_agent`**: Uses `search_database` (user-scoped `pgvector` similarity search) and `list_pdfs` to gather grounded passages with file names and page numbers.
   - **`file_edit_agent`**: Uses `list_pdfs` and `edit_pdf` (PyMuPDF `apply_edit` in `src/agents/tools.py`) to perform `replace_text`, `remove_content` (pages or text redaction), or `add_content`. Original files are never modified; edited copies are saved to MinIO and PostgreSQL as versioned files (`_v1`, `_v2`, ... with timestamps) and a presigned download link is returned.
   - **`synthesizer`**: Combines all worker outputs into the final response while preserving citations and download links.
3. The final answer, agent outputs, tool calls, and step-by-step `AgentStep` rows are persisted in PostgreSQL.
4. In the Streamlit Chat page, the `Target PDF` dropdown queries `GET /files?embedded_only=true`, which reads distinct `file_name` values directly from `pgvector` so non-embedded edited PDFs do not clutter RAG scope selection.

## Project Structure

```text
.
├── core/
│   ├── db.py               # SQLAlchemy engine, session, schema initialization & migrations
│   ├── llm.py              # Gemini/Groq wrapper with fallback & max_tool_rounds=3
│   ├── minio.py            # MinIO client, bucket setup, upload/download/presigned URLs
│   ├── pgvector.py         # PGVector store, embeddings factory, PII masking, embedded file lookup
│   ├── pii.py              # Regex PII redaction helper
│   └── user.py             # UserDetail & JWT dependency
├── src/
│   ├── KB/knowledgebase.py # /files upload, background indexing, status, list, download, delete
│   ├── agents/
│   │   ├── graph.py        # LangGraph supervisor, rag_agent, file_edit_agent, synthesizer
│   │   ├── pdf_parser.py   # Page-level PDF text extraction
│   │   ├── prompt.py       # System prompts for orchestrator, workers, synthesizer
│   │   └── tools.py        # search_database, list_pdfs, apply_edit, edit_pdf
│   ├── auth/auth.py        # /auth/register, /auth/login
│   ├── chat/
│   │   ├── chat.py         # /chat, /chat/async, /conversations endpoints
│   │   └── chat_history.py # Conversation, message, and step persistence
│   └── models/
│       ├── agent.py        # Task & TaskPlan Pydantic schemas
│       └── db_models.py    # ORM models (User, Conversation, Message, AgentStep, UploadedFile)
├── tests/
│   └── test_backend.py     # Unit and integration test suite
├── main.py                 # FastAPI application entrypoint
├── streamlit_app.py        # Streamlit UI
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── uv.lock
└── .env.example
```

## Prerequisites

- **Docker & Docker Compose** (for containerized setup or running PostgreSQL + MinIO locally)
- **Astral `uv`** and **Python 3.11** (for local development without running the app inside Docker)
- At least one LLM API key (`GROQ_API_KEY` or `GOOGLE_API_KEY`)

## Environment Variables

Copy `.env.example` to `.env` and fill in your keys:

```bash
cp .env.example .env
```

Key variables:
- `DATABASE_URL`: PostgreSQL connection string using `psycopg` (`postgresql+psycopg://postgres:postgres@localhost:5432/multi_agent_pdf_assistant`). Overridden automatically inside Docker Compose to point at `postgres:5432`.
- `MINIO_ENDPOINT`, `MINIO_ACCESS_KEY`, `MINIO_SECRET_KEY`, `MINIO_BUCKET`: MinIO object storage settings. Overridden automatically inside Docker Compose to `minio:9000`.
- `JWT_SECRET_KEY`: Secret key for signing JWT access tokens.
- `LLM_PROVIDER`: `auto` (tries Gemini then falls back to Groq), `gemini`, or `groq`.
- `GOOGLE_API_KEY` / `GROQ_API_KEY` / `GROQ_MODEL`: LLM credentials and model selection.
- `EMBEDDING_PROVIDER`: `local` (FastEmbed, no external API key needed), `gemini`, `openai`, `ollama`, or `auto`.
- `FASTEMBED_MODEL`: Local embedding model (default `BAAI/bge-small-en-v1.5`).
- `MASK_PII_ON_EMBED`: Set `true` to redact emails and phone numbers before embedding chunks.
- `API_BASE_URL`: Backend URL used by Streamlit (`http://localhost:8000` locally, `http://api:8000` in Docker Compose).

## Running with Docker Compose (Recommended)

`docker-compose.yml` starts PostgreSQL (`pgvector/pgvector:pg16`), MinIO, the FastAPI backend (`api`), and the Streamlit frontend (`ui`) together:

```bash
cp .env.example .env
# Edit .env and add your GROQ_API_KEY or GOOGLE_API_KEY

docker compose up -d --build
```

Check container status and logs:

```bash
docker compose ps
docker compose logs -f api ui
```

Access the services:
- **Streamlit UI**: `http://localhost:8501`
- **FastAPI Docs**: `http://localhost:8000/docs`
- **MinIO Console**: `http://localhost:9001`

Stop all services:

```bash
docker compose down
```

## Local Development with Astral `uv`

### 1. Install Astral `uv`

Linux / macOS:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Windows (PowerShell):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Verify installation:

```bash
uv --version
```

### 2. Install Python & Dependencies (`uv sync`)

`uv` reads `.python-version`, `pyproject.toml`, and `uv.lock` to create `.venv` with Python 3.11 and exact locked dependencies:

```bash
uv python install 3.11
uv sync --frozen
```

### 3. Start PostgreSQL and MinIO

```bash
docker compose up -d postgres minio
```

### 4. Configure `.env`

```bash
cp .env.example .env
# Edit .env with your API keys (GOOGLE_API_KEY / GROQ_API_KEY) and JWT_SECRET_KEY
```

### 5. Run FastAPI and Streamlit

Terminal 1 (FastAPI backend):

```bash
uv run uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Terminal 2 (Streamlit UI):

```bash
uv run streamlit run streamlit_app.py --server.port 8501
```

## Running Tests

Run the full unit and integration test suite:

```bash
uv run python -m unittest discover -s tests -v
```

## Main API Endpoints

- `POST /auth/register`, `POST /auth/login` — User registration and JWT login
- `POST /files/upload` — Upload PDF and trigger background parsing/embedding
- `GET /files` (`?embedded_only=true`, `?conversation_id=...`) — List uploaded/edited PDFs or vector-indexed PDFs
- `GET /files/{file_name}/status` — Poll background ingestion status (`pending`, `processing`, `ready`, `failed`)
- `GET /files/{file_name}/download` — Generate a presigned MinIO download URL
- `DELETE /files/{file_name}` — Delete PDF from MinIO, PostgreSQL, and `pgvector`
- `POST /conversations`, `GET /conversations`, `GET /conversations/{id}/messages`, `DELETE /conversations/{id}` — Conversation management and history recovery
- `POST /chat` — Multi-agent chat execution (supports `background=true` for `202` async execution or synchronous `200` by default)
- `GET /health` — Backend and database health check

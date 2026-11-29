from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

os.environ.setdefault(
    "DATABASE_URL", "postgresql+psycopg://postgres:postgres@localhost:5432/test"
)

from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, HumanMessage
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

import core.llm as core_llm
from core.db import Base, get_db, init_db
from core.llm import agenerate, generate
from core.pgvector import PGVectorStore, get_embeddings, get_vector_store
from core.user import (
    UserDetail,
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)
from main import app
from src.KB.knowledgebase import _timestamped_name
from src.agents.graph import build_graph, rag_agent
from src.agents.tools import edit_pdf, search_database
from src.chat.chat_history import get_recent_messages
from src.models.agent import TaskPlan
from src.models.db_models import Conversation, Message, MessageStep, UploadedFile, User


def _dummy_schema():
    return [{"name": "search_database", "description": "d", "parameters": {"type": "object", "properties": {}}}]


class LLMWrapperTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self) -> None:
        core_llm._EXPIRED_OR_INVALID_KEYS.clear()
        core_llm._UNAVAILABLE_GROQ_MODELS.clear()

    def tearDown(self) -> None:
        core_llm._EXPIRED_OR_INVALID_KEYS.clear()
        core_llm._UNAVAILABLE_GROQ_MODELS.clear()

    async def test_agenerate_handles_thinking_part_before_function_call(self) -> None:
        thought_part = SimpleNamespace(function_call=None, text="thinking...")
        fc_part = SimpleNamespace(
            function_call=SimpleNamespace(name="search_database", args={"query": "revenue"})
        )
        first_resp = SimpleNamespace(
            candidates=[SimpleNamespace(content=SimpleNamespace(parts=[thought_part, fc_part]))],
            text=None,
        )
        second_resp = SimpleNamespace(
            candidates=[SimpleNamespace(content=SimpleNamespace(parts=[SimpleNamespace(function_call=None, text="Answer")]))],
            text="Answer",
        )

        mock_client = MagicMock()
        mock_client.aio.models.generate_content = AsyncMock(side_effect=[first_resp, second_resp])
        tool_calls: list[dict] = []

        def fake_tool(**kwargs):
            tool_calls.append(kwargs)
            return [{"page": 1, "text": "10M"}]

        trace: list[dict] = []
        with (
            patch.dict(os.environ, {"LLM_PROVIDER": "gemini"}, clear=False),
            patch("core.llm.google_genai.Client", return_value=mock_client),
        ):
            result = await agenerate(
                "sys",
                user_prompt="What is revenue?",
                tools=_dummy_schema(),
                tool_executor={"search_database": fake_tool},
                tool_trace=trace,
                thinking_budget=1024,
            )

        self.assertEqual(result, "Answer")
        self.assertEqual(tool_calls, [{"query": "revenue"}])
        self.assertEqual(
            trace,
            [{"tool": "search_database", "args": {"query": "revenue"}, "result": [{"page": 1, "text": "10M"}]}],
        )
        self.assertEqual(mock_client.aio.models.generate_content.await_count, 2)

    async def test_agenerate_records_tool_error_in_trace(self) -> None:
        fc_part = SimpleNamespace(
            function_call=SimpleNamespace(name="edit_pdf", args={"action": "replace_text", "pdf_name": "a.pdf"})
        )
        resp = SimpleNamespace(
            candidates=[SimpleNamespace(content=SimpleNamespace(parts=[fc_part]))],
            text=None,
        )
        mock_client = MagicMock()
        mock_client.aio.models.generate_content = AsyncMock(return_value=resp)
        trace: list[dict] = []

        def broken_tool(**kwargs):
            raise NotImplementedError("not implemented")

        with (
            patch.dict(os.environ, {"LLM_PROVIDER": "gemini"}, clear=False),
            patch("core.llm.google_genai.Client", return_value=mock_client),
        ):
            with self.assertRaises(NotImplementedError):
                await agenerate(
                    "sys",
                    user_prompt="Edit",
                    tools=[{"name": "edit_pdf", "description": "d", "parameters": {"type": "object", "properties": {}}}],
                    tool_executor={"edit_pdf": broken_tool},
                    tool_trace=trace,
                )

        self.assertEqual(
            trace,
            [
                {
                    "tool": "edit_pdf",
                    "args": {"action": "replace_text", "pdf_name": "a.pdf"},
                    "error": "not implemented",
                }
            ],
        )

    async def test_agenerate_handles_none_text_and_respects_max_tool_rounds(self) -> None:
        fc_part = SimpleNamespace(
            function_call=SimpleNamespace(name="ping", args=None)
        )
        fc_resp = SimpleNamespace(
            candidates=[SimpleNamespace(content=SimpleNamespace(parts=[fc_part]))],
            text=None,
        )
        mock_client = MagicMock()
        mock_client.aio.models.generate_content = AsyncMock(return_value=fc_resp)
        calls = 0

        def ping():
            nonlocal calls
            calls += 1
            return "pong"

        with (
            patch.dict(os.environ, {"LLM_PROVIDER": "gemini"}, clear=False),
            patch("core.llm.google_genai.Client", return_value=mock_client),
        ):
            result = await agenerate(
                "sys",
                user_prompt="ping",
                tools=[{"name": "ping", "description": "d", "parameters": {"type": "object", "properties": {}}}],
                tool_executor={"ping": ping},
                max_tool_rounds=1,
            )

        self.assertEqual(result, "")
        self.assertEqual(calls, 1)
        self.assertEqual(mock_client.aio.models.generate_content.await_count, 2)

    async def test_agenerate_defaults_max_tool_rounds_to_three(self) -> None:
        fc_part = SimpleNamespace(
            function_call=SimpleNamespace(name="ping", args=None)
        )
        fc_resp = SimpleNamespace(
            candidates=[SimpleNamespace(content=SimpleNamespace(parts=[fc_part]))],
            text=None,
        )
        mock_client = MagicMock()
        mock_client.aio.models.generate_content = AsyncMock(return_value=fc_resp)
        calls = 0

        def ping():
            nonlocal calls
            calls += 1
            return "pong"

        with (
            patch.dict(os.environ, {"LLM_PROVIDER": "gemini"}, clear=False),
            patch("core.llm.google_genai.Client", return_value=mock_client),
        ):
            await agenerate(
                "sys",
                user_prompt="ping",
                tools=[{"name": "ping", "description": "d", "parameters": {"type": "object", "properties": {}}}],
                tool_executor={"ping": ping},
            )

        self.assertEqual(calls, 3)
        self.assertEqual(mock_client.aio.models.generate_content.await_count, 4)

    def test_generate_schema_strips_json_fences_and_falls_back_to_google_api_key(self) -> None:
        resp = SimpleNamespace(
            candidates=[SimpleNamespace(content=SimpleNamespace(parts=[]))],
            text='```json\n{"tasks": []}\n```',
        )
        mock_client = MagicMock()
        mock_client.models.generate_content = MagicMock(return_value=resp)

        with (
            patch.dict(
                os.environ,
                {"LLM_PROVIDER": "gemini", "GOOGLE_API_KEY": "gk-test"},
                clear=False,
            ),
            patch("core.llm.google_genai.Client", return_value=mock_client) as client_cls,
        ):
            os.environ.pop("GEMINI_API_KEY", None)
            plan = generate("sys", user_prompt="hello", schema=TaskPlan)

        self.assertEqual(plan.tasks, [])
        self.assertEqual(client_cls.call_args.kwargs["api_key"], "gk-test")

    def test_generate_groq_structured_output_and_gorq_key_fallback(self) -> None:
        resp = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(
                        content='```json\n{"tasks": [{"agent": "rag_agent", "instruction": "Find term"}]}\n```',
                        tool_calls=None,
                    )
                )
            ]
        )
        mock_client = MagicMock()
        mock_client.chat.completions.create = MagicMock(return_value=resp)

        with (
            patch.dict(
                os.environ,
                {
                    "LLM_PROVIDER": "groq",
                    "GROQ_MODEL": "llama-3.3-70b-versatile",
                    "gorq_key": "gsk-legacy-name",
                },
                clear=True,
            ),
            patch("core.llm.OpenAI", return_value=mock_client) as openai_cls,
        ):
            plan = generate(
                "sys",
                user_prompt="Find term",
                history=[HumanMessage(content="Hi"), AIMessage(content="Hello!")],
                schema=TaskPlan,
            )

        self.assertEqual(len(plan.tasks), 1)
        self.assertEqual(plan.tasks[0].agent, "rag_agent")
        self.assertEqual(openai_cls.call_args.kwargs["api_key"], "gsk-legacy-name")
        self.assertEqual(
            openai_cls.call_args.kwargs["base_url"],
            "https://api.groq.com/openai/v1",
        )
        create_kwargs = mock_client.chat.completions.create.call_args.kwargs
        self.assertEqual(create_kwargs["model"], "llama-3.3-70b-versatile")
        self.assertEqual(create_kwargs["response_format"], {"type": "json_object"})
        self.assertEqual(
            [m["role"] for m in create_kwargs["messages"]],
            ["system", "user", "assistant", "user"],
        )
        mock_client.close.assert_called_once()

    async def test_agenerate_groq_tool_calling_and_trace(self) -> None:
        tc = SimpleNamespace(
            id="call_1",
            function=SimpleNamespace(
                name="search_database", arguments='{"query": "revenue"}'
            ),
        )
        first_resp = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=None, tool_calls=[tc]))]
        )
        second_resp = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="Revenue is $10M (doc.pdf, p.1).", tool_calls=None)
                )
            ]
        )
        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(side_effect=[first_resp, second_resp])
        mock_client.close = AsyncMock()
        trace: list[dict] = []

        def fake_tool(**kwargs):
            return [{"page": 1, "text": "10M", "args": kwargs}]

        with (
            patch.dict(
                os.environ,
                {"LLM_PROVIDER": "groq", "GROQ_API_KEY": "gsk-test"},
                clear=True,
            ),
            patch("core.llm.AsyncOpenAI", return_value=mock_client),
        ):
            answer = await agenerate(
                "sys",
                user_prompt="What is revenue?",
                tools=_dummy_schema(),
                tool_executor={"search_database": fake_tool},
                tool_trace=trace,
                thinking_budget=1024,
            )

        self.assertEqual(answer, "Revenue is $10M (doc.pdf, p.1).")
        self.assertEqual(len(trace), 1)
        self.assertEqual(trace[0]["tool"], "search_database")
        self.assertEqual(trace[0]["args"], {"query": "revenue"})
        self.assertEqual(mock_client.chat.completions.create.await_count, 2)
        mock_client.close.assert_awaited_once()

    async def test_agenerate_auto_falls_back_from_expired_gemini_to_groq_and_caches_bad_key(self) -> None:
        mock_gemini = MagicMock()
        mock_gemini.aio.models.generate_content = AsyncMock(
            side_effect=RuntimeError("400 API_KEY_INVALID: API key expired")
        )
        groq_resp = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="From Groq", tool_calls=None))]
        )
        mock_groq = MagicMock()
        mock_groq.chat.completions.create = AsyncMock(return_value=groq_resp)
        mock_groq.close = AsyncMock()

        env = {
            "LLM_PROVIDER": "auto",
            "GEMINI_API_KEY": "expired-gem-key",
            "GROQ_API_KEY": "gsk-valid",
        }
        with (
            patch.dict(os.environ, env, clear=True),
            patch("core.llm.google_genai.Client", return_value=mock_gemini),
            patch("core.llm.AsyncOpenAI", return_value=mock_groq),
        ):
            first = await agenerate("sys", user_prompt="hello")
            second = await agenerate("sys", user_prompt="hello again")

        self.assertEqual(first, "From Groq")
        self.assertEqual(second, "From Groq")
        # Gemini was tried once, cached as expired, and skipped on the second call.
        self.assertEqual(mock_gemini.aio.models.generate_content.await_count, 1)
        self.assertEqual(mock_groq.chat.completions.create.await_count, 2)

        # Rotating to a fresh Gemini key should retry Gemini again.
        fresh_resp = SimpleNamespace(
            candidates=[SimpleNamespace(content=SimpleNamespace(parts=[]))],
            text="From Fresh Gemini",
        )
        mock_gemini_fresh = MagicMock()
        mock_gemini_fresh.aio.models.generate_content = AsyncMock(return_value=fresh_resp)
        with (
            patch.dict(
                os.environ,
                {
                    "LLM_PROVIDER": "auto",
                    "GEMINI_API_KEY": "fresh-gem-key",
                    "GROQ_API_KEY": "gsk-valid",
                },
                clear=True,
            ),
            patch("core.llm.google_genai.Client", return_value=mock_gemini_fresh),
            patch("core.llm.AsyncOpenAI", return_value=mock_groq),
        ):
            third = await agenerate("sys", user_prompt="hello fresh")

        self.assertEqual(third, "From Fresh Gemini")
        self.assertEqual(mock_gemini_fresh.aio.models.generate_content.await_count, 1)

    async def test_agenerate_auto_does_not_fallback_on_local_tool_error(self) -> None:
        fc_part = SimpleNamespace(
            function_call=SimpleNamespace(name="edit_pdf", args={"action": "replace_text", "pdf_name": "a.pdf"})
        )
        gemini_resp = SimpleNamespace(
            candidates=[SimpleNamespace(content=SimpleNamespace(parts=[fc_part]))],
            text=None,
        )
        mock_gemini = MagicMock()
        mock_gemini.aio.models.generate_content = AsyncMock(return_value=gemini_resp)
        mock_groq = MagicMock()
        mock_groq.chat.completions.create = AsyncMock()

        def broken_tool(**kwargs):
            raise NotImplementedError("not implemented")

        with (
            patch.dict(
                os.environ,
                {
                    "LLM_PROVIDER": "auto",
                    "GEMINI_API_KEY": "valid-gem-key",
                    "GROQ_API_KEY": "gsk-valid",
                },
                clear=True,
            ),
            patch("core.llm.google_genai.Client", return_value=mock_gemini),
            patch("core.llm.AsyncOpenAI", return_value=mock_groq),
        ):
            with self.assertRaises(NotImplementedError):
                await agenerate(
                    "sys",
                    user_prompt="Edit",
                    tools=[{"name": "edit_pdf", "description": "d", "parameters": {"type": "object", "properties": {}}}],
                    tool_executor={"edit_pdf": broken_tool},
                )

        mock_groq.chat.completions.create.assert_not_called()

    def test_invalid_llm_provider_raises_value_error(self) -> None:
        with patch.dict(os.environ, {"LLM_PROVIDER": "unknown"}, clear=True):
            with self.assertRaises(ValueError):
                generate("sys", user_prompt="hi")

    async def test_agenerate_groq_falls_back_on_404_model_not_found_and_caches_bad_model(self) -> None:
        attempted_models: list[str] = []

        async def fake_create(**kwargs):
            attempted_models.append(kwargs["model"])
            if kwargs["model"] == "llama-3.3-70b-versatile":
                raise RuntimeError(
                    "Error code: 404 - The model llama-3.3-70b-versatile does not exist or you do not have access to it."
                )
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="OK from fallback", tool_calls=None))]
            )

        mock_client = MagicMock()
        mock_client.chat.completions.create = AsyncMock(side_effect=fake_create)
        mock_client.close = AsyncMock()

        with (
            patch.dict(
                os.environ,
                {
                    "LLM_PROVIDER": "groq",
                    "GROQ_API_KEY": "gsk-test",
                    "GROQ_MODEL": "llama-3.3-70b-versatile",
                },
                clear=True,
            ),
            patch("core.llm.AsyncOpenAI", return_value=mock_client),
        ):
            first = await agenerate("sys", user_prompt="hello")
            second = await agenerate("sys", user_prompt="hello again")

        self.assertEqual(first, "OK from fallback")
        self.assertEqual(second, "OK from fallback")
        self.assertEqual(
            attempted_models,
            ["llama-3.3-70b-versatile", "openai/gpt-oss-120b", "openai/gpt-oss-120b"],
        )

    def test_generate_groq_falls_back_on_404_model_not_found(self) -> None:
        attempted_models: list[str] = []

        def fake_create(**kwargs):
            attempted_models.append(kwargs["model"])
            if kwargs["model"] == "llama-3.3-70b-versatile":
                raise RuntimeError("Error code: 404 - model_not_found")
            return SimpleNamespace(
                choices=[SimpleNamespace(message=SimpleNamespace(content="Sync fallback ok", tool_calls=None))]
            )

        mock_client = MagicMock()
        mock_client.chat.completions.create = MagicMock(side_effect=fake_create)

        with (
            patch.dict(
                os.environ,
                {
                    "LLM_PROVIDER": "groq",
                    "GROQ_API_KEY": "gsk-sync-test",
                    "GROQ_MODEL": "llama-3.3-70b-versatile",
                },
                clear=True,
            ),
            patch("core.llm.OpenAI", return_value=mock_client),
        ):
            out = generate("sys", user_prompt="hello")

        self.assertEqual(out, "Sync fallback ok")
        self.assertEqual(attempted_models, ["llama-3.3-70b-versatile", "openai/gpt-oss-120b"])


class PGVectorAndToolsTests(unittest.TestCase):
    def test_similarity_search_wraps_or_filter_inside_and(self) -> None:
        from langchain_postgres import PGVector

        user = UserDetail(user_id="user-1", username="alice", organization_name="acme")
        captured: dict = {}

        fake_pgv = MagicMock()
        fake_pgv.similarity_search.side_effect = lambda q, k, filter: (
            captured.update({"filter": filter})
            or [
                Document(
                    page_content="Revenue was $5M.",
                    metadata={"file_name": "doc_123.pdf", "original_name": "doc.pdf", "page": 2},
                )
            ]
        )

        store = object.__new__(PGVectorStore)
        store.current_user = user
        store.store = fake_pgv

        with patch("src.agents.tools.get_vector_store", return_value=store):
            results = search_database("revenue", current_user=user, pdf_name="doc.pdf")

        self.assertEqual(
            captured["filter"],
            {
                "$and": [
                    {"user_id": "user-1"},
                    {"organization_name": "acme"},
                    {"$or": [{"file_name": "doc.pdf"}, {"original_name": "doc.pdf"}]},
                ]
            },
        )
        self.assertEqual(results[0]["original_name"], "doc.pdf")
        self.assertEqual(results[0]["file_name"], "doc_123.pdf")
        self.assertEqual(results[0]["page"], 2)

        # Verify langchain_postgres accepts our nested $and + $or structure.
        import sqlalchemy as sa

        dummy_pgv = object.__new__(PGVector)
        dummy_pgv._handle_field_filter = lambda k, v: sa.column(k) == v
        clause = PGVector._create_filter_clause(dummy_pgv, captured["filter"])
        self.assertIsNotNone(clause)

    def test_apply_edit_replace_remove_add_and_validation(self) -> None:
        import pymupdf

        from src.agents.tools import apply_edit

        src_doc = pymupdf.open()
        p1 = src_doc.new_page()
        p1.insert_text((72, 72), "Invoice #1001 Secret Note")
        p2 = src_doc.new_page()
        p2.insert_text((72, 72), "Second page details")
        raw_pdf = src_doc.tobytes()
        src_doc.close()

        # 1. replace_text actually redacts and replaces text.
        replaced_bytes, summary1 = apply_edit(
            raw_pdf, "replace_text", find="Invoice", replace_with="Receipt"
        )
        self.assertIn("Replaced 1 occurrence(s) of 'Invoice'", summary1)
        with pymupdf.open(stream=replaced_bytes, filetype="pdf") as d1:
            txt1 = d1[0].get_text()
            self.assertNotIn("Invoice", txt1)
            self.assertIn("Receipt", txt1)

        # 2. remove_content with find removes text.
        removed_txt_bytes, summary2 = apply_edit(
            raw_pdf, "remove_content", find="Secret"
        )
        self.assertIn("Removed 1 occurrence(s) of 'Secret'", summary2)
        with pymupdf.open(stream=removed_txt_bytes, filetype="pdf") as d2:
            self.assertNotIn("Secret", d2[0].get_text())

        # 3. remove_content with pages deletes pages.
        removed_pg_bytes, summary3 = apply_edit(
            raw_pdf, "remove_content", pages=[2]
        )
        self.assertEqual(summary3, "Removed page(s) [2].")
        with pymupdf.open(stream=removed_pg_bytes, filetype="pdf") as d3:
            self.assertEqual(len(d3), 1)

        # 4. add_content appends a new page at the end.
        added_bytes, summary4 = apply_edit(
            raw_pdf, "add_content", replace_with="Appendix Notes"
        )
        self.assertEqual(summary4, "Added a new page at the end.")
        with pymupdf.open(stream=added_bytes, filetype="pdf") as d4:
            self.assertEqual(len(d4), 3)
            self.assertIn("Appendix Notes", d4[2].get_text())

        # 5. Validation errors.
        with self.assertRaisesRegex(ValueError, "User context is required"):
            edit_pdf(action="replace_text", pdf_name="doc.pdf")
        with self.assertRaisesRegex(ValueError, "out of range"):
            apply_edit(raw_pdf, "remove_content", pages=[5])
        with self.assertRaisesRegex(ValueError, "Can't remove every page"):
            apply_edit(raw_pdf, "remove_content", pages=[1, 2])
        with self.assertRaisesRegex(ValueError, "in the PDF text"):
            apply_edit(raw_pdf, "replace_text", find="MissingToken", replace_with="X")
        blank_doc = pymupdf.open()
        blank_doc.new_page()
        blank_pdf = blank_doc.tobytes()
        blank_doc.close()
        with self.assertRaisesRegex(ValueError, "no searchable text"):
            apply_edit(blank_pdf, "replace_text", find="MissingToken", replace_with="X")
        with self.assertRaisesRegex(ValueError, "Unknown operation"):
            apply_edit(raw_pdf, "rotate_pages")

    def test_edit_pdf_and_list_pdfs_versioning_with_timestamps(self) -> None:
        import re
        import pymupdf

        from src.agents.tools import list_pdfs

        src_doc = pymupdf.open()
        src_doc.new_page().insert_text((72, 72), "Original Invoice #1001")
        raw_pdf = src_doc.tobytes()
        src_doc.close()

        eng = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        Base.metadata.create_all(bind=eng)
        SessionLocal = sessionmaker(bind=eng, autoflush=False, expire_on_commit=False)
        try:
            user = UserDetail(user_id="user-1", username="alice", organization_name="acme")
            with SessionLocal() as db:
                db.add(
                    User(
                        user_id="user-1",
                        username="alice",
                        password_hash="h",
                        organization_name="acme",
                    )
                )
                db.add(
                    UploadedFile(
                        file_name="doc_2026.pdf",
                        original_name="doc.pdf",
                        object_key="user-1/uploads/doc_2026.pdf",
                        uploaded_by="user-1",
                        status="ready",
                        chunks_stored=1,
                    )
                )
                db.commit()

            fake_store = MagicMock()
            uploaded: list[tuple[bytes, str]] = []
            with (
                patch("src.agents.tools.SessionLocal", SessionLocal),
                patch("src.agents.tools.download_bytes", return_value=raw_pdf),
                patch(
                    "src.agents.tools.upload_bytes",
                    side_effect=lambda b, k: uploaded.append((b, k)) or k,
                ),
                patch("src.agents.tools.get_vector_store", return_value=fake_store),
                patch(
                    "src.agents.tools.get_presigned_url",
                    side_effect=lambda k: f"http://localhost:9000/{k}?sig=1",
                ),
            ):
                msg1 = edit_pdf(
                    action="replace_text",
                    pdf_name="doc.pdf",
                    find_text="Invoice",
                    replace_with="Receipt",
                    current_user=user,
                )
                msg2 = edit_pdf(
                    action="add_content",
                    replace_with="Extra page",
                    current_user=user,
                    default_pdf_name="doc_2026.pdf",
                )
                listed = list_pdfs(current_user=user, include_download_links=True)
                v1_name = next(f["file_name"] for f in listed if f["original_name"] == "doc_v1.pdf")
                msg3 = edit_pdf(
                    action="add_content",
                    replace_with="Third version page",
                    pdf_name=v1_name,
                    current_user=user,
                )
                listed_filtered = list_pdfs(current_user=user, name_filter="v2")

            self.assertEqual(len(uploaded), 3)
            self.assertEqual(fake_store.add_documents.call_count, 3)

            with SessionLocal() as db:
                rows = db.query(UploadedFile).order_by(UploadedFile.id).all()
                self.assertEqual(
                    [r.original_name for r in rows],
                    ["doc.pdf", "doc_v1.pdf", "doc_v2.pdf", "doc_v3.pdf"],
                )
                self.assertRegex(rows[1].file_name, r"^doc_2026_v1_\d{8}_\d{6}_\d{6}\.pdf$")
                self.assertRegex(rows[2].file_name, r"^doc_2026_v2_\d{8}_\d{6}_\d{6}\.pdf$")
                self.assertRegex(rows[3].file_name, r"^doc_2026_v3_\d{8}_\d{6}_\d{6}\.pdf$")
                self.assertIn(rows[1].file_name, msg1)
                self.assertIn(f"http://localhost:9000/user-1/edited/{rows[1].file_name}?sig=1", msg1)
                self.assertIn(rows[2].file_name, msg2)
                self.assertIn(rows[3].file_name, msg3)
                self.assertEqual(rows[1].status, "ready")
                self.assertGreater(rows[1].chunks_stored, 0)

            self.assertEqual(len(listed), 3)
            self.assertTrue(all("download_url" in item for item in listed))
            self.assertEqual(len(listed_filtered), 1)
            self.assertEqual(listed_filtered[0]["original_name"], "doc_v2.pdf")
        finally:
            Base.metadata.drop_all(bind=eng)
            eng.dispose()

    def test_list_embedded_files_returns_distinct_file_names_from_pgvector(self) -> None:
        from sqlalchemy import Column, String, Table
        from sqlalchemy.dialects.sqlite import JSON

        user = UserDetail(user_id="user-1", username="alice", organization_name="acme")
        fake_session = MagicMock()
        fake_session.execute.return_value.scalars.return_value.all.return_value = [
            {"file_name": "a_1.pdf", "page": 1},
            {"file_name": "a_1.pdf", "page": 2},
            {"file_name": "b_1.pdf", "page": 1},
            {"other": "ignored"},
        ]
        fake_pg = MagicMock()
        fake_pg._make_sync_session.return_value.__enter__.return_value = fake_session
        fake_pg.get_collection.return_value = SimpleNamespace(uuid="col-1")
        fake_pg._create_filter_clause.return_value = True
        fake_pg.EmbeddingStore = SimpleNamespace(collection_id="col_id", cmetadata="cmeta")

        # Patch sa_select so our SimpleNamespace EmbeddingStore works without a mapped table.
        with (
            patch("core.pgvector.PGVector", return_value=fake_pg),
            patch("core.pgvector.sa_select") as mock_select,
        ):
            mock_select.return_value.where.return_value.where.return_value = "STMT"
            store = PGVectorStore(MagicMock(), current_user=user)
            names = store.list_embedded_files()

        self.assertEqual(names, {"a_1.pdf", "b_1.pdf"})
        fake_pg._create_filter_clause.assert_called_once_with(
            {"user_id": "user-1", "organization_name": "acme"}
        )

    def test_get_embeddings_supports_local_gemini_openai_ollama_and_explains_groq_gap(self) -> None:
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        from langchain_ollama import OllamaEmbeddings
        from langchain_openai import OpenAIEmbeddings
        import core.pgvector as core_pgvector

        core_pgvector._cached_fastembed.cache_clear()
        try:
            import numpy as np

            fake_text_embedding = MagicMock()
            fake_text_embedding.embed.return_value = [np.array([0.1, 0.2, 0.3])]
            fake_text_embedding.query_embed.return_value = iter([np.array([0.4, 0.5, 0.6])])
            with (
                patch.dict(
                    os.environ,
                    {
                        "EMBEDDING_PROVIDER": "local",
                        "EMBEDDING_MODEL": "gemini-embedding-001",
                        "FASTEMBED_CACHE_DIR": "/tmp/test-fastembed-cache",
                    },
                    clear=True,
                ),
                patch(
                    "fastembed.TextEmbedding",
                    return_value=fake_text_embedding,
                ) as fastembed_cls,
            ):
                loc1 = get_embeddings()
                loc2 = get_embeddings()
                self.assertEqual(loc1.embed_documents(["hello"]), [[0.1, 0.2, 0.3]])
                self.assertEqual(loc1.embed_documents([]), [])
                self.assertEqual(loc1.embed_query("hi"), [0.4, 0.5, 0.6])
            self.assertIs(loc1, loc2)
            self.assertIsInstance(loc1, core_pgvector.LocalFastEmbedEmbeddings)
            fastembed_cls.assert_called_once_with(
                model_name="BAAI/bge-small-en-v1.5",
                cache_dir="/tmp/test-fastembed-cache",
            )

            # Auto mode with only GROQ_API_KEY picks fastembed automatically when installed.
            core_pgvector._cached_fastembed.cache_clear()
            with (
                patch.dict(
                    os.environ,
                    {"GROQ_API_KEY": "gsk-only", "FASTEMBED_CACHE_DIR": "/tmp/test-fastembed-cache"},
                    clear=True,
                ),
                patch(
                    "fastembed.TextEmbedding",
                    return_value=fake_text_embedding,
                ) as fastembed_auto_cls,
            ):
                auto_loc = get_embeddings()
            self.assertIsInstance(auto_loc, core_pgvector.LocalFastEmbedEmbeddings)
            fastembed_auto_cls.assert_called_once()

            with patch.dict(
                os.environ,
                {
                    "EMBEDDING_PROVIDER": "gemini",
                    "GEMINI_EMBEDDING_KEY": "gem-emb-test",
                    "EMBEDDING_MODEL": "gemini-embedding-001",
                },
                clear=True,
            ):
                gem = get_embeddings()
            self.assertIsInstance(gem, GoogleGenerativeAIEmbeddings)
            self.assertEqual(gem.model, "gemini-embedding-001")

            # Legacy gemini-embedding-001 in EMBEDDING_MODEL should not bleed into OpenAI embeddings.
            with patch.dict(
                os.environ,
                {
                    "EMBEDDING_PROVIDER": "openai",
                    "OPENAI_API_KEY": "sk-test",
                    "EMBEDDING_BASE_URL": "https://embeddings.example.com/v1",
                    "EMBEDDING_MODEL": "gemini-embedding-001",
                },
                clear=True,
            ):
                oai = get_embeddings()
            self.assertIsInstance(oai, OpenAIEmbeddings)
            self.assertEqual(oai.model, "text-embedding-3-small")
            self.assertEqual(oai.openai_api_base, "https://embeddings.example.com/v1")

            with patch.dict(
                os.environ,
                {
                    "EMBEDDING_PROVIDER": "ollama",
                    "OLLAMA_BASE_URL": "http://localhost:11434",
                    "EMBEDDING_MODEL": "gemini-embedding-001",
                },
                clear=True,
            ):
                oll = get_embeddings()
            self.assertIsInstance(oll, OllamaEmbeddings)
            self.assertEqual(oll.model, "nomic-embed-text")
            self.assertEqual(oll.base_url, "http://localhost:11434")

            with (
                patch.dict(os.environ, {"GROQ_API_KEY": "gsk-only"}, clear=True),
                patch("core.pgvector.importlib.util.find_spec", return_value=None),
            ):
                with self.assertRaisesRegex(RuntimeError, "Groq does not provide an embeddings API"):
                    get_embeddings()
        finally:
            core_pgvector._cached_fastembed.cache_clear()

    def test_get_vector_store_respects_pgvector_collection_env(self) -> None:
        user = UserDetail(user_id="user-1", username="alice", organization_name="acme")
        fake_emb = MagicMock()
        with (
            patch.dict(os.environ, {"PGVECTOR_COLLECTION": "pdf_documents_ollama"}, clear=False),
            patch("core.pgvector.get_embeddings", return_value=fake_emb),
            patch("core.pgvector.PGVectorStore") as store_cls,
        ):
            get_vector_store(current_user=user)
        self.assertEqual(store_cls.call_args.kwargs["collection_name"], "pdf_documents_ollama")

    def test_mask_pii_redacts_emails_and_phones_and_preserves_non_pii(self) -> None:
        from core.pii import mask_pii

        sample = (
            "Name: Alex Example - Backend Developer\n"
            "Phone: 980-555-0199\n"
            "Mobile: +977 980-555-0123\n"
            "Tel: (01) 552-1234\n"
            "Direct: 9805550145\n"
            "US: +1 (555) 123-4567\n"
            "Email: alex.example.27@example.com\n"
            "Alt: mailto:support+help@company.co.uk\n"
            "SSN: 123-45-6789\n"
            "Card: 4111-1111-1111-1111\n"
            "Location: Bhaktapur, Nepal\n"
            "LinkedIn: linkedin.com/in/alex-example-53a221163\n"
            "Date: 2026-11-29 | Range: 2022 - 2025\n"
            "Revenue: $1,234,567 or $5000000000\n"
            "Table: 12345     67890\n"
            "Server: 192.168.1.100 | Order: #1234567890\n"
            "File: alex_example_20261129_070219_350975.pdf\n"
            "URL: https://example.com/item?id=1234567890\n"
        )
        masked = mask_pii(sample)

        # Emails and phone numbers must be redacted.
        for secret in (
            "980-555-0199",
            "980-555-0123",
            "552-1234",
            "9805550145",
            "123-4567",
            "alex.example.27@example.com",
            "support+help@company.co.uk",
        ):
            self.assertNotIn(secret, masked)

        self.assertIn("Phone: [REDACTED_PHONE]", masked)
        self.assertIn("Mobile: [REDACTED_PHONE]", masked)
        self.assertIn("Tel: [REDACTED_PHONE]", masked)
        self.assertIn("Direct: [REDACTED_PHONE]", masked)
        self.assertIn("Email: [REDACTED_EMAIL]", masked)
        self.assertIn("Alt: [REDACTED_EMAIL]", masked)

        # Non-PII tokens (and non-phone/email numbers) must remain intact.
        for keep in (
            "Name: Alex Example - Backend Developer",
            "Location: Bhaktapur, Nepal",
            "linkedin.com/in/alex-example-53a221163",
            "123-45-6789",
            "4111-1111-1111-1111",
            "2026-11-29",
            "2022 - 2025",
            "$1,234,567",
            "$5000000000",
            "12345     67890",
            "192.168.1.100",
            "#1234567890",
            "alex_example_20261129_070219_350975.pdf",
            "https://example.com/item?id=1234567890",
        ):
            self.assertIn(keep, masked)

        # Idempotent when applied twice.
        self.assertEqual(mask_pii(masked), masked)

    def test_pgvector_add_documents_and_pdf_parser_mask_pii_before_embedding(self) -> None:
        from src.agents.pdf_parser import load_pdf_documents

        user = UserDetail(user_id="user-1", username="alice", organization_name="acme")
        captured_docs: list[Document] = []

        fake_pgv = MagicMock()
        fake_pgv.add_documents.side_effect = lambda docs, ids=None: (
            captured_docs.extend(docs) or ["id-1"]
        )
        store = object.__new__(PGVectorStore)
        store.current_user = user
        store.store = fake_pgv

        with patch.dict(os.environ, {"MASK_PII_ON_EMBED": "true"}, clear=False):
            store.add_documents(
                [Document(page_content="Email: alice@example.com, Phone: 980-555-0199", metadata={"page": 1})],
                file_name="resume_1.pdf",
                original_name="resume.pdf",
            )
        self.assertEqual(
            captured_docs[0].page_content,
            "Email: [REDACTED_EMAIL], Phone: [REDACTED_PHONE]",
        )

        # Opting out preserves raw content when MASK_PII_ON_EMBED=false.
        captured_docs.clear()
        with patch.dict(os.environ, {"MASK_PII_ON_EMBED": "false"}, clear=False):
            store.add_documents(
                [Document(page_content="Email: alice@example.com, Phone: 980-555-0199", metadata={"page": 1})],
                file_name="resume_1.pdf",
            )
        self.assertEqual(
            captured_docs[0].page_content,
            "Email: alice@example.com, Phone: 980-555-0199",
        )

        # load_pdf_documents masks page text before chunking.
        fake_page = MagicMock()
        fake_page.extract_text.return_value = "Contact alice@example.com or 980-555-0199 for details."
        fake_reader = MagicMock(pages=[fake_page])
        with (
            patch.dict(os.environ, {"MASK_PII_ON_EMBED": "true"}, clear=False),
            patch("src.agents.pdf_parser.PdfReader", return_value=fake_reader),
        ):
            chunks = load_pdf_documents(b"%PDF-1.4", "resume_1.pdf")
        self.assertEqual(len(chunks), 1)
        self.assertEqual(
            chunks[0].page_content,
            "Contact [REDACTED_EMAIL] or [REDACTED_PHONE] for details.",
        )


class GraphResilienceTests(unittest.IsolatedAsyncioTestCase):
    def test_files_context_indicates_all_pdfs_when_active_file_unset(self) -> None:
        from src.agents.graph import _files_context

        files = [
            {"file_name": "a_1.pdf", "original_name": "a.pdf"},
            {"file_name": "b_1.pdf", "original_name": "b.pdf"},
        ]
        all_ctx = _files_context({"available_files": files})
        self.assertIn("Active file: All uploaded PDFs (search across all)", all_ctx)
        self.assertIn("Uploaded files: a.pdf (a_1.pdf), b.pdf (b_1.pdf)", all_ctx)

        single_ctx = _files_context({"file_name": "a_1.pdf", "available_files": files})
        self.assertIn("Active file: a_1.pdf", single_ctx)
        self.assertNotIn("All uploaded PDFs", single_ctx)

    async def test_supervisor_and_agents_limit_calls_to_max_three(self) -> None:
        from src.agents.graph import MAX_AGENT_CALLS, dispatch, supervisor
        from src.models.agent import Task

        self.assertEqual(MAX_AGENT_CALLS, 3)
        user = UserDetail(user_id="user-1", username="alice", organization_name="acme")
        many_tasks = [Task(agent="rag_agent", instruction=f"Task {i}") for i in range(5)]

        with patch("src.agents.graph.agenerate", new=AsyncMock(return_value=TaskPlan(tasks=many_tasks))):
            sup_out = await supervisor(
                {"messages": [HumanMessage(content="Do 5 things")], "current_user": user}
            )

        self.assertEqual(len(sup_out["tasks"]), 3)
        sends = dispatch({"tasks": [{"agent": "rag_agent", "instruction": f"t{i}"} for i in range(5)]})
        self.assertEqual(len(sends), 3)

        with patch("src.agents.graph.agenerate", new=AsyncMock(return_value="ok")) as mock_gen:
            await rag_agent({"current_user": user, "task_instruction": "find"})
        self.assertEqual(mock_gen.await_args.kwargs["max_tool_rounds"], 3)

    async def test_rag_agent_error_is_captured_as_agent_output(self) -> None:
        user = UserDetail(user_id="user-1", username="alice", organization_name="acme")
        state = {
            "messages": [HumanMessage(content="Summarize")],
            "current_user": user,
            "task_instruction": "Summarize",
            "available_files": [{"file_name": "a_1.pdf", "original_name": "a.pdf"}],
        }
        with patch("src.agents.graph.agenerate", side_effect=RuntimeError("API down")):
            out = await rag_agent(state)

        self.assertEqual(out["agent_outputs"], ["[rag_agent] Search failed: API down"])

    async def test_build_graph_no_workers_synthesizes_cleanly(self) -> None:
        user = UserDetail(user_id="user-1", username="alice", organization_name="acme")
        graph = build_graph()
        with patch(
            "src.agents.graph.agenerate",
            new=AsyncMock(side_effect=[TaskPlan(tasks=[]), "Hi Alice!"]),
        ) as mock_gen:
            res = await graph.ainvoke(
                {
                    "messages": [HumanMessage(content="hello")],
                    "current_user": user,
                    "available_files": [],
                }
            )

        self.assertEqual(res["messages"][-1].content, "Hi Alice!")
        synth_prompt = mock_gen.await_args_list[1].kwargs["user_prompt"]
        self.assertNotIn("ask them to upload a file", synth_prompt)

    async def test_build_graph_captures_supervisor_tool_and_agent_steps(self) -> None:
        from src.models.agent import Task

        user = UserDetail(user_id="user-1", username="alice", organization_name="acme")
        graph = build_graph()

        async def fake_agenerate(system_instruction, **kwargs):
            if kwargs.get("schema") is TaskPlan:
                return TaskPlan(tasks=[Task(agent="rag_agent", instruction="Find term")])
            if kwargs.get("tools"):
                fn = kwargs["tool_executor"]["search_database"]
                res = fn(query="term")
                kwargs["tool_trace"].append(
                    {"tool": "search_database", "args": {"query": "term"}, "result": res}
                )
                return "Term is 12 months (doc.pdf, p.1)."
            return "The contract term is 12 months."

        fake_snippets = [{"file_name": "doc_1.pdf", "original_name": "doc.pdf", "page": 1, "text": "12 months"}]
        with (
            patch("src.agents.graph.agenerate", side_effect=fake_agenerate),
            patch("src.agents.graph.search_database", return_value=fake_snippets),
        ):
            res = await graph.ainvoke(
                {
                    "messages": [HumanMessage(content="What is the term?")],
                    "current_user": user,
                    "available_files": [{"file_name": "doc_1.pdf", "original_name": "doc.pdf"}],
                }
            )

        self.assertEqual(res["messages"][-1].content, "The contract term is 12 months.")
        self.assertEqual(len(res["tool_calls"]), 1)
        self.assertEqual(res["tool_calls"][0]["tool"], "search_database")
        self.assertEqual([s["role"] for s in res["steps"]], ["supervisor", "tool", "agent"])

    async def test_file_edit_agent_continues_to_next_pdf_when_first_pdf_lacks_target_text(self) -> None:
        from src.agents.graph import file_edit_agent

        user = UserDetail(user_id="user-1", username="alice", organization_name="acme")
        state = {
            "messages": [HumanMessage(content="Rename Suresh to Alias Sudip")],
            "current_user": user,
            "task_instruction": "Replace Suresh with Alias Sudip",
            "available_files": [
                {"file_name": "a_1.pdf", "original_name": "a.pdf"},
                {"file_name": "b_1.pdf", "original_name": "b.pdf"},
            ],
        }

        def fake_edit_pdf(**kwargs):
            if kwargs.get("pdf_name") == "a_1.pdf":
                raise ValueError("Couldn't find 'Suresh' in the PDF text.")
            return "Replaced 4 occurrence(s) of 'Suresh'. Saved as 'b_1_v1.pdf'."

        async def fake_agenerate(system_instruction, **kwargs):
            fn = kwargs["tool_executor"]["edit_pdf"]
            first_res = fn(action="replace_text", pdf_name="a_1.pdf", find_text="Suresh", replace_with="Alias Sudip")
            second_res = fn(action="replace_text", pdf_name="b_1.pdf", find_text="Suresh", replace_with="Alias Sudip")
            return f"{first_res} | {second_res}"

        with (
            patch("src.agents.graph.edit_pdf", side_effect=fake_edit_pdf),
            patch("src.agents.graph.agenerate", side_effect=fake_agenerate),
        ):
            out = await file_edit_agent(state)

        self.assertIn("Edit failed for 'a_1.pdf': Couldn't find 'Suresh' in the PDF text.", out["agent_outputs"][0])
        self.assertIn("Replaced 4 occurrence(s) of 'Suresh'.", out["agent_outputs"][0])


class APIIntegrationTests(unittest.TestCase):
    def setUp(self) -> None:
        import tempfile

        self._db_tmpdir = tempfile.TemporaryDirectory()
        self.engine = create_engine(
            f"sqlite:///{self._db_tmpdir.name}/test.db",
            connect_args={"check_same_thread": False},
        )
        Base.metadata.create_all(bind=self.engine)
        self.SessionLocal = sessionmaker(bind=self.engine, autoflush=False, expire_on_commit=False)

        def override_get_db():
            db = self.SessionLocal()
            try:
                yield db
            finally:
                db.close()

        app.dependency_overrides[get_db] = override_get_db
        self.client = TestClient(app)

        reg = self.client.post(
            "/auth/register",
            json={
                "username": "alice",
                "password": "password123",
                "organization_name": "acme",
            },
        )
        self.assertEqual(reg.status_code, 201)
        data = reg.json()
        self.user_id = data["user"]["user_id"]
        self.headers = {"Authorization": f"Bearer {data['access_token']}"}

    def tearDown(self) -> None:
        app.dependency_overrides.clear()
        Base.metadata.drop_all(bind=self.engine)
        self.engine.dispose()
        self._db_tmpdir.cleanup()

    def test_auth_register_login_jwt_validation_and_expiry(self) -> None:
        # Duplicate username returns 409; invalid fields return 400.
        dup = self.client.post(
            "/auth/register",
            json={"username": "ALICE", "password": "password123", "organization_name": "acme"},
        )
        self.assertEqual(dup.status_code, 409)
        self.assertEqual(
            self.client.post(
                "/auth/register", json={"username": "ab", "password": "password123"}
            ).status_code,
            400,
        )
        self.assertEqual(
            self.client.post(
                "/auth/register", json={"username": "charlie", "password": "123"}
            ).status_code,
            400,
        )

        # Login succeeds with valid password and fails with wrong password.
        ok = self.client.post(
            "/auth/login", json={"username": "alice", "password": "password123"}
        )
        self.assertEqual(ok.status_code, 200)
        token = ok.json()["access_token"]
        self.assertEqual(len(token.split(".")), 3)
        self.assertEqual(decode_access_token(token)["username"], "alice")

        bad_pw = self.client.post(
            "/auth/login", json={"username": "alice", "password": "wrong-password"}
        )
        self.assertEqual(bad_pw.status_code, 401)

        # Protected endpoint accepts valid JWT and rejects missing/tampered/expired tokens.
        me_ok = self.client.get("/auth/me", headers={"Authorization": f"Bearer {token}"})
        self.assertEqual(me_ok.status_code, 200)
        self.assertEqual(me_ok.json()["user_id"], self.user_id)

        self.assertIn(self.client.get("/auth/me").status_code, (401, 403))

        tampered = token[:-1] + ("A" if token[-1] != "A" else "B")
        self.assertEqual(
            self.client.get("/auth/me", headers={"Authorization": f"Bearer {tampered}"}).status_code,
            401,
        )

        expired = create_access_token(
            UserDetail(user_id=self.user_id, username="alice", organization_name="acme"),
            expires_minutes=-1,
        )
        self.assertEqual(
            self.client.get("/auth/me", headers={"Authorization": f"Bearer {expired}"}).status_code,
            401,
        )

        # Password helper sanity check.
        hashed = hash_password("my-secret")
        self.assertTrue(verify_password("my-secret", hashed))
        self.assertFalse(verify_password("other", hashed))

    def test_timestamped_name_handles_dotfile_stem(self) -> None:
        name = _timestamped_name(".pdf")
        self.assertTrue(name.startswith("upload_"))
        self.assertTrue(name.endswith(".pdf"))

    def test_conversations_steps_and_chat_persistence(self) -> None:
        # Create two conversations for alice.
        conv_a = self.client.post(
            "/conversations", json={"title": "Contract Review"}, headers=self.headers
        )
        self.assertEqual(conv_a.status_code, 201)
        conv_a_id = conv_a.json()["id"]
        self.assertEqual(conv_a.json()["title"], "Contract Review")

        conv_b = self.client.post("/conversations", headers=self.headers)
        self.assertEqual(conv_b.status_code, 201)
        conv_b_id = conv_b.json()["id"]

        # Another registered user (bob) cannot see alice's conversation.
        bob_reg = self.client.post(
            "/auth/register",
            json={"username": "bob", "password": "password123", "organization_name": "acme"},
        )
        self.assertEqual(bob_reg.status_code, 201)
        other_headers = {"Authorization": f"Bearer {bob_reg.json()['access_token']}"}
        self.assertEqual(
            self.client.get(f"/conversations/{conv_a_id}/messages", headers=other_headers).status_code,
            404,
        )

        with self.SessionLocal() as db:
            db.add(
                UploadedFile(
                    file_name="contract_2026_1.pdf",
                    original_name="contract.pdf",
                    object_key=f"{self.user_id}/uploads/contract_2026_1.pdf",
                    uploaded_by=self.user_id,
                    conversation_id=conv_a_id,
                )
            )
            # Legacy unpaired empty-response row in conv_a should be ignored by get_recent_messages.
            db.add(
                Message(
                    conversation_id=conv_a_id,
                    user_id=self.user_id,
                    msg_query="orphan",
                    ai_response="",
                )
            )
            db.commit()

            recent = get_recent_messages(
                db, user_id=self.user_id, conversation_id=conv_a_id, limit=5
            )
            self.assertEqual(recent, [])

        captured_inputs: list[dict] = []

        async def fake_ainvoke(payload: dict):
            captured_inputs.append(payload)
            return {
                "messages": [*payload["messages"], AIMessage(content="Term is 12 months.")],
                "agent_outputs": ["[rag_agent] Term is 12 months."],
                "tool_calls": [
                    {
                        "agent": "rag_agent",
                        "tool": "search_database",
                        "args": {"query": "term"},
                        "result": [{"page": 1, "text": "12 months"}],
                    }
                ],
                "steps": [
                    {"role": "supervisor", "name": "supervisor", "agent": "supervisor", "input": "q", "output": [{"agent": "rag_agent"}]},
                    {"role": "tool", "name": "search_database", "agent": "rag_agent", "input": {"query": "term"}, "output": [{"page": 1}]},
                    {"role": "agent", "name": "rag_agent", "agent": "rag_agent", "input": "Find term", "output": "Term is 12 months."},
                ],
            }

        with patch("src.chat.chat.graph.ainvoke", side_effect=fake_ainvoke):
            resp1 = self.client.post(
                "/chat",
                data={
                    "query": "What is the term?",
                    "conversation_id": conv_a_id,
                    "file_name": "contract.pdf",
                },
                headers=self.headers,
            )
            self.assertEqual(resp1.status_code, 200)
            self.assertEqual(resp1.json()["conversation_id"], conv_a_id)
            self.assertEqual(captured_inputs[0]["file_name"], "contract_2026_1.pdf")
            self.assertEqual(
                captured_inputs[0]["available_files"],
                [{"file_name": "contract_2026_1.pdf", "original_name": "contract.pdf"}],
            )

            # Turn 2 in conv_a receives Turn 1 history.
            resp2 = self.client.post(
                "/chat",
                data={"query": "Follow up", "conversation_id": conv_a_id},
                headers=self.headers,
            )
            self.assertEqual(resp2.status_code, 200)
            self.assertEqual(
                [type(m) for m in captured_inputs[1]["messages"]],
                [HumanMessage, AIMessage, HumanMessage],
            )

            # conv_b stays isolated (no history from conv_a) and auto-titles from first query.
            resp_b = self.client.post(
                "/chat",
                data={"query": "Fresh topic in B", "conversation_id": conv_b_id},
                headers=self.headers,
            )
            self.assertEqual(resp_b.status_code, 200)
            self.assertEqual([type(m) for m in captured_inputs[2]["messages"]], [HumanMessage])

            # Omitting conversation_id auto-creates a conversation.
            resp_auto = self.client.post(
                "/chat", data={"query": "Quick standalone question"}, headers=self.headers
            )
            self.assertEqual(resp_auto.status_code, 200)
            auto_conv_id = resp_auto.json()["conversation_id"]
            self.assertNotIn(auto_conv_id, [conv_a_id, conv_b_id])

        # Invalid file or unknown conversation fail fast.
        self.assertEqual(
            self.client.post(
                "/chat",
                data={"query": "Hi", "conversation_id": conv_a_id, "file_name": "nope.pdf"},
                headers=self.headers,
            ).status_code,
            404,
        )
        self.assertEqual(
            self.client.post(
                "/chat",
                data={"query": "Hi", "conversation_id": "missing-conv"},
                headers=self.headers,
            ).status_code,
            404,
        )

        # Graph failure returns 502 and leaves zero failed rows.
        with patch("src.chat.chat.graph.ainvoke", side_effect=RuntimeError("LLM exploded")):
            failed = self.client.post(
                "/chat", data={"query": "Boom?", "conversation_id": conv_a_id}, headers=self.headers
            )
        self.assertEqual(failed.status_code, 502)

        # Verify persisted conversations, messages, tool_calls, and message_steps rows.
        hist = self.client.get(f"/conversations/{conv_a_id}/messages", headers=self.headers)
        self.assertEqual(hist.status_code, 200)
        msgs = hist.json()["messages"]
        self.assertEqual([m["query"] for m in msgs], ["orphan", "What is the term?", "Follow up"])
        self.assertEqual([s["role"] for s in msgs[1]["steps"]], ["supervisor", "tool", "agent"])
        self.assertEqual(msgs[1]["tool_calls"][0]["tool"], "search_database")

        with self.SessionLocal() as db:
            self.assertEqual(db.query(MessageStep).filter_by(conversation_id=conv_a_id).count(), 6)
            conv_b_row = db.get(Conversation, conv_b_id)
            self.assertEqual(conv_b_row.title, "Fresh topic in B")

        # Deleting conv_a removes its messages/steps while preserving the uploaded file record.
        del_resp = self.client.delete(f"/conversations/{conv_a_id}", headers=self.headers)
        self.assertEqual(del_resp.status_code, 200)
        with self.SessionLocal() as db:
            self.assertIsNone(db.get(Conversation, conv_a_id))
            self.assertEqual(db.query(Message).filter_by(conversation_id=conv_a_id).count(), 0)
            self.assertEqual(db.query(MessageStep).filter_by(conversation_id=conv_a_id).count(), 0)
            kept_file = db.query(UploadedFile).filter_by(file_name="contract_2026_1.pdf").first()
            self.assertIsNotNone(kept_file)
            self.assertIsNone(kept_file.conversation_id)

    def test_upload_with_invalid_conversation_id_returns_404_before_storage(self) -> None:
        with patch("src.KB.knowledgebase.upload_bytes") as mock_upload:
            resp = self.client.post(
                "/files/upload",
                data={"conversation_id": "nonexistent"},
                files={"file": ("doc.pdf", b"%PDF-1.4\nhello", "application/pdf")},
                headers=self.headers,
            )
        self.assertEqual(resp.status_code, 404)
        mock_upload.assert_not_called()

    def test_streamlit_format_assistant_markdown_converts_html_anchors(self) -> None:
        import streamlit_app

        raw = '| v1 | <a href="http://localhost:9000/pdf/doc_v1.pdf?X-Amz-Sig=abc">Download</a> |'
        converted = streamlit_app._format_assistant_markdown(raw)
        self.assertEqual(
            converted,
            "| v1 | [Download](http://localhost:9000/pdf/doc_v1.pdf?X-Amz-Sig=abc) |",
        )

    def test_streamlit_helper_api_request_handles_success_and_error(self) -> None:
        import streamlit_app

        ok_resp = MagicMock(is_error=False)
        ok_resp.json.return_value = {"status": "ok"}
        err_resp = MagicMock(is_error=True, status_code=404, text="Not found")
        err_resp.json.return_value = {"detail": "Conversation not found"}

        fake_client = MagicMock()
        fake_client.__enter__.return_value = fake_client
        fake_client.request.side_effect = [ok_resp, err_resp]

        with patch.object(streamlit_app.httpx, "Client", return_value=fake_client):
            self.assertEqual(
                streamlit_app._api_request(
                    "GET", "/health", api_url="http://localhost:8000", token="user-1"
                ),
                {"status": "ok"},
            )
            with self.assertRaisesRegex(RuntimeError, "HTTP 404: Conversation not found"):
                streamlit_app._api_request(
                    "GET",
                    "/conversations/x/messages",
                    api_url="http://localhost:8000",
                    token="user-1",
                )

    def test_streamlit_two_pages_render_chat_and_files_views(self) -> None:
        from pathlib import Path

        from streamlit.testing.v1 import AppTest

        app_path = str(Path(__file__).resolve().parents[1] / "streamlit_app.py")

        def fake_request(self_client, method, path, **kwargs):
            resp = MagicMock(is_error=False)
            if path == "/health":
                resp.json.return_value = {"status": "ok"}
            elif path == "/auth/login":
                resp.json.return_value = {
                    "access_token": "jwt.token.here",
                    "token_type": "bearer",
                    "user": {"user_id": "u-1", "username": "alice", "role": "user", "organization_name": "acme"},
                }
            elif path == "/conversations":
                resp.json.return_value = {
                    "conversations": [{"id": "conv-12345678", "title": "My Docs"}]
                }
            elif path == "/conversations/conv-12345678/messages":
                resp.json.return_value = {"messages": []}
            elif path == "/files":
                resp.json.return_value = {
                    "files": [
                        {
                            "id": 1,
                            "file_name": "report_2026.pdf",
                            "original_name": "report.pdf",
                            "conversation_id": "conv-12345678",
                            "uploaded_at": "2026-11-29T11:00:00Z",
                        }
                    ]
                }
            elif path == "/files/report_2026.pdf/download":
                resp.json.return_value = {"download_url": "http://localhost:9000/signed.pdf"}
            else:
                resp.json.return_value = {}
            return resp

        with patch("httpx.Client.request", new=fake_request):
            # Unauthenticated state renders Login/Register screen without sidebar items.
            auth_at = AppTest.from_file(app_path)
            auth_at.run()
            self.assertFalse(auth_at.exception)
            self.assertEqual([t.label for t in auth_at.tabs], ["Login", "Register"])
            self.assertEqual(len(auth_at.sidebar.button), 0)

            # Submitting login sets JWT and switches into top-nav Chat + Conversations sidebar.
            auth_at.text_input[1].input("alice")
            auth_at.text_input[2].input("password123")
            auth_at.button[0].click().run()
            self.assertFalse(auth_at.exception)
            self.assertEqual(auth_at.session_state["access_token"], "jwt.token.here")
            self.assertEqual(auth_at.title[0].value, "Chat")
            self.assertEqual(len(auth_at.chat_input), 1)
            sidebar_labels = [b.label for b in auth_at.sidebar.button]
            self.assertIn("Add Conversation", sidebar_labels)
            self.assertIn("My Docs", sidebar_labels)
            self.assertEqual([s.value for s in auth_at.sidebar.subheader], ["Conversations"])
            self.assertEqual(len(auth_at.sidebar.selectbox), 0)

            def run_files_page() -> None:
                import streamlit as st
                import streamlit_app

                st.session_state["api_url"] = "http://localhost:8000"
                st.session_state["access_token"] = "jwt.token.here"
                st.session_state["current_user"] = {"username": "alice", "organization_name": "acme"}
                st.session_state["backend_ok"] = True
                streamlit_app._render_files_page()

            files_at = AppTest.from_function(run_files_page)
            files_at.run()
            self.assertFalse(files_at.exception)
            self.assertEqual(files_at.title[0].value, "Files & Upload")
            button_labels = [b.label for b in files_at.button]
            self.assertIn("Download", button_labels)
            self.assertIn("Chat", button_labels)
            self.assertIn("Delete", button_labels)

            dl_btn = next(b for b in files_at.button if b.key == "dl_report_2026.pdf")
            dl_btn.click().run()
            self.assertFalse(files_at.exception)
            self.assertEqual(
                files_at.session_state["download_links"]["report_2026.pdf"],
                "http://localhost:9000/signed.pdf",
            )

    def test_streamlit_render_trace_avoids_st_json_for_plain_string_inputs(self) -> None:
        from streamlit.testing.v1 import AppTest

        def run_trace() -> None:
            import streamlit_app

            streamlit_app._render_trace(
                {
                    "steps": [
                        {
                            "role": "supervisor",
                            "name": "supervisor",
                            "agent": "supervisor",
                            "input": "who are you",
                            "output": [],
                        },
                        {
                            "role": "tool",
                            "name": "search_database",
                            "agent": "rag_agent",
                            "input": {"query": "term"},
                            "output": [{"page": 1}],
                        },
                        {
                            "role": "agent",
                            "name": "rag_agent",
                            "agent": "rag_agent",
                            "input": "Find term",
                            "output": "Term is 12 months.",
                        },
                    ]
                }
            )

        trace_at = AppTest.from_function(run_trace)
        trace_at.run()
        self.assertFalse(trace_at.exception)
        # Only dict/list payloads should be passed to st.json (never plain strings like "who are you").
        json_values = [j.value for j in trace_at.json]
        self.assertEqual(json_values, ["[]", '{"query": "term"}', '[{"page": 1}]'])
        markdown_values = [m.value for m in trace_at.markdown]
        self.assertIn("who are you", markdown_values)
        self.assertIn("Find term", markdown_values)
        self.assertIn("Term is 12 months.", markdown_values)

    def test_upload_rollback_preserves_original_error_even_if_cleanup_fails(self) -> None:
        with (
            patch("src.KB.knowledgebase.upload_bytes") as mock_upload_obj,
            patch("src.KB.knowledgebase.delete_object", side_effect=RuntimeError("minio cleanup failed")) as mock_del_obj,
        ):
            def fail_commit_db():
                db = self.SessionLocal()
                db.commit = MagicMock(side_effect=ValueError("db commit failed"))
                try:
                    yield db
                finally:
                    db.close()

            app.dependency_overrides[get_db] = fail_commit_db
            with self.assertRaises(ValueError):
                self.client.post(
                    "/files/upload",
                    files={"file": ("doc.pdf", b"%PDF-1.4\nhello", "application/pdf")},
                    headers=self.headers,
                )

        mock_upload_obj.assert_called_once()
        mock_del_obj.assert_called_once()

    def test_upload_queues_background_processing_and_updates_status(self) -> None:
        from src.KB.knowledgebase import process_pdf_background

        # 1. Request returns immediately (202, status='pending') without blocking on parse/embed.
        with (
            patch("src.KB.knowledgebase.upload_bytes") as mock_upload,
            patch("src.KB.knowledgebase.process_pdf_background") as mock_bg,
        ):
            resp = self.client.post(
                "/files/upload",
                files={"file": ("doc.pdf", b"%PDF-1.4\nhello", "application/pdf")},
                headers=self.headers,
            )

        self.assertEqual(resp.status_code, 202)
        body = resp.json()
        self.assertEqual(body["status"], "pending")
        self.assertEqual(body["chunks_stored"], 0)
        self.assertIsNone(body["error_message"])
        stored_name = body["file_name"]
        file_id = body["id"]
        mock_upload.assert_called_once()
        mock_bg.assert_called_once()

        status_resp = self.client.get(f"/files/{stored_name}/status", headers=self.headers)
        self.assertEqual(status_resp.status_code, 200)
        self.assertEqual(status_resp.json()["status"], "pending")

        # 2. Executing the background task transitions pending -> processing -> ready.
        fake_store = MagicMock()
        docs = [
            Document(page_content="chunk 1", metadata={"page": 1}),
            Document(page_content="chunk 2", metadata={"page": 2}),
        ]
        with (
            patch("src.KB.knowledgebase.load_pdf_documents", return_value=docs),
            patch("src.KB.knowledgebase.get_vector_store", return_value=fake_store),
        ):
            bg_kwargs = mock_bg.call_args.kwargs
            process_pdf_background(
                self.SessionLocal,
                file_id=file_id,
                data=bg_kwargs["data"],
                stored_name=stored_name,
                original_name="doc.pdf",
                current_user=bg_kwargs["current_user"],
            )

        ready_resp = self.client.get(f"/files/{stored_name}/status", headers=self.headers)
        self.assertEqual(ready_resp.status_code, 200)
        self.assertEqual(ready_resp.json()["status"], "ready")
        self.assertEqual(ready_resp.json()["chunks_stored"], 2)
        self.assertIsNone(ready_resp.json()["error_message"])
        fake_store.add_documents.assert_called_once_with(
            docs, stored_name, original_name="doc.pdf"
        )

    def test_background_pdf_failure_sets_failed_status_and_cleans_partial_vectors(self) -> None:
        from src.KB.knowledgebase import process_pdf_background

        # Case A: empty PDF text marks record as failed with clear error_message.
        with (
            patch("src.KB.knowledgebase.upload_bytes"),
            patch("src.KB.knowledgebase.load_pdf_documents", return_value=[]),
        ):
            resp = self.client.post(
                "/files/upload",
                files={"file": ("empty.pdf", b"%PDF-1.4\n", "application/pdf")},
                headers=self.headers,
            )
        self.assertEqual(resp.status_code, 202)
        empty_name = resp.json()["file_name"]
        st_resp = self.client.get(f"/files/{empty_name}/status", headers=self.headers)
        self.assertEqual(st_resp.status_code, 200)
        self.assertEqual(st_resp.json()["status"], "failed")
        self.assertEqual(st_resp.json()["chunks_stored"], 0)
        self.assertIn("No text found in PDF.", st_resp.json()["error_message"])

        # Case B: if file record is deleted mid-processing, newly embedded vectors are rolled back.
        with (
            patch("src.KB.knowledgebase.upload_bytes"),
            patch("src.KB.knowledgebase.process_pdf_background") as mock_bg,
        ):
            resp2 = self.client.post(
                "/files/upload",
                files={"file": ("race.pdf", b"%PDF-1.4\nhi", "application/pdf")},
                headers=self.headers,
            )
        race_name = resp2.json()["file_name"]
        race_id = resp2.json()["id"]
        bg_kwargs = mock_bg.call_args.kwargs

        fake_store = MagicMock()

        def add_and_delete_row(*args, **kwargs):
            with self.SessionLocal() as db:
                row = db.get(UploadedFile, race_id)
                if row:
                    db.delete(row)
                    db.commit()
            return ["id-1"]

        fake_store.add_documents.side_effect = add_and_delete_row
        with (
            patch("src.KB.knowledgebase.load_pdf_documents", return_value=[Document(page_content="hi", metadata={"page": 1})]),
            patch("src.KB.knowledgebase.get_vector_store", return_value=fake_store),
        ):
            process_pdf_background(
                self.SessionLocal,
                file_id=race_id,
                data=bg_kwargs["data"],
                stored_name=race_name,
                original_name="race.pdf",
                current_user=bg_kwargs["current_user"],
            )

        fake_store.delete_file.assert_called_once_with(race_name)

    def test_chat_excludes_non_ready_files_and_rejects_pending_or_failed_targets(self) -> None:
        with self.SessionLocal() as db:
            db.add_all(
                [
                    UploadedFile(
                        file_name="pending_1.pdf",
                        original_name="pending.pdf",
                        object_key=f"{self.user_id}/uploads/pending_1.pdf",
                        uploaded_by=self.user_id,
                        status="pending",
                    ),
                    UploadedFile(
                        file_name="failed_1.pdf",
                        original_name="failed.pdf",
                        object_key=f"{self.user_id}/uploads/failed_1.pdf",
                        uploaded_by=self.user_id,
                        status="failed",
                        error_message="No text found in PDF.",
                    ),
                    UploadedFile(
                        file_name="ready_1.pdf",
                        original_name="ready.pdf",
                        object_key=f"{self.user_id}/uploads/ready_1.pdf",
                        uploaded_by=self.user_id,
                        status="ready",
                        chunks_stored=4,
                    ),
                ]
            )
            db.commit()

        captured: list[dict] = []

        async def fake_ainvoke(payload: dict):
            captured.append(payload)
            return {"messages": [*payload["messages"], AIMessage(content="ok")]}

        with patch("src.chat.chat.graph.ainvoke", side_effect=fake_ainvoke):
            ok = self.client.post("/chat", data={"query": "hello"}, headers=self.headers)
        self.assertEqual(ok.status_code, 200)
        self.assertEqual(
            captured[0]["available_files"],
            [{"file_name": "ready_1.pdf", "original_name": "ready.pdf"}],
        )

        pending_resp = self.client.post(
            "/chat",
            data={"query": "hello", "file_name": "pending.pdf"},
            headers=self.headers,
        )
        self.assertEqual(pending_resp.status_code, 409)

        failed_resp = self.client.post(
            "/chat",
            data={"query": "hello", "file_name": "failed.pdf"},
            headers=self.headers,
        )
        self.assertEqual(failed_resp.status_code, 400)

    def test_chat_async_persists_query_immediately_and_updates_reply_in_background(self) -> None:
        import time

        async def fake_ainvoke(payload: dict):
            return {
                "messages": [*payload["messages"], AIMessage(content="Background answer.")],
                "agent_outputs": ["[rag_agent] Background answer."],
                "tool_calls": [],
                "steps": [
                    {"role": "supervisor", "name": "supervisor", "agent": "supervisor", "input": "q", "output": []},
                ],
            }

        def _wait_for_message(conv_id: str, index: int) -> dict:
            deadline = time.monotonic() + 2.0
            last_msg: dict = {}
            while time.monotonic() < deadline:
                hist = self.client.get(f"/conversations/{conv_id}/messages", headers=self.headers)
                self.assertEqual(hist.status_code, 200)
                last_msg = hist.json()["messages"][index]
                if last_msg["response"]:
                    return last_msg
                time.sleep(0.02)
            return last_msg

        with patch("src.chat.chat.graph.ainvoke", side_effect=fake_ainvoke):
            resp = self.client.post(
                "/chat",
                data={"query": "Remember this query", "background": "true"},
                headers=self.headers,
            )

            self.assertEqual(resp.status_code, 202)
            body = resp.json()
            self.assertEqual(body["status"], "pending")
            self.assertEqual(body["query"], "Remember this query")
            conv_id = body["conversation_id"]

            msg0 = _wait_for_message(conv_id, 0)
            self.assertEqual(msg0["query"], "Remember this query")
            self.assertEqual(msg0["response"], "Background answer.")
            self.assertEqual(len(msg0["steps"]), 1)

        # Background graph failure persists error text instead of leaving response empty.
        with patch("src.chat.chat.graph.ainvoke", side_effect=RuntimeError("Groq timeout")):
            err_resp = self.client.post(
                "/chat",
                data={"query": "Failing query", "conversation_id": conv_id, "background": "true"},
                headers=self.headers,
            )
            self.assertEqual(err_resp.status_code, 202)
            msg1 = _wait_for_message(conv_id, 1)
            self.assertIn("Assistant failed: Groq timeout", msg1["response"])

    def test_list_files_embedded_only_filters_using_vector_db(self) -> None:
        with self.SessionLocal() as db:
            db.add_all(
                [
                    UploadedFile(
                        file_name="embedded_1.pdf",
                        original_name="embedded.pdf",
                        object_key="u/embedded_1.pdf",
                        uploaded_by=self.user_id,
                        status="ready",
                        chunks_stored=4,
                    ),
                    UploadedFile(
                        file_name="edited_v1.pdf",
                        original_name="embedded_v1.pdf",
                        object_key="u/edited_v1.pdf",
                        uploaded_by=self.user_id,
                        status="ready",
                        chunks_stored=0,
                    ),
                ]
            )
            db.commit()

        fake_vs = MagicMock()
        fake_vs.list_embedded_files.return_value = {"embedded_1.pdf"}
        with patch("src.KB.knowledgebase.get_vector_store", return_value=fake_vs):
            all_resp = self.client.get("/files", headers=self.headers)
            emb_resp = self.client.get("/files", params={"embedded_only": "true"}, headers=self.headers)

        self.assertEqual(all_resp.status_code, 200)
        self.assertEqual({f["file_name"] for f in all_resp.json()["files"]}, {"embedded_1.pdf", "edited_v1.pdf"})
        self.assertEqual(emb_resp.status_code, 200)
        self.assertEqual([f["file_name"] for f in emb_resp.json()["files"]], ["embedded_1.pdf"])

    def test_streamlit_chat_submits_async_and_renders_pending_and_completed_messages(self) -> None:
        from streamlit.testing.v1 import AppTest

        posted_queries: list[str] = []

        def fake_request(self_client, method, path, **kwargs):
            resp = MagicMock(is_error=False)
            if path == "/files":
                resp.json.return_value = {"files": []}
            elif path == "/chat":
                self.assertEqual(kwargs["data"].get("background"), "true")
                posted_queries.append(kwargs["data"]["query"])
                resp.json.return_value = {
                    "id": 10,
                    "conversation_id": "conv-async-1",
                    "query": kwargs["data"]["query"],
                    "status": "pending",
                }
            elif path == "/conversations/conv-async-1/messages":
                resp.json.return_value = {
                    "messages": [
                        {
                            "id": 10,
                            "conversation_id": "conv-async-1",
                            "query": "My persisted query",
                            "response": "",
                            "steps": [],
                        }
                    ]
                }
            else:
                resp.json.return_value = {}
            return resp

        def run_chat() -> None:
            import streamlit as st
            import streamlit_app

            st.session_state["api_url"] = "http://localhost:8000"
            st.session_state["access_token"] = "jwt.token.here"
            st.session_state["current_user"] = {"username": "alice", "organization_name": "acme"}
            st.session_state["backend_ok"] = True
            streamlit_app._render_chat_page()

        with patch("httpx.Client.request", new=fake_request):
            at = AppTest.from_function(run_chat)
            at.run()
            self.assertFalse(at.exception)
            at.chat_input[0].set_value("My persisted query").run()

        self.assertFalse(at.exception)
        self.assertEqual(posted_queries, ["My persisted query"])
        self.assertEqual(at.session_state["active_conversation_id"], "conv-async-1")
        self.assertIn("My persisted query", [m.value for m in at.markdown])
        self.assertTrue(any("Agents are working..." in i.value for i in at.info))

    def test_streamlit_render_citations_popover_shows_source_pdfs_and_chunks(self) -> None:
        from streamlit.testing.v1 import AppTest

        def run_citations() -> None:
            import streamlit_app

            streamlit_app._render_chat_messages(
                [
                    {
                        "query": "How many CTF flags?",
                        "response": "There are 2 CTF flags.",
                        "tool_calls": [
                            {
                                "tool": "search_database",
                                "args": {"query": "CTF flag"},
                                "result": [
                                    {
                                        "file_name": "Suresh_20261129_072354_368138.pdf",
                                        "original_name": "Suresh.pdf",
                                        "page": 3,
                                        "text": "Captured flag-801b4e at Level 7.",
                                    },
                                    {
                                        "file_name": "Suresh_20261129_072354_368138.pdf",
                                        "original_name": "Suresh.pdf",
                                        "page": 3,
                                        "text": "Captured flag-801b4e at Level 7.",
                                    },
                                    {
                                        "file_name": "Suresh_20261129_072354_368138.pdf",
                                        "original_name": "Suresh.pdf",
                                        "page": 9,
                                        "text": "Captured flag-c1ebe2 at Level 6.",
                                    },
                                ],
                            }
                        ],
                        "steps": [],
                    }
                ]
            )

        at = AppTest.from_function(run_citations)
        at.run()
        self.assertFalse(at.exception)
        md_values = [m.value for m in at.markdown]
        self.assertIn("**[1] Suresh.pdf — Page 3**", md_values)
        self.assertIn("**[2] Suresh.pdf — Page 9**", md_values)
        text_values = [t.value for t in at.text]
        self.assertEqual(
            text_values,
            ["Captured flag-801b4e at Level 7.", "Captured flag-c1ebe2 at Level 6."],
        )

    def test_streamlit_files_page_renders_processing_failed_and_ready_statuses(self) -> None:
        from streamlit.testing.v1 import AppTest

        def fake_request(self_client, method, path, **kwargs):
            resp = MagicMock(is_error=False)
            if path == "/files":
                resp.json.return_value = {
                    "files": [
                        {
                            "id": 1,
                            "file_name": "q_1.pdf",
                            "original_name": "queued.pdf",
                            "conversation_id": None,
                            "status": "pending",
                            "chunks_stored": 0,
                            "error_message": None,
                            "uploaded_at": "2026-11-29T13:00:00Z",
                        },
                        {
                            "id": 2,
                            "file_name": "bad_1.pdf",
                            "original_name": "bad.pdf",
                            "conversation_id": None,
                            "status": "failed",
                            "chunks_stored": 0,
                            "error_message": "No text found in PDF.",
                            "uploaded_at": "2026-11-29T13:01:00Z",
                        },
                        {
                            "id": 3,
                            "file_name": "ok_1.pdf",
                            "original_name": "ok.pdf",
                            "conversation_id": None,
                            "status": "ready",
                            "chunks_stored": 3,
                            "error_message": None,
                            "uploaded_at": "2026-11-29T13:02:00Z",
                        },
                    ]
                }
            else:
                resp.json.return_value = {}
            return resp

        def run_files() -> None:
            import streamlit as st
            import streamlit_app

            st.session_state["api_url"] = "http://localhost:8000"
            st.session_state["access_token"] = "jwt.token.here"
            st.session_state["current_user"] = {"username": "alice", "organization_name": "acme"}
            st.session_state["backend_ok"] = True
            streamlit_app._render_files_page()

        with patch("httpx.Client.request", new=fake_request):
            at = AppTest.from_function(run_files)
            at.run()

        self.assertFalse(at.exception)
        md_values = [m.value for m in at.markdown]
        self.assertIn("⏳ Queued", md_values)
        self.assertIn("❌ Failed", md_values)
        self.assertIn("✅ Ready (3 chunks)", md_values)
        chat_q = next(b for b in at.button if b.key == "chat_q_1.pdf")
        chat_bad = next(b for b in at.button if b.key == "chat_bad_1.pdf")
        chat_ok = next(b for b in at.button if b.key == "chat_ok_1.pdf")
        self.assertTrue(chat_q.disabled)
        self.assertTrue(chat_bad.disabled)
        self.assertFalse(chat_ok.disabled)

    def test_init_db_migrates_legacy_tables_without_password_hash_or_conversation_id(self) -> None:
        from sqlalchemy import text

        legacy_engine = create_engine(
            "sqlite://",
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
        try:
            # Simulate pre-auth / pre-conversations tables from earlier commits.
            with legacy_engine.begin() as conn:
                conn.execute(
                    text(
                        "CREATE TABLE users ("
                        "user_id VARCHAR(64) PRIMARY KEY, "
                        "username VARCHAR(128) NOT NULL, "
                        "role VARCHAR(32), "
                        "organization_name VARCHAR(128) NOT NULL, "
                        "created_at DATETIME)"
                    )
                )
                conn.execute(
                    text(
                        "CREATE TABLE messages ("
                        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                        "user_id VARCHAR(64) NOT NULL, "
                        "msg_query TEXT NOT NULL, "
                        "ai_response TEXT, "
                        "created_at DATETIME)"
                    )
                )
                conn.execute(
                    text(
                        "CREATE TABLE uploaded_files ("
                        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
                        "file_name VARCHAR(256) NOT NULL, "
                        "uploaded_by VARCHAR(64) NOT NULL, "
                        "uploaded_at DATETIME)"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO users (user_id, username, role, organization_name) "
                        "VALUES ('legacy-1', 'olduser', 'user', 'acme')"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO messages (user_id, msg_query, ai_response) "
                        "VALUES ('legacy-1', 'hi', 'hello')"
                    )
                )
                conn.execute(
                    text(
                        "INSERT INTO uploaded_files (file_name, uploaded_by) "
                        "VALUES ('old.pdf', 'legacy-1')"
                    )
                )

            init_db(bind_engine=legacy_engine)
            # Idempotent second run should also succeed cleanly.
            init_db(bind_engine=legacy_engine)

            Session = sessionmaker(bind=legacy_engine)
            with Session() as db:
                legacy_msg = db.query(Message).filter_by(user_id="legacy-1").first()
                self.assertIsNotNone(legacy_msg.conversation_id)
                legacy_file = db.query(UploadedFile).filter_by(uploaded_by="legacy-1").first()
                self.assertEqual(legacy_file.original_name, "old.pdf")
                self.assertEqual(legacy_file.object_key, "legacy-1/uploads/old.pdf")
                self.assertEqual(legacy_file.status, "ready")
                self.assertEqual(legacy_file.chunks_stored, 0)
                self.assertIsNone(legacy_file.error_message)

            def legacy_get_db():
                db = Session()
                try:
                    yield db
                finally:
                    db.close()

            app.dependency_overrides[get_db] = legacy_get_db
            client = TestClient(app)
            reg = client.post(
                "/auth/register",
                json={"username": "suresh", "password": "password123", "organization_name": "acme"},
            )
            self.assertEqual(reg.status_code, 201)
            self.assertEqual(reg.json()["user"]["username"], "suresh")
        finally:
            app.dependency_overrides.clear()
            legacy_engine.dispose()


if __name__ == "__main__":
    unittest.main()

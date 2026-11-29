from __future__ import annotations

import os
import re
from typing import Any, Optional
from urllib.parse import unquote

import httpx
import streamlit as st

DEFAULT_API_URL = os.getenv("API_BASE_URL", "http://localhost:8000")


def _clear_session_auth() -> None:
    st.session_state["access_token"] = None
    st.session_state["current_user"] = None
    st.session_state["active_conversation_id"] = None
    st.session_state["selected_file"] = None
    st.session_state["download_links"] = {}


def _handle_api_error(exc: Exception, container: Any = st, prefix: str = "") -> None:
    """Clear auth on 401 and display API errors on the target Streamlit container."""
    msg = str(exc)
    if "HTTP 401" in msg:
        _clear_session_auth()
        st.rerun()
    container.error(f"{prefix}{msg}")


def _api_request(
    method: str,
    path: str,
    *,
    api_url: str,
    token: Optional[str] = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Send a request to the FastAPI backend and return parsed JSON."""
    headers = kwargs.pop("headers", {})
    if token:
        headers["Authorization"] = f"Bearer {token}"
    with httpx.Client(base_url=api_url.rstrip("/"), timeout=60.0) as client:
        resp = client.request(method, path, headers=headers, **kwargs)
    if resp.is_error:
        try:
            detail = resp.json().get("detail", resp.text)
        except Exception:
            detail = resp.text
        raise RuntimeError(f"HTTP {resp.status_code}: {detail}")
    return resp.json()


def _init_state() -> None:
    st.session_state.setdefault("api_url", DEFAULT_API_URL)
    st.session_state.setdefault("access_token", None)
    st.session_state.setdefault("current_user", None)
    st.session_state.setdefault("active_conversation_id", None)
    st.session_state.setdefault("selected_file", None)
    st.session_state.setdefault("download_links", {})


def _ctx() -> tuple[str, Optional[str], bool]:
    return (
        st.session_state.get("api_url", DEFAULT_API_URL),
        st.session_state.get("access_token"),
        bool(st.session_state.get("backend_ok", False)),
    )


def _check_backend() -> None:
    api_url, _, _ = _ctx()
    try:
        health = _api_request("GET", "/health", api_url=api_url)
        st.session_state["backend_ok"] = health.get("status") == "ok"
        st.session_state["backend_error"] = None
    except Exception as exc:
        st.session_state["backend_ok"] = False
        st.session_state["backend_error"] = str(exc)


def _render_step_payload(label: str, value: Any) -> None:
    """Render structured trace payloads as JSON and plain scalars/strings as text."""
    if value is None:
        return
    st.caption(label)
    if isinstance(value, (dict, list)):
        st.json(value)
    else:
        st.write(value)


def _extract_citations(msg: dict[str, Any]) -> list[dict[str, Any]]:
    """Collect unique retrieved PDF chunks from search_database tool calls/steps."""
    raw_results: list[dict[str, Any]] = []
    for tc in msg.get("tool_calls") or []:
        if tc.get("tool") == "search_database" and isinstance(tc.get("result"), list):
            raw_results.extend(item for item in tc["result"] if isinstance(item, dict))

    if not raw_results:
        for step in msg.get("steps") or []:
            if (
                step.get("role") == "tool"
                and step.get("name") == "search_database"
                and isinstance(step.get("output"), list)
            ):
                raw_results.extend(
                    item for item in step["output"] if isinstance(item, dict)
                )

    citations: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()
    for item in raw_results:
        file_name = str(item.get("file_name") or item.get("original_name") or "unknown")
        original_name = str(item.get("original_name") or file_name)
        page = str(item.get("page", "?"))
        text = str(item.get("text") or "").strip()
        if not text:
            continue
        key = (file_name, page, text)
        if key in seen:
            continue
        seen.add(key)
        citations.append(
            {
                "file_name": file_name,
                "original_name": original_name,
                "page": page,
                "text": text,
            }
        )
    return citations


def _render_citations(msg: dict[str, Any]) -> None:
    """Render an (i) citation popover below the answer showing source PDFs and chunks."""
    citations = _extract_citations(msg)
    if not citations:
        return

    unique_pdfs = list(dict.fromkeys(c["original_name"] for c in citations))
    label = (
        f"Sources ({len(citations)}) · {', '.join(unique_pdfs[:2])}"
        + ("…" if len(unique_pdfs) > 2 else "")
    )
    with st.popover(label, icon=":material/info:"):
        for idx, c in enumerate(citations, start=1):
            st.markdown(f"**[{idx}] {c['original_name']} — Page {c['page']}**")
            if c["file_name"] != c["original_name"]:
                st.caption(f"Stored file: `{c['file_name']}`")
            st.text(c["text"])
            if idx < len(citations):
                st.divider()


def _render_trace(msg: dict[str, Any]) -> None:
    """Render supervisor, worker-agent, and tool execution trace for one turn."""
    steps = msg.get("steps") or []
    agent_outputs = msg.get("agent_outputs") or []
    tool_calls = msg.get("tool_calls") or []
    if not (steps or agent_outputs or tool_calls):
        return

    with st.expander("Agent & Tool Trace"):
        if steps:
            for idx, step in enumerate(steps, start=1):
                role = step.get("role", "step").upper()
                name = step.get("name", "unknown")
                parent = step.get("agent")
                label = f"{idx}. [{role}] {name}"
                if parent and parent != name:
                    label += f" (by {parent})"
                st.markdown(f"**{label}**")
                _render_step_payload("Input", step.get("input"))
                _render_step_payload("Output", step.get("output"))
        else:
            for out in agent_outputs:
                st.write(out)
            if tool_calls:
                if isinstance(tool_calls, (dict, list)):
                    st.json(tool_calls)
                else:
                    st.write(tool_calls)


def _render_auth_page() -> None:
    """Render Login and Register tabs when unauthenticated."""
    api_url, _, backend_ok = _ctx()
    _, center, _ = st.columns([1, 2, 1])

    with center:
        st.title("Multi-Agent PDF Assistant")
        st.caption("Sign in or create an account to continue.")

        with st.expander("Backend Settings", expanded=not backend_ok):
            new_url = st.text_input("Backend API URL", value=api_url)
            if new_url != api_url:
                st.session_state["api_url"] = new_url
                st.rerun()
            if backend_ok:
                st.success("Backend: ok")
            else:
                st.error(f"Backend unreachable: {st.session_state.get('backend_error')}")

        login_tab, register_tab = st.tabs(["Login", "Register"])

        with login_tab:
            with st.form("login_form"):
                username = st.text_input("Username")
                password = st.text_input("Password", type="password")
                submitted = st.form_submit_button(
                    "Sign In",
                    type="primary",
                    use_container_width=True,
                )
                if submitted:
                    try:
                        auth = _api_request(
                            "POST",
                            "/auth/login",
                            api_url=api_url,
                            json={"username": username, "password": password},
                        )
                        _clear_session_auth()
                        st.session_state["access_token"] = auth["access_token"]
                        st.session_state["current_user"] = auth["user"]
                        st.rerun()
                    except Exception as exc:
                        st.error(str(exc))

        with register_tab:
            with st.form("register_form"):
                reg_username = st.text_input("Username", help="Minimum 3 characters")
                reg_org = st.text_input("Organization", value="default")
                reg_password = st.text_input(
                    "Password", type="password", help="Minimum 6 characters"
                )
                reg_confirm = st.text_input("Confirm Password", type="password")
                reg_submitted = st.form_submit_button(
                    "Create Account",
                    type="primary",
                    use_container_width=True,
                )
                if reg_submitted:
                    if reg_password != reg_confirm:
                        st.error("Passwords do not match.")
                    else:
                        try:
                            auth = _api_request(
                                "POST",
                                "/auth/register",
                                api_url=api_url,
                                json={
                                    "username": reg_username,
                                    "password": reg_password,
                                    "organization_name": reg_org,
                                },
                            )
                            _clear_session_auth()
                            st.session_state["access_token"] = auth["access_token"]
                            st.session_state["current_user"] = auth["user"]
                            st.rerun()
                        except Exception as exc:
                            st.error(str(exc))


def _render_conversations_sidebar() -> None:
    """Render ONLY conversation creation and conversation list in the left sidebar."""
    api_url, token, backend_ok = _ctx()
    st.sidebar.subheader("Conversations")

    if not backend_ok:
        st.sidebar.error("Backend unreachable.")
        return

    title_nonce = st.session_state.setdefault("conv_title_nonce", 0)
    new_title = st.sidebar.text_input(
        "New conversation",
        placeholder="Conversation title (optional)...",
        label_visibility="collapsed",
        key=f"new_conv_title_{title_nonce}",
    )
    if st.sidebar.button(
        "Add Conversation",
        icon=":material/add:",
        type="primary",
        use_container_width=True,
    ):
        try:
            payload = {"title": new_title.strip()} if new_title.strip() else None
            created = _api_request(
                "POST",
                "/conversations",
                api_url=api_url,
                token=token,
                json=payload,
            )
            st.session_state["active_conversation_id"] = created["id"]
            st.session_state["conv_title_nonce"] = title_nonce + 1
            st.rerun()
        except Exception as exc:
            _handle_api_error(exc, st.sidebar)

    st.sidebar.divider()

    try:
        conversations = _api_request(
            "GET", "/conversations", api_url=api_url, token=token
        ).get("conversations", [])
    except Exception as exc:
        _handle_api_error(exc, st.sidebar)
        return

    conv_ids = [c["id"] for c in conversations]
    active_conv = st.session_state.get("active_conversation_id")
    if conv_ids and active_conv not in conv_ids:
        active_conv = conv_ids[0]
        st.session_state["active_conversation_id"] = active_conv
    elif not conv_ids:
        active_conv = None
        st.session_state["active_conversation_id"] = None

    if not conversations:
        st.sidebar.info("No conversations yet.")
        return

    for conv in conversations:
        cid = conv["id"]
        is_active = cid == active_conv
        select_col, del_col = st.sidebar.columns([5, 1])
        if select_col.button(
            conv["title"],
            key=f"select_conv_{cid}",
            type="primary" if is_active else "secondary",
            use_container_width=True,
        ):
            st.session_state["active_conversation_id"] = cid
            st.rerun()
        if del_col.button(
            "",
            icon=":material/delete:",
            key=f"del_conv_{cid}",
            help="Delete conversation",
            use_container_width=True,
        ):
            try:
                _api_request(
                    "DELETE",
                    f"/conversations/{cid}",
                    api_url=api_url,
                    token=token,
                )
                if active_conv == cid:
                    st.session_state["active_conversation_id"] = None
                st.rerun()
            except Exception as exc:
                _handle_api_error(exc, st.sidebar)


def _render_account_popover(container: Any) -> None:
    """Compact account, backend settings, and logout popover in the page header."""
    api_url, _, backend_ok = _ctx()
    user = st.session_state.get("current_user") or {}
    label = user.get("username", "Account")

    with container.popover(label, icon=":material/account_circle:", use_container_width=True):
        if user:
            st.markdown(f"**{user.get('username')}** (`{user.get('role', 'user')}`)")
            st.caption(f"Org: {user.get('organization_name', '-')}")
        st.caption(
            "Backend: ok"
            if backend_ok
            else f"Offline: {st.session_state.get('backend_error')}"
        )

        new_url = st.text_input("Backend API URL", value=api_url)
        if new_url != api_url:
            st.session_state["api_url"] = new_url
            st.rerun()

        if st.button(
            "Logout",
            icon=":material/logout:",
            type="secondary",
            use_container_width=True,
        ):
            _clear_session_auth()
            st.rerun()


_HTML_ANCHOR_RE = re.compile(
    r"""<a\s+[^>]*href=(["'])(.*?)\1[^>]*>(.*?)</a>""",
    re.IGNORECASE | re.DOTALL,
)
_PRESIGNED_URL_RE = re.compile(
    r"https?://[^\n)>\"']+\?[^\s)>\"']*X-Amz-Signature=[^\s)>\"']+"
)


def _extract_tool_download_urls(msg: dict[str, Any]) -> dict[str, str]:
    """Map presigned base path -> exact unmangled presigned URL from tool_calls."""
    exact: dict[str, str] = {}
    for tc in msg.get("tool_calls") or []:
        res = tc.get("result")
        if isinstance(res, str):
            for match in _PRESIGNED_URL_RE.findall(res):
                exact[match.split("?", 1)[0]] = match
        elif isinstance(res, list):
            for item in res:
                if isinstance(item, dict) and isinstance(item.get("download_url"), str):
                    url = item["download_url"]
                    exact[url.split("?", 1)[0]] = url
    return exact


def _format_assistant_markdown(
    text: str, exact_urls: Optional[dict[str, str]] = None
) -> str:
    """Convert raw HTML anchors to Markdown links and repair any LLM-mangled presigned URLs."""
    formatted = _HTML_ANCHOR_RE.sub(
        lambda m: f"[{(m.group(3) or 'Download').strip()}]({m.group(2).strip()})",
        text,
    )
    if exact_urls:
        formatted = _PRESIGNED_URL_RE.sub(
            lambda m: exact_urls.get(
                m.group(0).split("?", 1)[0].replace(" ", "%20"), m.group(0)
            ),
            formatted,
        )
    return formatted


def _render_chat_messages(messages: list[dict[str, Any]]) -> None:
    for msg in messages:
        with st.chat_message("user"):
            st.write(msg["query"])
        with st.chat_message("assistant"):
            reply_text = (msg.get("response") or "").strip()
            if reply_text:
                exact_urls = _extract_tool_download_urls(msg)
                st.markdown(_format_assistant_markdown(msg["response"], exact_urls))
                for url in exact_urls.values():
                    fname = unquote(url.split("?", 1)[0].rsplit("/", 1)[-1])
                    st.link_button(f"Download {fname}", url)
                _render_citations(msg)
                _render_trace(msg)
            else:
                st.info("⏳ Agents are working...")


@st.fragment(run_every=1.5)
def _poll_chat_fragment(
    api_url: str,
    token: Optional[str],
    conversation_id: str,
) -> None:
    messages = st.session_state.pop("_initial_chat_messages", None)
    if messages is None:
        try:
            payload = _api_request(
                "GET",
                f"/conversations/{conversation_id}/messages",
                api_url=api_url,
                token=token,
            )
            messages = payload.get("messages", [])
        except Exception as exc:
            _handle_api_error(exc, st, "Failed to load messages: ")
            return

    _render_chat_messages(messages)
    still_pending = any(not (m.get("response") or "").strip() for m in messages)
    if not still_pending:
        st.rerun(scope="app")


def _render_chat_page() -> None:
    api_url, token, backend_ok = _ctx()
    title_col, scope_col, account_col = st.columns(
        [5, 3, 1.8], vertical_alignment="center"
    )
    title_col.title("Chat")
    _render_account_popover(account_col)

    if not backend_ok:
        st.warning("Backend API is unreachable. Open Account settings in the top-right.")
        return

    files: list[dict[str, Any]] = []
    try:
        files = _api_request(
            "GET",
            "/files",
            api_url=api_url,
            token=token,
            params={"embedded_only": "true"},
        ).get("files", [])
    except Exception as exc:
        _handle_api_error(exc, st, "Failed to load PDFs: ")

    ready_files = [f for f in files if f.get("status", "ready") == "ready"]
    pending_count = sum(
        1 for f in files if f.get("status", "ready") in ("pending", "processing")
    )
    file_options = [None] + [f["file_name"] for f in ready_files]
    current_file = st.session_state.get("selected_file")
    if current_file not in file_options:
        current_file = None
        st.session_state["selected_file"] = None

    file_labels = {
        f["file_name"]: f"{f['original_name']} ({f['file_name']})" for f in ready_files
    }
    selected_file = scope_col.selectbox(
        "Target PDF",
        options=file_options,
        index=file_options.index(current_file),
        label_visibility="collapsed",
        format_func=lambda fn: (
            "All uploaded PDFs" if fn is None else file_labels.get(fn, fn)
        ),
    )
    st.session_state["selected_file"] = selected_file

    active_conv_id = st.session_state.get("active_conversation_id")
    scope_label = selected_file or "All uploaded PDFs"
    conv_label = active_conv_id or "New conversation (created on first message)"
    st.caption(f"Conversation: `{conv_label}` | PDF scope: `{scope_label}`")
    if pending_count:
        st.info(
            f"{pending_count} PDF(s) are still processing in the background and will appear in Target PDF once ready."
        )

    messages: list[dict[str, Any]] = []
    if active_conv_id:
        try:
            payload = _api_request(
                "GET",
                f"/conversations/{active_conv_id}/messages",
                api_url=api_url,
                token=token,
            )
            messages = payload.get("messages", [])
        except Exception as exc:
            _handle_api_error(exc, st, "Failed to load messages: ")

    has_pending = bool(
        active_conv_id
        and any(not (m.get("response") or "").strip() for m in messages)
    )
    if has_pending and active_conv_id:
        st.session_state["_initial_chat_messages"] = messages
        _poll_chat_fragment(api_url, token, active_conv_id)
    else:
        _render_chat_messages(messages)

    prompt = st.chat_input("Ask a question about your PDFs or request an edit...")
    if prompt:
        form_data: dict[str, str] = {"query": prompt, "background": "true"}
        if active_conv_id:
            form_data["conversation_id"] = active_conv_id
        if selected_file:
            form_data["file_name"] = selected_file
        try:
            reply = _api_request(
                "POST",
                "/chat",
                api_url=api_url,
                token=token,
                data=form_data,
            )
            st.session_state["active_conversation_id"] = reply["conversation_id"]
            st.rerun()
        except Exception as exc:
            _handle_api_error(exc, st, "Chat failed: ")


def _format_file_status(file_row: dict[str, Any]) -> str:
    status = file_row.get("status", "ready")
    if status == "pending":
        return "⏳ Queued"
    if status == "processing":
        return "⚙️ Processing..."
    if status == "failed":
        return "❌ Failed"
    chunks = file_row.get("chunks_stored") or 0
    return f"✅ Ready ({chunks} chunks)" if chunks else "✅ Ready"


def _render_files_table(
    files: list[dict[str, Any]],
    api_url: str,
    token: Optional[str],
) -> None:
    if not files:
        st.info("No PDFs uploaded yet.")
        return

    download_links = st.session_state.setdefault("download_links", {})
    c_name, c_stored, c_status, c_conv, c_time, c_actions = st.columns(
        [2.0, 2.2, 1.5, 1.1, 1.6, 2.7]
    )
    c_name.markdown("**Original Name**")
    c_stored.markdown("**Stored File Name**")
    c_status.markdown("**Status**")
    c_conv.markdown("**Conversation**")
    c_time.markdown("**Uploaded At**")
    c_actions.markdown("**Actions**")
    st.divider()

    for f in files:
        fname = f["file_name"]
        conv_id = f.get("conversation_id")
        status = f.get("status", "ready")
        col1, col2, col_status, col3, col4, col5 = st.columns(
            [2.0, 2.2, 1.5, 1.1, 1.6, 2.7]
        )
        col1.write(f["original_name"])
        col2.code(fname, language=None)
        col_status.write(_format_file_status(f))
        if status == "failed" and f.get("error_message"):
            col_status.caption(f["error_message"])
        col3.write(conv_id[:8] if conv_id else "Global")
        col4.write(str(f.get("uploaded_at", ""))[:19].replace("T", " "))

        with col5:
            b1, b2, b3 = st.columns(3)
            if b1.button("Download", key=f"dl_{fname}", use_container_width=True):
                try:
                    dl = _api_request(
                        "GET",
                        f"/files/{fname}/download",
                        api_url=api_url,
                        token=token,
                    )
                    download_links[fname] = dl["download_url"]
                except Exception as exc:
                    _handle_api_error(exc, st)

            if b2.button(
                "Chat",
                key=f"chat_{fname}",
                disabled=status != "ready",
                use_container_width=True,
            ):
                st.session_state["selected_file"] = fname
                st.switch_page(st.session_state["_chat_page"])

            if b3.button("Delete", key=f"del_{fname}", use_container_width=True):
                try:
                    _api_request(
                        "DELETE",
                        f"/files/{fname}",
                        api_url=api_url,
                        token=token,
                    )
                    download_links.pop(fname, None)
                    if st.session_state.get("selected_file") == fname:
                        st.session_state["selected_file"] = None
                    st.rerun()
                except Exception as exc:
                    _handle_api_error(exc, st)

            if fname in download_links:
                st.link_button(
                    "Open PDF",
                    download_links[fname],
                    use_container_width=True,
                )


@st.fragment(run_every=2)
def _poll_files_fragment(api_url: str, token: Optional[str]) -> None:
    files = st.session_state.pop("_initial_files", None)
    if files is None:
        try:
            files = _api_request("GET", "/files", api_url=api_url, token=token).get(
                "files", []
            )
        except Exception as exc:
            _handle_api_error(exc, st, "Failed to load files: ")
            return

    _render_files_table(files, api_url, token)
    still_active = any(
        f.get("status", "ready") in ("pending", "processing") for f in files
    )
    if not still_active:
        st.rerun(scope="app")


def _render_files_page() -> None:
    api_url, token, backend_ok = _ctx()
    title_col, account_col = st.columns([8, 1.8], vertical_alignment="center")
    title_col.title("Files & Upload")
    _render_account_popover(account_col)

    if not backend_ok:
        st.warning("Backend API is unreachable. Open Account settings in the top-right.")
        return

    st.subheader("Upload PDF")
    uploader_nonce = st.session_state.setdefault("uploader_nonce", 0)
    uploaded_pdf = st.file_uploader(
        "Select a PDF document (max 10 MB)",
        type=["pdf"],
        key=f"pdf_uploader_{uploader_nonce}",
    )

    active_conv_id = st.session_state.get("active_conversation_id")
    attach_conv = False
    if active_conv_id:
        attach_conv = st.checkbox(
            f"Tag upload to active conversation ({active_conv_id[:8]})",
            value=True,
        )

    if st.button(
        "Upload to Knowledge Base",
        type="primary",
        disabled=uploaded_pdf is None,
    ):
        assert uploaded_pdf is not None
        try:
            data = (
                {"conversation_id": active_conv_id}
                if attach_conv and active_conv_id
                else None
            )
            res = _api_request(
                "POST",
                "/files/upload",
                api_url=api_url,
                token=token,
                data=data,
                files={
                    "file": (
                        uploaded_pdf.name,
                        uploaded_pdf.getvalue(),
                        "application/pdf",
                    )
                },
            )
            st.session_state["uploader_nonce"] = uploader_nonce + 1
            status = res.get("status", "pending")
            if status == "ready":
                st.session_state["upload_notice"] = (
                    f"Uploaded {res['original_name']} as `{res['file_name']}` "
                    f"({res.get('chunks_stored', 0)} chunks indexed)."
                )
            else:
                st.session_state["upload_notice"] = (
                    f"Queued {res['original_name']} as `{res['file_name']}` for background processing."
                )
            st.rerun()
        except Exception as exc:
            _handle_api_error(exc, st)

    if notice := st.session_state.pop("upload_notice", None):
        st.success(notice)

    st.divider()
    header_col, btn_col = st.columns([4, 1])
    header_col.subheader("Uploaded Files")
    if btn_col.button("Refresh", use_container_width=True):
        st.rerun()

    try:
        files = _api_request("GET", "/files", api_url=api_url, token=token).get(
            "files", []
        )
    except Exception as exc:
        _handle_api_error(exc, st, "Failed to load files: ")
        return

    has_active = any(
        f.get("status", "ready") in ("pending", "processing") for f in files
    )
    if has_active:
        st.session_state["_initial_files"] = files
        _poll_files_fragment(api_url, token)
    else:
        _render_files_table(files, api_url, token)


def main() -> None:
    st.set_page_config(page_title="Multi-Agent PDF Assistant", layout="wide")
    _init_state()
    _check_backend()

    if not st.session_state.get("access_token"):
        _render_auth_page()
        return

    chat_page = st.Page(
        _render_chat_page,
        title="Chat",
        icon=":material/chat:",
        url_path="chat",
        default=True,
    )
    files_page = st.Page(
        _render_files_page,
        title="Files & Upload",
        icon=":material/folder_open:",
        url_path="files",
    )
    st.session_state["_chat_page"] = chat_page

    pg = st.navigation([chat_page, files_page], position="top")
    _render_conversations_sidebar()
    pg.run()


if __name__ == "__main__":
    main()

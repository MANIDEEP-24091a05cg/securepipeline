"""ShieldAI Streamlit frontend communicating strictly with the local FastAPI backend."""

from __future__ import annotations

import base64
import html
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import httpx
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.categories import CATEGORIES, get_category_key, get_category_spec

BACKEND_URL = os.getenv("SHIELDAI_BACKEND_URL", "http://127.0.0.1:8000").rstrip("/")
BACKEND_START_CMD = "python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000"
TOKEN_PILL_RE = re.compile(r"\[\[([A-Za-z][A-Za-z0-9_]*?)_(\d+)\]\]")

EXAMPLE_PROMPTS: list[dict[str, str]] = [
    {
        "label": "Invoice GST calculation",
        "mode": "finance",
        "prompt": (
            "Calculate 18% GST and the final payable total for Vikram Rao "
            "(PAN: ABCDE1234F, GSTIN: 27ABCDE1234F1Z5) on invoice amount ₹1,25,000.50."
        ),
    },
    {
        "label": "Legal notice summary",
        "mode": "legal",
        "prompt": (
            "Summarize key deadlines and obligations in this notice issued on 15/03/2026 to "
            "Vikram Rao (DOB: 14/07/1988) under Section 138 of the Negotiable Instruments Act, 1881 "
            "citing (2019) 5 SCC 123. Reply required by 30/03/2026."
        ),
    },
    {
        "label": "Code debugging check",
        "mode": "code",
        "prompt": (
            "Find any security or logic bugs in this Python snippet:\n\n"
            "```python\n"
            'openai_key = "sk-proj-fakeDemoKey9876543210"\n'
            'db_dsn = "postgres://fakeuser:FakePass99@db-prod.corp.internal:5432/billing"\n'
            "def calculatePremium(amount, rate):\n"
            "    return amount + amount * rate / 100\n"
            "```"
        ),
    },
]


def render_cloud_html(text: str) -> str:
    """HTML-escape plain text and render [[TYPE_N]] tokens as category-coloured pills."""
    parts: list[str] = ['<div style="line-height:1.65;word-wrap:break-word;">']
    cursor = 0
    for match in TOKEN_PILL_RE.finditer(text):
        before = text[cursor : match.start()]
        if before:
            parts.append(html.escape(before, quote=True).replace("\n", "<br>"))

        token = match.group(0)
        entity_type = match.group(1)
        spec = get_category_spec(entity_type)
        parts.append(
            f'<span title="Category: {html.escape(spec.label, quote=True)}" '
            f'style="background:{spec.color};color:{spec.text_color};'
            "padding:2px 8px;border-radius:999px;font-family:monospace;"
            'font-size:0.84em;font-weight:700;display:inline-block;margin:1px 2px;">'
            f"{html.escape(token, quote=True)}</span>"
        )
        cursor = match.end()

    tail = text[cursor:]
    if tail:
        parts.append(html.escape(tail, quote=True).replace("\n", "<br>"))
    parts.append("</div>")
    return "".join(parts)


def _backend_unreachable_message() -> str:
    return (
        f"Cannot reach the ShieldAI backend at `{BACKEND_URL}`. "
        f"Start it in a PowerShell terminal with:\n\n`{BACKEND_START_CMD}`"
    )


def _create_session() -> str | None:
    try:
        resp = httpx.post(f"{BACKEND_URL}/session", timeout=15.0)
        resp.raise_for_status()
        return str(resp.json()["session_id"])
    except httpx.RequestError:
        st.error(_backend_unreachable_message())
        return None
    except httpx.HTTPStatusError as exc:
        detail = _extract_error_detail(exc.response)
        st.error(f"Could not start a session: {detail}")
        return None


def _delete_session(session_id: str) -> None:
    try:
        httpx.delete(f"{BACKEND_URL}/session/{session_id}", timeout=15.0)
    except httpx.RequestError:
        pass


def _fetch_category_counts(session_id: str) -> dict[str, int]:
    counts: dict[str, int] = {spec.key: 0 for spec in CATEGORIES.values()}
    try:
        resp = httpx.get(f"{BACKEND_URL}/session/{session_id}/audit", timeout=10.0)
        if resp.status_code != 200:
            return counts
        records = resp.json().get("records", [])
    except httpx.RequestError:
        return counts

    seen_tokens: set[str] = set()
    for rec in records:
        for token in rec.get("tokens", []):
            if token in seen_tokens:
                continue
            seen_tokens.add(token)
            match = TOKEN_PILL_RE.match(token)
            etype = match.group(1) if match else "OTHER"
            cat_key = get_category_key(etype)
            counts[cat_key] = counts.get(cat_key, 0) + 1
    return counts


def _extract_error_detail(response: httpx.Response) -> str:
    try:
        data = response.json()
        if isinstance(data, dict) and "detail" in data:
            return str(data["detail"])
    except Exception:
        pass
    return f"HTTP {response.status_code}"


def _send_chat(
    session_id: str,
    prompt: str,
    mode: str,
    sensitivity: str,
    use_gliner: bool,
    deny_terms: list[str],
) -> dict[str, Any] | None:
    payload = {
        "session_id": session_id,
        "message": prompt,
        "mode": mode,
        "sensitivity": sensitivity,
        "use_gliner": use_gliner,
        "deny_terms": deny_terms,
    }
    try:
        resp = httpx.post(f"{BACKEND_URL}/chat", json=payload, timeout=60.0)
        resp.raise_for_status()
        return resp.json()
    except httpx.TimeoutException:
        st.error("The cloud model took too long")
        return None
    except httpx.RequestError:
        st.error(_backend_unreachable_message())
        return None
    except httpx.HTTPStatusError as exc:
        st.error(f"Backend error: {_extract_error_detail(exc.response)}")
        return None


def _handle_upload(
    session_id: str,
    uploaded_file: Any,
    mode: str,
    sensitivity: str,
    use_gliner: bool = False,
    deny_terms: list[str] | None = None,
) -> None:
    files = {
        "file": (
            uploaded_file.name,
            uploaded_file.getvalue(),
            uploaded_file.type or "application/octet-stream",
        )
    }
    data = {
        "session_id": session_id,
        "mode": mode,
        "sensitivity": sensitivity,
        "use_gliner": str(use_gliner).lower(),
        "deny_terms": json.dumps(deny_terms or []),
    }
    try:
        resp = httpx.post(f"{BACKEND_URL}/upload", data=data, files=files, timeout=60.0)
        resp.raise_for_status()
        result = resp.json()
        uploads = st.session_state.setdefault("uploads", [])
        uploads.append(
            {
                "filename": result.get("filename", uploaded_file.name),
                "file_type": result.get("file_type", ""),
                "entity_count": len(result.get("entities", [])),
                "page_count": int(result.get("page_count", 1)),
                "extracted_chars": int(result.get("extracted_chars", 0)),
                "sanitized_preview": result.get("sanitized_preview", ""),
                "sanitized_text": result.get("sanitized_text")
                or result.get("sanitized_preview", ""),
                "masked_image_base64": result.get("masked_image_base64"),
            }
        )
        masked_b64 = result.get("masked_image_base64")
        if masked_b64:
            uploaded_images = st.session_state.setdefault("uploaded_images", [])
            uploaded_images.append(
                {
                    "filename": result.get("filename", uploaded_file.name),
                    "original_bytes": uploaded_file.getvalue(),
                    "masked_bytes": base64.b64decode(masked_b64),
                }
            )
    except httpx.TimeoutException:
        st.sidebar.error("The cloud model took too long")
    except httpx.RequestError:
        st.sidebar.error(_backend_unreachable_message())
    except httpx.HTTPStatusError as exc:
        st.sidebar.error(f"Upload failed: {_extract_error_detail(exc.response)}")


def _render_calculations(calculations: list[dict[str, str]]) -> None:
    if not calculations:
        return
    with st.container(border=True):
        st.markdown("**Computed locally**")
        for calc in calculations:
            expr = calc.get("expression_with_tokens", "")
            res = calc.get("result", "")
            st.markdown(f"- `{expr}` → **{res}**")


def _select_example(mode_value: str, prompt_text: str) -> None:
    """Callback executed before widgets instantiate so domain_mode can be updated safely."""
    st.session_state["domain_mode"] = mode_value
    st.session_state["pending_prompt"] = prompt_text


def _init_state() -> None:
    if "messages" not in st.session_state:
        st.session_state["messages"] = []
    if "uploads" not in st.session_state:
        st.session_state["uploads"] = []
    if "uploaded_images" not in st.session_state:
        st.session_state["uploaded_images"] = []
    if "session_id" not in st.session_state or not st.session_state["session_id"]:
        st.session_state["session_id"] = _create_session()
    if "last_upload_key" not in st.session_state:
        st.session_state["last_upload_key"] = None
    if "domain_mode" not in st.session_state:
        st.session_state["domain_mode"] = "general"


def main() -> None:
    """Render the ShieldAI Streamlit chat application."""
    st.set_page_config(page_title="ShieldAI", page_icon="🛡️", layout="wide")

    st.markdown(
        """
        <style>
        .shield-header {
            padding: 0.25rem 0 0.75rem 0;
            border-bottom: 1px solid rgba(16, 185, 129, 0.28);
            margin-bottom: 1rem;
        }
        .shield-title {
            font-size: 2rem;
            font-weight: 800;
            color: #E2E8F0;
            margin: 0;
        }
        .shield-tagline {
            color: #10B981;
            font-size: 0.98rem;
            margin-top: 0.2rem;
        }
        .input-hint {
            color: #94A3B8;
            font-size: 0.85rem;
            margin-top: 0.3rem;
        }
        </style>
        <div class="shield-header">
            <div class="shield-title">🛡️ ShieldAI</div>
            <div class="shield-tagline">Use cloud AI on sensitive data. The cloud never sees the real values.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    _init_state()

    with st.sidebar:
        st.header("Privacy Controls")
        mode = st.selectbox(
            "Domain mode",
            options=["general", "finance", "legal", "medical", "code"],
            key="domain_mode",
        )
        sensitivity_label = st.select_slider(
            "Sensitivity",
            options=["Low", "Medium", "High"],
            value="Medium",
        )
        sensitivity = sensitivity_label.lower()
        use_gliner = st.toggle("GLiNER second-pass NER", value=False)
        deny_raw = st.text_area(
            "Always mask these terms",
            placeholder="One term per line (e.g. Project Apollo)",
            height=100,
        )
        deny_terms = [line.strip() for line in deny_raw.splitlines() if line.strip()]
        if deny_terms:
            pills_html = " ".join(
                f'<span style="background:#1E293B;border:1px solid #A78BFA;color:#E2E8F0;'
                f'padding:2px 8px;border-radius:999px;font-size:0.78em;display:inline-block;'
                f'margin:2px 2px 6px 0;">{html.escape(term, quote=True)}</span>'
                for term in deny_terms
            )
            st.markdown(pills_html, unsafe_allow_html=True)

        uploaded = st.file_uploader("Upload document or image", key="sidebar_uploader")
        if uploaded is not None and st.session_state["session_id"]:
            file_key = f"{st.session_state['session_id']}:{uploaded.name}:{uploaded.size}"
            if st.session_state["last_upload_key"] != file_key:
                st.session_state["last_upload_key"] = file_key
                _handle_upload(
                    st.session_state["session_id"],
                    uploaded,
                    mode,
                    sensitivity,
                    use_gliner=use_gliner,
                    deny_terms=deny_terms,
                )

        if st.session_state["uploads"]:
            for up in st.session_state["uploads"]:
                pages = up.get("page_count", 1)
                chars = up.get("extracted_chars", 0)
                page_word = "page" if pages == 1 else "pages"
                st.caption(
                    f"📄 **{up['filename']}** — {up['entity_count']} protected entities · "
                    f"{pages:,} {page_word}, {chars:,} characters extracted"
                )
                with st.expander(f"Sanitized preview ({up['filename']})"):
                    st.code(up["sanitized_preview"] or "(empty)", language=None)
                with st.expander(f"View full sanitized text ({up['filename']})"):
                    st.code(up.get("sanitized_text") or up["sanitized_preview"] or "(empty)", language=None)

        st.divider()
        st.subheader("Protected Entities (Session)")
        if st.session_state["session_id"]:
            counts = _fetch_category_counts(st.session_state["session_id"])
            for spec in CATEGORIES.values():
                count = counts.get(spec.key, 0)
                if spec.key == "other" and count == 0:
                    continue
                st.markdown(
                    f'<span style="display:inline-block;width:10px;height:10px;border-radius:50%;'
                    f'background:{spec.color};margin-right:8px;"></span>'
                    f"<strong>{html.escape(spec.label)}</strong>: {count}",
                    unsafe_allow_html=True,
                )

        st.divider()
        if st.button("New session", use_container_width=True, type="primary"):
            old_sid = st.session_state.get("session_id")
            if old_sid:
                _delete_session(old_sid)
            st.session_state["messages"] = []
            st.session_state["uploads"] = []
            st.session_state["uploaded_images"] = []
            st.session_state["last_upload_key"] = None
            st.session_state.pop("pending_prompt", None)
            st.session_state["session_id"] = _create_session()
            st.rerun()

    wiretap_view = st.toggle("Wiretap view", value=False)

    if st.session_state["uploaded_images"]:
        st.markdown("#### Uploaded Image Inspection")
        for img_item in st.session_state["uploaded_images"]:
            col_orig, col_mask = st.columns(2)
            with col_orig:
                st.image(img_item["original_bytes"], caption="Your image", use_container_width=True)
            with col_mask:
                st.image(
                    img_item["masked_bytes"],
                    caption="What the cloud sees",
                    use_container_width=True,
                )
        st.divider()

    pending_prompt: str | None = st.session_state.pop("pending_prompt", None)
    if not st.session_state["messages"]:
        st.markdown("#### Try an example")
        cols = st.columns(3)
        for col, example in zip(cols, EXAMPLE_PROMPTS):
            with col:
                st.button(
                    example["label"],
                    key=f"example_btn_{example['mode']}",
                    use_container_width=True,
                    on_click=_select_example,
                    args=(example["mode"], example["prompt"]),
                )

    for item in st.session_state["messages"]:
        if wiretap_view:
            col_user, col_cloud = st.columns(2)
            with col_user:
                st.markdown("#### 👤 Your view")
                with st.chat_message("user"):
                    st.write(item["user_prompt"])
                with st.chat_message("assistant"):
                    st.write(item["answer"])
                    _render_calculations(item.get("calculations", []))
                    if item.get("notice"):
                        st.info(item["notice"])
            with col_cloud:
                st.markdown("#### ☁️ What the cloud saw")
                with st.chat_message("user"):
                    st.markdown(render_cloud_html(item["sanitized_prompt"]), unsafe_allow_html=True)
                with st.chat_message("assistant"):
                    st.markdown(render_cloud_html(item["raw_llm_response"]), unsafe_allow_html=True)
                    st.caption(f"Provider: {item['provider']} · Latency: {item['latency_ms']} ms")
            st.divider()
        else:
            with st.chat_message("user"):
                st.write(item["user_prompt"])
            with st.chat_message("assistant"):
                st.write(item["answer"])
                _render_calculations(item.get("calculations", []))
                if item.get("notice"):
                    st.info(item["notice"])
                st.caption(f"Provider: {item['provider']} · Latency: {item['latency_ms']} ms")

    user_input = st.chat_input("Ask anything about sensitive documents, invoices, notices, or code...")
    st.markdown(
        '<div class="input-hint">Tip: wrap anything in {{ }} to force-mask it.</div>',
        unsafe_allow_html=True,
    )

    prompt_to_send = pending_prompt or user_input
    if prompt_to_send:
        if not st.session_state["session_id"]:
            st.session_state["session_id"] = _create_session()
        sid = st.session_state["session_id"]
        if sid:
            with st.spinner("Sanitizing and asking the cloud model..."):
                result = _send_chat(
                    session_id=sid,
                    prompt=prompt_to_send,
                    mode=mode,
                    sensitivity=sensitivity,
                    use_gliner=use_gliner,
                    deny_terms=deny_terms,
                )
            if result is not None:
                st.session_state["messages"].append(
                    {
                        "user_prompt": prompt_to_send,
                        "answer": result["answer"],
                        "sanitized_prompt": result["sanitized_prompt"],
                        "raw_llm_response": result["raw_llm_response"],
                        "entities": result.get("entities", []),
                        "provider": result.get("provider", "unknown"),
                        "latency_ms": result.get("latency_ms", 0),
                        "calculations": result.get("calculations", []),
                        "notice": result.get("notice"),
                    }
                )
                st.rerun()


if __name__ == "__main__":
    main()

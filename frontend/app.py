"""ShieldAI Streamlit frontend communicating strictly with the local FastAPI backend."""

from __future__ import annotations

import base64
import html
import io
import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import httpx
import streamlit as st
from PIL import Image, ImageDraw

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
    debug: bool = False,
) -> dict[str, Any] | None:
    payload = {
        "session_id": session_id,
        "message": prompt,
        "mode": mode,
        "sensitivity": sensitivity,
        "use_gliner": use_gliner,
        "deny_terms": deny_terms,
        "debug": debug,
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
    debug: bool = False,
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
        "debug": str(debug).lower(),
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
                "detection_details": result.get("detection_details", []),
                "image_debug": result.get("image_debug"),
            }
        )
        masked_b64 = result.get("masked_image_base64")
        if masked_b64:
            uploaded_images = st.session_state.setdefault("uploaded_images", [])
            uploaded_images.append(
                {
                    "upload_id": result.get("upload_id", ""),
                    "filename": result.get("filename", uploaded_file.name),
                    "original_bytes": uploaded_file.getvalue(),
                    "masked_bytes": base64.b64decode(masked_b64),
                    "status": "pending",
                    "manual_region_count": 0,
                    "clear_nonce": 0,
                    "clear_version": "",
                    "entities": result.get("entities", []),
                }
            )
    except httpx.TimeoutException:
        st.sidebar.error("The cloud model took too long")
    except httpx.RequestError:
        st.sidebar.error(_backend_unreachable_message())
    except httpx.HTTPStatusError as exc:
        st.sidebar.error(f"Upload failed: {_extract_error_detail(exc.response)}")


_CANVAS_ORIGIN_OFFSET = {"left": 0.0, "top": 0.0, "center": 0.5, "right": 1.0, "bottom": 1.0}


def extract_canvas_regions(
    json_data: dict[str, Any] | None,
    scale_x: float,
    scale_y: float,
    background_fit: dict[str, float] | None = None,
) -> list[dict[str, int]]:
    """Convert Fabric.js rect objects from streamlit-drawable-canvas into image pixel boxes."""
    if not json_data:
        return []
    objects = json_data.get("objects")
    if not isinstance(objects, list):
        return []

    eff_sx = scale_x
    eff_sy = scale_y
    offset_x = 0.0
    offset_y = 0.0
    if background_fit:
        fit_sx = float(background_fit.get("scale_x", 0.0) or 0.0)
        fit_sy = float(background_fit.get("scale_y", 0.0) or 0.0)
        if fit_sx > 0 and fit_sy > 0:
            eff_sx = fit_sx
            eff_sy = fit_sy
            offset_x = float(background_fit.get("offset_x", 0.0) or 0.0)
            offset_y = float(background_fit.get("offset_y", 0.0) or 0.0)

    if eff_sx <= 0 or eff_sy <= 0:
        return []

    regions: list[dict[str, int]] = []
    for obj in objects:
        if not isinstance(obj, dict):
            continue
        obj_type = str(obj.get("type", "")).strip().lower()
        if obj_type not in {"rect", "labeledrect"}:
            continue
        sx = float(obj.get("scaleX", 1.0) or 1.0)
        sy = float(obj.get("scaleY", 1.0) or 1.0)
        raw_w = abs(float(obj.get("width", 0.0) or 0.0) * sx)
        raw_h = abs(float(obj.get("height", 0.0) or 0.0) * sy)
        if raw_w <= 1.0 or raw_h <= 1.0:
            continue
        origin_x = _CANVAS_ORIGIN_OFFSET.get(str(obj.get("originX", "left")), 0.0)
        origin_y = _CANVAS_ORIGIN_OFFSET.get(str(obj.get("originY", "top")), 0.0)
        left = float(obj.get("left", 0.0) or 0.0) - origin_x * raw_w - offset_x
        top = float(obj.get("top", 0.0) or 0.0) - origin_y * raw_h - offset_y
        regions.append(
            {
                "x": max(0, int(round(left / eff_sx))),
                "y": max(0, int(round(top / eff_sy))),
                "width": max(1, int(round(raw_w / eff_sx))),
                "height": max(1, int(round(raw_h / eff_sy))),
            }
        )
    return regions


def draw_preview_rectangle(
    image_bytes: bytes,
    x: int,
    y: int,
    width: int,
    height: int,
) -> bytes:
    """Overlay a temporary highlight rectangle on masked image bytes for pixel-input preview."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        preview = img.convert("RGB")
    img_w, img_h = preview.size
    x1 = max(0, min(img_w - 1, int(x)))
    y1 = max(0, min(img_h - 1, int(y)))
    x2 = max(0, min(img_w - 1, int(x + max(1, width))))
    y2 = max(0, min(img_h - 1, int(y + max(1, height))))
    if x2 > x1 and y2 > y1:
        draw = ImageDraw.Draw(preview)
        draw.rectangle((x1, y1, x2, y2), outline=(6, 182, 212), width=3)
    buf = io.BytesIO()
    preview.save(buf, format="PNG")
    return buf.getvalue()


def _apply_image_regions(
    session_id: str,
    upload_id: str,
    regions: list[dict[str, int]],
) -> dict[str, Any] | None:
    try:
        resp = httpx.post(
            f"{BACKEND_URL}/upload/{upload_id}/regions",
            json={"session_id": session_id, "regions": regions},
            timeout=30.0,
        )
        resp.raise_for_status()
        return resp.json()
    except httpx.TimeoutException:
        st.error("The cloud model took too long")
        return None
    except httpx.RequestError:
        st.error(_backend_unreachable_message())
        return None
    except httpx.HTTPStatusError as exc:
        st.error(f"Could not apply manual regions: {_extract_error_detail(exc.response)}")
        return None


def _approve_image_upload(session_id: str, upload_id: str) -> dict[str, Any] | None:
    try:
        resp = httpx.post(
            f"{BACKEND_URL}/upload/{upload_id}/approve",
            json={"session_id": session_id},
            timeout=15.0,
        )
        resp.raise_for_status()
        return resp.json()
    except httpx.TimeoutException:
        st.error("The cloud model took too long")
        return None
    except httpx.RequestError:
        st.error(_backend_unreachable_message())
        return None
    except httpx.HTTPStatusError as exc:
        st.error(f"Could not approve image: {_extract_error_detail(exc.response)}")
        return None


def _reject_image_upload(session_id: str, upload_id: str) -> dict[str, Any] | None:
    try:
        resp = httpx.post(
            f"{BACKEND_URL}/upload/{upload_id}/reject",
            json={"session_id": session_id},
            timeout=15.0,
        )
        resp.raise_for_status()
        return resp.json()
    except httpx.TimeoutException:
        st.error("The cloud model took too long")
        return None
    except httpx.RequestError:
        st.error(_backend_unreachable_message())
        return None
    except httpx.HTTPStatusError as exc:
        st.error(f"Could not reject image: {_extract_error_detail(exc.response)}")
        return None


def _render_rect_canvas(
    image_bytes: bytes,
    upload_id: str,
    clear_version: str = "",
) -> tuple[list[dict[str, int]], tuple[int, int]]:
    """Render an interactive rectangle canvas via streamlit-drawable-canvas and return scaled regions."""
    with Image.open(io.BytesIO(image_bytes)) as img:
        rgb_img = img.convert("RGB")
    img_w, img_h = rgb_img.size

    try:
        from streamlit_drawable_canvas import st_canvas
    except Exception as exc:
        st.warning(f"Interactive canvas unavailable: {exc}")
        return [], (img_w, img_h)

    canvas_w = min(max(1, img_w), 640)
    scale = canvas_w / max(1, img_w)
    canvas_h = max(1, round(img_h * scale))
    initial_drawing = (
        {"objects": [], "version": clear_version} if clear_version else None
    )

    canvas_result = st_canvas(
        fill_color="rgba(6, 182, 212, 0.22)",
        stroke_width=2,
        stroke_color="#06B6D4",
        background_image=rgb_img,
        update_streamlit=True,
        width=canvas_w,
        height=canvas_h,
        drawing_mode="rect",
        initial_drawing=initial_drawing,
        background_image_fit="stretch",
        key=f"canvas_{upload_id}",
    )
    json_data = canvas_result.json_data if canvas_result is not None else None
    bg_fit = getattr(canvas_result, "background_fit", None) if canvas_result is not None else None
    regions = extract_canvas_regions(json_data, scale, scale, background_fit=bg_fit)
    st.caption(f"Regions drawn: {len(regions)}")
    return regions, (img_w, img_h)


def _render_calculations(calculations: list[dict[str, str]]) -> None:
    if not calculations:
        return
    with st.container(border=True):
        st.markdown("**Computed locally**")
        for calc in calculations:
            expr = calc.get("expression_with_tokens", "")
            res = calc.get("result", "")
            st.markdown(f"- `{expr}` → **{res}**")


def _render_detection_details(details: list[dict[str, Any]], label: str = "Detection details") -> None:
    """Render candidate span diagnostics (token and type only, never raw values)."""
    if not details:
        return
    rows = [
        {
            "entity_type": d.get("entity_type", ""),
            "recognizer": d.get("recognizer_name", ""),
            "score": d.get("score", 0.0),
            "status": "kept" if d.get("kept") else "dropped",
            "drop_reason": d.get("drop_reason") or "",
            "token": d.get("token") or "",
        }
        for d in details
    ]
    with st.expander(label):
        st.dataframe(rows, use_container_width=True, hide_index=True)


def send_message(
    prompt_text: str,
    mode: str,
    sensitivity: str,
    use_gliner: bool,
    deny_terms: list[str],
    debug: bool = False,
) -> bool:
    """Single entry point to send any user/example prompt to /chat and record the exchange."""
    if not prompt_text or not prompt_text.strip():
        return False

    if not st.session_state.get("session_id"):
        st.session_state["session_id"] = _create_session()
    sid = st.session_state.get("session_id")
    if not sid:
        return False

    with st.spinner("Sanitizing and asking the cloud model..."):
        result = _send_chat(
            session_id=sid,
            prompt=prompt_text,
            mode=mode,
            sensitivity=sensitivity,
            use_gliner=use_gliner,
            deny_terms=deny_terms,
            debug=debug,
        )
    if result is None:
        return False

    st.session_state["messages"].append(
        {
            "user_text": prompt_text,
            "sanitized_prompt": result["sanitized_prompt"],
            "answer": result["answer"],
            "raw_llm_response": result["raw_llm_response"],
            "entities": result.get("entities", []),
            "calculations": result.get("calculations", []),
            "notice": result.get("notice"),
            "detection_details": result.get("detection_details", []),
            "provider": result.get("provider", "unknown"),
            "latency_ms": result.get("latency_ms", 0),
        }
    )
    return True


def _render_user_column(item: dict[str, Any], show_meta: bool = False) -> None:
    """Render the user's real prompt and restored answer."""
    with st.chat_message("user"):
        st.write(item["user_text"])
    with st.chat_message("assistant"):
        st.write(item["answer"])
        _render_calculations(item.get("calculations", []))
        if item.get("notice"):
            st.info(item["notice"])
        if show_meta:
            st.caption(f"Provider: {item['provider']} · Latency: {item['latency_ms']} ms")
        _render_detection_details(item.get("detection_details", []))


def _render_cloud_column(item: dict[str, Any]) -> None:
    """Render the sanitized prompt and raw tokenized LLM reply seen by the cloud."""
    with st.chat_message("user"):
        st.markdown(render_cloud_html(item["sanitized_prompt"]), unsafe_allow_html=True)
    with st.chat_message("assistant"):
        st.markdown(render_cloud_html(item["raw_llm_response"]), unsafe_allow_html=True)
        st.caption(f"Provider: {item['provider']} · Latency: {item['latency_ms']} ms")


def render_exchange(item: dict[str, Any], wiretap_view: bool) -> None:
    """Render a single conversation exchange in normal or side-by-side Wiretap mode."""
    if wiretap_view:
        col_user, col_cloud = st.columns(2)
        with col_user:
            st.markdown("#### 👤 Your view")
            _render_user_column(item, show_meta=False)
        with col_cloud:
            st.markdown("#### ☁️ What the cloud saw")
            _render_cloud_column(item)
        st.divider()
    else:
        _render_user_column(item, show_meta=True)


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
        show_debug = st.toggle("Show detection details", value=False)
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
                    debug=show_debug,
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
                _render_detection_details(
                    up.get("detection_details", []),
                    label=f"Detection details ({up['filename']})",
                )
                img_dbg = up.get("image_debug")
                if img_dbg:
                    with st.expander(f"Image debug stats ({up['filename']})"):
                        st.markdown(
                            f"- **Plates found (cascade)**: {img_dbg.get('cascade_plate_count', 0)}\n"
                            f"- **Plates found (colour+shape)**: {img_dbg.get('color_shape_plate_count', 0)}\n"
                            f"- **Total plates masked**: {img_dbg.get('total_plate_count', 0)}\n"
                            f"- **Faces / QR / Barcodes**: "
                            f"{img_dbg.get('face_count', 0)} / {img_dbg.get('qr_count', 0)} / {img_dbg.get('barcode_count', 0)}"
                        )
                        st.caption("OCR text read (sanitized):")
                        st.code(img_dbg.get("sanitized_ocr_text") or "(none)", language=None)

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
        active_sid = st.session_state.get("session_id")
        for idx, img_item in enumerate(list(st.session_state["uploaded_images"])):
            upload_id = img_item.get("upload_id", "")
            status = img_item.get("status", "pending")
            filename = img_item.get("filename", "image.png")

            col_orig, col_mask = st.columns(2)
            with col_orig:
                st.image(img_item["original_bytes"], caption="Your image", use_container_width=True)
            with col_mask:
                st.image(
                    img_item["masked_bytes"],
                    caption="What the cloud sees",
                    use_container_width=True,
                )

            if status == "pending" and upload_id and active_sid:
                st.warning(
                    f"**{filename}** is awaiting your review and will NOT be sent to the cloud model until approved."
                )
                with st.expander(f"Draw extra regions to blur ({filename})"):
                    st.caption("Draw rectangles on the canvas, then click Blur drawn regions.")
                    drawn_regions, (img_w, img_h) = _render_rect_canvas(
                        img_item["masked_bytes"],
                        upload_id=upload_id,
                        clear_version=str(img_item.get("clear_version", "")),
                    )
                    if st.button("Blur drawn regions", key=f"blur_{upload_id}_{idx}"):
                        if not drawn_regions:
                            st.warning("Draw at least one rectangle first")
                        else:
                            updated = _apply_image_regions(active_sid, upload_id, drawn_regions)
                            if updated is not None:
                                img_item["masked_bytes"] = base64.b64decode(updated["masked_image_base64"])
                                img_item["manual_region_count"] = updated.get(
                                    "manual_region_count",
                                    img_item.get("manual_region_count", 0) + len(drawn_regions),
                                )
                                img_item["entities"] = updated.get("entities", img_item.get("entities", []))
                                next_nonce = int(img_item.get("clear_nonce", 0)) + 1
                                img_item["clear_nonce"] = next_nonce
                                img_item["clear_version"] = f"clear_{next_nonce}"
                                st.rerun()

                    st.divider()
                    st.caption(
                        f"Coordinate fallback (original image pixels: {img_w} × {img_h}):"
                    )
                    c1, c2, c3, c4 = st.columns(4)
                    with c1:
                        fb_x = st.number_input(
                            "X",
                            min_value=0,
                            max_value=max(0, img_w - 1),
                            value=0,
                            step=10,
                            key=f"fb_x_{upload_id}",
                        )
                    with c2:
                        fb_y = st.number_input(
                            "Y",
                            min_value=0,
                            max_value=max(0, img_h - 1),
                            value=0,
                            step=10,
                            key=f"fb_y_{upload_id}",
                        )
                    with c3:
                        fb_w = st.number_input(
                            "Width",
                            min_value=1,
                            max_value=max(1, img_w),
                            value=min(160, max(1, img_w)),
                            step=10,
                            key=f"fb_w_{upload_id}",
                        )
                    with c4:
                        fb_h = st.number_input(
                            "Height",
                            min_value=1,
                            max_value=max(1, img_h),
                            value=min(60, max(1, img_h)),
                            step=10,
                            key=f"fb_h_{upload_id}",
                        )
                    preview_bytes = draw_preview_rectangle(
                        img_item["masked_bytes"],
                        int(fb_x),
                        int(fb_y),
                        int(fb_w),
                        int(fb_h),
                    )
                    st.image(
                        preview_bytes,
                        caption="Fallback region preview (cyan outline)",
                        use_container_width=True,
                    )
                    if st.button("Add region", key=f"fb_add_{upload_id}_{idx}"):
                        updated = _apply_image_regions(
                            active_sid,
                            upload_id,
                            [{"x": int(fb_x), "y": int(fb_y), "width": int(fb_w), "height": int(fb_h)}],
                        )
                        if updated is not None:
                            img_item["masked_bytes"] = base64.b64decode(updated["masked_image_base64"])
                            img_item["manual_region_count"] = updated.get(
                                "manual_region_count",
                                img_item.get("manual_region_count", 0) + 1,
                            )
                            img_item["entities"] = updated.get("entities", img_item.get("entities", []))
                            st.rerun()

                act_approve, act_reject = st.columns(2)
                with act_approve:
                    if st.button(
                        "Approve and send",
                        key=f"approve_{upload_id}_{idx}",
                        type="primary",
                        use_container_width=True,
                    ):
                        res = _approve_image_upload(active_sid, upload_id)
                        if res is not None:
                            img_item["status"] = "approved"
                            st.rerun()
                with act_reject:
                    if st.button(
                        "Reject",
                        key=f"reject_{upload_id}_{idx}",
                        use_container_width=True,
                    ):
                        res = _reject_image_upload(active_sid, upload_id)
                        if res is not None:
                            st.session_state["uploaded_images"] = [
                                item
                                for item in st.session_state["uploaded_images"]
                                if item.get("upload_id") != upload_id
                            ]
                            st.rerun()
            elif status == "approved":
                st.success(f"**{filename}** approved for the next chat turn.")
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
        render_exchange(item, wiretap_view=wiretap_view)

    user_input = st.chat_input("Ask anything about sensitive documents, invoices, notices, or code...")
    st.markdown(
        '<div class="input-hint">Tip: wrap anything in {{ }} to force-mask it.</div>',
        unsafe_allow_html=True,
    )

    prompt_to_send = pending_prompt or user_input
    if prompt_to_send:
        if send_message(
            prompt_text=prompt_to_send,
            mode=mode,
            sensitivity=sensitivity,
            use_gliner=use_gliner,
            deny_terms=deny_terms,
            debug=show_debug,
        ):
            st.rerun()


if __name__ == "__main__":
    main()

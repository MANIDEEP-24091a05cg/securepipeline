"""Step 1 tests: human review gate (approve/reject), manual canvas regions, and session cleanup."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from types import SimpleNamespace

import pytest
import spacy
from cryptography.fernet import Fernet
from fastapi.testclient import TestClient
from PIL import Image, ImageChops, ImageDraw

from backend.config import Settings
from backend.detector import SensitiveDataDetector
from backend.image_masker import (
    detect_plate_boxes_color_shape,
    load_vision_redactors,
)
from backend.llm_client import LLMClient
from backend.main import create_app
from frontend.app import draw_preview_rectangle, extract_canvas_regions
from tests.test_phase6 import _synthetic_invoice_ocr

_TEST_SPACY_MODEL = (
    "en_core_web_lg" if spacy.util.is_package("en_core_web_lg") else "en_core_web_sm"
)


@pytest.fixture(scope="module")
def shared_detector() -> SensitiveDataDetector:
    """Load spaCy + Presidio once for Step 1 human-review tests."""
    return SensitiveDataDetector(spacy_model=_TEST_SPACY_MODEL, load_gliner=False)


def _test_settings(tmp_path: Path) -> Settings:
    return Settings(
        base_dir=tmp_path,
        data_dir=tmp_path / "data",
        db_path=tmp_path / "data" / "gateway.db",
        gemini_api_key="fake-gemini",
        gemini_model="gemini-3.5-flash-lite",
        groq_api_key="fake-groq",
        groq_model="openai/gpt-oss-120b",
        vault_key=Fernet.generate_key().decode("utf-8"),
        internal_domains=(),
        tesseract_cmd=r"C:\Program Files\Tesseract-OCR\tesseract.exe",
    )


def _sample_photo_png() -> bytes:
    """Create a synthetic RGB PNG matching invoice OCR bounds with distinct colored shapes."""
    img = Image.new("RGB", (960, 440), color=(245, 248, 250))
    draw = ImageDraw.Draw(img)
    draw.rectangle((40, 40, 180, 120), fill=(220, 38, 38))
    draw.rectangle((220, 160, 360, 240), fill=(37, 99, 235))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_unapproved_and_rejected_images_never_reach_llm(
    tmp_path: Path, shared_detector: SensitiveDataDetector
) -> None:
    """Staged image and its OCR context must NEVER be sent to /chat until explicitly approved."""
    settings = _test_settings(tmp_path)
    img_bytes = _sample_photo_png()

    class _RecordingGemini:
        def __init__(self) -> None:
            self.calls: list[dict] = []
            self.models = self

        def generate_content(self, **kwargs):
            self.calls.append(kwargs)
            return SimpleNamespace(text="No image attached.")

    gemini = _RecordingGemini()
    app = create_app(
        settings=settings,
        detector=shared_detector,
        llm_client=LLMClient(settings, gemini_client=gemini, groq_client=None),
        ocr_fn=_synthetic_invoice_ocr,
    )

    with TestClient(app) as client:
        sid = client.post("/session").json()["session_id"]

        # 1. Upload an image — held in staging until approved.
        up_res = client.post(
            "/upload",
            data={"session_id": sid, "mode": "general", "sensitivity": "medium"},
            files={"file": ("doc.png", img_bytes, "image/png")},
        )
        assert up_res.status_code == 200
        upload_id = up_res.json()["upload_id"]
        assert up_res.json()["requires_approval"] is True

        # 2. Call /chat BEFORE approval -> zero image parts and zero uploaded OCR context.
        chat_before = client.post(
            "/chat",
            json={"session_id": sid, "message": "Hello there.", "mode": "general"},
        )
        assert chat_before.status_code == 200
        parts_before = gemini.calls[-1]["contents"][-1].parts
        assert len(parts_before) == 1
        assert "INVOICE" not in str(gemini.calls[-1]["contents"])

        # 3. Reject the staged image -> discards it permanently.
        rej = client.post(f"/upload/{upload_id}/reject", json={"session_id": sid})
        assert rej.status_code == 200
        assert rej.json()["rejected"] is True

        # Approving after rejection returns 404.
        late_approve = client.post(f"/upload/{upload_id}/approve", json={"session_id": sid})
        assert late_approve.status_code == 404

        # Chat after rejection still has no image or OCR context.
        chat_after = client.post(
            "/chat",
            json={"session_id": sid, "message": "Still no image?", "mode": "general"},
        )
        assert chat_after.status_code == 200
        assert len(gemini.calls[-1]["contents"][-1].parts) == 1


def test_manual_regions_endpoint_blurs_labels_and_sends_after_approve(
    tmp_path: Path, shared_detector: SensitiveDataDetector
) -> None:
    """POST /upload/{id}/regions blurs drawn rectangles, labels [[MANUAL_REGION_N]], then sends after approve."""
    settings = _test_settings(tmp_path)
    img_bytes = _sample_photo_png()

    class _RecordingGemini:
        def __init__(self) -> None:
            self.calls: list[dict] = []
            self.models = self

        def generate_content(self, **kwargs):
            self.calls.append(kwargs)
            return SimpleNamespace(text="Image reviewed.")

    gemini = _RecordingGemini()
    app = create_app(
        settings=settings,
        detector=shared_detector,
        llm_client=LLMClient(settings, gemini_client=gemini, groq_client=None),
        ocr_fn=lambda _img: {"text": [], "left": [], "top": [], "width": [], "height": []},
    )

    with TestClient(app) as client:
        sid = client.post("/session").json()["session_id"]
        up_res = client.post(
            "/upload",
            data={"session_id": sid, "mode": "general", "sensitivity": "medium"},
            files={"file": ("photo.png", img_bytes, "image/png")},
        )
        assert up_res.status_code == 200
        upload_id = up_res.json()["upload_id"]
        before_png = base64.b64decode(up_res.json()["masked_image_base64"])

        # Add two manual rectangular regions over the blue rectangle and blank top-right strip.
        reg_res = client.post(
            f"/upload/{upload_id}/regions",
            json={
                "session_id": sid,
                "regions": [
                    {"x": 220, "y": 160, "width": 140, "height": 80},
                    {"x": 300, "y": 20, "width": 80, "height": 40},
                ],
            },
        )
        assert reg_res.status_code == 200
        reg_body = reg_res.json()
        assert reg_body["manual_region_count"] == 2
        assert [e["token"] for e in reg_body["added_entities"]] == [
            "[[MANUAL_REGION_1]]",
            "[[MANUAL_REGION_2]]",
        ]

        after_png = base64.b64decode(reg_body["masked_image_base64"])
        with Image.open(io.BytesIO(before_png)) as img_b, Image.open(io.BytesIO(after_png)) as img_a:
            assert len(img_a.getexif()) == 0
            # Blurred drawn region (220..360, 160..240) must differ from pre-region image.
            changed = ImageChops.difference(
                img_b.convert("RGB").crop((220, 160, 360, 240)),
                img_a.convert("RGB").crop((220, 160, 360, 240)),
            )
            assert changed.getbbox() is not None
            # Untouched red rectangle (50..160, 50..110) must stay identical.
            untouched = ImageChops.difference(
                img_b.convert("RGB").crop((50, 50, 160, 110)),
                img_a.convert("RGB").crop((50, 50, 160, 110)),
            )
            assert untouched.getbbox() is None

        # Approve and verify the updated blurred PNG reaches Gemini on the next /chat call.
        assert (
            client.post(f"/upload/{upload_id}/approve", json={"session_id": sid}).status_code
            == 200
        )
        chat_res = client.post(
            "/chat",
            json={"session_id": sid, "message": "Inspect image.", "mode": "general"},
        )
        assert chat_res.status_code == 200
        parts = gemini.calls[-1]["contents"][-1].parts
        assert len(parts) == 2
        assert parts[1].inline_data.data == after_png

        # Audit records log [[MANUAL_REGION_1]] and [[MANUAL_REGION_2]] without raw values.
        audit = client.get(f"/session/{sid}/audit").json()["records"]
        all_tokens = [tok for rec in audit for tok in rec.get("tokens", [])]
        assert "[[MANUAL_REGION_1]]" in all_tokens
        assert "[[MANUAL_REGION_2]]" in all_tokens


def test_delete_session_clears_staged_uploads(
    tmp_path: Path, shared_detector: SensitiveDataDetector
) -> None:
    """DELETE /session/{id} deletes unapproved staged uploads for that session."""
    settings = _test_settings(tmp_path)
    app = create_app(
        settings=settings,
        detector=shared_detector,
        llm_client=LLMClient(settings, gemini_client=None, groq_client=None),
        ocr_fn=lambda _img: {"text": [], "left": [], "top": [], "width": [], "height": []},
    )
    with TestClient(app) as client:
        sid = client.post("/session").json()["session_id"]
        up_res = client.post(
            "/upload",
            data={"session_id": sid, "mode": "general", "sensitivity": "medium"},
            files={"file": ("photo.png", _sample_photo_png(), "image/png")},
        )
        upload_id = up_res.json()["upload_id"]
        assert client.delete(f"/session/{sid}").status_code == 200
        assert (
            client.post(f"/upload/{upload_id}/approve", json={"session_id": sid}).status_code
            == 404
        )


def test_extract_canvas_regions_scales_to_image_pixels() -> None:
    """Canvas Fabric.js rect / Rect coordinates scale cleanly with scaleX/scaleY and background_fit."""
    json_data = {
        "objects": [
            {
                "type": "Rect",
                "left": 50,
                "top": 25,
                "width": 100,
                "height": 40,
                "scaleX": 1.5,
                "scaleY": 1.0,
                "originX": "left",
                "originY": "top",
            },
            {
                "type": "rect",
                "left": 100,
                "top": 50,
                "width": 40,
                "height": 20,
                "scaleX": 2.0,
                "scaleY": 1.5,
                "originX": "center",
                "originY": "center",
            },
            {"type": "path", "left": 10, "top": 10},  # ignored non-rect
            {"type": "rect", "left": 5, "top": 5, "width": 0, "height": 10},  # ignored zero-width
        ]
    }
    regions = extract_canvas_regions(json_data, scale_x=0.5, scale_y=0.5)
    assert regions[0] == {"x": 100, "y": 50, "width": 300, "height": 80}
    # Second rect centered at (100, 50) with size (80, 30) in canvas space -> top-left (60, 35) -> /0.5 => (120, 70, 160, 60)
    assert regions[1] == {"x": 120, "y": 70, "width": 160, "height": 60}

    # Verify background_fit overrides fallback scale/offset when provided
    fit_regions = extract_canvas_regions(
        {"objects": [json_data["objects"][0]]},
        scale_x=1.0,
        scale_y=1.0,
        background_fit={"scale_x": 0.5, "scale_y": 0.5, "offset_x": 10.0, "offset_y": 5.0},
    )
    assert fit_regions == [{"x": 80, "y": 40, "width": 300, "height": 80}]


def test_streamlit_pending_image_canvas_warning_and_pixel_fallback(
    tmp_path: Path, shared_detector: SensitiveDataDetector, monkeypatch
) -> None:
    """Blur drawn regions stays enabled, warns when empty, and coordinate fallback adds & blurs regions."""
    from streamlit.testing.v1 import AppTest

    import frontend.app as fe_app

    settings = _test_settings(tmp_path)
    app = create_app(
        settings=settings,
        detector=shared_detector,
        llm_client=LLMClient(settings, gemini_client=SimpleNamespace(models=None), groq_client=None),
        ocr_fn=lambda _img: {"text": [], "left": [], "top": [], "width": [], "height": []},
    )

    with TestClient(app) as client:
        monkeypatch.setattr(
            fe_app.httpx,
            "post",
            lambda url, **kw: client.post(
                url.removeprefix(fe_app.BACKEND_URL),
                json=kw.get("json"),
                data=kw.get("data"),
                files=kw.get("files"),
            ),
        )
        monkeypatch.setattr(
            fe_app.httpx,
            "get",
            lambda url, **kw: client.get(url.removeprefix(fe_app.BACKEND_URL)),
        )
        monkeypatch.setattr(
            fe_app.httpx,
            "delete",
            lambda url, **kw: client.delete(url.removeprefix(fe_app.BACKEND_URL)),
        )

        sid = client.post("/session").json()["session_id"]
        raw_png = _sample_photo_png()
        up_res = client.post(
            "/upload",
            data={"session_id": sid, "mode": "general", "sensitivity": "medium"},
            files={"file": ("photo.png", raw_png, "image/png")},
        )
        assert up_res.status_code == 200
        up_body = up_res.json()
        upload_id = up_body["upload_id"]
        initial_masked = base64.b64decode(up_body["masked_image_base64"])

        # Preview rectangle helper alters border pixels cleanly without modifying original bytes.
        preview_bytes = draw_preview_rectangle(initial_masked, 40, 40, 140, 80)
        assert preview_bytes != initial_masked

        app_path = Path(__file__).resolve().parent.parent / "frontend" / "app.py"
        at = AppTest.from_file(str(app_path))
        at.session_state["session_id"] = sid
        at.session_state["uploaded_images"] = [
            {
                "upload_id": upload_id,
                "filename": "photo.png",
                "original_bytes": raw_png,
                "masked_bytes": initial_masked,
                "status": "pending",
                "manual_region_count": 0,
                "clear_nonce": 0,
                "clear_version": "",
                "entities": [],
            }
        ]
        at.run()

        captions = " ".join(c.value for c in at.caption)
        assert "Regions drawn: 0" in captions

        blur_btns = [b for b in at.button if b.label == "Blur drawn regions"]
        assert len(blur_btns) == 1
        assert blur_btns[0].disabled is False
        blur_btns[0].click().run()
        assert any("Draw at least one rectangle first" in w.value for w in at.warning)

        # Use coordinate fallback ("Add region") to blur (220, 160, 140, 80)
        at.number_input(key=f"fb_x_{upload_id}").set_value(220)
        at.number_input(key=f"fb_y_{upload_id}").set_value(160)
        at.number_input(key=f"fb_w_{upload_id}").set_value(140)
        at.number_input(key=f"fb_h_{upload_id}").set_value(80)
        add_btn = [b for b in at.button if b.label == "Add region"][0]
        add_btn.click().run()

        updated_masked = at.session_state["uploaded_images"][0]["masked_bytes"]
        assert updated_masked != initial_masked


def test_plate_cascade_and_color_shape_union_masks_uk_and_indian_plates(
    tmp_path: Path, shared_detector: SensitiveDataDetector
) -> None:
    """Colour-and-shape detector catches yellow UK & white Indian plates and ignores blank boxes."""
    import numpy as np
    from PIL import ImageFont

    font_path = Path(r"C:\Windows\Fonts\arialbd.ttf")
    font = ImageFont.truetype(str(font_path), 38) if font_path.exists() else ImageFont.load_default()

    # Photo-like canvas (900x600 = 540,000 px):
    # - Yellow UK plate SN66 XMZ at (300, 320, 540, 376) -> 240x56 = 13,440 px (~2.49% area, aspect 4.29)
    # - White Indian plate AP 16 AB 1234 at (50, 80, 290, 134) -> 240x54 = 12,960 px (~2.40% area, aspect 4.44)
    # - Blank yellow sticker at (600, 100, 820, 154) -> NO dark text/edges (must be ignored!)
    img = Image.new("RGB", (900, 600), color=(70, 85, 100))
    draw = ImageDraw.Draw(img)
    draw.rectangle((300, 320, 540, 376), fill=(250, 204, 21), outline=(25, 25, 25), width=2)
    draw.text((318, 327), "SN66 XMZ", fill=(15, 15, 15), font=font)

    draw.rectangle((50, 80, 290, 134), fill=(248, 250, 252), outline=(25, 25, 25), width=2)
    draw.text((62, 87), "AP 16 AB 1234", fill=(15, 15, 15), font=font)

    draw.rectangle((600, 100, 820, 154), fill=(250, 204, 21))

    arr = np.array(img)
    boxes = detect_plate_boxes_color_shape(arr)
    # Should find both plates, and NOT flag the blank yellow box around x=600..820.
    assert any(b[0] <= 320 and b[2] >= 520 and b[1] <= 335 and b[3] >= 365 for b in boxes)
    assert any(b[0] <= 70 and b[2] >= 270 and b[1] <= 95 and b[3] >= 125 for b in boxes)
    assert not any(b[0] >= 580 and b[1] <= 160 for b in boxes)

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    raw_bytes = buf.getvalue()

    def _plate_crop_or_empty_ocr(crop_img: Image.Image) -> dict[str, list]:
        # Full image (900x600) mimics --psm 3 missing the plates; smaller cropped ROIs return the plate text.
        if crop_img.size[0] >= 800:
            return {"text": [], "left": [], "top": [], "width": [], "height": []}
        # Distinguish yellow vs white crop by mean saturation/blue channel.
        mean_blue = float(np.mean(np.array(crop_img)[:, :, 2]))
        text = "SN66 XMZ" if mean_blue < 180 else "AP 16 AB 1234"
        return {
            "text": text.split(),
            "left": [10] * len(text.split()),
            "top": [10] * len(text.split()),
            "width": [40] * len(text.split()),
            "height": [20] * len(text.split()),
            "block_num": [1] * len(text.split()),
            "par_num": [1] * len(text.split()),
            "line_num": [1] * len(text.split()),
        }

    settings = _test_settings(tmp_path)
    app = create_app(
        settings=settings,
        detector=shared_detector,
        llm_client=LLMClient(settings, gemini_client=SimpleNamespace(models=None), groq_client=None),
        ocr_fn=_plate_crop_or_empty_ocr,
        vision_redactors=load_vision_redactors(),
    )

    with TestClient(app) as client:
        sid = client.post("/session").json()["session_id"]
        res = client.post(
            "/upload",
            data={"session_id": sid, "mode": "general", "sensitivity": "medium", "debug": "true"},
            files={"file": ("car.png", raw_bytes, "image/png")},
        )
        assert res.status_code == 200
        body = res.json()
        assert body["image_debug"] is not None
        assert body["image_debug"]["color_shape_plate_count"] >= 2
        assert body["image_debug"]["total_plate_count"] >= 2
        tokens = [e["token"] for e in body["entities"]]
        assert any(t.startswith("[[VEHICLE_REG_") for t in tokens)

        masked_bytes = base64.b64decode(body["masked_image_base64"])
        with Image.open(io.BytesIO(masked_bytes)) as masked_img:
            plate_diff = ImageChops.difference(
                img.crop((300, 320, 540, 376)),
                masked_img.convert("RGB").crop((300, 320, 540, 376)),
            )
            assert plate_diff.getbbox() is not None


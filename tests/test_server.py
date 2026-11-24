r"""Test cho FastAPI backend (`server/app.py`).

Chạy từ gốc repo: .\medical_venv\Scripts\python tests/test_server.py
"""
import base64
import io
import sys
from pathlib import Path

from fastapi.testclient import TestClient
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from server.app import MAX_UPLOAD_BYTES, app


def _first_kvasir_image() -> Path:
    img_dir = Path("data/raw/Kvasir-SEG/images")
    imgs = sorted(img_dir.glob("*.jpg"))
    assert imgs, f"Không tìm thấy ảnh trong {img_dir}"
    return imgs[0]


def run_tests():
    img_path = _first_kvasir_image()
    img_bytes = img_path.read_bytes()
    with Image.open(io.BytesIO(img_bytes)) as im:
        orig_w, orig_h = im.size

    with TestClient(app) as client:
        # 1. GET /health
        r = client.get("/health")
        assert r.status_code == 200, r.text
        h = r.json()
        assert h["status"] == "ok"
        assert "unet" in h["models_loaded"] and "unet_r34" in h["models_loaded"]

        # 2. GET /models
        r = client.get("/models")
        assert r.status_code == 200, r.text
        models_by_id = {m["id"]: m for m in r.json()["models"]}
        assert models_by_id["unet"]["params"] == 31037633
        assert models_by_id["unet_r34"]["params"] == 24436369
        assert isinstance(models_by_id["unet"]["checkpoint_loaded"], bool)

        # 3. POST /predict cho cả unet và unet_r34
        for model_name in ("unet", "unet_r34"):
            r = client.post(
                "/predict",
                files={"file": (img_path.name, img_bytes, "image/jpeg")},
                data={"model": model_name, "threshold": "0.5"},
            )
            assert r.status_code == 200, r.text
            body = r.json()
            assert body["model"] == model_name
            assert (body["width"], body["height"]) == (orig_w, orig_h)
            assert 0.0 <= body["area_pct"] <= 100.0
            assert body["latency_ms"] > 0.0

            mask = Image.open(io.BytesIO(base64.b64decode(body["mask_png_b64"])))
            heat = Image.open(io.BytesIO(base64.b64decode(body["heatmap_png_b64"])))
            assert mask.size == (orig_w, orig_h)
            assert heat.size == (orig_w, orig_h)

        # 4. Các ca lỗi đầu vào
        r_bad_model = client.post(
            "/predict",
            files={"file": (img_path.name, img_bytes, "image/jpeg")},
            data={"model": "unknown_model"},
        )
        assert r_bad_model.status_code == 400

        r_bad_thr = client.post(
            "/predict",
            files={"file": (img_path.name, img_bytes, "image/jpeg")},
            data={"model": "unet", "threshold": "1.5"},
        )
        assert r_bad_thr.status_code == 422

        r_bad_img = client.post(
            "/predict",
            files={"file": ("not_image.jpg", b"not-an-image-bytes", "image/jpeg")},
            data={"model": "unet"},
        )
        assert r_bad_img.status_code == 400

        r_big = client.post(
            "/predict",
            files={"file": ("big.jpg", b"x" * (MAX_UPLOAD_BYTES + 1), "image/jpeg")},
            data={"model": "unet"},
        )
        assert r_big.status_code == 413

        # 5. CORS preflight cho localhost và Vercel
        for origin in ("http://localhost:3000", "https://medseg-demo.vercel.app"):
            r_cors = client.options(
                "/predict",
                headers={
                    "Origin": origin,
                    "Access-Control-Request-Method": "POST",
                },
            )
            assert r_cors.status_code == 200
            assert r_cors.headers.get("access-control-allow-origin") == origin


if __name__ == "__main__":
    run_tests()
    print("OK")

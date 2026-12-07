# MedSeg FastAPI Backend (`server/`)

Backend suy luận cho demo web Next.js (§8.2–§8.3).

## Chạy local

Từ thư mục gốc repo:

```powershell
.\medical_venv\Scripts\uvicorn server.app:app --reload --port 7860
```

Kiểm tra nhanh:
- `GET http://localhost:7860/health`
- `GET http://localhost:7860/models`
- `POST http://localhost:7860/predict` (`multipart/form-data`: `file`, `model`, `threshold`)

## Biến môi trường

Xem `server/.env.example`. Tên file checkpoint mặc định tìm trong `MODEL_DIR` hoặc `HF_REPO_ID`:
- `unet_best.pth`
- `unet_r34_best.pth`
- `segformer_best.pth`

## Deploy lên Hugging Face Space

`deploy/space/` chứa `Dockerfile` và thẻ README của Space. `python scripts/deploy_space.py --checkpoints server/checkpoints` tải checkpoint lên HF Hub và đẩy backend lên Space; chi tiết xem [`web/README.md`](../web/README.md#deploy-lên-internet-hugging-face-space--vercel).

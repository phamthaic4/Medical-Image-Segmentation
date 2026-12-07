---
title: Polyp Segmentation API
emoji: 🩺
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
short_description: FastAPI phân đoạn polyp Kvasir-SEG (U-Net, U-Net-R34, SegFormer)
---

# Polyp Segmentation API

Backend suy luận cho demo web của bài tập lớn *Phân đoạn ảnh y tế* (Kvasir-SEG).
Sản phẩm học tập, **không dùng để chẩn đoán y khoa**.

| Endpoint | Chức năng |
| --- | --- |
| `GET /health` | Trạng thái và danh sách mô hình đã nạp |
| `GET /models` | Mô hình, số tham số, Dice test |
| `POST /predict` | `multipart/form-data`: `file`, `model` ∈ {`unet`, `unet_r34`, `segformer`}, `threshold` |

Biến cấu hình (Settings → Variables): `HF_REPO_ID` (model repo chứa `unet_best.pth`,
`unet_r34_best.pth`, `segformer_best.pth`), `ALLOWED_ORIGINS`, `ALLOWED_ORIGIN_REGEX`.

Mã nguồn được đẩy lên bằng `scripts/deploy_space.py` từ repo của nhóm.

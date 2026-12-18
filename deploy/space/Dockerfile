# Hugging Face Space (SDK docker) cho backend FastAPI — §8.3.
# Không gọi trực tiếp: scripts/deploy_space.py gom server/, src/, tracks/long/models/ vào cùng thư mục với file này.
FROM python:3.11-slim

ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

# HF Spaces chạy container bằng user uid 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    PATH=/home/user/.local/bin:$PATH \
    HF_HOME=/home/user/.cache/huggingface
WORKDIR /home/user/app

COPY --chown=user server/requirements.txt server/requirements.txt
RUN pip install --user -r server/requirements.txt

# SegFormer dựng kiến trúc từ nvidia/mit-b2 trước khi nạp checkpoint: tải sẵn vào image
# để mỗi lần Space thức dậy không phải tải lại.
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('nvidia/mit-b2')"

COPY --chown=user . .

# Checkpoint lấy từ HF Hub (biến HF_REPO_ID đặt trong Settings của Space) hoặc thư mục checkpoints/.
ENV MODEL_DIR=/home/user/app/checkpoints \
    ALLOW_UNWEIGHTED_FALLBACK=false \
    DEVICE=cpu

EXPOSE 7860
CMD ["uvicorn", "server.app:app", "--host", "0.0.0.0", "--port", "7860"]

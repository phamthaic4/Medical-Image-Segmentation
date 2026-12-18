"""Quản lý và nạp sẵn các mô hình cho FastAPI backend (§8.3).

- Đọc checkpoint cục bộ trong `MODEL_DIR` hoặc tải từ Hugging Face Hub (`HF_REPO_ID`).
- Nếu chưa có checkpoint và `ALLOW_UNWEIGHTED_FALLBACK=true`, vẫn nạp skeleton mô hình
  để chạy thử API sớm trước khi huấn luyện xong.
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import torch.nn as nn

from src.infer import load_model

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelSpec:
    id: str
    name: str
    factory_name: str
    checkpoint: str
    default_test_dice: float | None = None


MODEL_SPECS: tuple[ModelSpec, ...] = (
    ModelSpec(
        id="unet",
        name="U-Net (Scratch)",
        factory_name="unet",
        checkpoint="unet_best.pth",
        default_test_dice=0.8624,
    ),
    ModelSpec(
        id="unet_r34",
        name="U-Net + ResNet34 (ImageNet)",
        factory_name="unet_r34",
        checkpoint="unet_r34_best.pth",
        default_test_dice=0.8978,
    ),
    ModelSpec(
        id="segformer",
        name="SegFormer-B2 (ImageNet)",
        factory_name="segformer_b2_pre",
        checkpoint="segformer_best.pth",
        default_test_dice=0.8924,
    ),
)


@dataclass
class LoadedModel:
    spec: ModelSpec
    model: nn.Module
    params: int
    test_dice: float | None
    checkpoint_loaded: bool


def _parse_bool_env(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


def _load_metrics_overrides() -> dict[str, float]:
    raw = os.getenv("METRICS_JSON", "").strip()
    if not raw:
        return {}
    p = Path(raw)
    try:
        data = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else json.loads(raw)
        return {str(k): float(v) for k, v in data.items() if v is not None}
    except Exception as exc:
        logger.warning("Không đọc được METRICS_JSON (%s): %s", raw, exc)
        return {}


class ModelRegistry:
    """Kho mô hình nạp sẵn vào RAM khi khởi động FastAPI."""

    def __init__(
        self,
        device: str | None = None,
        img_size: int | None = None,
        model_dir: str | Path | None = None,
        hf_repo_id: str | None = None,
        hf_token: str | None = None,
        allow_unweighted_fallback: bool | None = None,
        enabled_models: set[str] | None = None,
    ) -> None:
        self.device = device or os.getenv("DEVICE", "cpu")
        self.img_size = img_size if img_size is not None else int(os.getenv("IMG_SIZE", "256"))
        self.model_dir = Path(model_dir or os.getenv("MODEL_DIR", "server/checkpoints"))
        self.hf_repo_id = (hf_repo_id if hf_repo_id is not None else os.getenv("HF_REPO_ID", "")).strip()
        self.hf_token = (hf_token if hf_token is not None else os.getenv("HF_TOKEN", "")).strip() or None
        self.allow_unweighted_fallback = (
            allow_unweighted_fallback
            if allow_unweighted_fallback is not None
            else _parse_bool_env("ALLOW_UNWEIGHTED_FALLBACK", True)
        )
        if enabled_models is not None:
            self.enabled_models = enabled_models
        else:
            raw_enabled = os.getenv("ENABLED_MODELS", "").strip()
            self.enabled_models = (
                {m.strip() for m in raw_enabled.split(",") if m.strip()}
                if raw_enabled
                else {s.id for s in MODEL_SPECS}
            )
        self._models: dict[str, LoadedModel] = {}

    def _resolve_checkpoint(self, filename: str) -> Path | None:
        local_path = self.model_dir / filename
        if local_path.is_file():
            return local_path

        if not self.hf_repo_id:
            return None

        try:
            from huggingface_hub import hf_hub_download

            downloaded = hf_hub_download(
                repo_id=self.hf_repo_id,
                filename=filename,
                token=self.hf_token,
            )
            return Path(downloaded)
        except Exception as exc:
            logger.warning("Không tải được %s từ HF Hub (%s): %s", filename, self.hf_repo_id, exc)
            return None

    def load_all(self) -> None:
        self._models.clear()
        metrics_overrides = _load_metrics_overrides()

        for spec in MODEL_SPECS:
            if spec.id not in self.enabled_models:
                continue

            ckpt_path = self._resolve_checkpoint(spec.checkpoint)
            if ckpt_path is None and not self.allow_unweighted_fallback:
                logger.warning("Bỏ qua %s: không có checkpoint và fallback đã tắt.", spec.id)
                continue

            try:
                model = load_model(
                    spec.factory_name,
                    checkpoint_path=ckpt_path,
                    device=self.device,
                )
            except ImportError as exc:
                logger.warning("Bỏ qua %s: %s", spec.id, exc)
                continue
            except Exception as exc:
                logger.warning("Lỗi nạp mô hình %s: %s", spec.id, exc)
                continue

            params = sum(p.numel() for p in model.parameters())
            test_dice = metrics_overrides.get(spec.id, spec.default_test_dice)
            self._models[spec.id] = LoadedModel(
                spec=spec,
                model=model,
                params=params,
                test_dice=test_dice,
                checkpoint_loaded=ckpt_path is not None,
            )
            logger.info(
                "Đã nạp %s (%s params, checkpoint=%s)",
                spec.id,
                f"{params:,}",
                ckpt_path if ckpt_path is not None else "unweighted",
            )

    def __contains__(self, model_id: str) -> bool:
        return model_id in self._models

    def get(self, model_id: str) -> LoadedModel | None:
        return self._models.get(model_id)

    def available_ids(self) -> list[str]:
        return list(self._models.keys())

    def list_metadata(self) -> list[dict]:
        return [
            {
                "id": item.spec.id,
                "name": item.spec.name,
                "params": item.params,
                "test_dice": item.test_dice,
                "checkpoint_loaded": item.checkpoint_loaded,
            }
            for item in self._models.values()
        ]

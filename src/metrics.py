"""Binary segmentation metrics, one value per image (macro aggregation)."""
import torch


@torch.no_grad()
def compute_metrics(logits, mask, thr=0.5):
    if logits.shape != mask.shape or logits.ndim != 4 or logits.shape[1] != 1:
        raise ValueError("Expected matching Bx1xHxW logits and mask")
    if not 0 <= thr <= 1:
        raise ValueError("Threshold must be in [0, 1]")
    pred = logits.float().sigmoid() >= thr
    target = mask > 0.5
    dims = (1, 2, 3)
    tp = (pred & target).sum(dims).float()
    fp = (pred & ~target).sum(dims).float()
    fn = (~pred & target).sum(dims).float()

    def ratio(numerator, denominator):
        return torch.where(denominator > 0, numerator / denominator.clamp_min(1),
                           torch.ones_like(denominator))

    # Empty/empty is a perfect match; undefined precision/recall use 1.
    return {"dice": ratio(2 * tp, 2 * tp + fp + fn),
            "iou": ratio(tp, tp + fp + fn),
            "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn)}

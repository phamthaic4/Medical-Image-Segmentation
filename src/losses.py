"""Các hàm loss cho phân đoạn nhị phân (C phụ trách, §6.4 của kế hoạch).

Chữ ký chốt theo §7.2:
    build_loss(name) -> nn.Module
    forward(logits, mask) -> scalar
        logits: B×1×H×W, CHƯA áp sigmoid (đầu ra thô của mô hình)
        mask  : B×1×H×W, giá trị {0., 1.}

Quy ước:
- Dice và Tversky tính THEO TỪNG ẢNH rồi lấy trung bình trên batch, cho khớp với
  cách tính metric (§4.4). Nhờ vậy polyp nhỏ không bị polyp lớn trong cùng batch "lấn át".
- BCE và Focal tính theo từng pixel rồi lấy trung bình.
- Mọi phép tính ép về float32 để an toàn khi bật AMP (fp16 dễ tràn ở log/sigmoid).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

LOSS_NAMES = ("bce", "dice", "focal", "tversky", "bce_dice", "focal_dice")


def _flatten(logits, mask):
    """B×1×H×W -> (xác suất B×N, mask B×N), đều float32."""
    p = torch.sigmoid(logits.float()).flatten(1)
    g = mask.float().flatten(1)
    return p, g


class BCELoss(nn.Module):
    """BCEWithLogits trên từng pixel (ổn định số hơn sigmoid + BCE)."""

    def forward(self, logits, mask):
        return F.binary_cross_entropy_with_logits(logits.float(), mask.float())


class DiceLoss(nn.Module):
    """Dice loss = 1 − (2·Σp·g + ε) / (Σp + Σg + ε), ε = 1 (soft Dice trên xác suất)."""

    def __init__(self, eps=1.0):
        super().__init__()
        self.eps = eps

    def forward(self, logits, mask):
        p, g = _flatten(logits, mask)
        inter = (p * g).sum(1)
        dice = (2 * inter + self.eps) / (p.sum(1) + g.sum(1) + self.eps)
        return (1 - dice).mean()


class FocalLoss(nn.Module):
    """Focal loss nhị phân (Lin et al., 2017), γ = 2, α = 0.25.

    FL = −α_t · (1 − p_t)^γ · log(p_t)
    trong đó p_t là xác suất mô hình gán cho NHÃN ĐÚNG của pixel.
    Pixel dễ (p_t ≈ 1) bị nhân (1 − p_t)^γ ≈ 0 nên gần như không đóng góp;
    loss dồn vào pixel khó, thường là vùng biên polyp.
    """

    def __init__(self, gamma=2.0, alpha=0.25):
        super().__init__()
        self.gamma, self.alpha = gamma, alpha

    def forward(self, logits, mask):
        logits, g = logits.float(), mask.float()
        ce = F.binary_cross_entropy_with_logits(logits, g, reduction="none")  # = −log(p_t)
        p = torch.sigmoid(logits)
        p_t = p * g + (1 - p) * (1 - g)
        loss = ce * (1 - p_t) ** self.gamma
        if self.alpha >= 0:
            alpha_t = self.alpha * g + (1 - self.alpha) * (1 - g)
            loss = alpha_t * loss
        return loss.mean()


class TverskyLoss(nn.Module):
    """Tversky loss = 1 − TP / (TP + α·FP + β·FN), α = 0.3, β = 0.7.

    β > α nên bỏ sót polyp (FN) bị phạt nặng hơn báo nhầm (FP) → kéo Recall lên,
    hợp với polyp nhỏ. Khi α = β = 0.5 thì Tversky trùng với Dice.
    """

    def __init__(self, alpha=0.3, beta=0.7, eps=1.0):
        super().__init__()
        self.alpha, self.beta, self.eps = alpha, beta, eps

    def forward(self, logits, mask):
        p, g = _flatten(logits, mask)
        tp = (p * g).sum(1)
        fp = (p * (1 - g)).sum(1)
        fn = ((1 - p) * g).sum(1)
        ti = (tp + self.eps) / (tp + self.alpha * fp + self.beta * fn + self.eps)
        return (1 - ti).mean()


class ComboLoss(nn.Module):
    """Tổng có trọng số của nhiều loss, ví dụ 0.5·BCE + 0.5·Dice."""

    def __init__(self, losses, weights):
        super().__init__()
        assert len(losses) == len(weights)
        self.losses = nn.ModuleList(losses)
        self.weights = list(weights)

    def forward(self, logits, mask):
        return sum(w * l(logits, mask) for w, l in zip(self.weights, self.losses))


def build_loss(name: str, **kw) -> nn.Module:
    """Tạo loss theo tên trong config: bce | dice | focal | tversky | bce_dice | focal_dice.

    kw (tùy chọn) để ghi đè siêu tham số, ví dụ build_loss("tversky", alpha=0.5, beta=0.5).
    """
    name = name.lower()
    if name == "bce":
        return BCELoss()
    if name == "dice":
        return DiceLoss(**kw)
    if name == "focal":
        return FocalLoss(**kw)
    if name == "tversky":
        return TverskyLoss(**kw)
    if name == "bce_dice":
        return ComboLoss([BCELoss(), DiceLoss()], [0.5, 0.5])
    if name == "focal_dice":
        return ComboLoss([FocalLoss(), DiceLoss()], [0.5, 0.5])
    raise ValueError(f"Loss không hợp lệ: {name!r}. Chọn một trong {LOSS_NAMES}")

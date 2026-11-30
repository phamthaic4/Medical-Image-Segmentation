"""Kiểm tra "overfit 1 batch" (việc ngày 21/11 của C, mốc M1 ngày 23/11).

Ý tưởng: lấy ĐÚNG MỘT batch ảnh train (không augmentation) rồi train lặp đi lặp lại chỉ trên batch đó.
Nếu pipeline đúng (ảnh khớp mask, loss đúng, gradient chảy, optimizer cập nhật) thì mô hình phải
"học thuộc" được batch này: loss → gần 0 và Dice → gần 1.
Nếu Dice không lên được ~1 thì có lỗi ở đâu đó (mask lệch ảnh, loss sai dấu, quên optimizer.step, ...),
nên phải sửa trước khi tốn hàng giờ GPU để train thật.

Cách chạy (từ thư mục gốc repo):
    python scripts/overfit_one_batch.py --config configs/debug.yaml                      # dữ liệu giả
    python scripts/overfit_one_batch.py --config configs/base.yaml --set model.name=unet  # Kvasir + U-Net của A
Kết quả: in loss/Dice theo bước, lưu hình runs/_overfit/{exp}.png (ảnh | mask thật | dự đoán).
"""
import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.losses import build_loss  # noqa: E402
from src.train import apply_overrides, build_loaders, build_model_from_cfg, compute_metrics, load_config  # noqa: E402
from src.utils.seed import seed_everything  # noqa: E402

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


def save_figure(batch, logits, path, n=4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n = min(n, batch["image"].size(0))
    fig, ax = plt.subplots(n, 3, figsize=(7.5, 2.5 * n), squeeze=False)
    for i in range(n):
        img = batch["image"][i].cpu()
        img = (img * STD + MEAN) if img.min() >= -3 else img  # bỏ chuẩn hóa ImageNet để hiển thị
        img = (img - img.min()) / (img.max() - img.min() + 1e-8)
        pred = (torch.sigmoid(logits[i, 0].float()) > 0.5).cpu()
        for j, (im, title) in enumerate([(img.permute(1, 2, 0), batch["id"][i]),
                                         (batch["mask"][i, 0].cpu(), "mask thật"), (pred, "dự đoán")]):
            ax[i, j].imshow(im, cmap=None if j == 0 else "gray")
            ax[i, j].set_title(title, fontsize=8)
            ax[i, j].axis("off")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=100)
    plt.close(fig)


def overfit(cfg, steps=300, lr=1e-3, batch_size=8, target=0.95, fig_path=None):
    seed_everything(cfg["seed"])
    cfg["data"]["aug"] = "none"  # tắt augmentation: phải là cùng 1 batch y hệt mỗi bước
    cfg["train"]["batch_size"] = batch_size
    device = torch.device(cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu"))
    batch = next(iter(build_loaders(cfg)[0]))
    x, y = batch["image"].to(device), batch["mask"].to(device)
    model = build_model_from_cfg(cfg).to(device).train()
    loss_fn = build_loss(cfg["loss"])
    opt = torch.optim.Adam(model.parameters(), lr=lr)  # không weight decay, không scheduler: chỉ cần học thuộc

    print(f"Overfit 1 batch: {x.shape[0]} ảnh {tuple(x.shape[2:])}, model={cfg['model']['name']}, "
          f"loss={cfg['loss']}, lr={lr}, device={device}")
    dice = 0.0
    for step in range(1, steps + 1):
        logits = model(x)
        loss = loss_fn(logits, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        dice = compute_metrics(logits.detach(), y)["dice"].mean().item()
        if step == 1 or step % max(1, steps // 10) == 0 or step == steps:
            print(f"  bước {step:4d} | loss {loss.item():.4f} | Dice {dice:.4f}")
    ok = dice >= target
    print(("ĐẠT" if ok else "CHƯA ĐẠT") + f": Dice cuối = {dice:.4f} (cần ≥ {target})")
    if fig_path:
        save_figure(batch, logits.detach(), Path(fig_path))
        print(f"Đã lưu hình: {fig_path}")
    return dice


def main(argv=None):
    ap = argparse.ArgumentParser(description="Kiểm tra pipeline bằng cách overfit 1 batch.")
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], metavar="KHOA=GIA_TRI")
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--target", type=float, default=0.95, help="Dice tối thiểu để coi là đạt")
    args = ap.parse_args(argv)
    cfg = apply_overrides(load_config(args.config), args.set)
    cfg["train"]["num_workers"] = 0
    fig = ROOT / "runs" / "_overfit" / f"{cfg['exp']}.png"
    dice = overfit(cfg, args.steps, args.lr, args.batch_size, args.target, fig)
    sys.exit(0 if dice >= args.target else 1)


if __name__ == "__main__":
    main()

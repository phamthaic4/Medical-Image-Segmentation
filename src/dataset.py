"""KvasirDataset và get_dataloaders (chữ ký chốt theo §7.2 của kế hoạch).

Mỗi batch là dict:
    "image": FloatTensor B×3×H×W (đã chuẩn hóa ImageNet)
    "mask" : FloatTensor B×1×H×W (giá trị {0., 1.})
    "id"   : list[str]
"""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from torch.utils.data import DataLoader, Dataset

try:
    from src.transforms import get_eval_tf, get_train_tf
except ImportError:  # chạy trực tiếp từ trong src/
    from transforms import get_eval_tf, get_train_tf


class KvasirDataset(Dataset):
    def __init__(self, split, root="data/raw/Kvasir-SEG", splits_csv="data/splits/splits.csv",
                 img_size=256, aug="basic"):
        assert split in {"train", "val", "test"}
        df = pd.read_csv(splits_csv)
        self.ids = df.loc[df["split"] == split, "id"].tolist()
        self.root = Path(root)
        # chỉ tập train mới augment; val/test luôn dùng transform đánh giá
        self.tf = get_train_tf(aug, img_size) if split == "train" else get_eval_tf(img_size)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        id_ = self.ids[i]
        img = np.array(Image.open(self.root / "images" / f"{id_}.jpg").convert("RGB"))
        mask = np.array(Image.open(self.root / "masks" / f"{id_}.jpg").convert("L"))
        mask = (mask > 127).astype(np.uint8)  # nhị phân hóa trước khi resize/augment
        out = self.tf(image=img, mask=mask)
        m = out["mask"].unsqueeze(0).float()
        assert set(m.unique().tolist()) <= {0.0, 1.0}, f"mask {id_} có giá trị lạ"
        return {"image": out["image"].float(), "mask": m, "id": id_}


def get_dataloaders(cfg):
    """cfg là dict theo mẫu config.yaml (§7.3). Trả về (train, val, test) loader."""
    d, bs = cfg["data"], cfg["train"]["batch_size"]
    kw = dict(root=d.get("root", "data/raw/Kvasir-SEG"), splits_csv=d["splits"], img_size=d["img_size"])
    seed = cfg.get("seed", 0)
    nw = cfg["train"].get("num_workers", 2)

    import torch
    g = torch.Generator().manual_seed(seed)
    train = DataLoader(KvasirDataset("train", aug=d.get("aug", "basic"), **kw), batch_size=bs,
                       shuffle=True, num_workers=nw, drop_last=False, generator=g, pin_memory=True)
    val = DataLoader(KvasirDataset("val", **kw), batch_size=bs, shuffle=False, num_workers=nw, pin_memory=True)
    test = DataLoader(KvasirDataset("test", **kw), batch_size=bs, shuffle=False, num_workers=nw, pin_memory=True)
    return train, val, test

"""Cố định seed cho random, numpy, torch và cudnn để chạy lại ra cùng kết quả (§4.2)."""
import os
import random

import numpy as np
import torch


def seed_everything(seed: int, deterministic: bool = True) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # deterministic=True: chậm hơn một chút nhưng lặp lại được.
    # Một số phép trên GPU (ví dụ upsample bilinear lúc backward) vẫn có thể lệch rất nhỏ giữa các lần chạy.
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic

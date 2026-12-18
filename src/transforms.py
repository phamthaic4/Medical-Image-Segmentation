"""Augmentation cho Kvasir-SEG (3 mức: none | basic | strong).

Hình học áp đồng thời cho ảnh và mask (mask dùng nearest); biến đổi màu chỉ áp cho ảnh.
Ảnh được resize về img_size (bilinear), mask về img_size (nearest), rồi chuẩn hóa ImageNet.
"""
import albumentations as A
import cv2
from albumentations.pytorch import ToTensorV2

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def _resize(size):
    return A.Resize(size, size, interpolation=cv2.INTER_LINEAR, mask_interpolation=cv2.INTER_NEAREST)


def _finish():
    return [A.Normalize(mean=MEAN, std=STD), ToTensorV2()]


def get_train_tf(level="basic", img_size=256):
    assert level in {"none", "basic", "strong"}, f"aug level không hợp lệ: {level}"
    ops = [_resize(img_size)]
    if level in {"basic", "strong"}:
        ops += [
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.Affine(
                rotate=(-30, 30), scale=(0.9, 1.1), translate_percent=(-0.06, 0.06),
                interpolation=cv2.INTER_LINEAR, mask_interpolation=cv2.INTER_NEAREST,
                border_mode=cv2.BORDER_CONSTANT, fill=0, fill_mask=0, p=0.5,
            ),
            A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        ]
    if level == "strong":
        ops += [A.OneOf([A.GaussianBlur(blur_limit=(3, 7)), A.GaussNoise(std_range=(0.02, 0.1))], p=0.5)]
    return A.Compose(ops + _finish())


def get_eval_tf(img_size=256):
    return A.Compose([_resize(img_size)] + _finish())

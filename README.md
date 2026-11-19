# Medical-Image-Segmentation

Bài tập lớn Học sâu — Đề tài 2: phân đoạn ảnh y tế (Kvasir-SEG), so sánh CNN (U-Net) và Transformer (SegFormer), kèm SAM zero-shot.
Kế hoạch chi tiết: [KeHoach_BTL_PhanDoanAnhYTe_Final.md](KeHoach_BTL_PhanDoanAnhYTe_Final.md).

## 1. Cài môi trường

Yêu cầu Python 3.10+ (đã chạy thử với 3.13). Chạy từ thư mục gốc repo.

```powershell
# Windows (PowerShell)
python -m venv medical_venv
.\medical_venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m ipykernel install --user --name medical-venv --display-name "Medical Venv"   # để mở notebook
```

```bash
# Linux / macOS
python -m venv medical_venv
source medical_venv/bin/activate
pip install -r requirements.txt
python -m ipykernel install --user --name medical-venv --display-name "Medical Venv"
```

> `medical_venv/` đã nằm trong `.gitignore`, không commit. Khi mở notebook, chọn kernel **Medical Venv**.
> Bản `torch` mặc định có thể là CPU. Nếu có GPU NVIDIA, cài bản CUDA theo hướng dẫn tại https://pytorch.org/get-started/locally/ rồi mới cài phần còn lại.

## 2. Tải dữ liệu Kvasir-SEG

Dữ liệu **không** được commit lên git (`data/raw/` nằm trong `.gitignore`). Mỗi người tự tải về máy.

1. Tải file zip (~46 MB) từ trang chính thức: https://datasets.simula.no/kvasir-seg/ (trực tiếp: https://datasets.simula.no/downloads/kvasir-seg.zip).
2. Giải nén vào `data/raw/` sao cho có đúng cấu trúc:

```
data/raw/Kvasir-SEG/
├── images/   # 1000 ảnh .jpg
└── masks/    # 1000 mask .jpg (cùng tên với ảnh)
```

Hoặc dùng PowerShell:

```powershell
New-Item -ItemType Directory -Force data\raw | Out-Null
Invoke-WebRequest https://datasets.simula.no/downloads/kvasir-seg.zip -OutFile data\raw\kvasir-seg.zip
Expand-Archive data\raw\kvasir-seg.zip -DestinationPath data\raw
```

Kiểm tra nhanh (phải ra 1000 và 1000):

```powershell
(Get-ChildItem data\raw\Kvasir-SEG\images).Count; (Get-ChildItem data\raw\Kvasir-SEG\masks).Count
```

## 3. Chia tập dữ liệu

`data/splits/splits.csv` (800/100/100, seed 42) **đã được commit**, mọi người dùng chung, **không tự chia lại**.
Nếu cần tạo lại để kiểm tra (kết quả phải giống hệt):

```powershell
python scripts/make_splits.py
```

Script cũng kiểm tra mỗi ảnh có đúng một mask cùng tên và cùng kích thước.

## 4. Kiểm tra pipeline dữ liệu

```powershell
python tests/test_dataset.py     # in "OK" nếu dataloader đúng shape, mask chỉ {0,1}
```

Dùng trong code (chữ ký đã chốt ở §7.2 của kế hoạch):

```python
from src.dataset import get_dataloaders
train, val, test = get_dataloaders(cfg)   # batch: {"image": B×3×H×W, "mask": B×1×H×W, "id": list[str]}
```

`cfg` theo mẫu `config.yaml` trong kế hoạch (§7.3), cần các khóa `data.img_size`, `data.aug` (`none|basic|strong`), `data.splits`, `train.batch_size`.

## 5. Cấu trúc repo

```
configs/      cấu hình huấn luyện
data/raw/     dữ liệu thô (không commit)
data/splits/  splits.csv (commit)
notebooks/    eda.ipynb
scripts/      make_splits.py, ...
src/          dataset.py, transforms.py, models/, losses.py, metrics.py, train.py, ...
tests/        test nhanh
results/      kết quả, hình (figures/)
server/ web/  demo FastAPI + Next.js
report/       báo cáo ACL
```

## 6. Quy ước git

- Làm việc trên nhánh cá nhân (`thai`, ...), mở Pull Request vào `dev`, khi ổn mới merge `main`.
- **Không commit** dữ liệu, checkpoint (`*.pth`, `runs/`) hay thư mục venv.
- Commit mỗi ngày, thông điệp rõ ràng.

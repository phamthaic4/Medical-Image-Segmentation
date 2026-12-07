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

## 7. Phần việc riêng theo thành viên

### Phần CNN (E1, E2) và Backend FastAPI của A (Thái)

- **Mô hình:** `src/models/unet.py` (M1 — U-Net tự cài, 31,04M tham số) và `src/models/unet_r34.py` (M2 — U-Net + ResNet34 ImageNet qua `segmentation-models-pytorch`, 24,44M tham số), đăng ký qua `src/models/__init__.py`.
- **Chạy thực nghiệm E1 & E2 (trên GPU local hoặc Kaggle qua `notebooks/run_e1_e2_kaggle.ipynb`):**
  ```bash
  python scripts/run_a_queue.py --stages e2 e1 --seeds 0 1 2 --no-wandb
  python scripts/plot_a_figures.py   # sinh hình learning curve, Bảng 2x2 và phân tích lỗi
  python scripts/build_results_final.py   # results_final.csv (E1–E7) + kiểm định Wilcoxon theo cặp
  ```
  Log huấn luyện từng epoch của 9 run (E1, E2, dò LR E1) được lưu tại `results/a_track/logs/`.
- **Kết quả chính (3 seed, 100 ảnh test Kvasir-SEG, 256×256, ngưỡng 0,5):**
  - **E1 (U-Net scratch, `lr=3e-4`):** Test Dice **0.8624 ± 0.0209**, Test IoU **0.7844 ± 0.0268**.
  - **E2 (U-Net-R34 pretrained, `lr=1e-4`):** Test Dice **0.8978 ± 0.0147**, Test IoU **0.8376 ± 0.0197**.
  - Chi tiết bảng tổng hợp: [`results/a_track/tables.md`](results/a_track/tables.md), [`results/a_track/worst10_cnn.csv`](results/a_track/worst10_cnn.csv), hình tại `results/figures/a_track/` và nháp báo cáo cuối tại [`report/thai/sections_3_1_4_5_1.md`](report/thai/sections_3_1_4_5_1.md).
- **Chạy Backend FastAPI local (`server/`):**
  Đặt checkpoint (`unet_best.pth`, `unet_r34_best.pth`, `segformer_best.pth`) vào `server/checkpoints/` rồi chạy từ thư mục gốc repo:
  ```powershell
  .\medical_venv\Scripts\uvicorn server.app:app --reload --port 7860
  ```
  Endpoint: `GET /health`, `GET /models`, `POST /predict` (`file`, `model`, `threshold`). Chi tiết: [`server/README.md`](server/README.md).

### Phần Training loop, Loss (E5), Augmentation (E7) và SAM (E6) của C (Linh)

- **Vòng lặp huấn luyện chung — `src/train.py`:** dùng cho mọi mô hình CNN. AdamW (weight decay 1e-4), warmup 3 epoch rồi cosine (cập nhật mỗi bước), AMP fp16 + `GradScaler`, tối đa 100 epoch, batch 16, dừng sớm khi val Dice không tăng sau 15 epoch. Lưu `best.pth` (val Dice cao nhất) và `last.pth` (để `--resume`); test chỉ chạy một lần trên `best.pth` và ghi 1 dòng vào `results/results.csv`.
  ```powershell
  python src/train.py --config configs/debug.yaml                                   # chạy thử với dữ liệu giả, không cần Kvasir
  python src/train.py --config configs/e5_unet_r34_tversky.yaml --set seed=1 optim.lr=1e-4
  python src/train.py --config configs/e5_unet_r34_tversky.yaml --set seed=1 --resume  # chạy tiếp khi bị ngắt
  ```
  Config kế thừa `configs/base.yaml` qua khoá `base:` và chỉ ghi phần khác, nên mỗi thí nghiệm khác mốc E2 đúng một yếu tố. `--set khoá=giá_trị` ghi đè bất kỳ khoá nào.
- **Hàm loss — `src/losses.py`:** `build_loss(name)` với `bce | dice | focal | tversky | bce_dice | focal_dice`. Dice và Tversky tính theo từng ảnh rồi lấy trung bình; mọi loss nhận logits chưa sigmoid và tính ở float32 (an toàn với AMP). Focal: γ = 2, α = 0,25. Tversky: α = 0,3 (FP), β = 0,7 (FN).
- **Chạy toàn bộ E5 + E7:**
  ```powershell
  python scripts/run_c_queue.py --lr 1e-4     # bỏ --lr để tự dò LR {3e-4, 1e-4, 3e-5} trên val
  python scripts/summarize_c.py              # sinh results/c_track/tables.md
  ```
  Hàng đợi an toàn khi bị ngắt: run đã có trong `results.csv` thì bỏ qua, run dở thì tự `--resume`.
- **SAM zero-shot — `src/sam_eval.py`:** `facebook/sam-vit-base` qua Hugging Face, không fine-tune. Prompt sinh từ mask thật: hộp GT, hộp nhiễu ±10% (3 seed), một điểm sâu nhất trong polyp (distance transform). Image encoder chạy một lần mỗi ảnh, embedding dùng lại cho mọi prompt.
  ```powershell
  python src/sam_eval.py --prompt box --limit 5                    # thử nhanh 5 ảnh (lần đầu tải ~375 MB)
  python src/sam_eval.py --prompt all --seeds 0 1 2 --save-vis 6   # E6 đầy đủ, ~3 phút trên GPU
  ```
  Vì prompt lấy từ ground truth, kết quả E6 là **cận trên lạc quan**, không so sánh ngang hàng với mô hình có giám sát.
- **Kết quả chính (100 ảnh test, mean ± std qua 3 seed):**
  - **E5:** Tversky Dice **0.9005 ± 0.0072**, Recall **0.9417** (cao nhất); Focal Precision **0.9392** (cao nhất); mốc BCE+Dice 0.8978 ± 0.0147; Dice 0.8874 ± 0.0125.
  - **E7 (1 seed):** none 0.8852 · basic 0.8841 · strong 0.8776 — chênh nhỏ hơn nhiễu giữa seed.
  - **E6:** hộp GT **0.9158** · hộp nhiễu 0.8733 ± 0.0143 · một điểm 0.5755.
  - Bảng đầy đủ: [`results/c_track/tables.md`](results/c_track/tables.md); nháp báo cáo cuối: [`report/linh/sections_abs_1_3_3_3_4_5_3_6.md`](report/linh/sections_abs_1_3_3_3_4_5_3_6.md).
- **Test:** `$env:PYTHONPATH="."; python -m pytest -q tests/test_losses.py tests/test_train.py tests/test_sam_eval.py`
- **Demo web — `web/` (Next.js 16 + TypeScript + Tailwind):** 3 trang *Phân đoạn* (upload/ảnh mẫu, chọn mô hình, ngưỡng τ, overlay mask, heatmap, Dice so với GT), *So sánh mô hình* (2–3 mô hình cạnh nhau + độ đồng thuận) và *Benchmark* (kết quả E1–E7, SAM, kiểm định theo cặp — tĩnh, không cần backend). Gồm cả phần lõi của B và phần phụ của C (§8.4).
  ```powershell
  .\run_demo.bat                       # chạy demo local: backend :7860 + web http://localhost:3000
  .\run_demo.bat -Public              # như trên + link công khai https://….trycloudflare.com (không cần tài khoản)
  python scripts/export_web_data.py    # sinh lại ảnh mẫu + số liệu Benchmark khi kết quả thay đổi
  ```
  Deploy theo §8: backend lên Hugging Face Space bằng `python scripts/deploy_space.py --checkpoints server/checkpoints`, frontend lên Vercel bằng `scripts\deploy_web.ps1 -ApiUrl <URL Space>`; chưa có tài khoản thì `run_demo.bat -Public` cho link công khai từ chính máy chạy demo; `run_demo.bat` là phương án dự phòng chạy local. Hướng dẫn từng bước, checklist trước giờ thuyết trình và kịch bản video demo dự phòng: [`web/README.md`](web/README.md).

### Phần Transformer (E3, E4) của B (Long)

Phần Transformer của Long (B) nằm trong [`tracks/long/`](tracks/long/README.md): model, trainer, cấu hình và test riêng. Xem hướng dẫn chạy và theo dõi log tại đó.

Dataset, transforms, metrics và split dùng chung vẫn nằm ở `src/` và `data/` để CNN/Transformer dùng cùng chuẩn đánh giá. Log/checkpoint riêng của Long nằm tại `runs/long/` (không commit).

### Điều chỉnh huấn luyện của B — cập nhật 22/11/2026

| Nội dung | Kế hoạch ban đầu | Thực tế của Long |
| --- | --- | --- |
| Tổ chức train | Trainer chung `src/train.py` do C phụ trách | Trainer PyTorch riêng `tracks/long/train.py`, model/config/test trong cùng track; wrapper tại `src/models/segformer.py` giữ đường dẫn tích hợp |
| Tìm LR E3 | `0.0003`, `0.0001`, `0.00003`; seed 0, tối đa 40 epoch | Đã thử `0.0001`, `0.0003`, `0.0005`, `0.001`; tạm bỏ `0.00003`; chọn LR đỉnh `0.0003` theo val Dice |
| Run chính E3 | Tối đa 100 epoch, seed 0/1/2 | Đã hoàn tất cả lịch 100 và lịch 40 với đủ 3 seed; hiện chọn lịch 40, patience 15; tận dụng seed 0 từ lượt tìm LR |
| Theo dõi và xuất kết quả | W&B và `results/results.csv` | Đã có log CSV/console, config, summary, best/last checkpoint local; chưa tích hợp W&B, resume tự động hoặc CSV kết quả chung |

Các yếu tố giữ nguyên: SegFormer-B2, encoder ImageNet `nvidia/mit-b2` ở E3
(decoder khởi tạo mới), split 800/100/100, ảnh 256×256, augmentation basic,
loss `0.5 BCEWithLogits + 0.5 Dice`, AdamW (weight decay `1e-4`), cosine,
warmup 3 epoch, AMP trên CUDA và chọn checkpoint theo val Dice. Batch thực tế là 4,
phù hợp ngoại lệ SegFormer 4–8 trong kế hoạch. BCE+Dice đã thuộc kế hoạch chung,
không phải thay đổi loss mới.

| Giao thức E3, LR 0.0003, seed 0/1/2 | Val Dice (mean ± sample std) | Val IoU tại best Dice | Tổng phút train |
| --- | --- | --- | ---: |
| Lịch 40 epoch — hiện chọn | **0.908140 ± 0.015113** | **0.846868 ± 0.019128** | 42.28 |
| Lịch 100 epoch — giữ để đối chiếu | 0.896799 ± 0.011160 | 0.831240 ± 0.021359 | 57.59 |

Đây là **validation**, chưa có điểm test. Thay budget cũng thay lịch cosine;
warmup cùng seed chưa trùng hoàn toàn giữa run, nên chưa cô lập được tác động
của scheduler. Lịch 40 có std cao hơn; không kết luận ổn định hơn hay có ý nghĩa
thống kê từ 3 seed. Cần thống nhất giao thức và ngân sách tìm kiếm với track CNN
trước bảng so sánh cuối, rồi khóa giao thức trước khi đánh giá test.
Chi tiết và lịch sử quyết định: [PLAN_PROPOSAL.md](tracks/long/PLAN_PROPOSAL.md).

### Tiến độ B — cập nhật 23/11/2026

| Hạng mục | Trạng thái | Mốc kế hoạch |
| --- | --- | --- |
| Metrics + unit test | Có code; 3 test metrics cùng test evaluator/trainer/visualizer đã qua trên Colab | 19/11 |
| Wrapper SegFormer-B2 | Có pretrained/scratch; cả hai đã forward và train thật | 20/11 |
| E3 pretrained | Xong train 9 run; chọn LR 0.0003, lịch 40. Test GPU đủ 3 seed đã hoàn tất, Dice 0.892346 ± 0.015059; artifact CPU đã khôi phục và xác minh sau khi runtime cũ kết thúc | 30/11 |
| E4 scratch | Hoàn tất 3 LR và 3 seed; chọn LR 0.0001, budget 100. Test GPU đủ 3 seed đã hoàn tất, Dice 0.794711 ± 0.015694; artifact CPU đã khôi phục và xác minh | 01/12 |
| `evaluate.py`, `visualize.py` | Đã có code, test và kết quả thật cho cả 3 seed E4: CSV từng ảnh, curve, overlay và TP/FP/FN trên validation | 24/11 |
| Khung ACL, nội dung báo cáo và slide của B | Đã có nháp Markdown §2/§3.2/§4.3 và phân tích E3/E4; chưa ghép template ACL hoặc làm slide | Theo lịch nhóm |
| Frontend Next.js lõi | Đã có trong `web/` (Linh làm cùng phần so sánh/Benchmark của C, 07/12) | 30/11 |
| Test và tổng hợp | E3/E4 đủ 3 seed, 600 ảnh test; đã rà soát 25 ảnh worst-10 duy nhất, phân loại lỗi và tạo 8 Grad-CAM. Bảng 2×2 toàn nhóm còn chờ; ISIC tùy chọn | 02/12 |

Ưu tiên: bàn giao kết quả test đã xác minh; hoàn thiện khung ACL và frontend lõi, rồi phân tích với track CNN. Danh sách đầy đủ việc còn lại sau đối chiếu toàn bộ kế hoạch ở [README Long](tracks/long/README.md#đối-chiếu-toàn-bộ-kế-hoạch-việc-b-còn-lại--23112026).
Config E4 hiện mặc định 40 epoch phục vụ tìm LR; run chính theo kế hoạch gốc
phải truyền `--epochs 100` nếu chưa có quyết định điều chỉnh riêng cho E4.
Code B mới hiện còn untracked trên nhánh `long`; cần đưa vào commit/PR để bàn giao.

Đã có pipeline `python tracks/long/run_e4.py`: tìm đủ 3 LR ở 40 epoch, chọn
theo validation rồi train 3 seed ở 100 epoch, eval validation và vẽ hình.
E4 đã chạy trên Colab vì import SegFormer ở môi trường Windows local bị
Application Control chặn DLL phụ thuộc; GPU local khả dụng nhưng model chưa nạp được. Chi tiết lệnh và giới hạn
được ghi trong [README của Long](tracks/long/README.md#evaluate-và-visualize--cập-nhật-22112026).

Đã chuẩn bị cách chạy trên GPU remote qua
[`E4_remote.ipynb`](tracks/long/notebooks/E4_remote.ipynb) cho Colab/Kaggle;
gói code và dữ liệu tạo bằng `python tracks/long/build_remote_bundle.py --with-data`.
Xem [hướng dẫn remote](tracks/long/README.md#chạy-trên-gpu-remote-khi-môi-trường-windows-bị-chặn).
Notebook đã chạy xong E4 trên Colab ngày 23/11/2026. Đã lưu đủ 6 run và 12 checkpoint
vào `runs/long/colab_e4_20261123/`, xác minh SHA256/CRC và kết quả validation.
Xem [bảng validation E4](results/long/e4_20261123/validation.csv),
[hình và bằng chứng](results/long/e4_20261123/README.md) và
[ghi chú Colab do lỗi Windows](tracks/long/README.md#e4-hoàn-tất-trên-colab--23112026).

Kết quả test và ghi chú CPU/GPU: [E3/E4 test ngày 23/11](results/long/test_20261123/README.md).

Đầu ra viết và phân tích B ngày 23/11: [nháp §2, §3.2, §4.3](report/long/sections_2_3_2_4_3.md),
[phân tích lỗi E3/E4](report/long/error_analysis.md), [Grad-CAM và giới hạn](report/long/gradcam.md).
Grad-CAM dùng gradient thật, GT ROI và checkpoint seed 0; không train lại. Các hình và CSV ở
`results/long/analysis_20261123/` và `results/long/gradcam_20261123/`.

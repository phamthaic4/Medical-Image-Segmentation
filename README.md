# Phân đoạn polyp nội soi trên Kvasir-SEG

**Đồ án môn Học sâu — Phân đoạn ảnh y tế**

Dự án xây dựng một pipeline hoàn chỉnh cho bài toán phân đoạn polyp trong ảnh nội soi đại tràng trên bộ dữ liệu [Kvasir-SEG](https://datasets.simula.no/kvasir-seg/): từ tiền xử lý dữ liệu, huấn luyện và đánh giá các mô hình CNN, Transformer, mô hình prompt-based (SAM), đến phân tích lỗi và một ứng dụng web cho phép chạy suy luận trực tiếp.

![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![Next.js](https://img.shields.io/badge/Next.js-16-000000?logo=next.js&logoColor=white)
![FastAPI](https://img.shields.io/badge/API-FastAPI-009688?logo=fastapi&logoColor=white)

---

## Mục lục

- [1. Tóm tắt dự án](#1-tóm-tắt-dự-án)
- [2. Cấu trúc repository](#2-cấu-trúc-repository)
- [3. Bài toán và dữ liệu](#3-bài-toán-và-dữ-liệu)
- [4. Phương pháp](#4-phương-pháp)
- [5. Thiết lập thí nghiệm](#5-thiết-lập-thí-nghiệm)
- [6. Kết quả](#6-kết-quả)
- [7. Phân tích lỗi](#7-phân-tích-lỗi)
- [8. Cài đặt và chạy dự án](#8-cài-đặt-và-chạy-dự-án)
- [9. Demo web](#9-demo-web)
- [10. Hạn chế](#10-hạn-chế)
- [11. Tài liệu tham khảo](#11-tài-liệu-tham-khảo)

---

## 1. Tóm tắt dự án

Phân đoạn polyp là bài toán dự đoán ở mức điểm ảnh: với một ảnh nội soi đầu vào, mô hình phải xác định vùng không gian mà polyp chiếm giữ. Đây là bước quan trọng hỗ trợ bác sĩ trong sàng lọc và theo dõi polyp đại tràng.

Dự án tập trung vào ba câu hỏi chính:

1. **Pretraining có quan trọng không?** So sánh mô hình huấn luyện từ đầu với mô hình dùng trọng số ImageNet.
2. **CNN hay Transformer phù hợp hơn?** So sánh U-Net và SegFormer-B2 trong cùng một giao thức đánh giá.
3. **Các yếu tố huấn luyện ảnh hưởng thế nào?** Khảo sát hàm loss, augmentation và khả năng của SAM ở chế độ zero-shot.

### Điểm nổi bật

- **Pipeline tái lập được**: cùng split, cùng tiền xử lý, cùng metric và seed cố định.
- **So sánh công bằng**: 4 mô hình chính, 3 seed, 100 ảnh test dùng chung.
- **Phân tích sâu**: ablation loss, ablation augmentation, SAM zero-shot, thống kê lỗi trên toàn bộ 100 ảnh test.
- **Kiểm định thống kê**: Wilcoxon signed-rank theo cặp trên Dice từng ảnh, hiệu chỉnh Holm.
- **Demo hoàn chỉnh**: FastAPI backend, Next.js frontend, chạy local hoặc deploy cloud.

### Kết quả nổi bật

| Mô hình | Pretrained | Test Dice | Test IoU |
| --- | --- | ---: | ---: |
| U-Net (từ đầu) | Không | 0.8624 ± 0.0209 | 0.7844 ± 0.0268 |
| **U-Net-ResNet34** | ImageNet | **0.8978 ± 0.0147** | **0.8376 ± 0.0197** |
| SegFormer-B2 | ImageNet | 0.8924 ± 0.0151 | 0.8276 ± 0.0210 |
| SegFormer-B2 (từ đầu) | Không | 0.7947 ± 0.0157 | 0.7018 ± 0.0201 |

> Pretraining là yếu tố quyết định nhất. Khi cùng pretrained, CNN và Transformer không khác biệt có ý nghĩa thống kê (p = 0.29).

---

## 2. Cấu trúc repository

```text
Medical-Image-Segmentation/
├── configs/                  # Cấu hình huấn luyện cho từng thí nghiệm
├── data/
│   ├── raw/                  # Dữ liệu Kvasir-SEG gốc (không commit)
│   └── splits/               # splits.csv: chia 800/100/100, seed 42
├── notebooks/                # EDA và notebook huấn luyện trên Kaggle/Colab
├── src/                      # Mã nguồn dùng chung
│   ├── dataset.py            # Dataset và dataloader
│   ├── transforms.py         # Tiền xử lý và augmentation
│   ├── models/               # U-Net, U-Net-ResNet34, SegFormer
│   ├── losses.py             # BCE, Dice, Focal, Tversky, kết hợp
│   ├── metrics.py            # Dice, IoU, Precision, Recall
│   ├── train.py              # Vòng lặp huấn luyện
│   ├── evaluate.py           # Đánh giá trên test
│   ├── infer.py              # Suy luận cho một ảnh
│   └── sam_eval.py           # SAM zero-shot
├── tracks/long/              # Track Transformer: train, eval, notebook remote
├── scripts/                  # Runner thí nghiệm, phân tích, vẽ hình, export
├── server/                   # FastAPI backend
├── web/                      # Next.js frontend
├── results/                  # Bảng kết quả, hình, phân tích lỗi
├── report/                   # Báo cáo cuối và slide
├── tests/                    # Kiểm thử tự động
├── run_demo.bat              # Chạy toàn bộ demo local
├── requirements.txt
└── README.md
```

**Nguyên tắc tổ chức:**

- `src/` chứa logic dùng chung, không phụ thuộc vào một thí nghiệm cụ thể.
- `configs/` chỉ chứa phần khác biệt so với `base.yaml`.
- `results/` là nguồn số liệu chính thức; mọi bảng trong README đều lấy từ đây.
- `server/` và `web/` tách biệt hoàn toàn với quá trình huấn luyện.

---

## 3. Bài toán và dữ liệu

### 3.1. Bài toán

Cho ảnh nội soi RGB kích thước bất kỳ, dự đoán mask nhị phân:

- `1`: điểm ảnh thuộc polyp.
- `0`: nền hoặc vùng không phải polyp.

Mục tiêu là tối đa hóa độ trùng khớp giữa mask dự đoán và mask do bác sĩ gán nhãn.

### 3.2. Dữ liệu Kvasir-SEG

- **Nguồn:** [Simula Research Laboratory](https://datasets.simula.no/kvasir-seg/).
- **Quy mô:** 1.000 ảnh nội soi và 1.000 mask nhị phân tương ứng.
- **Định dạng:** ảnh JPG, mask JPG nhị phân.
- **Kích thước gốc:** thay đổi, được resize về 256 × 256 khi huấn luyện.
- **Phân bố polyp:** nhỏ (< 5% diện tích), vừa (5–20%), lớn (> 20%).

### 3.3. Chia dữ liệu

| Tập | Số ảnh | Tỷ lệ |
| --- | ---: | ---: |
| Train | 800 | 80% |
| Validation | 100 | 10% |
| Test | 100 | 10% |

- Split cố định tại `data/splits/splits.csv`, seed `42`.
- Tái tạo bằng: `python scripts/make_splits.py`.
- Không sử dụng test trong quá trình chọn mô hình hay dò learning rate.

### 3.4. Tiền xử lý và augmentation

- Resize về `256 × 256`.
- Chuẩn hóa theo mean/std ImageNet cho mô hình pretrained.
- **Basic augmentation:** lật ngang, lật dọc, affine (xoay ±30°, scale 0.9–1.1, dịch chuyển ±6%), thay đổi độ sáng/tương phản ±20%.
- **Strong augmentation:** thêm ngẫu nhiên Gaussian blur hoặc Gaussian noise.
- Mask được resize bằng nearest-neighbor để giữ giá trị nhị phân.

---

## 4. Phương pháp

### 4.1. Các mô hình

#### U-Net (từ đầu)

- Kiến trúc encoder–decoder đối xứng cổ điển.
- Số tham số: **31,04M**.
- Không dùng pretrained weights.
- Phù hợp làm baseline để đo giá trị của pretraining.

#### U-Net-ResNet34

- Encoder ResNet-34 pretrained trên ImageNet.
- Decoder U-Net khởi tạo mới.
- Số tham số: **24,44M**.
- Là mô hình supervised tốt nhất trong dự án.

#### SegFormer-B2

- Kiến trúc Transformer phân cấp với lightweight MLP decoder.
- Số tham số: **27,35M**.
- Hai biến thể:
  - **Pretrained:** encoder `nvidia/mit-b2` từ ImageNet.
  - **From scratch:** khởi tạo ngẫu nhiên toàn bộ.

#### SAM ViT-B (zero-shot)

- `facebook/sam-vit-base`, không fine-tune.
- Prompt sinh từ ground truth:
  - Hộp bao quanh polyp.
  - Hộp nhiễu ±10% (3 seed).
  - Một điểm nằm sâu nhất trong polyp.
- Kết quả SAM với prompt từ GT là **cận trên lạc quan**, không so sánh ngang hàng với mô hình supervised.

### 4.2. Hàm loss

| Loss | Mô tả | Trọng số |
| --- | --- | --- |
| BCE | Binary cross-entropy trên logits | — |
| Dice | 1 − Dice coefficient, tính theo từng ảnh | — |
| Focal | BCE có trọng số theo độ khó | γ = 2, α = 0.25 |
| Tversky | Cân bằng FP/FN | α = 0.3 (FP), β = 0.7 (FN) |
| BCE + Dice | Kết hợp 0.5 BCE + 0.5 Dice | Mặc định |

### 4.3. Huấn luyện

- **Optimizer:** AdamW, weight decay `1e-4`.
- **Scheduler:** warmup 3 epoch, sau đó cosine.
- **AMP:** fp16 trên GPU.
- **Batch size:** 16 cho CNN, 4 cho SegFormer.
- **Số epoch tối đa:** 100 (CNN), 40 (SegFormer pretrained).
- **Early stopping:** dừng khi val Dice không tăng sau 15 epoch.
- **Checkpoint:** lưu `best.pth` theo val Dice và `last.pth` để resume.

### 4.4. Đánh giá

- **Metrics:** Dice, IoU, Precision, Recall.
- **Ngưỡng:** xác suất ≥ 0.5 được coi là polyp.
- **Đánh giá:** chỉ chạy một lần trên test với checkpoint tốt nhất theo validation.
- **Thống kê:** mean ± std qua 3 seed.
- **Kiểm định:** Wilcoxon signed-rank hai phía trên Dice từng ảnh, hiệu chỉnh Holm.

---

## 5. Thiết lập thí nghiệm

| Mã | Nội dung | Mô hình | Số seed |
| --- | --- | --- | ---: |
| E1 | Baseline CNN từ đầu | U-Net | 3 |
| E2 | CNN có pretraining | U-Net-ResNet34 | 3 |
| E3 | Transformer có pretraining | SegFormer-B2 pretrained | 3 |
| E4 | Transformer từ đầu | SegFormer-B2 scratch | 3 |
| E5 | So sánh hàm loss | U-Net, U-Net-R34, SegFormer | 3 |
| E6 | SAM zero-shot | SAM ViT-B | 0 (GT box, point), 3 (box nhiễu) |
| E7 | Ablation augmentation | U-Net-R34 | 1 |

**Biến kiểm soát:** split, kích thước ảnh, metric, ngưỡng, quy trình chọn checkpoint.

**Biến thay đổi có chủ đích:** kiến trúc, pretraining, hàm loss, augmentation.

---

## 6. Kết quả

### 6.1. Bảng 2 × 2: CNN vs Transformer, pretrained vs scratch

| Mô hình | Pretrain | Val Dice | Test Dice | Test IoU | Precision | Recall | Tham số |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| E1 — U-Net | Không | 0.8645 ± 0.0155 | 0.8624 ± 0.0209 | 0.7844 ± 0.0268 | 0.8790 | 0.8909 | 31.04M |
| **E2 — U-Net-R34** | ImageNet | **0.8988 ± 0.0022** | **0.8978 ± 0.0147** | **0.8376 ± 0.0197** | 0.8931 | 0.9323 | 24.44M |
| E3 — SegFormer-B2 | ImageNet | 0.9081 ± 0.0151 | 0.8924 ± 0.0151 | 0.8276 ± 0.0210 | 0.9003 | 0.9175 | 27.35M |
| E4 — SegFormer-B2 | Không | 0.7844 ± 0.0086 | 0.7947 ± 0.0157 | 0.7018 ± 0.0201 | 0.8188 | 0.8347 | 27.35M |

**Nhận xét:**

- Pretraining giúp CNN tăng **+0.0354 Dice** và Transformer tăng **+0.0976 Dice**.
- Khi cùng pretrained, U-Net-R34 và SegFormer-B2 chênh nhau chỉ **+0.0055 Dice** (p = 0.29).
- Khi cùng train từ đầu, CNN tốt hơn Transformer **+0.0677 Dice** (p < 0.001).

### 6.2. Kiểm định theo cặp (Wilcoxon + Holm)

| So sánh | Câu hỏi | Chênh Dice [CI 95%] | p (Holm) | Kết luận |
| --- | --- | ---: | ---: | --- |
| E2 − E1 | Pretrain cho CNN | +0.0354 [+0.0165, +0.0544] | 6.9e-05 | Có ý nghĩa |
| E3 − E4 | Pretrain cho Transformer | +0.0976 [+0.0686, +0.1309] | 2.2e-13 | Có ý nghĩa |
| E1 − E4 | CNN vs Transformer khi scratch | +0.0677 [+0.0418, +0.0975] | 1.4e-07 | Có ý nghĩa |
| E2 − E3 | CNN vs Transformer khi pretrained | +0.0055 [-0.0046, +0.0158] | 0.29 | Chưa đủ bằng chứng |

### 6.3. So sánh hàm loss

| Loss | Test Dice | Precision | Recall | Dice polyp nhỏ |
| --- | ---: | ---: | ---: | ---: |
| BCE + Dice | 0.8978 ± 0.0147 | 0.8931 | 0.9323 | 0.8576 |
| Dice | 0.8874 ± 0.0125 | 0.8924 | 0.9150 | 0.8562 |
| Focal | 0.8964 ± 0.0073 | 0.9392 | 0.8842 | 0.8489 |
| Tversky | **0.9005 ± 0.0072** | 0.8888 | **0.9417** | **0.8780** |

**Nhận xét:**

- Tversky có Dice trung bình cao nhất và Recall cao nhất.
- Focal có Precision cao nhất nhưng Recall thấp hơn.
- Khác biệt giữa các loss không lớn; BCE + Dice là lựa chọn ổn định.

### 6.4. Ablation augmentation

| Augmentation | Val Dice | Test Dice | Test IoU |
| --- | ---: | ---: | ---: |
| None | 0.8753 | **0.8852** | **0.8252** |
| Basic | **0.8971** | 0.8841 | 0.8187 |
| Strong | 0.8891 | 0.8776 | 0.8080 |

**Nhận xét:** với chỉ 1 seed, chênh lệch giữa các mức augmentation nhỏ hơn nhiễu giữa các lần huấn luyện. Chưa thể kết luận augmentation có tác động rõ rệt.

### 6.5. SAM zero-shot

| Prompt | Dice | IoU | Precision | Recall |
| --- | ---: | ---: | ---: | ---: |
| Hộp GT | **0.9158** | **0.8564** | 0.9668 | 0.8756 |
| Hộp nhiễu ±10% | 0.8733 ± 0.0143 | 0.8020 ± 0.0112 | 0.9485 | 0.8246 |
| Một điểm trong polyp | 0.5755 | 0.4957 | 0.8830 | 0.6015 |

**Nhận xét:**

- SAM với hộp GT đạt Dice 0.9158, cao hơn cả U-Net-R34.
- Tuy nhiên prompt được sinh từ ground truth, nên đây là **cận trên lạc quan**.
- Khi chỉ có một điểm, SAM giảm mạnh còn 0.5755 — cho thấy SAM rất nhạy với chất lượng prompt.

### 6.6. Hiệu năng suy luận

| Mô hình | ms/ảnh (CPU) |
| --- | ---: |
| U-Net-R34 | 2.2 |
| U-Net | 8.8 |
| SegFormer-B2 | 640 |
| SAM ViT-B | 303 |

---

## 7. Phân tích lỗi

Phân tích được thực hiện trên **toàn bộ 100 ảnh test**, 4 mô hình chính × 3 seed. Quy ước:

- **Lỗi:** Dice < 0.80.
- **Hỏng:** Dice < 0.10.
- **Thiếu vùng:** FN trội.
- **Thừa vùng:** FP trội.

### 7.1. Phân bố loại lỗi

| Mô hình | Đạt | Thiếu vùng | Thừa vùng | Lẫn lộn | Hỏng |
| --- | ---: | ---: | ---: | ---: | ---: |
| U-Net | 79.3 | 8.7 | 11.3 | 0.7 | 0.0 |
| U-Net-ResNet34 | **88.7** | 2.7 | 7.0 | 1.0 | 0.7 |
| SegFormer-B2 (pretrain) | 87.7 | 5.3 | 6.0 | 0.0 | 1.0 |
| SegFormer-B2 (từ đầu) | 68.3 | 13.3 | 13.3 | 2.0 | 3.0 |

- **61 ảnh** không mô hình nào lỗi.
- **39 ảnh** có ít nhất một mô hình lỗi.
- **7 ảnh** cả 4 mô hình đều lỗi.

### 7.2. Tỷ lệ lỗi theo kích thước polyp

| Kích thước | Số ảnh | U-Net | U-Net-R34 | SegFormer pre | SegFormer scratch |
| --- | ---: | ---: | ---: | ---: | ---: |
| Nhỏ (< 5%) | 18 | 16.7% | 13.0% | 7.4% | 40.7% |
| Vừa (5–20%) | 57 | 21.1% | 11.1% | 11.1% | 22.8% |
| Lớn (> 20%) | 25 | 22.7% | 10.7% | 18.7% | 45.3% |

### 7.3. Tỷ lệ lỗi theo đặc điểm ảnh

- Polyp **chạm mép ảnh**: tỷ lệ lỗi tăng rõ ở U-Net và SegFormer.
- **Tương phản cao**: U-Net và SegFormer pretrain lỗi nhiều hơn bất ngờ — có thể do viền polyp bị cháy sáng.
- **Độ sắc biên cao**: SegFormer pretrain tăng lỗi.
- Tương quan Spearman giữa đặc điểm ảnh và Dice đều yếu (|ρ| ≤ 0.23), chưa đủ để kết luận nhân quả.

Chi tiết đầy đủ: [`results/error_stats_100/README.md`](results/error_stats_100/README.md).

---

## 8. Cài đặt và chạy dự án

### 8.1. Yêu cầu

| Thành phần | Phiên bản |
| --- | --- |
| Python | 3.10+ |
| Node.js | 20+ (cho web demo) |
| PyTorch | 2.x |
| GPU | Tùy chọn, khuyến nghị cho huấn luyện |

### 8.2. Cài đặt Python

```powershell
# Windows PowerShell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

```bash
# Linux / macOS
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Nếu có GPU NVIDIA, cài PyTorch bản CUDA phù hợp trước theo [hướng dẫn chính thức](https://pytorch.org/get-started/locally/), sau đó cài các dependency còn lại.

### 8.3. Tải dữ liệu

Tải Kvasir-SEG tại <https://datasets.simula.no/downloads/kvasir-seg.zip> và giải nén để được cấu trúc:

```text
data/raw/Kvasir-SEG/
├── images/    # 1.000 ảnh JPG
└── masks/     # 1.000 mask JPG cùng tên
```

Sau khi giải nén, tạo hoặc kiểm tra split:

```bash
python scripts/make_splits.py
```

Kết quả mong đợi: `data/splits/splits.csv` với 800/100/100 ảnh, seed 42.

### 8.4. Kiểm tra pipeline

```bash
python tests/test_dataset.py
```

Hoặc chạy toàn bộ test:

```bash
python -m pytest -q
```

### 8.5. Huấn luyện

```bash
# Chạy thử nhanh với dữ liệu giả
python src/train.py --config configs/debug.yaml

# Huấn luyện một cấu hình cụ thể
python src/train.py --config configs/e2_unet_r34.yaml --set seed=0

# Resume khi bị ngắt
python src/train.py --config configs/e2_unet_r34.yaml --set seed=0 --resume
```

Chạy toàn bộ thí nghiệm CNN:

```bash
python scripts/run_a_queue.py --stages e2 e1 --seeds 0 1 2 --no-wandb
python scripts/run_c_queue.py --lr 1e-4
```

### 8.6. Đánh giá và tổng hợp

```bash
# Sinh bảng và hình cho track CNN
python scripts/plot_a_figures.py
python scripts/plot_cnn_figures.py

# Tổng hợp kết quả E1–E7 và kiểm định thống kê
python scripts/build_results_final.py

# Phân tích lỗi trên 100 ảnh test
python scripts/error_stats_100.py
```

### 8.7. SAM zero-shot

```bash
# Thử nhanh 5 ảnh
python src/sam_eval.py --prompt box --limit 5

# Chạy đầy đủ với 3 seed
python src/sam_eval.py --prompt all --seeds 0 1 2 --save-vis 6
```

### 8.8. Backend FastAPI

```bash
python -m uvicorn server.app:app --reload --port 7860
```

| Endpoint | Mô tả |
| --- | --- |
| `GET /health` | Trạng thái dịch vụ và mô hình |
| `GET /models` | Danh sách mô hình |
| `POST /predict` | Suy luận với `file`, `model`, `threshold` |

Chi tiết: [`server/README.md`](server/README.md).

### 8.9. Frontend Next.js

```bash
cd web
npm ci
npm run dev
```

Mở <http://localhost:3000>.

### 8.10. Chạy toàn bộ demo local

```powershell
.\run_demo.bat
```

Script khởi động cả backend (port 7860) và frontend (port 3000).

---

## 9. Demo web

Ứng dụng web gồm 3 trang:

| Trang | Chức năng |
| --- | --- |
| **Phân đoạn** | Upload ảnh hoặc chọn ảnh mẫu, chọn mô hình, điều chỉnh ngưỡng τ, xem mask/heatmap/GT, đọc Dice và latency |
| **So sánh mô hình** | Chạy 2–3 mô hình trên cùng ảnh, so sánh mask cạnh nhau và độ đồng thuận |
| **Benchmark** | Bảng kết quả E1–E7, dot-plot, Precision–Recall, Dice theo kích thước, SAM zero-shot, forest plot |

### Checkpoint cho demo

Đặt các file sau vào `server/checkpoints/`:

```text
unet_best.pth
unet_r34_best.pth
segformer_best.pth
```

Nếu thiếu checkpoint, backend có thể chạy với trọng số ngẫu nhiên nhưng kết quả sẽ không có ý nghĩa.

### Các chế độ chạy

```powershell
.\run_demo.bat              # build production rồi chạy
.\run_demo.bat -SkipBuild   # bỏ qua build, mở nhanh
.\run_demo.bat -Dev         # chế độ dev, tự reload
.\run_demo.bat -Public      # tạo link công khai qua Cloudflare Tunnel
```

Hướng dẫn chi tiết về deploy lên Hugging Face Space và Vercel: [`web/README.md`](web/README.md).

---

## 10. Hạn chế

1. **Dữ liệu nhỏ:** 1.000 ảnh là tập dữ liệu khiêm tốn so với bài toán lâm sàng thực tế.
2. **SAM dùng prompt từ GT:** kết quả SAM là cận trên lạc quan, không phản ánh khả năng tự động phát hiện polyp.
3. **Augmentation chỉ 1 seed:** ablation E7 chưa đủ độ tin cậy để kết luận.
4. **Khác biệt ngân sách huấn luyện:** SegFormer pretrained dùng 40 epoch, CNN dùng tối đa 100 epoch.
5. **Đặc điểm ảnh là proxy tự động:** phản quang, tương phản, độ sắc biên được tính bằng công thức, chưa có bác sĩ xác nhận.
6. **Chưa đánh giá trên dữ liệu ngoài:** mô hình chưa được kiểm tra trên các bộ dữ liệu polyp khác.

---

## 11. Tài liệu tham khảo

### Bài báo

- Jha, D., et al. *Kvasir-SEG: A Segmented Polyp Dataset.* MMM 2020. [Link](https://datasets.simula.no/kvasir-seg/)
- Ronneberger, O., et al. *U-Net: Convolutional Networks for Biomedical Image Segmentation.* MICCAI 2015. [arXiv](https://arxiv.org/abs/1505.04597)
- Xie, E., et al. *SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers.* NeurIPS 2021. [arXiv](https://arxiv.org/abs/2105.15203)
- Kirillov, A., et al. *Segment Anything.* ICCV 2023. [arXiv](https://arxiv.org/abs/2304.02643)

### Tài liệu nội bộ

- [Báo cáo cuối](report/baocao.pdf)
- [Slide thuyết trình](report/slide.pdf)
- [Kết quả track CNN](results/a_track/tables.md)
- [Kết quả track C](results/c_track/tables.md)
- [Kiểm định thống kê](results/stats_paired.md)
- [Phân tích lỗi](results/error_stats_100/README.md)
- [Hướng dẫn frontend](web/README.md)
- [Hướng dẫn backend](server/README.md)

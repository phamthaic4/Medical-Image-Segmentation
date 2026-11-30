# Tuần 1 (18–23/11) — Thành viên C đã làm được gì

Tài liệu ôn cho thành viên C (Vòng lặp huấn luyện, Hàm loss, SAM). Đọc kỹ: **vấn đáp có thể hỏi bất kỳ dòng code nào.**

## 0. Tổng quan

| Ngày | Việc theo kế hoạch (§9) | File | Trạng thái |
| --- | --- | --- | --- |
| 18/11 | Khung `train.py`, `configs/base.yaml`, dùng dữ liệu và mô hình giả | `configs/base.yaml`, `configs/debug.yaml` | ✅ |
| 19/11 | `losses.py`: BCE, Dice, Focal, Tversky, BCE+Dice | `src/losses.py`, `tests/test_losses.py` | ✅ 10/10 test |
| 20/11 | **Bàn giao `train.py`**: AMP, AdamW, cosine, dừng sớm, log CSV và W&B | `src/train.py`, `src/utils/seed.py`, `tests/test_train.py` | ✅ 6/6 test |
| 21/11 | Nối `dataset.py` của A vào `train.py`; overfit 1 batch | `scripts/overfit_one_batch.py` | ✅ với dữ liệu giả · ⏳ cần Kvasir thật + U-Net của A |
| 22/11 | Viết phần Loss/SAM, ghép và **nộp Proposal** | `report/proposal/proposal_draft.md` | ✅ bản nháp · ⏳ A, B sửa phần mình rồi nộp |
| 23/11 | Môi trường SAM, `sam_eval.py`, thử trên 5 ảnh | `src/sam_eval.py`, `tests/test_sam_eval.py` | ✅ code + 5/5 test · ⏳ cần tải SAM + Kvasir để chạy 5 ảnh |

Chạy toàn bộ test (từ thư mục gốc repo):

```powershell
python tests/test_losses.py
python tests/test_train.py
python tests/test_sam_eval.py
```

---

## 1. `src/losses.py` — các hàm loss (19/11)

**Nhiệm vụ:** `build_loss(name)` trả về một `nn.Module`; gọi `loss(logits, mask)` ra một số. `logits` là đầu ra thô của mô hình, **chưa qua sigmoid**.

| Tên | Công thức | Ý nghĩa |
| --- | --- | --- |
| `bce` | −[g·log p + (1−g)·log(1−p)], trung bình trên pixel | Xét từng pixel độc lập. Nền chiếm đa số nên polyp nhỏ dễ bị "chìm" |
| `dice` | 1 − (2Σpg + 1)/(Σp + Σg + 1) | Đo độ chồng lấp cả vùng, không bị nền lấn át. ε = 1 tránh chia 0 và làm mượt |
| `focal` | −α_t (1−p_t)^γ log p_t, γ=2, α=0.25 | Pixel dễ (p_t ≈ 1) có (1−p_t)² ≈ 0 nên gần như không đóng góp; dồn sức vào pixel khó (biên polyp) |
| `tversky` | 1 − TP/(TP + 0.3·FP + 0.7·FN) | β = 0.7 > α = 0.3: bỏ sót (FN) bị phạt nặng hơn báo nhầm (FP) → Recall tăng, hợp với polyp nhỏ |
| `bce_dice` | 0.5·BCE + 0.5·Dice | Loss mặc định cho E1–E4 và E7, mốc so sánh của E5 |
| `focal_dice` | 0.5·Focal + 0.5·Dice | Biến thể tùy chọn |

**Ba quyết định cần giải thích được:**
1. **Dùng `binary_cross_entropy_with_logits`** thay cho `sigmoid` rồi `BCE`. Hàm này gộp hai bước bằng log-sum-exp nên ổn định số; khi logit rất lớn, `log(sigmoid(x))` có thể ra `log(0) = −inf`.
2. **Dice và Tversky tính theo từng ảnh rồi mới lấy trung bình.** Nếu cộng dồn cả batch, một polyp to sẽ quyết định gần hết loss, polyp nhỏ trong cùng batch gần như không được học. Cách này cũng khớp với metric, vốn tính theo từng ảnh (§4.4).
3. **Ép về `float32`.** Khi bật AMP, logits ở dạng fp16 (lớn nhất khoảng 65504, độ chính xác thấp). Phép tổng trên 65536 pixel hoặc phép log dễ tràn hoặc mất chính xác.

**Test đã chứng minh:**
- Đoán đúng thì loss ≈ 0; đoán sai thì loss lớn hơn.
- Dice khớp công thức tính tay.
- Tversky với α = β = 0.5 trùng Dice.
- Tversky phạt FN nặng hơn FP.
- Focal với γ = 0 và không có α trùng BCE.
- Gradient chảy được với đầu vào fp16.

**Câu hỏi vấn đáp hay gặp:**
- *Vì sao Dice loss hợp với ảnh mất cân bằng?* Mẫu số chỉ gồm pixel dự đoán và pixel thật của polyp. Hàng chục nghìn pixel nền đúng (TN) không xuất hiện trong công thức, nên không "pha loãng" được loss.
- *Tversky với α = β = 0.5 là gì?* Chính là Dice. Với α = β = 1 thì là Jaccard (IoU).
- *Vì sao kết hợp BCE và Dice?* BCE cho gradient mượt và ổn định ngay từ đầu. Dice tối ưu trực tiếp thước đo cuối cùng, nhưng gradient có thể dao động khi vùng dự đoán còn nhỏ.

---

## 2. `configs/base.yaml` và `configs/debug.yaml` (18/11)

- `base.yaml` là toàn bộ siêu tham số của §4.2 ở một chỗ: AdamW lr 1e-4, wd 1e-4, cosine 3 epoch warmup, 100 epoch, batch 16, AMP, patience 15, loss `bce_dice`, aug `basic`.
- **Kế thừa:** config nào có dòng `base: base.yaml` thì chỉ cần ghi phần khác. Ví dụ config E5 sau này chỉ cần `loss: tversky`. Nhờ vậy các thí nghiệm chắc chắn chỉ khác đúng một yếu tố, đúng quy tắc công bằng ở §4.4.
- `debug.yaml` dùng **dữ liệu giả + mô hình giả**, chạy vài giây, để kiểm tra pipeline mà không cần Kvasir hay model của A và B.
- Viết số trong YAML có dấu chấm (`1.0e-4`). Chuẩn YAML 1.1 đọc `1e-4` thành **chuỗi**. Mình đã bắt được lỗi này khi test và cho `--set` tự đổi sang số.

---

## 3. `src/train.py` — vòng lặp huấn luyện (20/11, việc quan trọng nhất của C)

### 3.1. Chạy thế nào
```powershell
python src/train.py --config configs/debug.yaml --overwrite
python src/train.py --config configs/base.yaml --set model.name=unet seed=1 optim.lr=3e-4
python src/train.py --config configs/base.yaml --resume
```
- `--set khóa=giá_trị`: đổi tham số không cần sửa file.
- `--resume`: chạy tiếp từ `last.pth` khi Kaggle bị ngắt.
- `--overwrite`: chạy lại từ đầu. Nếu không có `--overwrite` hay `--resume`, chương trình **từ chối** ghi đè run cũ để tránh mất kết quả.
- `--no-wandb`: tắt W&B.

### 3.2. Luồng chạy
1. **Gộp config:** `base.yaml` + config thí nghiệm + `--set`. Bản đầy đủ được lưu vào `runs/{tên run}/config.yaml` để sau này biết chính xác run đó dùng gì.
2. **Cố định seed** (`src/utils/seed.py`): `random`, `numpy`, `torch`, CUDA và `cudnn.deterministic = True`.
3. **Dữ liệu:** `data.name: kvasir` gọi `get_dataloaders` của A; `fake` dùng `FakeSegDataset` (ảnh nhiễu có một hình tròn sáng).
4. **Mô hình:** `model.name: dummy` dùng `TinySegNet`; tên khác gọi `build_model` của A và B trong `src/models`.
5. **Optimizer AdamW** + **scheduler cosine có warmup**, cập nhật **mỗi bước** (iteration):
   - Warmup: LR tăng tuyến tính từ gần 0 lên LR gốc trong 3 epoch đầu. Lúc đầu trọng số còn ngẫu nhiên, gradient lớn và hỗn loạn; bước nhỏ giúp không "văng" (đặc biệt quan trọng với Transformer).
   - Cosine: sau warmup, LR giảm mượt theo nửa chu kỳ cos về 0, để cuối quá trình mô hình tinh chỉnh bằng bước nhỏ.
   - Cập nhật theo bước thay vì theo epoch giúp warmup mượt, kể cả khi mỗi epoch chỉ có 50 bước.
6. **Mỗi epoch train:**
   ```
   autocast(fp16):  logits = model(x); loss = loss_fn(logits, y)
   optimizer.zero_grad()
   scaler.scale(loss).backward()      # nhân loss với hệ số lớn để gradient fp16 không bị làm tròn về 0
   (nếu clip) scaler.unscale_(opt); clip_grad_norm_   # phải unscale TRƯỚC khi clip, nếu không ngưỡng clip sai
   scaler.step(optimizer)             # chia lại hệ số; nếu gradient có inf/NaN thì BỎ QUA bước này
   scaler.update()                    # tự giảm hệ số nếu vừa tràn, tăng dần nếu ổn
   scheduler.step()
   ```
   Nếu loss ra NaN hoặc inf, chương trình dừng ngay và gợi ý giảm LR hoặc bật `grad_clip`, thay vì chạy tiếp vô ích hàng giờ.
7. **Mỗi epoch val:** tính Dice, IoU, Precision, Recall **theo từng ảnh** rồi lấy trung bình, cùng val loss.
8. **Checkpoint và dừng sớm:**
   - Val Dice tăng → lưu `best.pth`, đặt lại bộ đếm.
   - Không tăng → bộ đếm +1; bộ đếm chạm 15 → dừng.
   - Lưu `last.pth` mỗi epoch (gồm cả trạng thái optimizer, scheduler, scaler) để `--resume` chạy tiếp y hệt.
9. **Kết thúc:**
   - Nạp lại `best.pth`, đánh giá tập **test đúng một lần**, đo **ms mỗi ảnh**.
   - Ghi một dòng vào `results/results.csv` với đủ 16 cột của §4.5.
   - Khi dò LR, đặt `train.eval_test=false` để không nhìn tập test.

### 3.3. Vì sao các chi tiết này quan trọng
- **AMP (mixed precision):** tính bằng fp16 nên nhanh gấp khoảng 2 lần và tốn ít VRAM hơn trên GPU (RTX 4060, T4). `GradScaler` chống underflow, tức gradient nhỏ bị làm tròn về 0 trong fp16. AMP chỉ bật khi chạy trên GPU.
- **Dừng sớm theo val Dice chứ không theo val loss:** Dice là thước đo cuối cùng. Loss và Dice không phải lúc nào cũng cùng chiều, nhất là với Focal.
- **Test chỉ chạy một lần, trên best theo val:** nếu chọn mô hình hay LR dựa trên test thì kết quả test bị "nhìn trộm", không còn khách quan (§4.4).
- **Chưa có code của bạn khác thì code vẫn chạy:** `metrics.py` của B chưa có nên `train.py` dùng một hàm `compute_metrics` tạm cùng công thức. B đẩy lên là tự dùng bản của B, không phải sửa gì.

### 3.4. Hai lỗi đã phát hiện và sửa nhờ test
1. `--set optim.lr=3e-4` bị YAML đọc thành chuỗi → đã tự đổi sang số.
2. Khi dừng sớm, cột `epochs` trong `results.csv` bị dư 1, vì điều kiện dừng được kiểm tra ở đầu epoch kế tiếp → đã chuyển xuống cuối epoch.

### 3.5. Test đã chứng minh (`tests/test_train.py`)
- Config kế thừa đúng; `--set` đúng kiểu dữ liệu.
- Chạy đủ: tạo đủ 4 file, mô hình học được (val Dice > 0.8), ghi `results.csv`.
- Resume chạy tiếp đúng epoch; không cho ghi đè âm thầm.
- Dừng sớm đúng lúc (LR = 0 → dừng sau 1 + patience epoch).
- **Chạy được với `dataset.py` thật của A:** test tạo một thư mục JPG giả đúng cấu trúc Kvasir, kích thước lệch nhau, và chạy với aug `strong`.
- Cả 6 loại loss, chạy trên CPU (không AMP) cũng chạy.

---

## 4. `scripts/overfit_one_batch.py` — kiểm tra overfit 1 batch (21/11)

**Ý tưởng:** lấy đúng một batch ảnh train, tắt augmentation, rồi train lặp lại 300 bước chỉ trên batch đó. Pipeline đúng thì mô hình phải "học thuộc", Dice tiến về gần 1. Không đạt nghĩa là có lỗi, ví dụ mask lệch ảnh, loss sai, quên `optimizer.step()`, hay LR quá nhỏ. Kiểm tra này rẻ, nên luôn làm **trước** khi tốn hàng giờ GPU.

Kết quả trên dữ liệu giả: Dice 0.17 → 0.97 (bước 30) → **1.00** (bước 180) → **ĐẠT**. Script lưu hình `runs/_overfit/*.png` gồm ảnh, mask thật và dự đoán để nhìn bằng mắt.

**Còn phải làm khi có dữ liệu thật và U-Net của A:**
```powershell
python scripts/overfit_one_batch.py --config configs/base.yaml --set model.name=unet
```

---

## 5. `src/sam_eval.py` — SAM zero-shot (23/11, chuẩn bị cho E6)

**Quy trình cho mỗi ảnh test:**
1. Đọc ảnh và mask **gốc**; tách mask thành các **thành phần liên thông** (polyp rời nhau). Bỏ vùng < 0.1% diện tích ảnh, thường là nhiễu nén JPEG của mask.
2. Tạo prompt cho từng vùng:
   - `box`: hộp bao sát vùng đó.
   - `box_noisy`: hộp bị dịch hoặc giãn ngẫu nhiên ±10% kích thước, có seed để lặp lại được.
   - `point`: điểm **sâu nhất** trong vùng, tìm bằng distance transform. Không dùng trọng tâm vì với polyp hình chữ C, trọng tâm có thể rơi ra ngoài polyp. Test `test_point_is_inside_even_for_c_shape` chứng minh điều này.
3. SAM tính embedding ảnh **một lần** (bước nặng, ViT-B), rồi chạy decoder nhẹ cho từng prompt với `multimask_output=False`. Mask cuối là **hợp** các mask.
4. Đưa mask dự đoán và mask thật về **256×256 bằng nearest**, rồi tính Dice, IoU, P, R giống hệt các mô hình khác.
5. Lưu `results/sam/per_image_*.csv` cho từng ảnh, in 5 ảnh SAM làm kém nhất để phân tích lỗi, ghi một dòng vào `results.csv`. Chạy `--limit` để thử nhanh thì **không** ghi vào `results.csv`.

**Vì sao phải nói rõ "cận trên lạc quan":** hộp và điểm lấy từ mask thật, tức SAM được "gợi ý đáp án" về vị trí polyp. Trong khi đó U-Net và SegFormer phải tự tìm. Vì vậy số của SAM không so ngang hàng được; nó cho biết **nếu biết chỗ polyp, SAM vẽ biên tốt đến đâu**. Phần phân tích nên tập trung vào khác biệt miền (ảnh tự nhiên so với nội soi), độ nhạy với chất lượng prompt (box so với box_noisy so với point), và các ca sai như phản quang hay biên mờ.

**Test đã chứng minh** (không cần tải SAM, dùng "SAM giả" tô kín hộp):
- Tách vùng và tạo hộp đúng toạ độ.
- Điểm luôn nằm trong polyp.
- Hộp nhiễu luôn nằm trong ảnh và lệch không quá khoảng 20%.
- Metric khớp unit test của §6.5 (TP = 800, FP = 100, FN = 200 → IoU ≈ 0.727, Dice ≈ 0.842).
- Vòng đánh giá chạy trọn và ghi đúng file.

**Còn phải làm (cần mạng):**
```powershell
pip install transformers
python src/sam_eval.py --prompt box --limit 5
```
Lần đầu chạy sẽ tải trọng số `facebook/sam-vit-base` (~375 MB). Phần gọi mô hình SAM thật **chưa được chạy thử** vì chưa tải; nếu có lỗi ở bước này, sửa trong class `SamPredictor`.

---

## 6. `report/proposal/proposal_draft.md` — Proposal (22/11)

- **Phần C viết:** §4 (Loss, Augmentation, SAM) và §6 (Phân công và lịch). Đã hoàn chỉnh.
- **Phần A và B:** C soạn sẵn từ kế hoạch; A và B sửa lại cho đúng ý mình.
- **Việc tiếp theo:**
  1. Điền tên, lớp, link repo.
  2. B chép vào template ACL và biên dịch XeLaTeX, kiểm tra ≤ 2 trang.
  3. C nộp trước hạn 22/11.

---

## 7. Danh sách việc bạn cần tự làm để đóng tuần 1

- [ ] **Commit và push** các file trên lên nhánh riêng (kế hoạch đặt là `c/train`), mở PR để **B duyệt**. Commit đều mỗi ngày được chấm ở mục "Quá trình".
- [ ] **Tải Kvasir-SEG** theo README mục 2. Khi A có `unet.py`, chạy overfit 1 batch với dữ liệu thật; mốc M1 ngày 23/11 cần mục này.
- [ ] `pip install wandb` → `wandb login` → chạy lại `debug.yaml` với `--set log.wandb_project=btl-medseg` để kiểm tra log lên W&B.
- [ ] `pip install transformers` → `python src/sam_eval.py --prompt box --limit 5`.
- [ ] Gửi Proposal nháp cho A và B; ghép bản cuối và **nộp 22/11**.
- [ ] Nhắn nhóm: `train.py` đã sẵn sàng, cách chạy ở mục 3.1. A và B chỉ cần đảm bảo `build_model(name)` trả logits B×1×H×W.
- [ ] Đọc lại tài liệu này và **tự giải thích được từng dòng** trong `train.py` và `losses.py`.

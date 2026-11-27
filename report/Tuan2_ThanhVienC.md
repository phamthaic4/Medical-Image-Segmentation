# Tuần 2 (24–30/11) — Thành viên C đã làm được gì

Tài liệu ôn tuần 2 cho C, tiếp theo `report/Tuan1_ThanhVienC.md`. Mục 6 là những việc **bạn phải tự làm**.

## 0. Tổng quan

| Ngày | Việc theo kế hoạch (§9) | File | Trạng thái |
| --- | --- | --- | --- |
| 24/11 | Hoàn thiện `sam_eval.py`; chuẩn bị config E5, E7 | `src/sam_eval.py`, `configs/e5_*.yaml`, `configs/e7_*.yaml`, `scripts/run_c_queue.py` | ✅ 6/6 test |
| 25/11 | E6: SAM hộp GT trên 100 ảnh test | `results/sam/` | ✅ Dice 0,916 |
| 26–28/11 | Nhận LR E2 từ A, chạy E5 (3 loss × 3 seed) | `scripts/run_c_queue.py` | ✅ Tự dò LR theo §4.3 (chọn 1e-4); 9 run xong. Tversky tốt nhất: Dice 0,901, Recall 0,942 |
| (sớm, hạn 01/12) | E7: aug `none`, `strong` | `scripts/run_c_queue.py` | ✅ 2 run xong; chờ mốc `basic` từ E2 của A |
| 28/11 | E6: hộp nhiễu và điểm | `results/sam/` | ✅ Hộp nhiễu 0,873 ± 0,014 (3 seed); điểm 0,576 |
| 29/11 | Hoàn tất E6; viết §Tiến độ, §Khó khăn, §Kế hoạch; ghép Milestone | `report/milestone/milestone_draft.md` | ✅ Phần C xong · ⏳ A, B điền phần mình |
| (thêm) | Gộp code A, B vào nhánh của C | merge `origin/dev` → `linh` | ✅ 30/30 test toàn repo qua |
| (thêm) | Script tổng hợp bảng cho báo cáo | `scripts/summarize_c.py` → `results/c_track/tables.md` | ✅ |

Chạy test (PowerShell, từ gốc repo):

```powershell
$env:PYTHONIOENCODING="utf-8"; $env:PYTHONPATH="."; python -m pytest -q tests
```

---

## 1. Gộp code của A và B (`git merge origin/dev`)

Nhánh `linh` của bạn trước đây chưa có `src/models/` (A) và `src/metrics.py`, `src/evaluate.py` (B). Không có chúng thì không train được U-Net-R34 cho E5/E7. Mình đã gộp `origin/dev` vào `linh` và không có xung đột. `train.py` tự nhận `metrics.py` của B thay cho bản tạm, đúng như thiết kế ở tuần 1. Ngoài ra đã cài thêm `segmentation-models-pytorch` vào `venv`.

---

## 2. `src/sam_eval.py` — bản hoàn thiện (24/11)

Thay đổi so với tuần 1:

| Thay đổi | Vì sao |
| --- | --- |
| Tách `embed(image)` và `predict(..., emb)` | Image encoder ViT-B là phần nặng (~95% thời gian). Mỗi ảnh chỉ mã hoá **1 lần**, rồi dùng chung cho mọi prompt. Chạy cả 5 biến thể chỉ tốn gần bằng 1 lần |
| `--prompt all --seeds 0 1 2` | Hộp nhiễu là ngẫu nhiên, nên chạy 3 seed nhiễu và báo mean ± std, giống quy tắc 3 seed của §4.4 |
| Cột `size_group` (nhỏ < 5%, vừa 5–20%, lớn > 20%) | Bảng theo kích thước polyp ở §5.3 |
| `summary_E6.csv`, ghi đè dòng cũ khi chạy lại | Chạy lại không làm `results.csv` bị trùng dòng |
| `--save-vis N`: lưới overlay TP xanh lá / FP đỏ / FN vàng, vẽ cả prompt | Hình định tính cho Milestone và §5.3 |
| `torch.cuda.synchronize()` trước khi bấm giờ | GPU chạy bất đồng bộ; không đồng bộ thì `ms/ảnh` đo sai, thấp hơn thực tế |

Lệnh đã chạy:

```powershell
python src/sam_eval.py --prompt all --seeds 0 1 2 --save-vis 6
```

Lệnh chạy khoảng 3 phút, log ở `runs/E6_sam_log.txt`.

---

## 3. Kết quả E6 (đã xong) — phải thuộc

| Prompt | Dice | IoU | P | R | Dice nhỏ / vừa / lớn |
| --- | --- | --- | --- | --- | --- |
| Hộp GT | **0,916** | 0,856 | 0,967 | 0,876 | 0,936 / 0,923 / 0,884 |
| Hộp nhiễu ±10% (3 seed) | 0,873 ± 0,014 | 0,802 | 0,949 | 0,825 | 0,934 / 0,897 / 0,775 |
| Điểm | 0,576 | 0,496 | 0,883 | 0,602 | 0,491 / 0,593 / 0,596 |
| *E3 SegFormer pre (B), không prompt* | 0,892 ± 0,015 | 0,828 | 0,900 | 0,917 | — |

**Năm ý phân tích (đã viết vào Milestone §5):**
1. **Prompt càng kém, Dice càng tụt:** hộp → hộp nhiễu giảm 0,04; hộp → điểm giảm 0,34. Có hộp GT, SAM chỉ hơn SegFormer có giám sát 0,023 và thắng 52/100 ảnh. Với hộp nhiễu, SAM thua (thắng 37/100 ảnh).
2. **Điểm cho kết quả hai cực:** 38 ảnh Dice > 0,85, 26 ảnh Dice < 0,1. Một điểm không nói đối tượng to đến đâu, nên SAM hay chỉ lấy một thuỳ hoặc một vùng phản quang. Vì vậy Precision cao (0,88) mà Recall thấp (0,60).
3. **Ca tệ nhất:** polyp chiếm 76% ảnh, hộp GT gần bằng cả khung hình nên không còn thông tin vị trí. Mình đã thử bật multimask: mask có điểm IoU dự đoán cao nhất còn tệ hơn (Dice 0,001). Kết luận: lỗi do prompt mơ hồ, không phải do `multimask_output=False`.
4. **Hộp nhiễu có thể làm SAM tô nhầm sang nền** khi cạnh hộp cắt ngang polyp (Dice ≈ 0 ở 2–3 ảnh mỗi seed).
5. **Khác miền:** biên mờ và phản quang trắng của ảnh nội soi; SAM học trên ảnh tự nhiên.

**Câu hỏi vấn đáp:**
- *Vì sao là "cận trên lạc quan"?* Prompt được tạo từ mask thật, tức SAM được cho biết polyp ở đâu. Khi dùng thật không có mask, nên con số thực tế chỉ có thể bằng hoặc thấp hơn. Hộp nhiễu mô phỏng bác sĩ vẽ hộp không chuẩn, và Dice giảm đúng như dự đoán.
- *SAM gồm những phần nào?* (1) Image encoder ViT-B (MAE pretrain) biến ảnh 1024×1024 thành embedding 64×64×256, chạy 1 lần mỗi ảnh. (2) Prompt encoder: điểm/hộp → positional encoding + embedding học được (hộp = 2 điểm góc). (3) Mask decoder: transformer hai chiều (token ↔ ảnh) nhẹ, cho ra mask 256×256 và điểm IoU dự đoán, rồi phóng về kích thước gốc.
- *Vì sao chọn điểm sâu nhất (distance transform) thay vì trọng tâm?* Với polyp hình chữ C, trọng tâm có thể rơi ra ngoài polyp. Test `test_point_is_inside_even_for_c_shape` chứng minh điều đó.
- *Sửa tại chỗ: đổi sang điểm ngẫu nhiên trên mask GT?* Trong `make_prompts`, nhánh `point` đổi thành: `ys, xs = np.nonzero(c); k = rng.integers(len(xs)); [float(xs[k]), float(ys[k])]` và truyền `rng` giống `box_noisy`.

---

## 4. Config E5/E7 và hàng đợi chạy (24/11)

- `configs/e5_unet_r34_{dice,focal,tversky}.yaml`: chỉ ghi `loss: …`, còn lại kế thừa `base.yaml`. Vì vậy E5 khác E2 **đúng một yếu tố** (quy tắc công bằng §4.4).
- `configs/e7_unet_r34_aug_{none,strong}.yaml`: chỉ đổi `data.aug`.
- `configs/lr_search_unet_r34.yaml`: 40 epoch, `eval_test: false` (không nhìn test), ghi riêng vào `results/lr_search_unet_r34.csv`.
- `scripts/run_c_queue.py`:
  1. Không có `--lr` → dò `{3e-4, 1e-4, 3e-5}` trên val, chọn LR có val Dice cao nhất, lưu `results/c_track/lr_choice.txt`.
  2. Chạy E5 theo thứ tự seed 0 của 3 loss trước, để sớm có bảng sơ bộ; rồi seed 1, seed 2.
  3. Chạy E7 (`none`, `strong`, seed 0).
  4. Sau mỗi run, gọi `src/evaluate.py` (của B) để lấy CSV từng ảnh test, dùng tính **Dice polyp nhỏ**.
  5. An toàn khi bị ngắt: run đã có trong `results.csv` thì bỏ qua; run dở thì `--resume`. Mỗi run là một tiến trình con riêng để VRAM được giải phóng sạch.
- `scripts/summarize_c.py` sinh `results/c_track/tables.md`: bảng dò LR, E5 (Val/Test Dice, Dice polyp nhỏ, Recall, Precision, mean ± std), E7, E6. Run nào chưa xong thì ghi "chưa chạy".

**Đo tốc độ:** U-Net-R34 mất khoảng 16–18 s/epoch trên RTX 4060 Laptop. Dò LR khoảng 35 phút; mỗi run E5/E7 tối đa khoảng 30 phút. Cả hàng đợi mất khoảng 4–5 giờ.

**Kết quả dò LR (val Dice, 40 epoch, seed 0):** 3e-4 → 0,8959 · **1e-4 → 0,8975** · 3e-5 → 0,8607. Chọn **1e-4**. 3e-4 chỉ kém 0,0016, tức gần như ngang nhau, còn 3e-5 thì rõ ràng quá nhỏ trong 40 epoch.

**Về LR:** theo kế hoạch, A phải báo LR của E2 trước 26/11, nhưng `origin/dev` chưa có kết quả E1/E2. Phần dò LR của C theo đúng giao thức §4.3, nên A có thể dùng lại luôn. Nếu A chốt LR khác, chạy lại:

```powershell
python scripts/run_c_queue.py --lr <LR của A>
```

Trước khi chạy lại, xoá các dòng E5/E7 cũ trong `results/results.csv`, nếu không script sẽ bỏ qua vì coi như đã chạy xong.

---

## 4b. Kết quả E5, E7 (xong 27/11) — phải thuộc

**E5 — hàm loss** (U-Net-R34, LR 1e-4, mean ± std qua 3 seed, 100 ảnh test):

| Loss | Test Dice | Dice polyp nhỏ | Recall | Precision | Số epoch |
| --- | --- | --- | --- | --- | --- |
| Dice | 0,887 ± 0,013 | 0,856 | 0,915 | 0,892 | 42 |
| Focal | 0,896 ± 0,007 | 0,849 | 0,884 | **0,939** | 72 |
| Tversky | **0,901 ± 0,007** | **0,878** | **0,942** | 0,889 | 85 |

**E7 — augmentation** (BCE+Dice, seed 0): `none` Test Dice 0,885 · `strong` 0,878. Chưa có `basic` (E2 của A).

**Ý chính cần nói được:**
1. **Tversky tăng Recall rõ rệt** (0,942 so với 0,884–0,915), vì β = 0,7 > α = 0,3 nghĩa là bỏ sót (FN) bị phạt nặng hơn tô nhầm (FP). Cái giá là Precision giảm nhẹ và train lâu gấp đôi.
2. **Focal ngược lại:** α = 0,25 giảm trọng số lớp polyp → mô hình thận trọng, Precision cao, Recall thấp.
3. **Dice tổng của 3 loss gần ngang nhau** (chênh ≤ 1–2 std), nên khác biệt thật là cân bằng Precision/Recall.
4. **Dice polyp nhỏ chỉ có 18 ảnh**, std lớn (0,035 với Tversky) → nói "có xu hướng tốt hơn", không nói "tốt hơn chắc chắn".
5. **E7 chưa kết luận được:** chênh 0,007 nhỏ hơn dao động giữa seed (~0,01) và chỉ 1 seed. `strong` val cao hơn nhưng test thấp hơn → đây là nhiễu, không phải xu hướng.

**Câu hỏi vấn đáp:**
- *Công thức Tversky?* TI = TP / (TP + α·FP + β·FN), loss = 1 − TI. Với α = β = 0,5 thì Tversky chính là Dice. Ở đây α = 0,3, β = 0,7.
- *Vì sao Dice loss thuần kém ổn định?* Gradient của Dice phụ thuộc tỷ lệ giữa vùng dự đoán và vùng thật, dao động mạnh khi mask nhỏ hoặc dự đoán gần 0. Seed 2 đạt val tốt nhất ngay epoch 10 rồi dừng sớm ở 25, Test Dice chỉ 0,875. BCE+Dice thêm BCE để gradient từng pixel ổn định hơn.
- *Vì sao chọn mô hình bằng val nhưng báo test?* Chọn trên test là "nhìn trộm đáp án", con số test sẽ bị lạc quan. Val dùng để chọn LR và epoch tốt nhất; test chỉ đo một lần ở cuối.
- *Vì sao `strong` dừng sớm ở epoch 30?* Augmentation mạnh làm val Dice dao động, 15 epoch không tăng là chạm patience. Có thể cần patience dài hơn cho `strong`, nhưng đổi sẽ phá quy tắc "chỉ khác 1 yếu tố".

Bảng đầy đủ: `results/c_track/tables.md` và §6 của Milestone.

---

## 5. Milestone (29/11)

File `report/milestone/milestone_draft.md`. C đã viết §1 (tóm tắt), §5 (E6, đầy đủ bảng và 5 nhận xét), §6 (E5/E7, 2 bảng và 6 nhận xét), §7 (tiến độ), §8 (khó khăn), §9 (kế hoạch còn lại), và điền sẵn bảng E3/E4 từ `results.csv` cho B. Các chỗ **[A điền]**, **[B]** để trống cho A, B.

---

## 6. Việc bạn cần tự làm để đóng tuần 2

- [x] Hàng đợi E5/E7 đã chạy xong 11/11 run, không lỗi (log: `runs/c_queue_log2.txt`).
- [x] Đã chạy `scripts/summarize_c.py` và điền bảng E5/E7 vào Milestone §1, §6. Khi A có E2, chạy lại script để có dòng mốc BCE+Dice và `basic`.
- [ ] Đọc kỹ mục 4b ở trên và tự giải thích được bảng E5.
- [ ] **Nhắn A:** C đã dò LR U-Net-R34 theo §4.3 (file `results/lr_search_unet_r34.csv`); hỏi A đã chốt LR E2 chưa và có trùng không. Nhắc A rằng bảng E5/E7 cần run E2 (`E2_unet_r34_bcedice_s{0,1,2}`) làm mốc.
- [ ] **Nhắn B:** E3 ghi 40 epoch (tên run `…_ep40`), còn giao thức §4.2 là tối đa 100 epoch với dừng sớm. Cần thống nhất để bảng 2×2 công bằng.
- [ ] Gửi `report/milestone/milestone_draft.md` cho A, B điền phần mình; B chép sang template ACL; **nộp 30/11**.
- [ ] Commit và push nhánh `linh`, mở PR để B duyệt.
- [ ] Mở `results/sam/figures/E6_sam_overlays.png` và tự giải thích được từng hàng (vấn đáp có thể hỏi).

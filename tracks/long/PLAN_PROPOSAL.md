# Đề xuất điều chỉnh kế hoạch E3 — 20/11/2026

Trạng thái: **đã hoàn thành kiểm chứng lịch 40 epoch theo yêu cầu của Long**.
Seed 1 và 2 đã kết thúc bình thường; tận dụng seed 0 lịch 40 đã có.
Cấu hình riêng E3 hiện chọn LR `0.0003`, budget 40 epoch, patience 15.
Các mục đề xuất ban đầu được giữ dưới đây như lịch sử quyết định trước khi chạy.
Các số dưới đây là **validation**, không phải test.

## Kết quả kiểm chứng và quyết định sau khi chạy

| Seed | Best val Dice, lịch 40 | Best val Dice, lịch 100 | Chênh lệch 40 − 100 |
| --- | ---: | ---: | ---: |
| 0 | 0.920235 | 0.908699 | +0.011537 |
| 1 | 0.891199 | 0.886567 | +0.004632 |
| 2 | 0.912987 | 0.895130 | +0.017856 |
| Mean ± sample std | **0.908140 ± 0.015113** | **0.896799 ± 0.011160** | **+0.011342** |

- IoU tại checkpoint best Dice: lịch 40 đạt `0.846868 ± 0.019128`,
  lịch 100 đạt `0.831240 ± 0.021359`.
- Seed 1 lịch 40: best epoch 5, dừng 20, khoảng 9.99 phút.
  Seed 2 lịch 40: best epoch 11, dừng 26, khoảng 13.20 phút.
- Tổng thời gian 3 seed lịch 40: 42.28 phút; lịch 100: 57.59 phút,
  giảm khoảng 26.6%. Hai run mới mất tổng khoảng 23.19 phút.
- Đã xác minh summary, log CSV/console, best epoch và sự hiện diện
  best.pth/last.pth của cả 6 run đối chiếu. Không chạy test.

**Chọn lịch 40 epoch làm cấu hình E3 hiện tại** vì mean val Dice cao hơn
và chi phí thấp hơn trong phép kiểm chứng này. Cấu hình riêng
`tracks/long/configs/e3_segformer_pre.yaml` được đặt LR `0.0003`, 40 epoch;
warmup 3, patience 15, augmentation, loss, batch và AMP giữ nguyên.
Các checkpoint lịch 40 đã có đủ seed 0/1/2, không cần train lại.

Độ lệch chuẩn Dice của lịch 40 **cao hơn**, nên không kết luận ổn định hơn.
Chỉ 3 seed và cùng tập validation chưa cho phép tuyên bố ý nghĩa thống kê
hoặc đảm bảo kết quả test. Seed 0 lịch 40 từng được dùng để chọn LR,
vì vậy đây là so sánh để chọn giao thức, không phải phép kiểm định độc lập.

**Giới hạn tái lập:** log warmup của cùng seed ở hai budget chưa trùng nhau
hoàn toàn dù LR ban đầu giống nhau. Trainer hiện chưa bật deterministic
algorithms nghiêm ngặt và chưa kiểm soát toàn bộ nguồn sai khác giữa các
tiến trình/thư viện. Chưa xác định nguyên nhân chính xác; không quy mọi
chênh lệch cho riêng scheduler hoặc diễn giải đây là ablation hoàn toàn
kiểm soát. Trước thí nghiệm tiếp theo, nên ghi phiên bản môi trường,
kiểm chứng tái lập và dùng cùng trọng số khởi tạo theo seed nếu muốn
cô lập tác động scheduler; thay đổi đó phải áp dụng nhất quán và ghi rõ.

Không đổi tự động kế hoạch của U-Net hoặc áp kết quả E3 cho E4 scratch.
Thống nhất giao thức so sánh với nhóm trước bảng kết quả cuối. Bước tiếp
theo là hoàn thiện evaluate/visualization và khóa giao thức trước khi dùng test.

## Kết quả đã kiểm chứng

LR đỉnh `0.0003`, warmup 3 epoch, cosine theo budget 100 epoch, batch 4,
AMP, BCE+Dice, augmentation basic, patience 15. Mỗi run khởi tạo lại
encoder ImageNet và decoder mới; cùng split dữ liệu.

| Seed | Best val Dice | IoU tại best Dice | Best epoch | Epoch dừng | Phút |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0 | 0.908699 | 0.853334 | 56 | 71 | 34.91 |
| 1 | 0.886567 | 0.810702 | 4 | 19 | 9.53 |
| 2 | 0.895130 | 0.829685 | 11 | 26 | 13.16 |
| Mean ± sample std | **0.896799 ± 0.011160** | **0.831240 ± 0.021359** | | | |

Best/last checkpoint của cả 3 seed tồn tại, log kết thúc bình thường.
Tổng thời gian hai seed vừa chạy khoảng 22.68 phút.

Đối chiếu riêng: LR `0.0003`, seed 0, lịch 40 epoch đã đạt val Dice
`0.920235`, IoU `0.863578`, best epoch 24, dừng epoch 39, thời gian 19.09 phút.
Không gộp run này vào thống kê của lịch 100 epoch.

Nguồn: `runs/long/E3_segformer_pre_bcedice_lr0.0003_s{0,1,2}_ep100/`
và `runs/long/E3_segformer_pre_bcedice_lr0.0003_s0_ep40/`;
đọc `config.yaml`, `log.csv`, `summary.json`, `console.log`.
Chạy `python tracks/long/summarize_e3.py` để tạo bảng tổng hợp local
`runs/long/e3_validation_comparison.md`.

## Nhận định trước khi kiểm chứng (lịch sử)

- Tăng budget 40 lên 100 đã đổi tốc độ cosine decay, không chỉ thêm epoch.
- Seed 1/2 của lịch 100 dừng ở epoch 19/26 khi LR còn tương đối cao.
  Có khả năng patience hết trước khi lịch LR tới giai đoạn tinh chỉnh thấp;
  đây là giả thuyết dựa trên log, chưa phải kết luận nhân quả.
- Seed 0 lịch 100 có train Dice 0.9559 và val Dice 0.9087 tại best;
  seed 1/2 có best sớm và train Dice thấp hơn val Dice. Không nên quy mọi
  kết quả thấp cho overfit; augmentation và train/eval mode cũng ảnh hưởng
  so sánh train/val.
- Mới có một seed lịch 40 nên chưa đủ kết luận lịch 40 ổn định hơn.
- Không tăng tiếp LR: `0.0005` và `0.001` đều thấp hơn `0.0003` ở seed 0
  trong các run tìm LR đã chạy. Không suy rộng thành kết luận cho mọi seed.

## Điều chỉnh đề xuất ban đầu (lịch sử)

1. Giữ LR đỉnh `0.0003`, kiểm chứng lịch cosine 40 epoch với seed 1 và 2.
   Tận dụng seed 0 lịch 40 đã hoàn tất; không chạy lại hoặc nối tiếp checkpoint.
   Giữ nguyên mọi yếu tố khác, gồm patience 15.
2. So sánh 40 và 100 trên cùng seed 0/1/2: mean/std best val Dice,
   chênh lệch theo từng seed, thời gian và learning curve. Xác định trước
   tiêu chí: ưu tiên mean val Dice cao hơn; nếu chênh lệch nhỏ, xem xét std
   và chi phí, không tuyên bố ý nghĩa thống kê từ chỉ 3 seed.
3. Chỉ chọn lịch 40 làm giao thức cuối nếu kết quả validation 3 seed hỗ trợ.
   Nếu không, giữ lịch hiện tại và xem xét một thí nghiệm riêng về scheduler
   hoặc thời điểm bắt đầu early stopping; không đổi nhiều yếu tố cùng lúc.
4. Ghi rõ lịch 40/100 là ablation về lịch LR/budget, không kết luận rằng
   mô hình học càng lâu càng kém. Lưới LR thực tế đã thử là
   `{0.0001, 0.0003, 0.0005, 0.001}` trên seed 0; mức `0.00003` chưa chạy.
   Giữ đầy đủ các run và công bố phần tìm kiếm thích nghi bổ sung.
5. Thống nhất giao thức cuối và ngân sách tìm kiếm tương đương với người làm
   U-Net; E4 scratch là thí nghiệm riêng, không mặc nhiên áp LR của pretrained.
6. Khóa giao thức trước khi đánh giá test. Không chọn seed tốt nhất để đại diện
   toàn bộ kết quả, không trộn seed khác lịch, không dò lại LR trên test.

Hai lệnh kiểm chứng đã thực thi theo yêu cầu của Long:

```powershell
python tracks/long/train.py --lr 0.0003 --epochs 40 --seed 1
python tracks/long/train.py --lr 0.0003 --epochs 40 --seed 2
```

Đã cập nhật agent.md và cấu hình riêng E3. Kế hoạch chung của nhóm chưa sửa;
cần thống nhất phạm vi điều chỉnh với người làm U-Net trước bảng so sánh cuối.

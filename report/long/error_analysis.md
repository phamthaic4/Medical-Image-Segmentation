# Phân tích lỗi E3/E4 — test 23/11/2026

## Phạm vi và cách đọc

Đã xem RGB, GT và bản đồ lỗi của **25 ảnh duy nhất**, là hợp của worst-10 theo Dice trong sáu run E3/E4 × seed 0/1/2. Có 60 dòng worst-10 vì một ảnh có thể lặp giữa run. Đối chiếu trực quan dùng seed 0 cố định cho cả hai mô hình; không chọn seed tốt nhất. Mô tả hình ảnh dùng chung giữa seed; số TP/FP/FN và độ phủ từng thành phần được tính riêng cho từng dòng, không suy diễn lỗi seed 1/2 từ ảnh seed 0.

Dữ liệu đầy đủ tại `results/long/analysis_20261123/`: `visual_annotations.csv` (25 ảnh), `worst10_reviewed.csv` (60 dòng), `paired_per_image.csv` (100 ảnh), `size_summary.csv`, `appearance_counts.csv` và năm contact sheet `worst_union_page_1.jpg` đến `worst_union_page_5.jpg`. Màu: xanh lá TP, đỏ FP, xanh dương FN. Chạy lại bằng `python scripts/analyze_errors.py` từ gốc repo; không cần mô hình hoặc train.

## Kết quả định lượng

Dice trung bình theo ba seed của E3 cao hơn E4 trên 92/100 ảnh; E4 cao hơn trên 8 ảnh. Khoảng cách trung bình là **0,09764**. Đây là so sánh mô tả trên cùng test, không phải kiểm định ý nghĩa thống kê hay kết luận nguyên nhân.

| Nhóm theo diện tích GT | Số ảnh | E3 Dice mean ± std | E4 Dice mean ± std | E3 − E4 |
|---|---:|---:|---:|---:|
| Nhỏ <5% | 18 | 0,87110 ± 0,02105 | 0,68795 ± 0,04514 | 0,18315 |
| Vừa 5–20% | 57 | 0,89773 ± 0,00335 | 0,84257 ± 0,01435 | 0,05516 |
| Lớn >20% | 25 | 0,89539 ± 0,03817 | 0,76247 ± 0,01372 | 0,13291 |

Std là độ lệch chuẩn mẫu giữa ba seed của điểm trung bình nhóm. E4 yếu nhất ở nhóm nhỏ và biến động giữa seed ở nhóm này cũng lớn hơn E3. Diện tích tương đối nhỏ có thể khiến sai lệch vài pixel ảnh hưởng mạnh đến overlap, nhưng chưa có thí nghiệm can thiệp để chứng minh cơ chế gây lỗi.

## Các dạng hình ảnh và lỗi quan sát

Các nhãn dưới đây được phép đồng xuất hiện. Mẫu số là **25 ảnh đã chọn vì có lỗi**, không phải 100 ảnh test; số lượng không thể dùng làm tỷ lệ xuất hiện hoặc nguy cơ lỗi của toàn bộ dataset.

| Dấu hiệu | Số ảnh / 25 | Nhận xét |
|---|---:|---|
| Phản quang/điểm sáng | 19 | Có thể ở trong tổn thương hoặc vùng lân cận; sự hiện diện không chứng minh gây lỗi |
| Biên khó phân định | 11 | Thiếu vùng biên hoặc lấy thêm mô gần polyp |
| Tương phản thấp | 4 | Màu foreground gần mô nền; không đồng nghĩa ảnh bị motion blur |
| Polyp nhỏ theo ngưỡng diện tích | 6 | Dễ thấy lỗi lệch vị trí, bỏ sót hoặc FP lớn hơn GT |
| Foreground lớn | 6 | Một số run bỏ sót vùng lớn dù đã tìm đúng một phần |
| GT bị cắt ở mép ảnh | 4 | Mask chỉ còn một phần hoặc có hình học khó |
| Nhầm nếp gấp / cuống | 5 / 4 | Dự đoán kéo dài ra mô lân cận ngoài GT |
| Nhiều thùy/vùng hình thái | 2 | Bỏ sót một thùy; GT sau resize vẫn liên thông, chưa xác nhận nhiều polyp |

Không gán nhãn “ảnh mờ” chỉ từ việc biên GT khó: bảng tách `boundary`, `low_contrast` và `specular`. Các nhận xét là rà soát hình ảnh kỹ thuật, chưa có xác nhận bác sĩ hoặc hai người gán nhãn độc lập.

### Ca nhỏ sát mép — cju1dg44i4z3w0801nyz4p6zf

GT chiếm khoảng 0,87% ảnh và nằm sát mép trái. E3 seed 0 đạt Dice 0,05222; E4 seed 0 bằng 0. Cả hai dự đoán nếp gấp lớn phía trên thay vì vùng GT nhỏ. Đây là đồng thời lỗi định vị và FP; không mô tả đơn giản là thiếu vài pixel ở biên. Có phản quang trong ảnh nhưng chưa thể quy nguyên nhân cho phản quang.

### Nhiều thùy trong mask — cju2uzabhs6er0993x3aaf87p

Hai thùy nhìn thấy trong GT; cả hai model seed 0 nhận thùy phía trên nhưng bỏ sót phần lớn thùy dưới/phải. Dice E3/E4 là 0,51563/0,46942. Kiểm tra kết nối 8 hướng cho thấy GT sau resize chỉ có một thành phần vì có cầu nối. Trường hợp `cju7dxffn2eam0817qxosfwch` cũng có GT liên thông, với thùy phía trên bị bỏ sót. Chỉ gọi là nhiều thùy/vùng hình thái, không kết luận số lượng polyp từ mask nhị phân.

### Phản quang và thiếu vùng trên — cju5xjn5mm78b09871spyqhhr

Mảng trắng mạnh nằm trên tổn thương; vùng dự đoán thiếu phần trên/phải so với GT. Dice E3/E4 seed 0 là 0,85887/0,71743. E4 giữ một lõi foreground nhỏ hơn E3. Có quan hệ đồng vị trí giữa vùng sáng và lỗi biên, nhưng hình tĩnh và Grad-CAM chưa chứng minh phản quang là tác nhân gây lỗi.

### Nhầm cuống/nếp gấp

`cju34uhepd3dd0799hs8782ad`: E4 seed 0 mở rộng dự đoán dọc cuống/nếp gấp. `cju1fj6axwfp30835ukhuzhw9`: cả hai đưa phần cuống dưới vào foreground dù GT không bao gồm. `cju87nkyrnb970801q84m47yt`: E4 nhận thêm nếp gấp rộng phía trên. Cần đối chiếu quy ước annotation trước khi gọi mọi phần lan ra là nhận nhầm giải phẫu.

## Quy tắc tự động và giới hạn

Trong CSV, `FP_dominant` khi FP > 2FN; `FN_dominant` khi FN > 2FP; còn lại `mixed`. Đây là nhãn mô tả chênh lệch số pixel, không phải taxonomy bệnh học. Thành phần GT dùng kết nối 8 hướng, giữ vùng có ít nhất `max(16 pixel, 1% tổng foreground)` để giảm thành phần nhiễu nhỏ sau tiền xử lý. `component_GT_coverage` là tỷ lệ pixel GT được dự đoán đúng trong từng thành phần, xếp theo diện tích giảm dần; không đặt ngưỡng tùy ý để biến thành sensitivity phát hiện polyp.

Nhãn kích thước và số thành phần liên thông có số đo mask; các nhãn phản quang, biên, nhiều thùy và nếp gấp là nhận xét thị giác. Không có số đo chất lượng quang học hoặc chuẩn lâm sàng. Kết quả hiện tại phù hợp với nhận xét “E3 tốt hơn trên phần lớn ảnh và chênh lệch rõ ở nhóm nhỏ”, chưa đủ để khẳng định pretraining là nguyên nhân duy nhất vì ngân sách train/môi trường E3 và E4 khác nhau.

## Đề xuất cho vòng nghiên cứu sau

Ưu tiên kiểm tra lại ở validation: lấy mẫu crop giữ tổn thương nhỏ, đánh giá độ phân giải cao hơn và rà soát quy ước mask với cuống/nhiều thành phần. Đây là đề xuất chưa thực hiện; không chỉnh threshold hay thử lại mô hình trên test hiện có để chọn cấu hình tốt hơn. Bảng phân tích hiện tại giữ nguyên các checkpoint đã chốt.

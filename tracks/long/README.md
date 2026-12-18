## 7. Chạy SegFormer — phần B

### Tổ chức file

```text
tracks/long/
├── train.py
├── models/                 # SegFormer và factory riêng của B
├── configs/                # E3 pretrained, E4 scratch
├── tests/                  # Test trainer riêng
├── requirements.txt        # Dependencies chung + Transformers
└── README.md
```

Chạy lệnh từ **thư mục gốc repo**, không phải từ `tracks/long/`.
Dataset/transforms, metric và split được dùng chung với người làm U-Net.
`src/models/segformer.py` chỉ chuyển tiếp import tới implementation tại đây,
giữ đường dẫn tích hợp chung theo kế hoạch nhóm.

```powershell
python -m pip install -r tracks/long/requirements.txt
python -m unittest discover -s tracks/long/tests -v
```

Log mới lưu ở `runs/long/`. Run cũ nếu có vẫn ở vị trí cũ, không tự di chuyển.

Kết quả so sánh đủ 3 seed của lịch 40/100 và quyết định riêng E3:
[PLAN_PROPOSAL.md](PLAN_PROPOSAL.md). E3 hiện chọn LR `0.0003`, lịch 40,
patience 15; đã có đủ checkpoint seed 0/1/2, không cần train lại.
Kế hoạch chung và cấu hình U-Net chưa thay đổi.
Tổng hợp validation local bằng `python tracks/long/summarize_e3.py`.

Script riêng `tracks/long/train.py` dùng BCE+Dice, AdamW, cosine warmup,
AMP trên CUDA và early stopping theo val Dice. Không thay thế `src/train.py`
của C. Dùng môi trường Python đã cài requirements; chạy từ gốc repo.
Script import torch trước để tránh xung đột OpenMP đã gặp trong Conda.

Kiểm tra model pretrained trên một batch validation, không cập nhật trọng số:

```powershell
python tracks/long/train.py --check
```

Lần đầu tải encoder ImageNet `nvidia/mit-b2` từ Hugging Face (cần internet),
decoder phân đoạn khởi tạo ngẫu nhiên. Cache mặc định ở
`~/.cache/huggingface/hub/`. Scratch dùng cùng kiến trúc B2.
Tham khảo [tài liệu SegFormer](https://huggingface.co/docs/transformers/model_doc/segformer).

### Tìm learning rate E3 (seed 0, tối đa 40 epoch)

Chạy lần lượt và theo dõi log ngay trong terminal:

```powershell
python tracks/long/train.py --lr 0.0003
python tracks/long/train.py --lr 0.0001
python tracks/long/train.py --lr 0.00003
```

Mặc định batch 4, ảnh 256, augmentation basic, patience 15, num_workers 0
phù hợp Windows. Nếu thiếu VRAM, dùng `--batch-size 2` và ghi rõ thay đổi.
Cấu hình gốc: `tracks/long/configs/e3_segformer_pre.yaml`.

### Log và checkpoint

Mỗi run tạo thư mục riêng, ví dụ:
`runs/long/E3_segformer_pre_bcedice_lr0.0001_s0_ep40/`.

| File | Nội dung |
| --- | --- |
| `console.log` | Log theo batch (mỗi 20 batch), ETA và tổng kết epoch |
| `log.csv` | Mỗi epoch: LR, train loss/Dice, val loss/Dice/IoU/Precision/Recall, thời gian, VRAM |
| `config.yaml` | Cấu hình thực tế sau khi áp dụng tham số dòng lệnh |
| `best.pth` | Model, optimizer, AMP scaler tại val Dice tốt nhất |
| `last.pth` | Checkpoint epoch vừa hoàn tất |
| `summary.json` | Best val Dice, best epoch, số tham số, thời gian tích lũy |

Xem log từ PowerShell thứ hai (đổi đường dẫn đúng run đang chạy):

```powershell
Get-Content runs/long/E3_segformer_pre_bcedice_lr0.0001_s0_ep40/console.log -Tail 30 -Wait
```

Các file CSV được flush sau mỗi epoch. `runs/` không được commit.
Script từ chối ghi đè run đã tồn tại; dùng `--run-name TEN_MOI` nếu cần chạy lại.
Ctrl+C dừng chạy, checkpoint của epoch hoàn tất gần nhất được giữ lại;
chưa hỗ trợ resume tự động. Log hiện lưu local, chưa tích hợp W&B.

### Giao thức ban đầu 100 epoch và E4

Chọn LR theo **best val Dice** của 3 run tìm LR, rồi chạy đủ 3 seed ở 100 epoch.
Đây là giao thức ban đầu đã thực thi để đối chiếu; E3 hiện dùng lịch 40
theo kết quả kiểm chứng ở đầu trang. Giữ các run lịch 100 làm bằng chứng.
Ví dụ dưới đây giả sử LR được chọn là `0.0001`; thay bằng LR thực tế:

```powershell
python tracks/long/train.py --lr 0.0001 --epochs 100 --seed 0
python tracks/long/train.py --lr 0.0001 --epochs 100 --seed 1
python tracks/long/train.py --lr 0.0001 --epochs 100 --seed 2
```

E4 scratch: truyền `--config tracks/long/configs/e4_segformer_scratch.yaml`, tìm LR
`0.001`, `0.0003`, `0.0001` với seed 0, rồi chạy 100 epoch với seed 0/1/2.
Không dùng test để chọn LR hoặc checkpoint. Script này không đánh giá test
và chưa tự ghi `results/results.csv`.

### Evaluate và visualize — cập nhật 22/11/2026

Đã bổ sung `src/evaluate.py` và `scripts/visualize.py`. Evaluator mặc định dùng
validation, giữ AMP theo config checkpoint, tính metric từng ảnh rồi lấy trung bình.
Nạp checkpoint đã có bằng kiến trúc scratch và load toàn bộ state dict để không
tải lại encoder pretrained. Factory dùng chung hiện chỉ có SegFormer; các model
CNN sẽ dùng được sau khi A bổ sung vào `src.models.build_model`.

```powershell
# Dùng môi trường đã cài đủ dependency của track; chạy từ gốc repo.
python src/evaluate.py --checkpoint runs/long/E3_segformer_pre_bcedice_lr0.0003_s0_ep40/best.pth --output runs/long/evaluations/E3_s0_ep40_val --save-predictions
python scripts/visualize.py --log runs/long/E3_segformer_pre_bcedice_lr0.0003_s0_ep40/log.csv --evaluation runs/long/evaluations/E3_s0_ep40_val --output results/figures/long_e3_s0_val

# Có thể vẽ learning curve ngay từ log đã có, không cần nạp model.
python scripts/visualize.py --log runs/long/E3_segformer_pre_bcedice_lr0.0003_s0_ep40/log.csv --output results/figures/long_e3_s0_ep40

# E4: 3 LR × seed 0 ở 40 epoch, chọn bằng val Dice,
# rồi 3 seed độc lập ở 100 epoch; eval val và vẽ hình sau từng run chính.
python tracks/long/run_e4.py
```

Evaluator xuất `per_image.csv`, `summary.json` (split, ngưỡng, SHA256 checkpoint,
metric và thông tin inference), và tùy chọn `predictions/*.npz`. Thời gian chỉ đo
forward theo batch chia số ảnh, có overhead batch đầu; không phải benchmark đã warmup.
Visualizer xuất curve loss/Dice/LR, ảnh gốc/GT/probability/overlay/bản đồ TP-FP-FN.
Lưới chọn theo hạng Dice trải từ thấp đến cao, không phải mẫu ngẫu nhiên.
Các lệnh từ chối ghi đè thư mục output để giữ bằng chứng cũ.

Chỉ truyền `--split test` sau khi khóa cấu hình/ngưỡng và checkpoint cuối;
pipeline E4 không chạy test. Chưa tự tổng hợp `results/results.csv` hoặc mean/std
test toàn nhóm. Pipeline lưu trạng thái vào `runs/long/e4_pipeline.json`, kiểm tra
run đã hoàn tất trước khi dùng lại; gặp run dở sẽ dừng, không tự resume/ghi đè.

**Trạng thái chạy thực tế 22/11:** GPU RTX 5050 khả dụng, nhưng việc import
SegFormer bị Windows Application Control chặn DLL phụ thuộc (đã ghi nhận ở
`sklearn` và `torchaudio`). Chưa bắt đầu E4; lần evaluate E3 chưa nạp được model,
chưa có CSV/overlay thật. Cần xử lý môi trường theo chính sách máy hoặc dùng
môi trường train được phép trước khi chạy các lệnh model. Không thay chính sách
bảo mật. Test synthetic của metrics/evaluator/trainer/visualizer đã qua;
learning curve E3 lấy từ log thật đã tạo tại `results/figures/long_e3_s0_ep40/`.

### Chạy trên GPU remote khi môi trường Windows bị chặn

Notebook: [`notebooks/E4_remote.ipynb`](notebooks/E4_remote.ipynb).
Build gói từ working tree hiện tại (gồm cả code chưa commit) bằng:

```powershell
python tracks/long/build_remote_bundle.py --with-data
```

Gói `runs/long/long_remote_bundle.zip` chứa code, split cố định và 1000 cặp
ảnh/mask; không chứa Git metadata, thông tin đăng nhập hoặc checkpoint E3.
Gói bị Git ignore qua `runs/`. Script không ghi đè ZIP có sẵn; dùng `--output`
để tạo gói mới. Mỗi file có SHA256 trong manifest để notebook kiểm tra sau giải nén.

1. Mở notebook trên Colab hoặc Kaggle và chọn GPU.
2. Colab: chạy cell đầu và upload ZIP. Có thể đặt `USE_GOOGLE_DRIVE=True` để
   checkpoint/log được ghi thẳng vào Drive. Kaggle: gắn ZIP dưới dạng dataset
   riêng, điền đường dẫn `BUNDLE`, bật Internet cho bước cài thư viện.
3. Chạy các cell lần lượt: xác minh gói, dependencies/GPU, dữ liệu/test/forward,
   pipeline E4 (3 LR ở 40 epoch, chọn LR rồi 3 seed ở 100 epoch), eval val và hình.
4. Lưu/tải kết quả trước khi kết thúc runtime. Kaggle cần lưu version có output;
   Colab không bật Drive thì dữ liệu runtime có thể mất khi phiên kết thúc.

Notebook giữ PyTorch/CUDA do runtime cung cấp và lưu `pip freeze`/GPU vào
`runs/long/remote_environment.txt`; khác phần cứng/môi trường có thể làm kết quả
khác local. Trainer chưa resume giữa run; run bị ngắt không tự ghi đè hoặc tiếp
tục. E3 cần upload checkpoint riêng để evaluate. Test set chưa được chạy tự động.

**Trạng thái 23/11/2026:** đã chạy xong 3 lượt tìm LR và đủ seed 0/1/2 E4 trên Colab Tesla T4; đã evaluate validation và visualize cho 3 seed. Chưa chạy test set.


### E4 hoàn tất trên Colab — 23/11/2026

E4 phải chuyển sang Colab trong đợt này vì Windows Application Control chặn
DLL khi import SegFormer qua Transformers (`sklearn/_cython_blas`; trước đó cũng
đã gặp `torchaudio`). Đây là lỗi môi trường local đã quan sát, không phải lỗi
checkpoint/GPU hay yêu cầu bắt buộc của SegFormer trên mọi máy Windows.
Không thay đổi chính sách bảo mật Windows để chạy. GPU remote: Tesla T4;
PyTorch `2.14.1+cu130`, Transformers `5.14.1`; môi trường thực tế lưu trong export.

Lưới LR scratch giữ kế hoạch: 0.001/0.0003/0.0001, seed 0, tối đa 40 epoch.
Chọn **0.0001** bằng best val Dice; chạy lại độc lập seed 0/1/2 ở budget 100,
BCE+Dice, basic augmentation, batch 4, warmup 3, cosine, AMP và patience 15.
Không áp lịch 40 của E3 cho E4.

| Seed | Best epoch | Val Dice | Val IoU |
| --- | ---: | ---: | ---: |
| 0 | 78 | 0.790766 | 0.695866 |
| 1 | 65 | 0.787789 | 0.691998 |
| 2 | 59 | 0.774522 | 0.671172 |

Val Dice mean ± sample std: **0.784359 ± 0.008648**. Các số trên là validation,
không phải test hoặc kết quả cuối của bảng 2×2. Metric theo từng ảnh ở 256×256,
ngưỡng 0.5. Khác phần cứng/phiên bản PyTorch với E3 local cần ghi trong báo cáo.

Notebook nguồn: [E4_remote.ipynb trên Colab](https://colab.research.google.com/drive/1n-uNgbg5ZnXXC_tEcezCvw0TMHL_1vCo).
Lượt chạy cũ ngày 22/11 bị mất ổ runtime; lượt hoàn tất này chạy lại ngày 23/11.

**Đã lưu và xác minh tại dự án ngày 23/11/2026:**

- `runs/long/colab_e4_20261123/`: đủ 6 run (3 tìm LR + 3 seed chính),
  12 checkpoint `best.pth`/`last.pth`, log, cấu hình, môi trường, notebook có output,
  300 bản đồ xác suất validation và hình. Đây là artifact local, được Git bỏ qua.
- [Bảng validation](../../results/long/e4_20261123/validation.csv),
  [nguồn và checksum](../../results/long/e4_20261123/provenance.json),
  CSV từng ảnh và hình cho từng seed ở `results/long/e4_20261123/`.
- Gói gốc và manifest nằm trong `runs/long/colab_exports/20261123/`.
  Tám phần tải về và ZIP ghép khớp SHA256; CRC giải nén hợp lệ; cả 3 hash best
  checkpoint khớp metadata evaluate; CSV đúng 100 ID validation gốc/seed và
  trung bình từng metric khớp summary. Không đánh giá lại model trên Windows.

Để nhập một export mới (không ghi đè artifact cũ):

```powershell
python tracks/long/import_e4.py <results.zip> --notebook <executed.ipynb> --tag <newtag>
```

`--verify-existing` dùng kiểm tra lại một lần giải nén chưa xuất kết quả:
đối chiếu kích thước/CRC file có sẵn trước khi tiếp tục, không ghi đè checkpoint.

### Đối chiếu toàn bộ kế hoạch: việc B còn lại — 23/11/2026

**Cập nhật sau test:** E3/E4 đã hoàn tất cả 3 seed. Artifact đã khôi phục,
nhập và xác minh đủ 600 ảnh/600 NPZ; đã xuất CSV chung sáu run, mean/std,
nhóm kích thước và danh sách worst-10 mỗi seed. Xem [kết quả test và nguồn số](../../results/long/test_20261123/README.md).
Lượt GPU đầu được lưu riêng; gói artifact bàn giao tái tạo trên CPU do runtime
cũ kết thúc và hết quota GPU, không tune lại. Phân loại lỗi bằng xem ảnh,
attention map, ghép CNN/A/C và các việc bên dưới vẫn chưa hoàn tất.

Nguồn: toàn bộ `KeHoach_BTL_PhanDoanAnhYTe_Final.md` (§1–§15), đối chiếu
working tree nhánh `long`. Việc chưa thấy ở đây có thể đã làm trên Overleaf,
Drive hoặc nhánh khác; chưa có bằng chứng thì chưa đánh dấu hoàn tất.

| Ưu tiên / hạn kế hoạch | Việc còn lại | Đầu ra và phụ thuộc |
| --- | --- | --- |
| Sớm nhất; hạn gốc 19/11 | Template ACL tiếng Việt | Chưa thấy `report/` hoặc `.tex`; cần bản biên dịch XeLaTeX/Overleaf, ACL final, A4 hai cột, BibTeX tác giả–năm |
| Sớm nhất; hạn proposal gốc 22/11 | Phần B trong proposal | Bài toán, SegFormer, đánh giá; xác nhận C đã ghép/nộp. `PLAN_PROPOSAL.md` là ghi chú thí nghiệm, chưa thay thế proposal ACL ≤2 trang |
| Sớm nhất | Log chia sẻ và bàn giao Git | Chưa có W&B/TensorBoard chia sẻ trong bằng chứng local; chia sẻ log thật đã có, không cần train lại chỉ để có log. Code B còn untracked; bàn giao commit/PR, A review B; B review PR C |
| 24/11 | Hoàn tất evaluator/visualizer dùng chung | SegFormer đã có test thật; factory hiện chỉ nhận SegFormer, cần ghép model CNN của A và xác minh cùng chuẩn. CLI hiện dùng `--checkpoint`, khác ví dụ `--run` trong kế hoạch: ghi rõ cách dùng chung |
| 29/11 | Phân tích lỗi và hình so sánh | Đã xong phần E3/E4 bằng script tái lập + Markdown: 60 dòng worst-10, 25 ảnh duy nhất, phân loại hình thái, 5 contact sheet. Còn ghép CNN cùng ID/thứ tự và chuẩn hóa hình nhóm; FN xanh dương đã ghi chú rõ |
| 30/11 | Frontend Next.js lõi | Chưa thấy `web/`: App Router/TS/Tailwind, upload/kéo thả, chọn model, ngưỡng, overlay/độ trong suốt, heatmap, diện tích, độ trễ, loading/error; `NEXT_PUBLIC_API_URL`, resize client ≤1024 px, gọi API A trực tiếp, cảnh báo sản phẩm học tập. Dùng API giả trước rồi nối API thật với A/C |
| 29–30/11 | Milestone phần B | Phương pháp, bảng LR/kết quả E3, phân tích lỗi sơ bộ và khó khăn Windows/Colab; gửi C ghép bản ACL ≤4 trang |
| 01/12 | Attention map hoặc Grad-CAM SegFormer | Đã có script, 8 Grad-CAM từ 4 ca × E3/E4 seed 0, hình control classifier và giải thích GT-ROI/giới hạn; không train lại. Grad-CAM CNN chỉ tùy chọn với A |
| 02/12 | Kết quả tổng hợp và phân tích chính | Nhận CSV/checkpoint A/C, xuất `results_final.csv` mean ± std, bảng 2×2, Dice theo nhóm nhỏ <5%, vừa 5–20%, lớn >20%, params/phút-run/ms-ảnh; ghi khác biệt lịch/môi trường train. Thời gian evaluator hiện có overhead batch đầu, chưa phải benchmark warmup |
| 30/11 → 02/12; tùy chọn | ISICDataset và train M3 một seed | Chỉ khi nhóm chốt mở ISIC: B làm loader/split/tiền xử lý trước A train M1/M2; B train/eval SegFormer. Đây là lượt train dài duy nhất còn dự kiến của B; chưa có loader/dữ liệu ISIC ở nhánh này |
| 03/12 | Khóa số/hình và tài liệu tái lập | README eval/SegFormer, môi trường/lệnh tái tạo, nguồn/giấy phép dataset và thư viện, link tải checkpoint cho nhóm; checkpoint đã lưu local nhưng chưa có link bàn giao bền vững. Không đưa `.pth`/data vào Git |
| 04–05/12 | Báo cáo B khoảng 2,4 trang | Đã có nháp Markdown §2/§3.2/§4.3 và phân tích E3/E4 trong `report/long/`; còn rút gọn/ghép ACL, §5 toàn nhóm, Limitations/đóng góp/khai báo AI và kiểm tra ≤8 trang |
| 05–06/12 | 4 slide và demo | 2 slide SegFormer/bảng 2×2, 1 phân tích/attention, 1 demo. C phụ trách video/Vercel; B phối hợp nối API, kiểm tra demo, link README, phương án local và tập bấm giờ |
| 06–07/12 | Ôn vấn đáp và kiểm tra nộp | Clone/cài/chạy pipeline trên môi trường sạch; hiểu metric macro, tensor, attention, upsample, bảng 2×2 và sửa nhanh code; đọc chéo code A/C, mock vấn đáp, kiểm tra checklist §14. Hạn thật/proposal/milestone và yêu cầu nộp cần xác nhận theo §15 |

**Phần chạy lâu:** E3/E4 train chính đã xong; test chỉ suy luận và vẽ hình,
không cần train lại. ISIC tùy chọn có thể mất hàng chục phút đến nhiều giờ tùy
dữ liệu/GPU/budget (chưa đo trên ISIC). Attention/Grad-CAM cần forward/backward
trên ảnh chọn, thường nhẹ hơn train cả run; thời gian viết và kiểm chứng script
cần tính riêng. E1/E2 của A, E5/E7 và SAM của C không phải run B được giao.

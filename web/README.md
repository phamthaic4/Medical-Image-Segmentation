# PolypSeg — Frontend demo (Next.js)

Giao diện web cho demo phân đoạn polyp (§8 kế hoạch). Gọi thẳng FastAPI backend (`server/`) từ trình duyệt.

| Trang | Nội dung |
| --- | --- |
| `/` — **Phân đoạn** | Chọn ảnh test mẫu hoặc kéo thả ảnh (tự thu nhỏ ≤ 1024 px), chọn mô hình, thanh trượt ngưỡng τ, 3 chế độ xem (phủ mask / heatmap / ảnh gốc), độ đậm lớp phủ, viền ground truth. Hiện Dice/IoU so với GT (ảnh mẫu), `area_pct`, `latency_ms`. |
| `/so-sanh` — **So sánh mô hình** | Chạy 2–3 mô hình trên cùng ảnh và cùng τ, ô Ground truth, đánh dấu mô hình Dice cao nhất, bảng tóm tắt và độ đồng thuận giữa các mô hình (Dice giữa hai mask). |
| `/benchmark` — **Benchmark** | Kết quả tính sẵn E1–E7: Bảng 2×2, dot-plot mọi thí nghiệm (có bảng), Precision–Recall theo hàm loss, Dice theo kích thước polyp, SAM zero-shot kèm lưới overlay, forest plot kiểm định theo cặp. Không cần backend. |

Lõi (upload, chọn mô hình, τ, overlay, heatmap) là phần của B; so sánh, thư viện ảnh mẫu và Benchmark là phần của C (§8.4). Cả hai do Linh làm.

## Chạy demo trên máy (local)

Cần Python venv của dự án và Node.js ≥ 20 (`winget install OpenJS.NodeJS.LTS`).

**Một lệnh:** từ thư mục gốc repo, nhấn đúp `run_demo.bat` hoặc chạy:

```powershell
.\run_demo.bat              # build bản production rồi chạy: backend :7860 (cửa sổ riêng) + web :3000
.\run_demo.bat -SkipBuild   # đã build rồi thì bỏ bước build, mở nhanh hơn
.\run_demo.bat -Dev         # bản dev, tự tải lại khi sửa code
.\run_demo.bat -Public      # thêm link công khai https://….trycloudflare.com để người khác vào
```

Rồi mở http://localhost:3000. Badge góc phải chuyển sang "Máy chủ sẵn sàng" khi backend nạp xong mô hình (~10–30 giây).

**Link công khai không cần tài khoản (`-Public`):**
- Cần cài cloudflared một lần: `winget install Cloudflare.cloudflared`.
- Script mở Cloudflare Tunnel và in dòng `LINK CÔNG KHAI: https://….trycloudflare.com`. Ai có link đều dùng được cả 3 trang, kể cả chạy mô hình.
- Chỉ cổng 3000 được mở ra ngoài. Web chuyển tiếp `/api/*` sang backend `127.0.0.1:7860` (cấu hình trong `next.config.ts`), nên backend không lộ trực tiếp.
- Hạn chế: link chỉ sống khi máy bật và cửa sổ script còn chạy; mỗi lần chạy lại ra link mới; tốc độ phụ thuộc mạng và CPU của máy.

**Chạy tay** (tương đương):

```powershell
uvicorn server.app:app --port 7860          # cửa sổ 1, từ thư mục gốc repo
cd web; copy .env.example .env.local; npm install; npm run dev   # cửa sổ 2
```

**Checkpoint:** đặt `unet_best.pth` (E1, Thái), `unet_r34_best.pth` (E2, Thái) và `segformer_best.pth` (E3, Long) vào `server/checkpoints/` (thư mục này đã có trong `.gitignore`). Thiếu file nào thì mô hình đó chạy bằng trọng số ngẫu nhiên; cả script lẫn giao diện đều cảnh báo.

Kiểm tra trước khi đẩy code: `npm run lint` (TypeScript) và `npm run build`.

## Deploy lên Internet (Hugging Face Space + Vercel)

Theo §8 kế hoạch: frontend đặt trên Vercel, backend PyTorch đặt trên Hugging Face Space, vì Vercel không chạy được PyTorch. Có 2 script làm hộ phần lớn công việc.

| Bước | Ai làm | Lệnh |
| --- | --- | --- |
| 0. Đăng nhập (một lần) | chủ tài khoản | `hf auth login` (token quyền **write**, tạo ở huggingface.co/settings/tokens) · `cd web; npx vercel login` |
| 1. Checkpoint lên HF Hub + backend lên Space | người có đủ 3 file `.pth` | `python scripts/deploy_space.py --checkpoints server/checkpoints` |
| 2. Đợi Space build (~5–10 phút) | | mở `https://<user>-polyp-seg-api.hf.space/health`, thấy đủ 3 mô hình là được |
| 3. Frontend lên Vercel | | `scripts\deploy_web.ps1 -ApiUrl https://<user>-polyp-seg-api.hf.space` |

- `deploy_space.py` tạo model repo `<user>/polyp-seg-checkpoints` (public) và Space `<user>/polyp-seg-api` (Docker, CPU miễn phí), đặt biến `HF_REPO_ID`, rồi chỉ đẩy những file backend cần (`server/`, `src/infer.py`, `src/models/`, `src/transforms.py`, `tracks/long/models/`). Lần sau chỉ sửa code thì bỏ `--checkpoints`.
- Trên Space đặt `ALLOW_UNWEIGHTED_FALLBACK=false`: thiếu checkpoint nào thì mô hình đó **không** xuất hiện, thay vì chạy bằng trọng số ngẫu nhiên.
- `deploy_web.ps1` nhúng `NEXT_PUBLIC_API_URL` lúc build (dùng `-Preview` nếu chỉ muốn deploy bản thử). CORS của backend đã cho phép `*.vercel.app`.
- Thử image Space trên máy (cần Docker Desktop): `python scripts/deploy_space.py --stage-only build/space`, rồi `docker build -t polyp-space build/space`.

## Trước giờ thuyết trình

- [ ] **Nếu dùng bản Vercel:** Space miễn phí sẽ ngủ khi không có ai truy cập. Mở link `/health` hoặc trang web trước giờ thuyết trình **≥ 10 phút**; badge "Đang đánh thức máy chủ" sẽ chuyển sang "Máy chủ sẵn sàng".
- [ ] **Nếu dùng link Cloudflare (`run_demo.bat -Public`):** chạy trước giờ thuyết trình, rồi mở thử link bằng điện thoại qua 4G (không dùng wifi chung mạng) để chắc người ngoài vào được.
- [ ] **Phương án dự phòng là local:** chạy `run_demo.bat` một lần từ hôm trước để build sẵn. Hôm thuyết trình chạy `run_demo.bat -SkipBuild`, không cần Internet (font hệ thống; ảnh mẫu và số liệu Benchmark có sẵn trong `web/`).
- [ ] Bấm thử 1 ảnh mẫu ở trang Phân đoạn để mô hình "nóng".
- [ ] Mở sẵn video demo dự phòng.

## Cập nhật số liệu và ảnh mẫu

Ảnh mẫu (`public/samples/`), số liệu Benchmark (`src/data/benchmark.json`) và hình SAM (`public/figures/`) sinh tự động, **không sửa tay**:

```powershell
python scripts/export_web_data.py   # đọc results/results_final.csv, results/stats_paired.csv, per_image.csv của E2, data/raw/Kvasir-SEG
```

Chọn 8 ảnh test: 2 polyp nhỏ, 3 vừa, 3 lớn; mỗi nhóm 1 ca khó (Dice của U-Net-R34 thấp) và các ca quanh trung vị.

## Kịch bản video demo dự phòng (~2 phút)

Quay màn hình 1920×1080, trình duyệt ẩn thanh dấu trang, zoom 100%. Mở bản đã deploy (hoặc `run_demo.bat`) và bấm thử một ảnh trước khi quay.

1. **(0:00–0:15) Trang Phân đoạn.** Giới thiệu: chọn ảnh test, chọn mô hình, ngưỡng τ. Bấm một ảnh polyp vừa → mask xanh ngọc khớp viền vàng GT, đọc Dice và thời gian suy luận.
2. **(0:15–0:35) Ngưỡng τ.** Kéo τ từ 0,5 xuống 0,2 rồi lên 0,8: diện tích polyp tăng/giảm. Chuyển sang **Heatmap** để thấy vùng mô hình phân vân ở viền.
3. **(0:35–0:50) Ca khó.** Chọn ảnh polyp nhỏ đầu tiên (Dice thấp) → chỉ ra lỗi bỏ sót/vẽ thừa.
4. **(0:50–1:15) So sánh mô hình.** Mở trang So sánh với ảnh polyp lớn: U-Net scratch / U-Net-R34 / SegFormer-B2 cạnh ô GT, đọc mô hình Dice cao nhất và độ đồng thuận.
5. **(1:15–1:45) Benchmark.** Cuộn qua Bảng 2×2 ("pretraining quan trọng hơn kiến trúc"), rê chuột lên biểu đồ Precision–Recall (Tversky Recall cao nhất), phần SAM (cận trên lạc quan).
6. **(1:45–2:00) Tải ảnh lên.** Kéo thả một ảnh nội soi công khai, nhấn mạnh dòng cảnh báo "không dùng để chẩn đoán".

Lưu video vào Drive nhóm, ghi link vào README gốc.

## Cấu trúc

```
web/
├── src/app/              layout, 3 trang (page.tsx, so-sanh/, benchmark/), globals.css (theme Tailwind v4)
├── src/components/       SegViewer (canvas overlay mask/GT/heatmap), ModelPicker, SourcePicker, controls, charts/
├── src/lib/              api.ts (gọi /health, /models, /predict), store.tsx (trạng thái chung + cache dự đoán), image.ts, models.ts, bench.ts
├── src/data/             samples.json, benchmark.json (tự sinh)
└── public/               samples/ (8 ảnh test + mask), figures/
```

Thiết kế: phong cách trợ lý AI hiện đại — nền trắng, bề mặt xám xanh rất nhạt, bo tròn lớn, nút dạng viên thuốc, tiêu đề chữ gradient xanh lá, ánh sáng xanh lá nhẹ ở đầu trang. Chữ dùng font hệ thống như ChatGPT, Claude, Facebook (Segoe UI trên Windows, San Francisco trên Mac, Roboto trên Android) — không tải font ngoài. Mask xanh lá sáng `#3ae387` (màu bổ sung của niêm mạc đỏ nên tương phản tốt), GT viền vàng `#ffc23d`. Màu định danh mô hình lấy 3 màu đầu của bảng categorical an toàn cho người mù màu. Đổi màu chủ đạo ở khối `@theme` trong `src/app/globals.css`.

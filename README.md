# FaceID — Điểm danh & kiểm soát ra vào bằng nhận dạng khuôn mặt real-time

Hệ thống chấm công và kiểm soát ra vào bằng khuôn mặt, xây dựng mới gồm **2 microservice Python**
(Web Admin + service nhận dạng), dùng **PostgreSQL** cho chấm công và **Qdrant** cho vector khuôn mặt.
Mô hình: **SCRFD-10G + ArcFace R50** (ONNX, chỉ cần CPU), chọn sau khi benchmark 4 pipeline của đề tài
trên dữ liệu thật (xem [Benchmark](#benchmark-4-pipeline)). Chạy native trên MacBook hoặc bằng Docker Compose.

## Chạy

**Native:**

```bash
./setup.sh      # lần đầu: Postgres, venv, thư viện, tải + kiểm tra mô hình, mã hoá ảnh train (~15 phút)
./run.sh        # mỗi lần demo: service nhận dạng (nền, :8001) + Web Admin (http://localhost:5001)
```

**Docker Compose (đủ 5 service, camera giả lập qua RTSP):**

```bash
./scripts/docker_seed.sh   # lần đầu: build image, chép mô hình + ảnh train + dữ liệu chấm công vào volume
docker compose up -d       # http://localhost:8080
```

| Địa chỉ | Là gì |
|---|---|
| http://localhost:8080 | Web Admin (Docker) — native là :5001 |
| http://localhost:8889/demo | Xem luồng camera qua WebRTC (độ trễ thấp) |
| rtsp://localhost:8554/demo | Luồng RTSP camera giả lập (phát lặp `media/demo.mp4`) |
| http://localhost:6333/dashboard | Qdrant dashboard (collection `faces_arcface_r50`) |
| http://127.0.0.1:8002/metrics | Chỉ số Prometheus của service nhận dạng (native: :8001) |

- Webcam thật với Docker: `./scripts/webcam_rtsp.sh` (ffmpeg đẩy webcam lên `rtsp://localhost:8554/cam`),
  rồi `CAMERA_URL=rtsp://mediamtx:8554/cam docker compose up -d recognizer`. Camera IP: đặt `CAMERA_URL=rtsp://…`.
- `media/demo.mp4` và `data/` chứa ảnh khuôn mặt (dữ liệu cá nhân) nên không đưa vào git; tự đặt một video
  vào `media/demo.mp4` trước khi build mediamtx.
- Đăng nhập quản trị: `ADMIN_USER` / `ADMIN_PASSWORD` trong file `.env` (không commit file này).
- Lần chạy native đầu, macOS hỏi quyền **Camera** cho Terminal → *Allow* (lỡ từ chối: *System Settings →
  Privacy & Security → Camera*).

**Dừng khi không dùng** (dữ liệu, ảnh, vector đều giữ nguyên, lần sau chạy lại như trên):

```bash
# Native: bấm Ctrl+C trong cửa sổ đang chạy ./run.sh (dừng cả web lẫn service nhận dạng), rồi tắt Postgres:
brew services stop postgresql@16
# Docker: dừng 5 container rồi tắt máy ảo Colima để trả RAM/CPU (chạy lại: colima start && docker compose up -d)
docker compose stop
colima stop
```

Không dùng `docker compose down -v`: cờ `-v` xoá luôn các volume (CSDL, Qdrant, ảnh, mô hình).

## Kịch bản trình bày (~5 phút)

| Bước | Trang | Nói gì / làm gì |
|---|---|---|
| 1 | **Camera chấm công** (`/`, chưa đăng nhập) | Khách chỉ thấy màn này. Bấm *🔈 Bật lời chào*. Đứng trước camera → "Đang xác minh…" với 3 chấm tiến độ, rồi khung xanh + dấu tích, tên hiện lên, loa đọc "Xin chào …". Người lạ → "Không nhận ra khuôn mặt"; giống 2 nhân viên gần như nhau → "Chưa chắc chắn" (không chấm bừa). Phòng tối → hình tự sáng lên, nền chuyển trắng. |
| 2 | **Bảng chấm công** (`/report`, đăng nhập) | Bấm *Hôm nay*: giờ vừa chấm đã có (xanh = đúng giờ, đỏ = muộn/sớm). Bấm vào giờ → ảnh lúc chấm. Chọn khoảng ngày → *Xuất Excel*. |
| 3 | Bảng chấm công | Chuột phải vào ô giờ → *Thêm giờ chấm công* hoặc *Thêm ghi chú* (nghỉ phép tự tính 0.25 ngày/buổi). |
| 4 | **Nhân viên & Train** (`/admin`) | *+ Thêm nhân viên* → *Tự động chụp 20 ảnh* → *Bắt đầu train* (chỉ mã hoá ảnh mới) → người mới được nhận ra ngay. Khung *Service nhận dạng* hiện mô hình, số vector Qdrant, độ trễ p50/p95 từng bước. |
| 5 | WebRTC / Qdrant / `/metrics` | Luồng camera qua WebRTC, các vector trong Qdrant, chỉ số Prometheus. |

## Kiến trúc

```
 Camera IP / webcam / video ──RTSP──► mediamtx ──WebRTC──► trình duyệt (xem trực tiếp, độ trễ thấp)
                                         │ RTSP
                                         ▼
 ┌─ recognizer.py :8001 ──────────────────────────────────────────────────────────┐
 │ SCRFD tìm mặt + 5 điểm ─► căn chỉnh ─► ArcFace 512 chiều ─► Qdrant top-5/người  │──HTTP──► Qdrant
 │ ─► luật ngưỡng + tỷ lệ ─► 3/5 khung ─► lưu ảnh + INSERT face_log                │──SQL───► PostgreSQL
 │ API: /stream  /api/live  /api/status  /metrics  /api/train  /api/capture        │            │ trigger
 └───────────────────────────────▲─────────────────────────────────────────────────┘            ▼
                                 │ REST (proxy)                                            time_report
 trình duyệt ──► app.py Web Admin :5001 (camera, bảng công, Excel, nhân viên, train) ──SQL──► PostgreSQL
```

| Thành phần | File | Việc |
|---|---|---|
| Web Admin | `app.py`, `templates/`, `static/` | Trang camera, bảng công, xuất Excel, sửa giờ/ghi chú, nhân viên, train; proxy sang recognizer |
| Service nhận dạng | `recognizer.py`, `face.py` | Đọc camera, nhận dạng, ghi chấm công, train vào Qdrant, `/metrics` |
| Mô hình | `faceengine.py` | SCRFD-10G (tìm mặt + 5 điểm mốc) và ArcFace R50 qua onnxruntime |
| Vector DB | `vectordb.py` | Qdrant: 1 điểm/ảnh train, payload `{user_id, path}`; nhúng (native) hoặc server (Docker) |
| CSDL | `db.py`, `schema.sql` | PostgreSQL: nhân viên, lượt chấm, bảng công; trigger tính công tức thì |
| Hạ tầng | `Dockerfile`, `docker-compose.yml`, `docker/` | 5 service: web, recognizer, postgres, qdrant, mediamtx |
| MLOps | `benchmark/`, `scripts/fetch_models.sh`, `.github/workflows/ci.yml` | Benchmark + chọn ngưỡng tái lập được, mô hình kiểm tra SHA-256, CI |

**Luật nhận dạng.** Điểm của một nhân viên = trung bình 5 khoảng cách (1 − cosine) nhỏ nhất từ khuôn mặt tới
ảnh train của người đó. Kết luận là người đứng đầu chỉ khi điểm ≤ `DISTANCE_THRESHOLD` (0,50) **và** ≤
`MATCH_RATIO` (0,80) × điểm người thứ 2; giống 2 người gần như nhau → "chưa chắc chắn"; xa mọi người → người lạ.
Phải ra cùng một người ở 3/5 khung gần nhất mới ghi, sau đó nghỉ 30 giây với người đó.

**Train.** Ảnh mới/đã sửa được mã hoá song song nhiều process, lưu đệm ở `data/embeddings_arcface.npz` và đồng
bộ vào Qdrant theo id = hash(đường dẫn, thời điểm sửa): train lại chỉ thêm ảnh mới và xoá điểm của ảnh đã xoá.
Toàn bộ 13.756 ảnh lần đầu ≈ 14 phút trên MacBook; train thêm 20 ảnh vài giây.

**Khung camera** (`templates/_facecam.html` + `static/facecam.js`, dùng chung cho trang Camera chấm công và Nhân
viên & Train). Hình lấy từ `/video_feed?overlay=0`
(luồng sạch, đã lật gương ở server nếu `CAMERA_MIRROR=1`); lớp phủ do trình duyệt vẽ từ `/api/live`, gồm khung
căn cố định (chính là vùng nhận diện 80% cạnh ngắn) và lớp bám mặt trên canvas: góc hộp mặt và **5 điểm mốc thật
của SCRFD** (2 mắt, mũi, 2 khoé miệng). Toạ độ trả về đã chuẩn hoá 0–1 theo khung hình đang hiển thị, trình duyệt
chỉ quy đổi theo `object-fit` (điện thoại cắt khung vuông). Trạng thái hướng dẫn lấy từ kết quả thật: đang mở camera,
chưa thấy mặt, tiến gần hơn (mặt nhỏ hơn 12% vùng nhận diện), chỉ một người, đưa vào giữa, đang xác minh (k/3 khung),
chưa chắc chắn, không nhận ra, đã xác minh, chấm công thành công (khi `checkins` tăng), lỗi / mất camera kèm nút
Thử lại. Tên chỉ hiện khi đã đủ 3/5 khung. Trang hỏi `/api/live` ~5 lần/giây (không gửi trùng khi đang chờ), vẽ bằng
`requestAnimationFrame` riêng, dừng luồng hình + hẹn giờ khi ẩn tab hoặc rời trang, tôn trọng
`prefers-reduced-motion`. Danh sách "Lượt chấm công gần đây" làm mới mỗi giây (chỉ vẽ lại khi có lượt mới). Nút
*Toàn màn hình* ẩn thanh menu.

**Phòng tối.** Service đo độ sáng trung bình vùng khung vàng mỗi lượt nhận dạng; dưới 0,40 thì tăng sáng hình
**hiển thị** bằng bảng tra gamma (0,4–1) và báo `brightened` qua `/api/live`; trang chấm công hiện nhãn "Phòng tối · đã
tăng sáng hình" và chuyển nền trắng hẳn để màn hình chiếu sáng mặt. Hình dùng để nhận dạng và ảnh lưu làm bằng chứng
vẫn là hình gốc. Tắt bằng `DISPLAY_BRIGHTEN=0`.

**Quyền truy cập.** Chưa đăng nhập chỉ có trang Camera chấm công (menu ẩn); `/report`, `/admin` chuyển sang đăng nhập,
các API bảng công / Excel / ảnh / danh sách nhân viên trả 401; ảnh trong `/logs` chỉ xem được khi đang hiện ở "Lượt
chấm công gần đây".

## Benchmark 4 pipeline

`benchmark/compare.py` chạy cùng một giao thức cho mọi pipeline: mỗi người 30 ảnh trải đều theo thời gian, nửa
đầu làm gallery (504 ảnh), nửa sau làm probe (505 ảnh), 34 người. Ảnh hiện trường: 63 ảnh một nhân viên chụp ở
nơi khác (ánh sáng, đeo kính) + 3 ảnh một em bé không phải nhân viên — là các ảnh chấm công trước 21:30 ngày
12/12/2026 (`FIELD_UNTIL`), nên chạy lại vẫn ra đúng bộ này. Độ trễ đo trên 30 khung 1280×720.

| Pipeline | Phát hiện mặt | Top-1 | EER | TAR@FAR 0,1% | ms/khung | Hiện trường: NV đúng | Người lạ bị từ chối |
|---|---|---|---|---|---|---|---|
| Haar Cascade + LBPH | 95,2% | 90,2% | 12,7% | 71,2% | 5 | 0/63 (chỉ thấy mặt 19/63) | 3/3 |
| MTCNN + FaceNet | 99,9% | 100% | 0,4% | 99,6% | 97 | 63/63 | **2/3** |
| RetinaFace + ArcFace | 100% | 100% | 0,0% | 100% | 345 | 63/63 | 3/3 |
| YOLOv8n-Face + ArcFace | 100% | 99,4% | 1,0% | 97,4% | 86 | 63/63 | 3/3 |
| **SCRFD-10G + ArcFace** (triển khai) | 95,7%* | 100% | 0,0% | 100% | 158 | 63/63 | 3/3 |
| HOG + dlib (baseline) | 95,6% | 99,8% | 1,2% | 96,3% | 278 | 56/63 | 3/3 |

\* Ảnh train là ảnh cắt sát mặt; trên khung camera thật SCRFD thấy mặt 63/63. Chọn SCRFD + ArcFace vì chính xác
như RetinaFace + ArcFace mà nhanh gấp ~2 lần; YOLOv8n nhanh hơn nhưng không cho điểm mốc để căn chỉnh nên kém
chính xác hơn. Chi tiết, đường DET, biểu đồ: `benchmark/results/` (`report.md`, `roc.png`, `accuracy.png`, `latency.png`).

```bash
python3.11 -m venv benchmark/.venv && benchmark/.venv/bin/pip install -r benchmark/requirements.txt
benchmark/.venv/bin/python benchmark/compare.py && benchmark/.venv/bin/python benchmark/report.py
.venv/bin/python benchmark/tune_thresholds.py      # chọn ngưỡng trên toàn bộ ảnh đã mã hoá
```

**Chọn ngưỡng** (`tune_thresholds.py`, 34 người, 6.860 ảnh gallery / 6.876 ảnh probe, lần lượt coi từng người là
người lạ): điểm người quen trung vị 0,081, 99% ≤ 0,295; người lạ gần nhất cũng ≥ 0,583. Ngưỡng 0,50 + tỷ lệ
0,80 cho 100% nhận đúng, 0 nhận nhầm, 0 người lạ lọt trên tập này.

## Hiệu năng và kiểm thử

| Đo | Kết quả |
|---|---|
| Độ trễ 1 khung (native, MacBook CPU) | p50 199 ms / p95 401 ms (tìm mặt 126 · mã hoá 57 · tra Qdrant + quyết định 16) |
| Độ trễ 1 khung (Docker, Colima) | p50 258 ms / p95 414 ms; tra Qdrant server 5 ms |
| Thời gian ghi công | ~1–2 giây từ lúc đứng vào khung (3/5 khung, mỗi 0,3 giây xử lý 1 khung) |
| Test tự động | 30 test pytest (luật quyết định, Qdrant, mô hình, web/đăng nhập/quyền khách, trigger chấm công, dữ liệu lớp phủ `/api/live`, tăng sáng hình) + ruff |
| CI (GitHub Actions) | lint → test với PostgreSQL → tải mô hình + kiểm tra SHA-256 → build image + smoke test |
| Luật chấm công | phát lại lượt chấm thực tế 16/11–12/12/2026 qua trigger, so với bảng công thực tế: 438/446 dòng khớp |

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/ruff check . && .venv/bin/pytest -q          # TEST_DATABASE_URL=… để chạy cả test trigger Postgres
```

**Lưu ý dữ liệu (đã xử lý 12/12/2026):** 20 ảnh trong `data/train/200_Đồng Khánh Trường` (chụp liên tục
ngày 13/05/2026) là ảnh của `35_Phan Anh`: khoảng cách ArcFace 0,17–0,24, trong khi người khác nhau
luôn > 0,58. Vì có 2 mã cùng một khuôn mặt, ID 35 hay bị báo "chưa chắc chắn". Đã chuyển 20 ảnh sang
`data/quarantine/200_Đồng Khánh Trường/`, train lại (Qdrant −20 vector), xoá lượt chấm nhầm 21:37:26 ngày 12/12
của ID 200 (bản sao lưu: `data/quarantine/*_200.csv`). Hồ sơ ID 200 vẫn giữ, thư mục ảnh đang trống: chụp ảnh
đúng người qua trang Nhân viên rồi train. Bản Docker đã xử lý tương tự trong volume `appdata`.

## Luật chấm công

| Cột | Lấy lượt chấm | Đúng giờ khi |
|---|---|---|
| Vào sáng (`in_time`) | sớm nhất trước 12:00 | ≤ 08:15 |
| Ra trưa (`half_time`) | sớm nhất trong 12:00–13:30 | trong 12:00–13:30 |
| Vào chiều (`half_in_time`) | muộn nhất trong 12:00–13:30, nếu không có thì sớm nhất trong 13:30–17:30 | ≤ 13:30 (đã có thì giữ nguyên) |
| Về (`out_time`) | muộn nhất sau 13:30 | ≥ 17:30 |

Trạng thái: 0 = không chấm, 1 = đúng giờ (xanh), 2 = muộn/về sớm (đỏ). Giờ về cách giờ vào chiều ≤ 5 phút
thì chưa tính là về.

## Thư mục và cấu hình

```
data/train/<mã>_<Tên>/*.jpg     ảnh khuôn mặt từng nhân viên (tên thư mục = mã NV + tên)
data/embeddings_arcface.npz      bộ nhớ đệm vector ArcFace (train lại chỉ mã hoá ảnh mới)
data/qdrant/                     Qdrant nhúng (chạy native)
data/logs/yyyy_mm_dd/<mã>/       ảnh chụp lúc chấm công
data/deleted/                    ảnh của nhân viên đã xoá (không xoá hẳn)
data/quarantine/                 ảnh gán nhãn sai đã cách ly (không dùng khi train) + bản sao lưu CSV
models/                          det_10g.onnx (SCRFD), w600k_r50.onnx (ArcFace) — scripts/fetch_models.sh
```

Biến trong `.env` (xem `.env.example`): `DATABASE_URL`, `CAMERA_SOURCE` (`0` = webcam, `rtsp://…`, đường dẫn
video), `CAMERA_MIRROR`, `DISPLAY_BRIGHTEN`, `ADMIN_USER`, `ADMIN_PASSWORD`, `SECRET_KEY`, `HOST`, `PORT`, `QDRANT_URL` (trống =
Qdrant nhúng), `RECOGNIZER_URL`, `DISTANCE_THRESHOLD`, `MATCH_RATIO`, `CONFIRM_NEEDED`, `COOLDOWN_SECONDS`.

Các lượt chấm công nhập sẵn để đối chiếu luật (16/11–12/12/2026) không có ảnh; lượt chấm do hệ thống ghi thì
có ảnh trong `data/logs/`.

Cổng mặc định là 5001, vì cổng 5000 trên macOS đã bị AirPlay Receiver chiếm.

## Folder này chạy độc lập

Mọi thứ cần để chạy nằm trong folder: ảnh train ở `data/train`, mô hình tải về `models/` bằng
`scripts/fetch_models.sh`.
Thứ duy nhất nằm ngoài folder là **dữ liệu chấm công trong PostgreSQL** của máy. Mang sang máy khác:

```bash
pg_dump -Fc --no-owner -d postgresql://face_id:face_id@localhost:5432/faceid -f faceid.dump   # máy nguồn
```

Chép folder (bỏ `.venv` cho nhẹ) và `faceid.dump` sang máy mới, chạy `./setup.sh`, rồi:

```bash
pg_restore --clean --if-exists --no-owner -d postgresql://face_id:face_id@localhost:5432/faceid faceid.dump
```

Dùng Docker Compose thì chỉ cần `./scripts/docker_seed.sh`: script tự chép dữ liệu chấm công từ Postgres native
sang Postgres trong Docker (nếu có).

## Xử lý sự cố

| Hiện tượng | Cách xử lý |
|---|---|
| Màn hình camera đen | Native: cấp quyền Camera cho Terminal, kiểm tra `CAMERA_SOURCE`. Docker: `docker compose logs mediamtx recognizer`. |
| Trang báo "service nhận dạng chưa chạy" | Native: `./run.sh` chạy cả 2 service. Docker: `docker compose ps`, lần đầu recognizer cần ~1 phút nạp Qdrant. |
| Không kết nối được DB | `brew services start postgresql@16`, rồi chạy lại `./setup.sh`. |
| Hay báo "Chua chac chan" | Ảnh train khác điều kiện hiện tại (ánh sáng, kính): chụp bổ sung 20 ảnh tại chỗ rồi train. Nếu luôn bị với một người: kiểm tra có thư mục nhân viên khác chứa ảnh của người đó không. |
| Nhận nhầm người | Chụp thêm ảnh tại nơi đặt camera rồi train; vẫn nhầm thì giảm `DISTANCE_THRESHOLD` hoặc `MATCH_RATIO`. |
| Không nhận ra dù đã train | Đứng vào giữa khung vàng, đủ sáng. |
| Qdrant nhúng báo "already accessed" | Chỉ một tiến trình được mở `data/qdrant`: tắt recognizer đang chạy, hoặc dùng Qdrant server (`QDRANT_URL`). |

"""Cấu hình ứng dụng. Mọi giá trị có thể ghi đè trong file .env (xem .env.example)."""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

# Nạp .env (KEY=VALUE mỗi dòng) — không cần thêm thư viện
_env = BASE_DIR / ".env"
if _env.exists():
    for _line in _env.read_text(encoding="utf-8").splitlines():
        _key, _sep, _value = _line.strip().partition("=")
        if _sep and not _key.startswith("#"):
            os.environ.setdefault(_key.strip(), _value.strip())


def _env_float(key, default):
    return float(os.getenv(key, default))


DB_BACKEND = os.getenv("DB_BACKEND", "postgres").strip().lower()
DATABASE_URL = os.getenv("DATABASE_URL", "postgresql://face_id:face_id@localhost:5432/faceid")
HOST = os.getenv("HOST", "127.0.0.1")   # "0.0.0.0" để máy khác trong mạng LAN xem được
PORT = int(os.getenv("PORT", "5001"))
SECRET_KEY = os.getenv("SECRET_KEY", "doi-chuoi-nay-khi-chay-that")
ADMIN_USER = os.getenv("ADMIN_USER", "admin")
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "admin")

# Camera: "0" = webcam MacBook, hoặc URL rtsp://... của camera IP, hoặc đường dẫn file video
CAMERA_SOURCE = os.getenv("CAMERA_SOURCE", "0")
CAMERA_MIRROR = os.getenv("CAMERA_MIRROR", "1") == "1"   # lật ảnh hiển thị như gương
# phòng tối: tăng sáng hình hiển thị trên trình duyệt (hình dùng để nhận dạng và ảnh lưu vẫn là hình gốc)
DISPLAY_BRIGHTEN = os.getenv("DISPLAY_BRIGHTEN", "1") == "1"

# Dữ liệu
DATA_DIR = Path(os.getenv("DATA_DIR", BASE_DIR / "data"))
TRAIN_DIR = Path(os.getenv("FACE_TRAIN_DIR", DATA_DIR / "train"))      # <id>_<tên>
LOG_DIR = Path(os.getenv("FACE_LOG_ROOT", DATA_DIR)) / "logs"         # logs/yyyy_mm_dd/<id>/<epoch>.jpg
TRASH_DIR = DATA_DIR / "deleted"    # ảnh của nhân viên đã xoá (không xoá hẳn)
EMBEDDINGS_PATH = DATA_DIR / "embeddings_arcface.npz"  # vector ArcFace của từng ảnh train (bộ nhớ đệm khi train lại)

# Vector DB khuôn mặt (Qdrant). Để trống QDRANT_URL = Qdrant nhúng, lưu ở data/qdrant (chạy native, không cần server).
QDRANT_URL = os.getenv("QDRANT_URL", "")                 # vd http://qdrant:6333 trong Docker Compose
QDRANT_PATH = DATA_DIR / "qdrant"
QDRANT_COLLECTION = os.getenv("QDRANT_COLLECTION", "faces_arcface_r50")

# Service nhận dạng (recognizer.py). Web admin gọi qua HTTP: luồng video, chụp ảnh, train, số liệu độ trễ.
RECOGNIZER_HOST = os.getenv("RECOGNIZER_HOST", "127.0.0.1")
RECOGNIZER_PORT = int(os.getenv("RECOGNIZER_PORT", "8001"))
RECOGNIZER_URL = os.getenv("RECOGNIZER_URL", f"http://127.0.0.1:{RECOGNIZER_PORT}")

# Nhận diện (SCRFD + ArcFace). Khoảng cách = 1 - cosine giữa 2 vector (0 = giống hệt).
# Điểm của 1 người = trung bình 5 khoảng cách nhỏ nhất tới ảnh train của người đó (nhỏ = giống).
# Ngưỡng chọn bằng benchmark/tune_thresholds.py (kết quả: benchmark/results/thresholds.json).
DISTANCE_THRESHOLD = _env_float("DISTANCE_THRESHOLD", 0.50)  # điểm tối đa để coi là người quen
MATCH_RATIO = _env_float("MATCH_RATIO", 0.80)                # điểm người thắng phải <= 80% điểm người thứ 2
CONFIRM_NEEDED = int(os.getenv("CONFIRM_NEEDED", "3"))       # số khung hình nhận ra (trong 5 khung gần nhất)
COOLDOWN_SECONDS = _env_float("COOLDOWN_SECONDS", 30)        # không ghi lại cùng người trong khoảng này
PROCESS_INTERVAL = _env_float("PROCESS_INTERVAL", 0.3)       # giây giữa 2 lần nhận diện

"""Cấu hình chung cho pytest.

* Test cần Postgres chỉ chạy khi có TEST_DATABASE_URL (CI tạo DB trống; KHÔNG trỏ vào DB thật — test ghi dữ liệu).
* Test cần mô hình ONNX tự bỏ qua nếu chưa chạy scripts/fetch_models.sh.
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

if os.getenv("TEST_DATABASE_URL"):
    os.environ["DATABASE_URL"] = os.environ["TEST_DATABASE_URL"]   # đặt trước khi import config / db
os.environ.setdefault("ADMIN_USER", "admin")
os.environ["ADMIN_PASSWORD"] = "test-password"
os.environ["SECRET_KEY"] = "test-secret"

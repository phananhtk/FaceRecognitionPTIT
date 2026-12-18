"""Windows: python run_oracle.py D:\\FaceID [--start]. Mặc định chỉ kiểm tra."""
import argparse
import ast
import os
import secrets
import subprocess
import sys
from datetime import date
from pathlib import Path
from urllib.parse import urlsplit


def legacy_settings(root):
    # Chỉ đọc hằng chuỗi, không chạy chương trình cũ hay in thông tin đăng nhập.
    def nodes(file):
        return ast.walk(ast.parse((root / file).read_text(encoding="utf-8-sig")))

    cameras = [n.value.value for n in nodes("facerec_from_webcam.py") if isinstance(n, ast.Assign)
               and any(isinstance(t, ast.Name) and t.id == "RTSP_URL" for t in n.targets)
               and isinstance(n.value, ast.Constant)]
    connections = [n for n in nodes("save_db.py") if isinstance(n, ast.Call)
                   and isinstance(n.func, ast.Attribute) and n.func.attr == "connect"
                   and isinstance(n.func.value, ast.Name) and n.func.value.id == "cx_Oracle"]
    if len(cameras) != 1 or len(connections) != 1 or urlsplit(cameras[0]).scheme not in ("rtsp", "rtsps"):
        raise ValueError("Không xác định được duy nhất một camera RTSP và một kết nối Oracle.")
    user, password, dsn = [ast.literal_eval(a) for a in connections[0].args[:3]]
    if not (root / "TRAIN_DIR").is_dir() or not (root / "logs").is_dir():
        raise ValueError("Kiểm tra TRAIN_DIR và logs của bản cũ.")
    return dict(DB_BACKEND="oracle", ORACLE_USER=user, ORACLE_PASSWORD=password, ORACLE_DSN=dsn,
                CAMERA_SOURCE=cameras[0], CAMERA_MIRROR="0", FACE_TRAIN_DIR=str(root / "TRAIN_DIR"),
                FACE_LOG_ROOT=str(root), HOST="127.0.0.1", RECOGNIZER_HOST="127.0.0.1",
                DATA_DIR=str(Path(__file__).resolve().parent / "data-oracle"), QDRANT_URL="",
                PYTHONUTF8="1", OPENCV_LOG_LEVEL="SILENT")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("legacy", type=Path)
    parser.add_argument("--start", action="store_true")
    args = parser.parse_args()
    os.environ.update(legacy_settings(args.legacy.resolve()))
    os.chdir(Path(__file__).resolve().parent)
    import cv2

    import config
    from people import person_dirs
    from storage import db

    db.init()
    ids = set(db.member_names())
    folders = set(person_dirs())
    if not ids.intersection(folders):
        raise RuntimeError("Không có mã nhân viên trùng giữa Oracle và TRAIN_DIR.")
    db.categories()
    db.report(date.today(), date.today())
    db.recent_logs(1)
    db.today_summary()
    print(f"Oracle OK. {len(ids & folders)}/{len(ids)} nhân viên có thư mục ảnh.")
    cam = cv2.VideoCapture(config.CAMERA_SOURCE, cv2.CAP_FFMPEG,
                           [cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 10000, cv2.CAP_PROP_READ_TIMEOUT_MSEC, 10000])
    try:
        if not cam.read()[0]:
            raise RuntimeError("Không đọc được camera IP.")
    finally:
        cam.release()
    print("RTSP OK.")
    if not args.start:
        return
    if config.ADMIN_PASSWORD in ("", "admin", "doi-mat-khau"):
        raise ValueError("Đặt ADMIN_PASSWORD riêng trong .env trước khi chạy.")
    os.environ["SECRET_KEY"] = secrets.token_urlsafe(48)
    config.DATA_DIR.mkdir(exist_ok=True)
    children = []
    try:
        for script in ("app.py", "recognizer.py"):
            children.append(subprocess.Popen([sys.executable, "-X", "utf8", script]))
        while True:
            for child in children:
                try:
                    code = child.wait(timeout=1)
                except subprocess.TimeoutExpired:
                    continue
                raise SystemExit(code)
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
            child.wait()


if __name__ == "__main__":
    main()

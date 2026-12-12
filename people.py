"""Thư mục ảnh nhân viên (data/train/<id>_<tên>/) — dùng chung cho web admin và service nhận dạng."""
import unicodedata

import config

IMAGE_EXT = {".jpg", ".jpeg", ".png"}


def ascii_text(text):
    """Bỏ dấu tiếng Việt (tên thư mục, chữ vẽ bằng OpenCV — font Hershey chỉ có ASCII)."""
    text = unicodedata.normalize("NFD", text.replace("đ", "d").replace("Đ", "D"))
    return "".join(c for c in text if unicodedata.category(c) != "Mn").encode("ascii", "ignore").decode()


def person_dirs():
    """{user_id: thư mục ảnh} của các thư mục dạng "<id>_<tên>" trong data/train."""
    if not config.TRAIN_DIR.is_dir():
        return {}
    return {int(d.name.split("_", 1)[0]): d for d in sorted(config.TRAIN_DIR.iterdir())
            if d.is_dir() and d.name.split("_", 1)[0].isdigit()}


def photos(folder):
    """Ảnh train trong 1 thư mục nhân viên."""
    return [f for f in folder.iterdir() if f.suffix.lower() in IMAGE_EXT] if folder else []

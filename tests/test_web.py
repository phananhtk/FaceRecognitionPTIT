"""Web admin: đăng nhập, phân quyền API, chuyển tiếp sang service nhận dạng, báo cáo chấm công (cần Postgres)."""
import os
from datetime import date, datetime

import pytest

import app as webapp
import config

needs_db = pytest.mark.skipif(not os.getenv("TEST_DATABASE_URL"), reason="cần TEST_DATABASE_URL (Postgres trống)")


@pytest.fixture()
def client():
    webapp.app.config["TESTING"] = True
    return webapp.app.test_client()


def login(client):
    return client.post("/login", data={"username": config.ADMIN_USER, "password": "test-password", "next": "/admin"})


def test_admin_api_requires_login(client):
    assert client.get("/api/employees").status_code == 401
    assert client.get("/admin").status_code == 302


def test_guest_only_sees_kiosk(client):
    """Chưa đăng nhập: chỉ có màn chấm công; bảng công, Excel, ảnh chấm công đều cần đăng nhập."""
    assert client.get("/report").status_code == 302
    for url in ("/api/report", "/api/export", "/api/members", "/api/categories",
                "/api/images?userId=1&at=2026-12-12T08:00"):
        assert client.get(url).status_code == 401, url
    html = client.get("/").get_data(as_text=True)
    assert 'href="/report"' not in html and 'href="/admin"' not in html and "/login" in html


def test_wrong_password_rejected(client):
    r = client.post("/login", data={"username": config.ADMIN_USER, "password": "sai"})
    assert r.status_code == 200 and "Sai tên đăng nhập".encode() in r.data


def test_open_redirect_blocked(client):
    r = client.post("/login", data={"username": config.ADMIN_USER, "password": "test-password",
                                    "next": "//evil.example"})
    assert r.headers["Location"] == "/report"


def test_recognizer_down_gives_503(client, monkeypatch):
    monkeypatch.setattr(config, "RECOGNIZER_URL", "http://127.0.0.1:9")   # cổng không có service
    login(client)
    r = client.get("/api/system")
    assert r.status_code == 503 and "chưa chạy" in r.get_json()["error"]


def test_live_overlay_data_reports_recognizer_down(client, monkeypatch):
    monkeypatch.setattr(config, "RECOGNIZER_URL", "http://127.0.0.1:9")   # trang camera công khai, không cần đăng nhập
    r = client.get("/api/live")
    assert r.status_code == 503 and r.headers["Cache-Control"] == "no-store"
    assert "chưa chạy" in r.get_json()["error"]


def test_kiosk_page_uses_clean_stream_and_overlay_script(client):
    html = client.get("/").get_data(as_text=True)
    assert 'class="fc-landmarks"' in html and "facecam.js" in html and "kiosk.js" in html
    assert 'aria-live="polite"' in html and 'id="btn-full"' in html


def test_admin_camera_uses_browser(client):
    login(client)
    html = client.get("/admin").get_data(as_text=True)
    assert "client-video" in html and "client-camera.js" in html and "video_feed" not in html
    assert 'href="/report"' in html and "Đăng xuất" in html          # đã đăng nhập: thấy đủ menu


@pytest.fixture()
def database():
    import db
    db.init()
    db.run("TRUNCATE face_log, time_report, user_info RESTART IDENTITY")
    db.add_member(901, "Nguyen Van Test")
    return db


@needs_db
def test_face_log_trigger_builds_daily_report(client, database):
    day = date(2026, 12, 14)                                         # thứ Hai
    database.add_log(901, "Nguyen Van Test", datetime(2026, 12, 14, 7, 55), None)
    database.add_log(901, "Nguyen Van Test", datetime(2026, 12, 14, 17, 40), None)
    rows = database.report(day, day, 901)
    assert len(rows) == 1
    assert rows[0]["in_time"].strftime("%H:%M") == "07:55"
    assert rows[0]["out_time"].strftime("%H:%M") == "17:40"
    login(client)
    r = client.get("/api/report?from=2026-12-14&to=2026-12-14&userId=901")
    assert r.status_code == 200 and r.get_json()[0]["in_time"] == "07:55:00"


@needs_db
def test_guest_sees_only_recent_log_images(client, database, tmp_path, monkeypatch):
    monkeypatch.setattr(config, "LOG_DIR", tmp_path)
    folder = tmp_path / "2026_12_14" / "901"
    folder.mkdir(parents=True)
    for name in ("a.jpg", "b.jpg"):
        (folder / name).write_bytes(b"jpg")
    database.add_log(901, "Nguyen Van Test", datetime(2026, 12, 14, 7, 55), "logs/2026_12_14/901/a.jpg")
    assert client.get("/logs/2026_12_14/901/a.jpg").status_code == 200      # đang hiện ở lượt gần đây
    assert client.get("/logs/2026_12_14/901/b.jpg").status_code == 401      # ảnh khác: cần đăng nhập
    login(client)
    assert client.get("/logs/2026_12_14/901/b.jpg").status_code == 200


def test_client_capture(client, tmp_path, monkeypatch):
    import cv2
    import numpy as np

    monkeypatch.setattr(config, 'TRAIN_DIR', tmp_path)
    monkeypatch.setattr(webapp.db, 'member_names', lambda: {42: "Test"})
    url = '/api/employees/42/capture'
    assert client.post(url).status_code == 401
    login(client)
    assert client.post(url).status_code == 415
    assert client.post(url, data=b'bad', content_type='image/jpeg').status_code == 400
    data = cv2.imencode('.jpg', np.zeros((60, 80, 3), dtype=np.uint8))[1].tobytes()
    opts = dict(data=data, content_type='image/jpeg')
    assert client.post('/api/employees/3/capture', **opts).status_code == 404
    monkeypatch.setattr(webapp, '_client_face', lambda frame: None)
    assert client.post(url, **opts).status_code == 422
    assert not list(tmp_path.iterdir())
    monkeypatch.setattr(webapp, '_client_face', lambda frame: frame[:20, :20])
    assert client.post(url, **opts).json == {'photos': 1}
    assert client.post(url, **opts).json == {'photos': 2}
    assert len(list((tmp_path / '42_Test').glob('*.jpg'))) == 2

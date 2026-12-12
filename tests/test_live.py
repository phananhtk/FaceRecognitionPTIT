"""Dữ liệu cho lớp vẽ trên trang camera (/api/live): trạng thái hướng dẫn, toạ độ hộp mặt + điểm mốc."""
import json
import time
from types import SimpleNamespace

import numpy as np

import config
import face
import recognizer as svc


def test_face_status():
    assert face.face_status(None, 35, True) == "stranger"
    assert face.face_status(face.UNSURE, 35, True) == "unsure"
    assert face.face_status(35, 35, True) == "recognized"
    assert face.face_status(35, 35, False) == "verifying"
    assert face.face_status(45, 35, True) == "verifying"     # người khác người đang được xác nhận


def test_live_state_guidance():
    one = lambda status, edge=False: {"status": status, "edge": edge}  # noqa: E731
    assert face.live_state([], 0) == "no_face"
    assert face.live_state([], 1) == "too_small"
    assert face.live_state([one("verifying"), one("stranger")], 0) == "multiple"
    assert face.live_state([one("verifying", edge=True)], 0) == "off_center"
    assert face.live_state([one("recognized", edge=True)], 0) == "recognized"   # đã xác minh thì báo thành công
    assert face.live_state([one("unsure")], 0) == "unsure"


def _live(mirror, monkeypatch, uid=35, confirmed=True, logged=None, luma=0.5):
    monkeypatch.setattr(config, "CAMERA_MIRROR", mirror)
    fake = SimpleNamespace(_last_logged={35: logged} if logged else {}, luma=luma)
    # như SCRFD thật: numpy.float32, toạ độ trong vùng khung vàng (cạnh 576)
    box = tuple(np.float32(v) for v in (100, 50, 200, 200, 0.9))
    pts = np.array([[130, 100], [170, 100], [150, 130], [135, 160], [165, 160]], np.float32)
    found = [(0, 0, 0, 0, uid, 0.2)]
    return face.Recognizer._live(fake, (720, 1280, 3), (352, 72, 576), [(box, pts)], found, 0,
                                 35, confirmed, {35: 2}, {35: "Phan Anh"})


def test_live_coordinates_follow_displayed_frame(monkeypatch):
    plain = _live(False, monkeypatch)
    mirrored = _live(True, monkeypatch)
    json.dumps([plain, mirrored])                        # phải tuần tự hoá được (không còn numpy.float32)
    assert plain["frame"] == [1280, 720] and plain["roi"] == [352 / 1280, 72 / 720, 576 / 1280, 576 / 720]
    f, g = plain["faces"][0], mirrored["faces"][0]
    assert f["box"] == [round(452 / 1280, 4), round(122 / 720, 4), round(552 / 1280, 4), round(272 / 720, 4)]
    # lật gương: x -> 1 - x, hộp vẫn trái < phải, y giữ nguyên
    assert g["box"][0] < g["box"][2]
    assert abs(g["box"][0] - (1 - f["box"][2])) < 1e-3 and g["box"][1] == f["box"][1]
    assert all(abs(gp[0] - (1 - fp[0])) < 1e-3 and gp[1] == fp[1] for gp, fp in zip(g["points"], f["points"]))
    assert len(f["points"]) == 5 and f["edge"] is False


def test_live_recognized_and_verifying_details(monkeypatch):
    rec = _live(False, monkeypatch, logged=time.time())["faces"][0]
    assert rec["status"] == "recognized" and rec["name"] == "Phan Anh" and "logged_at" in rec
    assert _live(False, monkeypatch)["brightened"] is False
    assert _live(False, monkeypatch, luma=0.15)["brightened"] is True      # phòng tối: giao diện báo đã tăng sáng
    ver = _live(False, monkeypatch, confirmed=False)["faces"][0]
    assert ver["status"] == "verifying" and ver["votes"] == 2 and "name" not in ver   # chưa xác minh: không lộ tên


def _service(monkeypatch, error=None, age=0.1, live_age=0.1):
    cam = SimpleNamespace(error=error, age=lambda: age)
    rec = SimpleNamespace(live={"at": time.time() - live_age, "frame": [1280, 720], "roi": [0, 0, 1, 1],
                                "faces": [{"status": "verifying"}], "state": "verifying"},
                          metrics=SimpleNamespace(checkins=3), last_checkin=None)
    monkeypatch.setattr(svc, "camera", cam, raising=False)
    monkeypatch.setattr(svc, "recognizer", rec, raising=False)


def test_live_payload_camera_states(monkeypatch):
    _service(monkeypatch, error="Đang mở camera...", age=None)
    assert svc.live_payload()["state"] == "starting"
    _service(monkeypatch, error="Không mở được camera: 0")
    p = svc.live_payload()
    assert p["state"] == "camera_error" and p["camera_error"].startswith("Không mở") and p["faces"] == []
    _service(monkeypatch, age=10)
    assert svc.live_payload()["state"] == "camera_lost"
    _service(monkeypatch, live_age=10)
    assert svc.live_payload()["state"] == "busy" and svc.live_payload()["faces"] == []
    _service(monkeypatch)
    p = svc.live_payload()
    assert p["state"] == "verifying" and p["faces"] and p["checkins"] == 3
    assert p["confirm_needed"] == config.CONFIRM_NEEDED


def test_display_gamma_only_brightens_dark_scenes():
    assert face.display_gamma(None) == 1.0 and face.display_gamma(0.5) == 1.0
    assert face.display_gamma(0.2) < 1.0
    assert face.display_gamma(0.05) == 0.4                          # chặn dưới: không đẩy nhiễu quá mức
    assert face.display_gamma(0.1) <= face.display_gamma(0.3) < 1.0   # càng tối càng tăng mạnh


def test_brighten_lifts_dark_frame_and_keeps_extremes():
    dark = np.full((4, 4, 3), 40, np.uint8)
    out = face.brighten(dark, face.display_gamma(40 / 255))
    assert out.mean() > dark.mean() * 2 and out.dtype == np.uint8
    edges = np.array([[[0, 0, 0], [255, 255, 255]]], np.uint8)
    assert (face.brighten(edges, 0.5) == edges).all()               # đen vẫn đen, trắng vẫn trắng
    assert face.brighten(dark, 1.0) is dark                          # đủ sáng: giữ nguyên, không tốn công

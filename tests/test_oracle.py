from datetime import date, datetime
from unittest.mock import Mock, MagicMock

import pytest

import db_oracle as db
import face
from run_oracle import legacy_settings


def test_legacy_config_never_runs_old_code(tmp_path):
    (tmp_path / "TRAIN_DIR").mkdir()
    (tmp_path / "logs").mkdir()
    (tmp_path / "facerec_from_webcam.py").write_text("RTSP_URL = 'rtsp://example/live'\nraise RuntimeError")
    (tmp_path / "save_db.py").write_text("cx_Oracle.connect('user', 'test', 'host:1521/service')")
    env = legacy_settings(tmp_path)
    assert env["CAMERA_SOURCE"] == "rtsp://example/live"
    assert env["DB_BACKEND"] == "oracle" and env["ORACLE_DSN"] == "host:1521/service"


def test_oracle_report_dates(monkeypatch):
    query = Mock(return_value=[{"report_day": datetime(2026, 12, 18)}, {"report_day": None}])
    monkeypatch.setattr(db, "rows", query)
    day = date(2026, 12, 18)
    assert db.report(day, day) == [{"report_day": day}, {"report_day": None}]
    assert query.call_args.kwargs["end_day"] == date(2026, 12, 19)


def test_manual_entry_atomic(monkeypatch):
    pool = MagicMock()
    monkeypatch.setattr(db, "pool", pool)
    conn = pool.acquire.return_value.__enter__.return_value
    cur = conn.cursor.return_value.__enter__.return_value
    cur.rowcount = 2
    when = datetime(2026, 12, 18, 8)
    with pytest.raises(ValueError):
        db.set_time(1, when.date(), "in_time", when, "Test", "logs/a.jpg")
    conn.rollback.assert_called_once()
    conn.commit.assert_not_called()
    cur.rowcount = 1
    db.add_log(1, "Test", when, "logs/b.jpg")
    conn.commit.assert_called_once()
    assert cur.execute.call_args.args[0] == db.LOG_SQL


def test_camera_masks_url(monkeypatch):
    monkeypatch.setattr(face.threading.Thread, "start", lambda self: None)
    camera = face.Camera("rtsp://user:private@example/live")
    assert camera.label == "Camera IP" and not camera.is_file


def test_no_repeat_or_stale_camera_votes(monkeypatch):
    rec = object.__new__(face.Recognizer)
    rec.camera = Mock()
    frame = object()
    rec.camera.read.side_effect = [(frame, 99), (frame, 99), (frame, 91), StopIteration]
    rec._votes = [1]
    rec._process = Mock()
    monkeypatch.setattr(face.time, "time", lambda: 100)
    monkeypatch.setattr(face.time, "sleep", lambda _: None)
    with pytest.raises(StopIteration):
        rec._run()
    rec._process.assert_called_once_with(frame, 99)
    assert not rec._votes


def test_corridor_roi(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setenv("CAMERA_ROI", "490,190,740")
    assert face.roi(SimpleNamespace(shape=(1440, 2560, 3))) == (490, 190, 740)
    assert face.roi(SimpleNamespace(shape=(720, 1280, 3))) == (245, 95, 370)

"""Truy cập PostgreSQL — toàn bộ câu SQL của ứng dụng nằm trong file này."""
from psycopg import sql
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

import config

pool = ConnectionPool(config.DATABASE_URL, min_size=1, max_size=8, open=False,
                      kwargs={"autocommit": True, "row_factory": dict_row})

SLOTS = ("in_time", "half_time", "half_in_time", "out_time")   # sáng, trưa, đầu chiều, cuối giờ
NOTE_SLOTS = {                                                  # mã buổi (category TIME) -> cột áp dụng
    "IN_TIME": SLOTS[:1], "HALF_TIME": SLOTS[1:2], "HALF_IN_TIME": SLOTS[2:3], "OUT_TIME": SLOTS[3:],
    "FULL_SANG": SLOTS[:2], "FULL_CHIEU": SLOTS[2:], "FULL": SLOTS,
}
LEAVE_COLUMN = {"NGHI_PHEP": "nghi_phep", "NGHI_KHONG_PHEP": "nghi_khong_phep"}


def init(apply_schema=True):
    """Mở pool; web admin còn tạo/cập nhật schema (schema.sql chạy lại nhiều lần được).

    Service nhận dạng gọi init(apply_schema=False) để 2 tiến trình không cùng lúc chạy DDL.
    """
    pool.open(wait=True, timeout=30)
    if apply_schema:
        with pool.connection() as conn:
            conn.execute((config.BASE_DIR / "schema.sql").read_text(encoding="utf-8"))


def rows(query, params=None):
    with pool.connection() as conn:
        return conn.execute(query, params).fetchall()


def run(query, params=None):
    with pool.connection() as conn:
        conn.execute(query, params)


# ─── Nhân viên ────────────────────────────────────────────────────────────────

def members():
    return rows("SELECT id, full_name FROM user_info WHERE deleted = 0 ORDER BY thu_tu NULLS LAST, id")


def member_names():
    return {r["id"]: r["full_name"] for r in members()}


def add_member(user_id, full_name):
    """Thêm mới, hoặc khôi phục nhân viên đã xoá. Trả về False nếu mã đang được dùng."""
    with pool.connection() as conn:
        cur = conn.execute(
            "INSERT INTO user_info (id, full_name, thu_tu) "
            "VALUES (%s, %s, (SELECT COALESCE(max(thu_tu), 0) + 1 FROM user_info)) "
            "ON CONFLICT (id) DO UPDATE SET full_name = EXCLUDED.full_name, deleted = 0 "
            "WHERE user_info.deleted = 1", (user_id, full_name))
        return cur.rowcount == 1


def delete_member(user_id):
    run("UPDATE user_info SET deleted = 1 WHERE id = %s", (user_id,))


def sync_members(folders):
    """Thư mục ảnh train {id: tên} chưa có trong user_info thì thêm vào (không đụng người đã xoá)."""
    with pool.connection() as conn:
        for user_id, name in folders.items():
            conn.execute("INSERT INTO user_info (id, full_name, thu_tu) "
                         "VALUES (%s, %s, (SELECT COALESCE(max(thu_tu), 0) + 1 FROM user_info)) "
                         "ON CONFLICT (id) DO NOTHING", (user_id, name))


def categories():
    return rows("SELECT type, code, name FROM category ORDER BY id")


# ─── Chấm công ────────────────────────────────────────────────────────────────

def add_log(user_id, name, when, img_url):
    """Ghi 1 lượt nhận diện. Trigger face_log_report sẽ tự cập nhật time_report."""
    run("INSERT INTO face_log (log_date, user_id, name, img_url) VALUES (%s, %s, %s, %s)",
        (when, user_id, name, img_url))


def report(day_from, day_to, user_id=None):
    """Mỗi nhân viên x mỗi ngày có dữ liệu; nhân viên chưa chấm công vẫn có 1 dòng trống."""
    return rows(
        # t.* đứng trước để user_id/full_name của user_info ghi đè (t.user_id NULL khi không có dữ liệu)
        "SELECT t.*, u.id AS user_id, u.full_name FROM user_info u "
        "LEFT JOIN time_report t ON t.user_id = u.id AND t.report_day BETWEEN %(f)s AND %(t)s "
        "WHERE u.deleted = 0 AND (%(u)s::bigint IS NULL OR u.id = %(u)s) "
        "ORDER BY u.thu_tu NULLS LAST, u.id, t.report_day",
        {"f": day_from, "t": day_to, "u": user_id})


def images_near(user_id, when, minutes=15):
    """Ảnh chụp lúc chấm công trong khoảng ±minutes quanh một mốc giờ."""
    return rows("SELECT log_date, img_url FROM face_log WHERE user_id = %s AND img_url IS NOT NULL "
                "AND log_date BETWEEN %s - make_interval(mins => %s) AND %s + make_interval(mins => %s) "
                "ORDER BY log_date", (user_id, when, minutes, when, minutes))


def recent_logs(limit=12):
    return rows("SELECT f.id, f.log_date, f.user_id, COALESCE(u.full_name, f.name) AS full_name, f.img_url "
                "FROM face_log f LEFT JOIN user_info u ON u.id = f.user_id ORDER BY f.id DESC LIMIT %s",
                (limit,))


def today_summary():
    return rows("SELECT count(*) FILTER (WHERE t.user_id IS NOT NULL) AS present, count(*) AS total "
                "FROM user_info u LEFT JOIN time_report t ON t.user_id = u.id AND t.report_day = CURRENT_DATE "
                "WHERE u.deleted = 0")[0]


def set_time(user_id, day, slot, when, name, img_url=None):
    """Thêm giờ chấm công bằng tay cho 1 buổi (trigger set_status_in tính lại trạng thái)."""
    assert slot in SLOTS
    upsert = sql.SQL(
        "INSERT INTO time_report (user_id, user_name, report_day, {col}, {status}) VALUES (%s, %s, %s, %s, 1) "
        "ON CONFLICT (user_id, report_day) DO UPDATE SET {col} = EXCLUDED.{col}, {status} = 1"
    ).format(col=sql.Identifier(slot), status=sql.Identifier(f"{slot}_status"))
    with pool.connection() as conn, conn.transaction():
        if img_url:
            conn.execute("INSERT INTO face_log (log_date, user_id, name, img_url) VALUES (%s, %s, %s, %s)",
                         (when, user_id, name, img_url))
        conn.execute(upsert, (user_id, name, day, when))


def set_note(user_id, day, time_code, reason, note, name):
    """Ghi chú / lý do cho 1 hoặc nhiều buổi; nghỉ phép cộng 0.25 ngày mỗi buổi (cả ngày = 1)."""
    cols = NOTE_SLOTS[time_code]
    sets = [sql.SQL("{} = %(note)s, {} = %(reason)s").format(sql.Identifier(f"{c}_note"),
                                                              sql.Identifier(f"{c}_reason")) for c in cols]
    leave = LEAVE_COLUMN.get(reason)
    if leave:
        expr = "1" if time_code == "FULL" else f"LEAST(COALESCE({leave}, 0) + {0.25 * len(cols)}, 1)"
        sets.append(sql.SQL("{} = " + expr).format(sql.Identifier(leave)))
    params = {"u": user_id, "d": day, "n": name, "note": note, "reason": reason}
    with pool.connection() as conn, conn.transaction():
        conn.execute("INSERT INTO time_report (user_id, user_name, report_day) VALUES (%(u)s, %(n)s, %(d)s) "
                     "ON CONFLICT (user_id, report_day) DO NOTHING", params)
        conn.execute(sql.SQL("UPDATE time_report SET {} WHERE user_id = %(u)s AND report_day = %(d)s")
                     .format(sql.SQL(", ").join(sets)), params)

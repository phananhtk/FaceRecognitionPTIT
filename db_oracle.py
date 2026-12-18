"""Schema FACE_ID hiện có. Oracle quản lý trigger và lịch tổng hợp CALL_TIME."""
import os
from contextlib import contextmanager
from datetime import datetime, timedelta

from attendance import LEAVE_COLUMN, NOTE_SLOTS, SLOTS

pool = None
LOG_SQL = "INSERT INTO face_log (log_date,user_id,name,img_url) VALUES (:ts,:uid_num,:nm,:img)"


def init(apply_schema=False):
    import oracledb

    global pool
    if os.getenv("ORACLE_CLIENT_DIR"):
        oracledb.init_oracle_client(lib_dir=os.environ["ORACLE_CLIENT_DIR"])
    pool = oracledb.create_pool(user=os.environ["ORACLE_USER"], password=os.environ["ORACLE_PASSWORD"],
                                dsn=os.environ["ORACLE_DSN"], min=1, max=6, increment=1)
    rows("SELECT id, full_name, deleted, thu_tu FROM user_info WHERE 1=0")


@contextmanager
def transaction():
    with pool.acquire() as conn, conn.cursor() as cur:
        try:
            yield cur
            conn.commit()
        except Exception:
            conn.rollback()
            raise


def rows(query, **params):
    with pool.acquire() as conn, conn.cursor() as cur:
        cur.execute(query, params)
        keys = [col[0].lower() for col in cur.description]
        return [dict(zip(keys, row)) for row in cur]


def members():
    return rows("SELECT id, full_name FROM user_info WHERE deleted=0 ORDER BY thu_tu NULLS LAST, id")


def member_names():
    return {r["id"]: r["full_name"] for r in members()}


def add_member(user_id, full_name):
    with transaction() as cur:
        cur.execute("LOCK TABLE user_info IN SHARE ROW EXCLUSIVE MODE WAIT 3")
        cur.execute("MERGE INTO user_info u USING (SELECT :uid_num person_id, :nm full_name FROM dual) s "
                    "ON (u.id=s.person_id) WHEN MATCHED THEN UPDATE SET u.full_name=s.full_name, "
                    "u.deleted=0 WHERE u.deleted=1 WHEN NOT MATCHED THEN INSERT (id,full_name,deleted,thu_tu) "
                    "VALUES (s.person_id,s.full_name,0,(SELECT NVL(MAX(thu_tu),0)+1 FROM user_info))",
                    uid_num=user_id, nm=full_name)
        return cur.rowcount == 1


def delete_member(user_id):
    with transaction() as cur:
        cur.execute("UPDATE user_info SET deleted=1 WHERE id=:uid_num", uid_num=user_id)


def categories():
    return rows("SELECT type, code, name FROM category ORDER BY id")


def add_log(user_id, name, when, img_url):
    with transaction() as cur:
        cur.execute(LOG_SQL, ts=when, uid_num=user_id, nm=name, img=img_url)


def report(day_from, day_to, user_id=None):
    data = rows("SELECT t.*, u.id AS user_id, u.full_name FROM user_info u LEFT JOIN time_report t "
                "ON t.user_id=u.id AND t.report_day>=:start_day AND t.report_day<:end_day "
                "WHERE u.deleted=0 AND (:uid_num IS NULL OR u.id=:uid_num) "
                "ORDER BY u.thu_tu NULLS LAST,u.id,t.report_day",
                start_day=day_from, end_day=day_to + timedelta(days=1), uid_num=user_id)
    for row in data:
        if isinstance(row["report_day"], datetime):
            row["report_day"] = row["report_day"].date()
    return data


def images_near(user_id, when, minutes=15):
    delta = timedelta(minutes=minutes)
    return rows("SELECT log_date,img_url FROM face_log WHERE user_id=:uid_num AND img_url IS NOT NULL "
                "AND log_date BETWEEN :lo AND :hi ORDER BY log_date", uid_num=user_id, lo=when-delta, hi=when+delta)


def recent_logs(limit=12):
    return rows("SELECT * FROM (SELECT f.id,f.log_date,f.user_id,NVL(u.full_name,f.name) AS full_name,f.img_url "
                "FROM face_log f LEFT JOIN user_info u ON u.id=f.user_id ORDER BY f.id DESC) WHERE ROWNUM<=:n",
                n=limit)


def today_summary():
    return rows("SELECT COUNT(DISTINCT t.user_id) AS present, COUNT(DISTINCT u.id) AS total FROM user_info u "
                "LEFT JOIN time_report t ON t.user_id=u.id AND TRUNC(t.report_day)=TRUNC(SYSDATE) "
                "WHERE u.deleted=0")[0]


def _save_report(cur, user_id, day, name, assignments, **params):
    cur.execute("SELECT id FROM user_info WHERE id=:uid_num AND deleted=0 FOR UPDATE WAIT 3", uid_num=user_id)
    if not cur.fetchone():
        raise ValueError("Nhân viên không tồn tại")
    cur.execute("INSERT INTO time_report (user_id,user_name,report_day) SELECT :uid_num,:nm,:dt FROM dual "
                "WHERE NOT EXISTS (SELECT 1 FROM time_report WHERE user_id=:uid_num AND TRUNC(report_day)=:dt)",
                uid_num=user_id, nm=name, dt=day)
    cur.execute(f"UPDATE time_report SET {assignments} WHERE user_id=:uid_num AND TRUNC(report_day)=:dt",
                uid_num=user_id, dt=day, **params)
    if cur.rowcount != 1:
        raise ValueError("Cần đúng một bản ghi chấm công cho nhân viên trong ngày")


def set_time(user_id, day, slot, when, name, img_url=None):
    if slot not in SLOTS:
        raise ValueError("Buổi chấm công không hợp lệ")
    with transaction() as cur:
        if img_url:
            cur.execute(LOG_SQL, ts=when, uid_num=user_id, nm=name, img=img_url)
        _save_report(cur, user_id, day, name, f"{slot}=:ts, {slot}_status=1", ts=when)


def set_note(user_id, day, time_code, reason, note, name):
    cols = NOTE_SLOTS[time_code]
    sets = [f"{c}_note=:memo, {c}_reason=:reason" for c in cols]
    leave = LEAVE_COLUMN.get(reason)
    if leave:
        sets.append(f"{leave}=LEAST(NVL({leave},0)+{len(cols)*0.25},1)")
    with transaction() as cur:
        _save_report(cur, user_id, day, name, ", ".join(sets), memo=note, reason=reason)

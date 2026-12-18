"""Chọn cùng một cơ sở dữ liệu cho web và dịch vụ nhận dạng."""
import config

if config.DB_BACKEND == "oracle":
    import db_oracle as db
elif config.DB_BACKEND == "postgres":
    import db
else:
    raise ValueError("DB_BACKEND phải là postgres hoặc oracle")

__all__ = ["db"]

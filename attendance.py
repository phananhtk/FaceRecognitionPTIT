SLOTS = ("in_time", "half_time", "half_in_time", "out_time")   # sáng, trưa, đầu chiều, cuối giờ
NOTE_SLOTS = {                                                  # mã buổi (category TIME) -> cột áp dụng
    "IN_TIME": SLOTS[:1], "HALF_TIME": SLOTS[1:2], "HALF_IN_TIME": SLOTS[2:3], "OUT_TIME": SLOTS[3:],
    "FULL_SANG": SLOTS[:2], "FULL_CHIEU": SLOTS[2:], "FULL": SLOTS,
}
LEAVE_COLUMN = {"NGHI_PHEP": "nghi_phep", "NGHI_KHONG_PHEP": "nghi_khong_phep"}

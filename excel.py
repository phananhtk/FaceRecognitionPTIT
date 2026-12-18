"""Xuất bảng chấm công ra Excel: mỗi nhân viên 1 dòng, mỗi ngày 4 cột (giống ExportExcel.java)."""
from datetime import timedelta
from io import BytesIO

from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, Side

from attendance import SLOTS

SLOT_HEADERS = ("8:00", "12:00", "13:30", "17:30")  # vào sáng, ra trưa, vào chiều, về
FONT = "Times New Roman"


def build(rows, members, day_from, day_to, title):
    days = [day_from + timedelta(n) for n in range((day_to - day_from).days + 1)]
    data = {(r["user_id"], r["report_day"]): r for r in rows if r["report_day"]}
    wb = Workbook()
    ws = wb.active
    ws.title = "Chấm công"

    ws.cell(1, 1, title).font = Font(name=FONT, bold=True, size=14)
    for col, text in ((1, "ID"), (2, "Họ và tên")):
        ws.cell(3, col, text)
        ws.merge_cells(start_row=3, start_column=col, end_row=4, end_column=col)
    for i, day in enumerate(days):
        col = 3 + 4 * i
        ws.cell(3, col, day.strftime("%d/%m/%Y"))
        ws.merge_cells(start_row=3, start_column=col, end_row=3, end_column=col + 3)
        for j, text in enumerate(SLOT_HEADERS):
            ws.cell(4, col + j, text)

    late = Font(name=FONT, color="C00000")  # muộn / về sớm tô đỏ
    for row, m in enumerate(members, start=5):
        ws.cell(row, 1, m["id"])
        ws.cell(row, 2, m["full_name"])
        for i, day in enumerate(days):
            rec = data.get((m["id"], day))
            for j, slot in enumerate(SLOTS):
                cell = ws.cell(row, 3 + 4 * i + j, rec[slot].strftime("%H:%M:%S") if rec and rec[slot] else None)
                if rec and rec[f"{slot}_status"] == 2:
                    cell.font = late

    side = Side(style="thin")
    for r_idx, cells in enumerate(ws.iter_rows(min_row=3, max_row=4 + len(members)), start=3):
        for cell in cells:
            cell.border = Border(left=side, right=side, top=side, bottom=side)
            cell.alignment = Alignment(horizontal="left" if cell.column == 2 and r_idx > 4 else "center",
                                       vertical="center")
            if r_idx <= 4:
                cell.font = Font(name=FONT, bold=True)
            elif cell.font.color is None:
                cell.font = Font(name=FONT)
    ws.column_dimensions["A"].width = 7
    ws.column_dimensions["B"].width = 28
    for col in range(3, 3 + 4 * len(days)):
        ws.column_dimensions[ws.cell(4, col).column_letter].width = 10
    ws.freeze_panes = "C5"

    buf = BytesIO()
    wb.save(buf)
    return buf.getvalue()

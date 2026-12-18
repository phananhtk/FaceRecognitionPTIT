# FaceID trên Windows với Oracle và camera RTSP

Giải nén vào thư mục riêng trên PC. Giữ nguyên thư mục FaceID cũ. Dùng PowerShell trong thư mục mới, Python 3.11 x64. Thay đường dẫn ví dụ bằng thư mục chứa save_db.py, facerec_from_webcam.py, TRAIN_DIR và logs trên máy đích.

```powershell
$OldFaceID = 'D:\FaceID'
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-oracle.txt
.\.venv\Scripts\python.exe -X utf8 run_oracle.py $OldFaceID
```

Lệnh cuối chỉ đọc Oracle, đối chiếu mã nhân viên với thư mục ảnh và thử một khung hình RTSP. Chương trình đọc RTSP_URL và ba đối số chuỗi của cx_Oracle.connect từ code cũ. Nếu máy dùng Oracle Client, có thể khai báo ORACLE_CLIENT_DIR trong .env trỏ tới thư mục chứa oci.dll. Không chạy schema.sql trên Oracle.

Trước khi chạy thật, tạo .env trong thư mục mới với ADMIN_USER và ADMIN_PASSWORD riêng, mỗi dòng một KEY=VALUE. Giữ tệp này riêng trên máy đích. Kiểm tra cổng 5001 và 8001 còn trống. Xác nhận cơ chế tổng hợp FACE_LOG sang TIME_REPORT của Oracle vẫn hoạt động. Dừng tiến trình nhận diện cũ trước khi chạy lệnh sau để tránh ghi trùng.

```powershell
.\.venv\Scripts\python.exe -X utf8 run_oracle.py $OldFaceID --start
```

Mở http://127.0.0.1:5001 trên PC. Lần đầu dịch vụ sẽ tạo bộ vector riêng trong data-oracle. Kiểm tra hình ảnh, số nhân viên và báo cáo. Ảnh train và logs dùng chung với bản cũ. Thay đổi nhân viên, ảnh và bảng công sẽ tác động tới dữ liệu thật. Không chạy hai chương trình nhận diện cùng lúc.

Để quay lại bản cũ, dùng Ctrl+C ở cửa sổ chạy bản mới, kiểm tra cả hai tiến trình đã dừng rồi khởi động lại bản cũ theo cách ban đầu. Các bản ghi đã lưu trong Oracle vẫn được giữ lại.

# PyGeoStat Professional — Streamlit UI Edition

Ứng dụng Python/Streamlit phục vụ phân tích địa thống kê trong dầu khí. Phiên bản này tập trung nâng cấp giao diện và trải nghiệm thao tác; giữ lại lõi xử lý địa thống kê và bộ tạo báo cáo hiện có.

## 1. Cấu trúc thư mục

- `app.py`: giao diện Streamlit, các màn hình 1D và 2D/3D.
- `geostat_core.py`: xử lý dữ liệu, thống kê, biến đổi, variogram, mô hình, kriging, KED/co-kriging, SGS và tính toán liên quan.
- `report_generator.py`: tạo báo cáo Word song ngữ.
- `requirements.txt`: thư viện Python cần cài.

## 2. Chạy trên Windows

1. Cài Python 3.10 hoặc mới hơn (khuyến nghị Python 3.11/3.12).
2. Giải nén toàn bộ thư mục dự án.
3. Mở Terminal/CMD tại thư mục có `app.py`.
4. Tạo môi trường ảo và cài thư viện:

```bash
python -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

5. Khởi chạy ứng dụng:

```bash
streamlit run app.py
```

Trình duyệt sẽ mở giao diện tại địa chỉ localhost do Streamlit cung cấp.

## 3. Chạy nhanh bằng file BAT

Có thể chạy `run_windows.bat`. Lần đầu vẫn cần cài dependencies bằng lệnh `pip install -r requirements.txt`.

## 4. Các khu vực giao diện

- **Workspace / Dữ liệu đầu vào:** tải dữ liệu hoặc mở bộ dữ liệu demo, đặt tên dự án và chọn cột.
- **Dữ liệu & Declustering:** kiểm tra dữ liệu, xử lý trùng tọa độ và hiệu chỉnh lệch mẫu cụm giếng.
- **Thống kê & Chuẩn hóa:** thống kê mô tả, kiểm tra phân phối và lựa chọn phép biến đổi.
- **Variogram 2D/3D:** phân tích đẳng hướng, dị hướng và phương ngang/phương đứng khi dữ liệu có tọa độ Z.
- **Mô hình & Cross-validation:** khớp mô hình variogram và đánh giá dự báo.
- **Ordinary Kriging / KED & Co-Kriging:** nội suy và sử dụng biến phụ khi dữ liệu đáp ứng yêu cầu.
- **SGS & Đánh giá trữ lượng:** mô phỏng và phân tích phân bố kết quả.
- **Báo cáo kỹ thuật:** xuất báo cáo Word tiếng Việt và tiếng Anh.

## 5. Định dạng dữ liệu hiện được bộ đọc hỗ trợ

- LAS 1.2 / LAS 2.0 (bao gồm WRAP YES/NO theo parser hiện có).
- GSLIB / Geo-EAS.
- DAT, CSV, TXT và tệp văn bản không có phần mở rộng khi nội dung phù hợp cấu trúc parser.

**Lưu ý:** UI phiên bản này chưa bổ sung parser mới cho Excel/XLSX, Parquet, HDF5, NetCDF, Shapefile, GeoJSON, GRDECL hay RESQML. Không chọn các định dạng đó với kỳ vọng chúng đã được hỗ trợ. Đây là hạng mục riêng của giai đoạn nâng cấp bộ đọc dữ liệu.

## 6. Phạm vi thay đổi của phiên bản UI

- Làm mới bố cục tổng thể, khu vực tiêu đề, sidebar, thẻ số liệu, tab, bảng và khung biểu đồ.
- Bỏ logo/nhận diện thương hiệu của website tham chiếu; dùng nhận diện trung tính riêng cho PyGeoStat Professional.
- Giữ luồng tính toán trong `geostat_core.py` và nội dung tạo báo cáo trong `report_generator.py`.
- Không thay đổi phương pháp địa thống kê chỉ để làm đẹp giao diện.

## 7. Lưu ý khoa học

Kết quả nội suy/mô phỏng phụ thuộc vào hệ tọa độ, đơn vị đo, chất lượng dữ liệu, xử lý giá trị null, mô hình variogram và các giả thiết đầu vào. Kiểm định thống kê không tự động chứng minh dữ liệu tuân theo phân phối chuẩn; kết quả kriging/SGS và chỉ tiêu trữ lượng cần được diễn giải theo bối cảnh địa chất–vỉa chứa.

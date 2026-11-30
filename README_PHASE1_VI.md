# PyGeoStat – Giai đoạn 1: Variogram có kiểm soát Pure Nugget

## Nội dung thay đổi

1. Bổ sung mô hình `Pure Nugget` độc lập.
2. Giữ quy ước tham số tương thích với phần còn lại của ứng dụng: `(Nugget, Partial sill, Range)`. Với Pure Nugget, `Partial sill = 0` và `Range = NaN` (không xác định).
3. Khớp Spherical, Exponential và Gaussian bằng WLS có trọng số theo số cặp ở từng lag.
4. Đánh dấu Range không đáng tin cậy nếu partial sill quá nhỏ, hoặc Range nằm ngoài miền lag có thể nhận dạng (nhỏ hơn lag đầu hoặc lớn hơn 1.5 lần lag cuối).
5. Chạy LOO Cross-validation cho các mô hình và so sánh với Pure Nugget.
6. Chỉ đề xuất mô hình cấu trúc nếu CV RMSE tốt hơn Pure Nugget ít nhất 1% và Range đạt điều kiện nhận dạng.
7. Báo cáo Word ghi `N/A` cho Range của Pure Nugget và tránh kết luận sai rằng mô hình Pure Nugget thể hiện một cấu trúc liên tục không gian.

## Cài đặt / cập nhật

1. Sao lưu thư mục dự án hiện tại.
2. Giải nén gói nâng cấp vào thư mục dự án PyGeoStat.
3. Chọn ghi đè các tệp `app.py`, `geostat_core.py`, `report_generator.py`, `requirements.txt`.
4. Giữ nguyên các tệp dữ liệu và thư mục khác của dự án.
5. Trong môi trường ảo đã kích hoạt, chạy:

```bash
python -m pip install -r requirements.txt
python -m py_compile app.py geostat_core.py report_generator.py
python -m unittest discover -s tests -v
streamlit run app.py
```

## Kết quả kiểm tra tham chiếu

Với bộ 50 mẫu FU1POR được nhúng trong mã nguồn tham chiếu, 8 lag và tối thiểu 5 cặp/lag:

- Pure Nugget LOO CV RMSE: xấp xỉ `3.7962`.
- Spherical: xấp xỉ `3.7963`; Range không được nhận dạng đủ tin cậy.
- Exponential: xấp xỉ `3.8098`; Range không được nhận dạng đủ tin cậy.
- Gaussian: xấp xỉ `3.9104`; Range không được nhận dạng đủ tin cậy.
- Mô hình được đề xuất: `Pure Nugget`.

Các giá trị trên là kết quả của cấu hình tham chiếu này, không phải kết luận phổ quát cho mọi bộ dữ liệu. Cần chạy lại với dữ liệu và tham số thực tế của người dùng.

## Giới hạn của giai đoạn 1

- CV hiện tại là LOO trên cùng bộ dữ liệu; đây chưa phải nested spatial block CV.
- Chưa thay đổi thuật toán anisotropy, Co-Kriging, SGS hay declustering.
- Streamlit chưa được cài trong môi trường kiểm thử đóng gói này; `app.py` đã được kiểm tra cú pháp nhưng cần chạy giao diện trên môi trường của người dùng.

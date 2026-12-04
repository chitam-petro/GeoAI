# PyGeoStat Pro – Bổ sung: Dự án nhiều giếng (LAS + Well head + Bản đồ mặt)

## Tệp mới / thay đổi
| Tệp | Trạng thái | Nội dung |
|---|---|---|
| `project_loader.py` | **mới** | Đọc N file LAS, file Well head (Petrel), các bản đồ mặt Petrel "scattered data"; QC; chia mẫu log theo lớp; tạo bảng số. |
| `project_ui.py` | **mới** | Giao diện nạp dự án (thanh bên + khu QC/bản đồ mặt). |
| `app.py` | sửa nhỏ | Thêm lựa chọn "Dự án nhiều giếng" ở mục 1; luồng 1D/2D/3D, KED, SGS, báo cáo giữ nguyên. |
| `geostat_core.py` | sửa nhỏ | Thêm chỉ số `CV NSE`; `CV R²` của Pure Nugget = NaN (xem mục Lưu ý). |
| `test_project_loader.py` | **mới** | 8 test tự chứa bằng dữ liệu tổng hợp. |
`report_generator.py` và `requirements.txt` không đổi.

## Cách dùng
1. Chép các tệp vào thư mục dự án (ghi đè `app.py`, `geostat_core.py`).
2. `streamlit run app.py` → ở thanh bên, mục **Nguồn dữ liệu** chọn *Dự án nhiều giếng*.
3. Nhập đường dẫn thư mục chứa toàn bộ file (LAS, Well head, các bản đồ). Nhận diện theo **nội dung**, không cần đuôi file; file rỗng và `*_crsmeta.xml` được bỏ qua.
4. Chọn giếng, curve facies, **mã facies = cát**, mức dữ liệu và lớp. Bảng kết quả đi thẳng vào các tab hiện có.

## Hai mức dữ liệu
- **Tóm tắt theo giếng & lớp (2D/KED):** mỗi giếng một dòng cho lớp đã chọn: `X, Y, NTG, P_facies_*, Thickness, <curve>_mean…`. Dùng cho variogram 2D, Ordinary Kriging, KED/Co-kriging (ví dụ biến phụ = `Thickness` hoặc `RMS_mean`).
- **Mẫu log theo độ sâu (3D):** mỗi mẫu một dòng, có `Depth` (tuyệt đối) và `Z_flat` (độ sâu theo địa tầng, đã "làm phẳng" theo lớp). Chọn cột Z trong thanh bên.

## Quy ước dữ liệu
- Độ sâu LAS và độ sâu bản đồ cùng hệ; datum KB = 0 nên MD = TVD (không có số liệu độ nghiêng).
- Lớp = khoảng giữa hai mặt liên tiếp, xếp từ nông đến sâu. Độ dày lớp lấy từ bản đồ tại giếng (nội suy song tuyến tính).
- Giếng ngoài vùng phủ bản đồ, hoặc có log sâu hơn mặt đáy, bị bỏ khỏi danh sách mặc định (vẫn chọn lại được).

## Lưu ý khoa học
- Facies là biến **phân loại**: không krig mã facies. Dùng `NTG` (tỉ lệ cát) hoặc `P_facies_*` (tỉ lệ từng facies) làm biến mục tiêu.
- Tab **SGS & Trữ lượng** tính STOIIP coi biến là **độ rỗng**. Với NTG chỉ nên đọc bản đồ P90/P50/P10 của NTG, không dùng con số STOIIP.
- Với ~30 giếng cách nhau trung vị ~4.4 km, range ngang khó xác định; kiểm tra cột "Range đáng tin cậy" và so với Pure Nugget.
- `CV R²` trước đây tính bằng r² nên Pure Nugget luôn ra 1.0 (dự báo LOO là trung bình các điểm còn lại, tương quan nghịch hoàn hảo với giá trị thật). Nay Pure Nugget = NaN; dùng `CV NSE` (1 − SSE/SST) để so sánh. Việc chọn mô hình vốn dựa trên CV RMSE nên không đổi.

## Bổ sung: hiển thị 3D giếng & mặt cắt (kiểu Petrel)
Trong khu **🗂️ Dự án** (mở expander phía trên các tab) có thêm 2 tab:
- **🧊 Giếng & mặt 3D** (`viz3d.py`): log facies tô màu theo legend, 5 mặt địa tầng bán trong suốt, tên giếng, nền tối, chỉnh độ phóng đại thẳng đứng. Bật ô "Vẽ cảnh 3D" khi cần (nặng hơn).
- **📐 Mặt cắt giếng**: chọn các giếng theo thứ tự dọc một đường; hiển thị mặt địa tầng nội suy và cột facies tại giếng.

Tên & màu facies lấy từ legend Petrel: Sandy Gravel, Gravelly Sand, Coral, Slightly Gravelly Sand, Gravelly Muddy Sand, Slightly Gravelly Muddy Sand, Silty Sand, Sand, Slightly Gravelly Mud, Gravelly Mud, Granite. **Thứ tự mã 1→11 là suy luận từ thứ tự legend** (mã 3 hiếm = Coral, mã 11 chỉ ở LK02 = Granite); sửa trong bảng nếu sai.

Giới hạn: giữa các giếng chưa có mô hình facies, nên chưa có ảnh "mặt cắt phủ kín facies" như cửa sổ Intersection của Petrel; cần bước mô phỏng facies 3D (SIS) trên lưới bám theo mặt địa tầng.

"""
prepare_project.py - Đóng gói dữ liệu dự án thành thư mục gọn để đưa vào repo GitHub / chạy trên Streamlit Cloud.

Cách dùng (chạy trên MÁY CỦA BẠN, nơi có dữ liệu gốc):
    python prepare_project.py "D:\\Downloads\\GeoAI\\raw_data" data
    python prepare_project.py "D:\\Downloads\\GeoAI\\raw_data" data --step 2     # lưới thưa 50 m, nhỏ hơn ~4 lần

Kết quả thư mục `data/` gồm: các file LAS, file Well head (copy nguyên), mỗi bản đồ mặt -> <tên>.npz (nén, ~6 MB/mặt).
Chép thư mục `data/` vào cùng chỗ với app.py trong repo rồi commit; app sẽ tự dùng làm nguồn dữ liệu mặc định.
"""
import os
import shutil
import sys

import project_loader as pl


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    step = 1
    if "--step" in sys.argv:
        step = int(sys.argv[sys.argv.index("--step") + 1])
        args = [a for a in args if a != str(step)]
    if not args:
        print(__doc__)
        return
    src_dir = args[0].strip().strip('"')
    out_dir = args[1] if len(args) > 1 else "data"
    os.makedirs(out_dir, exist_ok=True)
    total = 0
    for s in pl.sources_from_folder(src_dir):
        kind = pl.classify(s)
        if kind in ("las", "wellhead"):
            dst = os.path.join(out_dir, s.name)
            shutil.copyfile(os.path.join(src_dir, s.name), dst)
        elif kind == "surface":
            surf = pl.read_surface(s.read(), os.path.splitext(s.name)[0])
            dst = os.path.join(out_dir, surf["name"] + ".npz")
            with open(dst, "wb") as f:
                f.write(pl.surface_to_npz_bytes(surf, step))
        else:
            print(f"  bỏ qua: {s.name} ({kind})")
            continue
        sz = os.path.getsize(dst)
        total += sz
        print(f"  {kind:9s} {os.path.basename(dst):28s} {sz / 1e6:7.2f} MB")
    print(f"\nXong: {total / 1e6:.1f} MB trong thư mục '{out_dir}'. Mỗi file < 25 MB nên upload thẳng bằng giao diện web GitHub được.")


if __name__ == "__main__":
    main()

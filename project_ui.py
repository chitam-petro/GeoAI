"""
project_ui.py - Giao diện nạp "Dự án nhiều giếng" (LAS + Well head + Bản đồ mặt) cho PyGeoStat Pro.
Hàm chính: render_project_loader() -> (raw_df, meta); bảng số này được đưa vào luồng 2D/3D hiện có.
"""
import os

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import project_loader as pl

try:  # mô hình facies 3D là tuỳ chọn: thiếu file thì chỉ tắt tab này
    import facies3d as f3
    import viz_model as vmod
except Exception as _fm_err:  # noqa: BLE001
    f3 = vmod = None
    _FM_ERR = str(_fm_err)

import importlib

# Các module hiển thị/mô hình là TUỲ CHỌN và được nạp lười: nếu thiếu file thì chỉ tắt phần tương ứng, và tự thử nạp
# lại ở lần chạy sau (không cần khởi động lại app sau khi bổ sung file).
viz3d = f3 = vmod = None
_VIZ_ERR = _FM_ERR = ""


def _refresh_modules():
    global viz3d, f3, vmod, _VIZ_ERR, _FM_ERR
    if viz3d is None:
        try:
            viz3d = importlib.import_module("viz3d")
            _VIZ_ERR = ""
        except Exception as e:  # noqa: BLE001
            _VIZ_ERR = f"{type(e).__name__}: {e}"
    if f3 is None or vmod is None:
        try:
            f3 = importlib.import_module("facies3d")
            vmod = importlib.import_module("viz_model")
            _FM_ERR = ""
        except Exception as e:  # noqa: BLE001
            f3 = vmod = None
            _FM_ERR = f"{type(e).__name__}: {e}"


def _files_here():
    try:
        d = os.path.dirname(os.path.abspath(__file__))
        return ", ".join(sorted(f for f in os.listdir(d) if f.endswith(".py")))
    except Exception:  # noqa: BLE001
        return "(không liệt kê được)"


LEVEL_2D = "Tóm tắt theo giếng & lớp (2D / KED)"
LEVEL_3D = "Mẫu log theo độ sâu (3D)"
MAX_3D_POINTS = 3000


@st.cache_resource(show_spinner="Đang đọc LAS, Well head và bản đồ mặt (lần đầu mất vài giây)…")
def _load_cached(sig, _sources):
    return pl.load_project(_sources)


@st.cache_data(show_spinner=False)
def _build_table(sig, _proj, wells, facies_col, sand_codes, level, zone_sel, min_cover, min_thick, step, zones3d):
    S = pl.build_samples(_proj, list(wells), facies_col, sand_codes)
    if level == LEVEL_2D:
        Z = pl.build_zone_summary(_proj, S, facies_col, min_cover, min_thick)
        if Z.empty:
            raise ValueError("Không có giếng nào đủ dữ liệu trong các lớp. Kiểm tra: (1) giếng đã chọn có nằm trong "
                             "vùng phủ bản đồ không (xem tab QC giếng); (2) 'Độ phủ log tối thiểu' và 'Độ dày lớp "
                             "tối thiểu' có đặt quá cao không.")
        have = sorted(Z["Zone"].unique())
        Z = Z[Z["Zone"] == zone_sel].reset_index(drop=True)
        if Z.empty:
            raise ValueError(f"Lớp '{zone_sel}' không có giếng nào thoả điều kiện lọc. Lớp đang có dữ liệu: {', '.join(have)}.")
        first = [c for c in ("X", "Y", "NTG") if c in Z.columns]
        pf = [c for c in Z.columns if c.startswith("P_facies_")]
        rest = [c for c in Z.columns if c not in first + pf and c not in ("Well", "Zone")]
        df = Z[["Well"] + first + pf + rest]
        names = df["Well"].tolist()
        out = pl.numeric_table(df).dropna(axis=1, how="all")
        return out, names
    S = S[S["Zone_id"].isin(list(zones3d))]
    S = pl.resample_samples(S, step)
    first = [c for c in ("X", "Y", "Depth", "Z_flat", "SAND") if c in S.columns]
    rest = [c for c in S.columns if c not in first and c not in ("Well", "Zone_top", "Zone_base")]
    df = S[["Well"] + first + rest]
    names = df["Well"].tolist()
    return pl.numeric_table(df).dropna(axis=1, how="all"), names


DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")
BUNDLE = "Dữ liệu đi kèm ứng dụng (thư mục data/)"
LOCAL = "Đọc từ thư mục trên máy chạy app"
UPLOAD = "Upload nhiều file"


def _folder_sources(folder):
    srcs = pl.sources_from_folder(folder)
    sig = ("folder", folder, tuple((s.name, s.size, int(os.path.getmtime(os.path.join(folder, s.name)))) for s in srcs))
    return sig, srcs


def _sources_ui():
    st.markdown("**Nguồn file dự án**")
    has_bundle = os.path.isdir(DATA_DIR) and any(pl.classify(s) != "ignore" for s in pl.sources_from_folder(DATA_DIR))
    opts = ([BUNDLE] if has_bundle else []) + [LOCAL, UPLOAD]
    how = st.radio("Cách nạp", opts, key="pj_how", label_visibility="collapsed")
    if how == BUNDLE:
        st.caption("Dùng dữ liệu đã đóng gói sẵn cùng app (tạo bằng prepare_project.py). Nhanh và nhẹ.")
        return _folder_sources(DATA_DIR)
    if how == LOCAL:
        folder = st.text_input("Đường dẫn thư mục chứa LAS, Well head, bản đồ", value=st.session_state.get("pj_folder", ""),
                               placeholder=r"D:\Downloads\GeoAI\data", key="pj_folder")
        st.caption("Chỉ dùng khi app chạy trên chính máy của bạn. Trên Streamlit Cloud, đường dẫn này là máy chủ "
                   "chứ không phải máy bạn: hãy chép thư mục data/ vào repo.")
        if not folder:
            st.info("Nhập đường dẫn thư mục dữ liệu.")
            return None, None
        folder = folder.strip().strip('"')
        if not os.path.isdir(folder):
            st.error("Thư mục không tồn tại trên máy đang chạy app.")
            return None, None
        return _folder_sources(folder)
    ups = st.file_uploader("Chọn file: *.las, Well head, bản đồ *.npz (đã đóng gói). Bỏ qua *_crsmeta.xml",
                           accept_multiple_files=True, type=None, key="pj_ups")
    st.caption("Bản đồ gốc dạng text nặng ~90 MB/file, dễ bị ngắt kết nối khi upload. Nên chạy prepare_project.py để "
               "nén thành .npz (~6 MB/mặt) trước khi upload.")
    if not ups:
        return None, None
    srcs = [pl.source_from_bytes(u.name, u.getvalue()) for u in ups]
    return ("upload", tuple((s.name, s.size) for s in srcs)), srcs


def _map_preview(proj, qc, used, surf_name):
    s = next(x for x in proj.surfaces if x["name"] == surf_name)
    xs, ys, Z = pl.preview_surface(s)
    fig = go.Figure(go.Heatmap(x=xs, y=ys, z=Z, colorscale="Viridis", colorbar=dict(title="Độ sâu (m)"),
                               zsmooth=False))
    inside = qc["Well"].isin(used)
    fig.add_scatter(x=qc.loc[inside, "X"], y=qc.loc[inside, "Y"], mode="markers+text", text=qc.loc[inside, "Well"],
                    textposition="top center", textfont=dict(size=9, color="white"), name="Giếng dùng",
                    marker=dict(size=7, color="white", line=dict(width=1, color="black")))
    if (~inside).any():
        fig.add_scatter(x=qc.loc[~inside, "X"], y=qc.loc[~inside, "Y"], mode="markers+text",
                        text=qc.loc[~inside, "Well"], textposition="top center", name="Giếng bị loại",
                        marker=dict(size=9, color="red", symbol="x"))
    fig.update_layout(height=520, yaxis=dict(scaleanchor="x"), xaxis_title="X (m)", yaxis_title="Y (m)",
                      title=f"Mặt {surf_name} và vị trí giếng", legend=dict(orientation="h"))
    return fig


def render_project_loader():
    _refresh_modules()
    with st.sidebar:
        sig, srcs = _sources_ui()
    if srcs is None:
        st.info("⬅️ Chọn nguồn file dự án ở thanh bên (thư mục hoặc upload).")
        st.stop()
    try:
        proj = _load_cached(sig, srcs)
    except Exception as e:
        st.error(f"Không nạp được dự án: {e}")
        st.stop()

    qc = pl.build_qc(proj)
    cat = pl.curve_catalog(proj)
    disc = [c for c in cat["Curve"] if pl.is_discrete(c)] if not cat.empty else []

    with st.sidebar:
        st.markdown("**Giếng & facies**")
        default_wells = qc.loc[qc["Mặc định dùng"], "Well"].tolist()
        wells = st.multiselect("Giếng sử dụng", qc["Well"].tolist(), default=default_wells, key="pj_wells")
        if not wells:
            st.error("Chọn ít nhất 1 giếng.")
            st.stop()
        outside = qc.loc[qc["Well"].isin(wells) & qc["Cảnh báo"].str.contains("ngoài vùng phủ"), "Well"].tolist()
        if outside:
            if len(outside) == len(wells):
                st.error("Tất cả giếng đã chọn nằm ngoài vùng phủ bản đồ nên không chia được lớp. Hãy chọn thêm giếng khác.")
                st.stop()
            st.warning(f"Giếng ngoài vùng phủ bản đồ (sẽ không có lớp): {', '.join(outside)}")
        facies_col = None
        sand_codes = []
        if disc:
            fi = disc.index("FaciesLog") if "FaciesLog" in disc else 0
            facies_col = st.selectbox("Curve facies (rời rạc)", disc, index=fi, key="pj_fac")
            codes = pl.facies_codes(proj, facies_col)
            names = viz3d.FACIES_DEFAULT if viz3d is not None else {}
            labels = {int(k): f"{int(k)} – {names.get(int(k), ('Facies',))[0]}  ({int(v)} mẫu)"
                      for k, v in codes.items()}
            sand_codes = st.multiselect("Mã facies = CÁT / reservoir (để tính NTG)", list(labels),
                                        format_func=lambda k: labels[k], key="pj_sand")
            if not sand_codes:
                st.caption("Chưa chọn mã cát → chưa có NTG/SAND. Vẫn có tỉ lệ từng facies (P_facies_*) để làm biến mục tiêu.")
        level = st.radio("Mức dữ liệu đưa vào phân tích", [LEVEL_2D, LEVEL_3D], key="pj_level")
        zone_names = {k: v for k, v in proj.zone_names.items()}
        if level == LEVEL_2D:
            zone_sel = st.selectbox("Lớp (zone)", [zone_names[k] for k in sorted(zone_names)], key="pj_zone")
            min_cover = st.slider("Độ phủ log tối thiểu của lớp", 0.1, 1.0, 0.6, 0.05, key="pj_cov")
            min_thick = st.number_input("Độ dày lớp tối thiểu (m)", 0.0, 50.0, 0.5, 0.1, key="pj_thk")
            step, zones3d = 0.0, tuple()
        else:
            zsel = st.multiselect("Lớp đưa vào", [zone_names[k] for k in sorted(zone_names) if k > 0],
                                  default=[zone_names[k] for k in sorted(zone_names) if k > 0], key="pj_z3")
            inv = {v: k for k, v in zone_names.items()}
            zones3d = tuple(inv[z] for z in zsel) or tuple(k for k in zone_names if k > 0)
            step = st.number_input("Gộp mẫu mỗi (m); 0 = giữ nguyên 0.1 m", 0.0, 10.0, 0.5, 0.1, key="pj_step")
            zone_sel, min_cover, min_thick = "ALL", 0.6, 0.5
            st.caption("Mẫu log cách 0.1 m rất dày và tương quan mạnh; gộp 0.5 m giúp variogram 3D nhanh và ít thiên lệch.")

    tab_sig = (sig, tuple(wells), facies_col, tuple(sand_codes), level, zone_sel, min_cover, min_thick, step, zones3d)
    try:
        raw_df, row_names = _build_table(sig, proj, tuple(wells), facies_col, tuple(sand_codes), level, zone_sel,
                                         min_cover, min_thick, step, zones3d)
    except Exception as e:
        st.error(f"Không tạo được bảng dữ liệu: {e}")
        st.stop()
    # cột hằng số (ví dụ NTG = 1 khi tick tất cả mã là cát) làm variogram = 0 ở mọi lag
    const = [c for c in raw_df.columns if c not in ("X", "Y") and raw_df[c].nunique(dropna=True) <= 1]
    if const:
        raw_df = raw_df.drop(columns=const)
        shown = [c for c in const if not c.startswith(("Zone_", "Coverage"))]
        if shown:
            st.sidebar.warning("Đã bỏ cột không đổi (variance = 0, không thể làm variogram): " + ", ".join(shown)
                               + (". NTG không đổi thường do tick TẤT CẢ hoặc KHÔNG mã nào là cát; "
                                  "hãy chọn một nhóm mã cát hợp lý." if "NTG" in shown or "SAND" in shown else "."))
    if level == LEVEL_3D and len(raw_df) > MAX_3D_POINTS:
        st_new = max(step, 0.1)
        for _ in range(12):
            st_new *= 1.5
            raw_df, row_names = _build_table(sig, proj, tuple(wells), facies_col, tuple(sand_codes), level, zone_sel,
                                             min_cover, min_thick, round(st_new, 2), zones3d)
            if len(raw_df) <= MAX_3D_POINTS:
                break
        st.sidebar.warning(f"Bảng 3D quá lớn (> {MAX_3D_POINTS} điểm) làm variogram/kriging 3D tốn RAM và rất chậm; "
                           f"đã tự gộp mẫu mỗi {st_new:.2f} m → {len(raw_df)} điểm.")
    if len(raw_df) < 5 or raw_df.shape[1] < 3:
        st.error("Bảng kết quả quá nhỏ. Hãy nới độ phủ / độ dày tối thiểu hoặc chọn thêm giếng.")
        st.stop()

    # ------------------------------------------------ khu vực tổng quan dự án (trong trang chính)
    with st.expander(f"🗂️ Dự án: {len(proj.logs)} giếng LAS • {len(proj.surfaces)} mặt • "
                     f"bảng phân tích {raw_df.shape[0]} dòng × {raw_df.shape[1]} cột", expanded=False):
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Giếng đã nạp", len(proj.logs))
        c2.metric("Giếng đang dùng", len(wells))
        c3.metric("Số mặt", len(proj.surfaces))
        c4.metric("Số lớp", len(proj.zone_names) - 1)
        if proj.meta.get("crs"):
            st.caption(f"Hệ toạ độ: {proj.meta['crs']}")
        for n in proj.notes:
            st.warning(n)
        t1, t2, t3, t4, t5, t6, t7 = st.tabs(["QC giếng", "Bản đồ mặt", "Curve", "Bảng dữ liệu & tải xuống",
                                              "🧊 Giếng & mặt 3D", "📐 Mặt cắt giếng", "🧱 Mô hình facies 3D"])
        with t1:
            files = pd.DataFrame([{"Tệp": x.name, "Dung lượng (MB)": round(x.size / 1e6, 2), "Nhận diện": pl.classify(x)}
                                  for x in srcs])
            with st.expander(f"Tệp đã nhận diện ({(files['Nhận diện'] != 'ignore').sum()}/{len(files)} dùng được)"):
                st.dataframe(files, hide_index=True, width="stretch")
                st.caption("'las' = giếng, 'wellhead' = toạ độ, 'surface' = bản đồ mặt, 'ignore' = bỏ qua "
                           "(file rỗng, *_crsmeta.xml, .py, .csv khác…).")
            show = qc.drop(columns=[c for c in qc.columns if c in [s["name"] for s in proj.surfaces]])
            st.dataframe(show.style.format({"X": "{:.1f}", "Y": "{:.1f}", "Log top": "{:.2f}", "Log base": "{:.2f}"}),
                         hide_index=True, width="stretch")
            st.caption("Giếng có cảnh báo 'ngoài vùng phủ' hoặc 'log sâu hơn mặt đáy' bị bỏ khỏi danh sách mặc định.")
            if proj.well_surf is not None:
                names = [s["name"] for s in proj.surfaces]
                th = pd.DataFrame({proj.zone_names[k]: np.maximum.accumulate(proj.well_surf[names].values, axis=1)[:, k]
                                   - np.maximum.accumulate(proj.well_surf[names].values, axis=1)[:, k - 1]
                                   for k in range(1, len(names))}, index=proj.well_surf.index)
                th = th.loc[[w for w in wells if w in th.index]].dropna()
                st.markdown("**Độ dày lớp tại giếng đang dùng (m)**")
                st.dataframe(th.describe().loc[["count", "min", "mean", "max"]].T.round(2), width="stretch")
        with t2:
            sname = st.selectbox("Chọn mặt", [s["name"] for s in proj.surfaces], index=0, key="pj_surf")
            st.plotly_chart(_map_preview(proj, qc, wells, sname), width="stretch")
            st.caption("Thứ tự từ nông đến sâu: " + " → ".join(s["name"] for s in proj.surfaces)
                       + f". Độ phủ mỗi mặt ≈ {proj.surfaces[0]['coverage'] * 100:.0f}% diện tích khung lưới.")
        with t3:
            st.dataframe(cat, hide_index=True, width="stretch")
            if facies_col:
                st.markdown(f"**Phân bố mã {facies_col}**")
                st.dataframe(pl.facies_codes(proj, facies_col).rename("Số mẫu").to_frame().T, width="stretch")
        with t4:
            st.dataframe(raw_df.head(300), width="stretch", height=260)
            st.download_button("⬇️ Tải bảng đang dùng (CSV)", raw_df.to_csv(index=False).encode("utf-8-sig"),
                               file_name="PyGeoStat_project_table.csv", mime="text/csv")

        mapping = _viz_tabs(proj, wells, facies_col, t5, t6)
        if mapping is not None:
            _model_tab(proj, wells, facies_col, mapping, sand_codes, t7)
        else:
            with t7:
                st.info("Cần module hiển thị và một curve facies để dựng mô hình facies 3D.")

    meta = {"format": "PROJECT", "null_val": -999.0,
            "well_name": f"Dự án {len(wells)} giếng – {zone_sel if level == LEVEL_2D else '3D'}"}
    return raw_df, meta


def _viz_tabs(proj, wells, facies_col, t3d, tsec):
    """Tab 3D giếng/mặt và mặt cắt giếng (kiểu Petrel)."""
    if viz3d is None:
        for t in (t3d, tsec):
            with t:
                st.warning(f"Chưa dùng được phần hiển thị 3D vì thiếu/lỗi file viz3d.py ({_VIZ_ERR}). "
                           f"Các file .py hiện có cạnh app.py: {_files_here()}. Hãy chép viz3d.py vào cùng thư mục với app.py.")
        return None
    if not facies_col:
        with t3d:
            st.info("Cần một curve facies (rời rạc) để tô màu.")
        return None
    codes = pl.facies_codes(proj, facies_col).index.tolist()
    with t3d:
        st.markdown("**Bảng tên & màu facies** (tên theo legend Petrel; thứ tự mã 1→11 là suy luận từ legend, "
                    "hãy kiểm tra và sửa nếu sai)")
        edited = st.data_editor(viz3d.mapping_df(codes), key=f"pj_map_{facies_col}", hide_index=True,
                                disabled=["Mã"], width="stretch", height=200)
        mapping = viz3d.mapping_from_df(edited)
        c1, c2, c3, c4 = st.columns(4)
        vex = c1.slider("Độ phóng đại thẳng đứng (3D)", 10, 600, 150, 10, key="pj_vex")
        dark = c2.checkbox("Nền tối kiểu Petrel", value=True, key="pj_dark")
        surf_on = c3.checkbox("Hiện các mặt", value=True, key="pj_surf_on")
        labels = c4.checkbox("Tên giếng", value=True, key="pj_lbl")
        c5, c6 = st.columns(2)
        snames = c5.multiselect("Mặt hiển thị", [x["name"] for x in proj.surfaces],
                                default=[x["name"] for x in proj.surfaces], key="pj_snames")
        opac = c6.slider("Độ trong suốt các mặt", 0.05, 1.0, 0.35, 0.05, key="pj_opac")
        if st.checkbox("🧊 Vẽ cảnh 3D (xoay/zoom bằng chuột; nặng hơn, bật khi cần)", value=False, key="pj_show3d"):
            st.plotly_chart(viz3d.fig_wells_3d(proj, wells, facies_col, mapping, vexag=float(vex),
                                               show_surfaces=surf_on, surface_names=snames, surface_opacity=opac,
                                               show_labels=labels, dark=dark), width="stretch")
    with tsec:
        pool = [w for w in wells if w in set(proj.head["Well"])]
        pref = [w for w in ["T05", "T01", "T20", "T21", "T27"] if w in pool]
        if len(pref) < 2:
            hh = proj.head.set_index("Well").loc[pool]
            pref = (hh["X"] + hh["Y"]).sort_values().index.tolist()[:5]
        sel = st.multiselect("Giếng dọc mặt cắt (theo thứ tự chọn)", pool, default=pref, key="pj_line")
        d1, d2 = st.columns(2)
        vs = d1.slider("Độ phóng đại thẳng đứng (mặt cắt)", 20, 1500, 300, 10, key="pj_vexs")
        ds = d2.checkbox("Nền tối", value=False, key="pj_darks")
        if len(sel) >= 2:
            st.plotly_chart(viz3d.fig_section(proj, sel, facies_col, mapping, vexag=float(vs), dark=ds),
                            width="stretch")
            st.caption("Các đường là mặt địa tầng nội suy dọc đường nối giếng; cột màu là log facies tại giếng. "
                       "Giữa các giếng chưa có mô hình facies nên chỉ hiển thị mặt, không tô facies.")
        else:
            st.info("Chọn ít nhất 2 giếng.")
    return mapping


def _cached(key, params, fn):
    """Giữ kết quả lần tính gần nhất trong session; chỉ tính lại khi tham số đổi (tránh vẽ lại ở mỗi lần rerun)."""
    box = st.session_state.get(key)
    if box is not None and box[0] == params:
        return box[1]
    val = fn()
    st.session_state[key] = (params, val)
    return val


def _model_tab(proj, wells, facies_col, mapping, sand_codes, tab):
    with tab:
        if f3 is None or vmod is None:
            st.warning(f"Chưa dùng được mô hình facies 3D vì thiếu/lỗi facies3d.py hoặc viz_model.py ({_FM_ERR}). "
                       f"Các file .py hiện có cạnh app.py: {_files_here()}. Hãy đưa facies3d.py và viz_model.py lên "
                       "CÙNG thư mục với app.py (thư mục gốc của repo); app tự thử nạp lại ở lần chạy sau.")
            return
        st.markdown(
            "**Mô hình facies 3D bám theo địa tầng.** Mỗi lớp được chia thành các layer tỉ lệ giữa hai mặt, nên cột địa "
            "tầng ở các giếng được nối với nhau theo layer ngay cả khi độ dày đổi. Facies giữa các giếng được nội suy bằng "
            "indicator kriging (variogram gộp, bất đẳng hướng ngang/đứng). Ô chứa giếng giữ đúng facies đo được.")
        c1, c2, c3, c4 = st.columns(4)
        cell = c1.select_slider("Kích thước ô (m)", [250, 500, 750, 1000], value=500, key="fm_cell")
        nl = c2.slider("Số layer mỗi lớp", 4, 20, 10, key="fm_nl")
        md = c3.slider("Tối đa cách giếng (km)", 3, 20, 9, key="fm_md")
        K = c4.slider("Số điểm lân cận", 8, 48, 24, key="fm_k")
        auto = st.checkbox("Tự động ước lượng range/nugget từ variogram dữ liệu", value=True, key="fm_auto")
        a_h = a_v = nug = None
        if not auto:
            d1, d2, d3 = st.columns(3)
            a_h = d1.number_input("Range ngang a_h (m)", 500.0, 60000.0, 8000.0, 500.0, key="fm_ah")
            a_v = d2.number_input("Range đứng a_v (m)", 0.2, 50.0, 3.0, 0.2, key="fm_av")
            nug = d3.slider("Nugget (tỉ lệ)", 0.0, 0.7, 0.2, 0.05, key="fm_nug")
        est_s = 6.6 * (500.0 / cell) ** 2 * (nl / 10.0)
        st.caption(f"Ước tính thời gian dựng: khoảng {est_s:.0f} giây (ô 500 m × 10 layer ≈ 7 giây; ô 250 m × 16 layer ≈ 40 giây). "
                   "RAM vẫn dưới ~0.5 GB ở mức mịn nhất.")
        if st.button("🧱 Xây mô hình facies 3D", type="primary", key="fm_build"):
            bar = st.progress(0.0, text="Đang nội suy…")
            try:
                mdl = f3.build_model(proj, list(wells), facies_col, cell=float(cell), nl=int(nl),
                                     max_dist=float(md) * 1000, K=int(K), a_h=a_h, a_v=a_v, nugget=nug,
                                     progress=lambda f: bar.progress(min(float(f), 1.0), text="Đang nội suy…"))
                st.session_state["fm_model"] = mdl
                for k in ("fm_sec", "fm_3d", "fm_real"):
                    st.session_state.pop(k, None)
            except Exception as e:
                st.error(f"Không dựng được mô hình: {e}")
            bar.empty()
        mdl = st.session_state.get("fm_model")
        if mdl is None:
            st.info("Chọn tham số rồi bấm **Xây mô hình facies 3D** (khoảng 5–15 giây).")
            return
        if set(mdl.params["wells"]) != set(wells) or mdl.params["facies_col"] != facies_col:
            st.warning("Giếng hoặc curve facies đã đổi so với lúc dựng mô hình. Hãy bấm xây lại.")
        m = mdl.metrics
        a, b, c, d = st.columns(4)
        a.metric("Số ô hoạt động", f"{m['n_cells']:,}")
        b.metric("Số cột / layer", f"{m['n_columns']:,} / {mdl.shape[0]}")
        c.metric("Thời gian", f"{m['seconds']:.1f} s")
        if "loo_acc_model" in m:
            d.metric("Đúng khi bỏ từng giếng", f"{m['loo_acc_model'] * 100:.0f}%",
                     delta=f"{(m['loo_acc_model'] - m['loo_acc_prior']) * 100:+.0f} điểm so với đoán facies phổ biến nhất")
            st.caption(f"Kiểm định bỏ từng giếng (n = {m['loo_n']} ô layer): độ chính xác {m['loo_acc_model'] * 100:.1f}% "
                       f"so với {m['loo_acc_prior'] * 100:.1f}% nếu chỉ đoán facies phổ biến nhất; log-loss "
                       f"{m['loo_logloss']:.2f} so với {m['loo_logloss_prior']:.2f}. Đây là mức tin cậy thực tế của "
                       f"nội suy giữa các giếng với mạng giếng hiện có.")
        with st.expander("Variogram indicator & tham số đã dùng"):
            p = mdl.params
            st.write(f"a_h = **{p['a_h']:,.0f} m**, a_v = **{p['a_v']:.2f} m**, nugget = **{p['nugget']:.2f}**, "
                     f"ô {p['cell']:.0f} m, {p['nl']} layer/lớp.")
            for n in p["est"]["notes"]:
                st.warning(n)
            import plotly.graph_objects as go
            vv = mdl.vario
            cols2 = st.columns(2)
            for col, key, lab, ptag in ((cols2[0], "h", "Phương ngang (m)", "fit_h"), (cols2[1], "v", "Phương đứng (m)", "fit_v")):
                lg, gm, ct = vv[key]
                fg = go.Figure(go.Scatter(x=lg, y=gm, mode="markers", name="Thực nghiệm"))
                fit = p["est"][ptag]
                if fit is not None and len(lg):
                    hh = np.linspace(1e-6, lg.max(), 100)
                    fg.add_scatter(x=hh, y=f3.gc.gamma_model("Spherical", fit, hh), mode="lines", name="Spherical")
                fg.update_layout(height=280, title=f"γ gộp chuẩn hoá – {lab}", yaxis_range=[0, None], margin=dict(t=40, b=30))
                col.plotly_chart(fg, width="stretch")
        # tỉ lệ facies
        act = mdl.F >= 0
        tab_p = pd.DataFrame({
            "Mã": mdl.codes,
            "Dữ liệu giếng (%)": [100 * (mdl.ups["facies"] == c).mean() for c in mdl.codes],
            "Mô hình – khả dĩ nhất (%)": 100 * np.bincount(mdl.F[act], minlength=len(mdl.codes)) / act.sum(),
        })
        tab_p["Tên"] = [mapping.get(c, ("", ""))[0] for c in mdl.codes]

        # ---------------- chọn kiểu hiển thị
        st.markdown("#### Hiển thị")
        r1, r2 = st.columns([3, 1])
        mode = r1.radio("Nội dung hiển thị", ["Một thực hiện ngẫu nhiên (giữ đúng tỉ lệ facies, giống Petrel)",
                                              "Facies khả dĩ nhất (trơn, thiên về facies phổ biến)"], key="fm_mode")
        seed = int(r2.number_input("Seed", 0, 9999, 1, key="fm_seed"))
        use_real = mode.startswith("Một")
        if use_real:
            Fv = _cached("fm_real", (id(mdl), seed), lambda: f3.realize(mdl, seed))
            tab_p["Thực hiện hiển thị (%)"] = 100 * np.bincount(Fv[act], minlength=len(mdl.codes)) / act.sum()
        else:
            Fv = mdl.F
        st.dataframe(tab_p[["Mã", "Tên"] + [c for c in tab_p.columns if c.endswith("(%)")]].style.format(
            {c: "{:.1f}" for c in tab_p.columns if c.endswith("(%)")}), hide_index=True, width="stretch")
        if not use_real:
            st.caption("Facies khả dĩ nhất (argmax) luôn nghiêng về facies phổ biến nên tỉ lệ lệch so với dữ liệu; "
                       "bản thực hiện ngẫu nhiên giữ đúng tỉ lệ nhưng chi tiết giữa giếng mang tính ngẫu nhiên có điều kiện.")

        # ---------------- mặt cắt 2D
        st.markdown("#### Mặt cắt 2D (nối các giếng)")
        pool = [w for w in wells if w in set(proj.head["Well"])]
        pref = [w for w in ["T05", "T01", "T20", "T21", "T27"] if w in pool]
        if len(pref) < 2:
            hh_ = proj.head.set_index("Well").loc[pool]
            pref = (hh_["X"] + hh_["Y"]).sort_values().index.tolist()[:5]
        sel = st.multiselect("Giếng dọc mặt cắt (theo thứ tự chọn)", pool, default=pref, key="fm_line")
        e1, e2, e3, e4 = st.columns(4)
        vs = e1.slider("Phóng đại thẳng đứng", 20, 1500, 300, 10, key="fm_vexs")
        dzs = e2.select_slider("Bước độ sâu (m)", [0.1, 0.2, 0.25, 0.5], value=0.25, key="fm_dz")
        logs_on = e3.checkbox("Chồng log giếng", value=True, key="fm_logs")
        dk = e4.checkbox("Nền tối", value=False, key="fm_dark")
        H = proj.head.set_index("Well")
        if len(sel) >= 2:
            line = np.array([[H.loc[w, "X"], H.loc[w, "Y"]] for w in sel])
            try:
                fs = _cached("fm_sec", (id(mdl), use_real, seed, tuple(sel), vs, dzs, logs_on, dk),
                             lambda: vmod.fig_section_model(mdl, line, mapping, F=Fv, vexag=float(vs), dz=float(dzs),
                                                            proj=proj if logs_on else None, dark=dk))
                st.plotly_chart(fs, width="stretch")
            except Exception as e:
                st.error(f"Không vẽ được mặt cắt: {e}")
        else:
            st.info("Chọn ít nhất 2 giếng.")

        # ---------------- 3D
        st.markdown("#### Cảnh 3D (fence + lát layer)")
        if st.checkbox("🧊 Vẽ cảnh 3D (nặng hơn; xoay/zoom bằng chuột)", value=False, key="fm_show3d"):
            g1, g2, g3 = st.columns(3)
            v3 = g1.slider("Phóng đại thẳng đứng (3D)", 20, 600, 150, 10, key="fm_v3")
            sel2 = g2.multiselect("Fence thứ hai (tuỳ chọn)", pool, default=[], key="fm_line2")
            lay = g3.selectbox("Lát facies bám theo layer", ["Không"] + [f"{n} – layer đầu" for n in mdl.zone_names]
                               + [f"{n} – layer cuối" for n in mdl.zone_names], key="fm_layer")
            surf_on = st.checkbox("Hiện các mặt địa tầng mờ", value=False, key="fm_surfs")
            fences = [np.array([[H.loc[w, "X"], H.loc[w, "Y"]] for w in sel])] if len(sel) >= 2 else []
            if len(sel2) >= 2:
                fences.append(np.array([[H.loc[w, "X"], H.loc[w, "Y"]] for w in sel2]))
            layer = None
            if lay != "Không":
                nm = lay.split(" – ")[0]
                layer = (mdl.zone_names.index(nm), 0 if "đầu" in lay else mdl.nl - 1)
            if fences or layer:
                st.plotly_chart(_cached("fm_3d", (id(mdl), use_real, seed, tuple(sel), tuple(sel2), v3, lay, surf_on),
                                        lambda: vmod.fig_model_3d(mdl, mapping, fences, F=Fv, layer=layer, vexag=float(v3),
                                                                  proj=proj, show_surfaces=surf_on)), width="stretch")
            else:
                st.info("Chọn giếng cho mặt cắt hoặc một lát layer.")

        # ---------------- bản đồ
        st.markdown("#### Bản đồ")
        cA, cB = st.columns(2)
        zsel = cA.selectbox("Lớp", mdl.zone_names, key="fm_mapz")
        kz = mdl.zone_names.index(zsel)
        jl = cB.slider("Layer", 1, mdl.nl, 1, key="fm_mapj") - 1
        wxy = proj.head[proj.head["Well"].isin(wells)]
        st.plotly_chart(vmod.fig_layer_map(mdl, mapping, kz, jl, F=Fv, wells_xy=wxy), width="stretch")
        if sand_codes:
            A = f3.ntg_map(mdl, sand_codes, zone=kz)
            st.plotly_chart(vmod.fig_scalar_map(mdl, A, f"NTG kỳ vọng từ mô hình – lớp {zsel}", zmin=0, zmax=1,
                                                wells_xy=wxy, label="NTG"), width="stretch")
        else:
            st.caption("Chọn mã facies = cát ở thanh bên để xem bản đồ NTG suy từ mô hình.")
        conf = mdl.P.max(-1)
        conf = np.where(mdl.F >= 0, conf, np.nan)[kz * mdl.nl:(kz + 1) * mdl.nl].mean(0)
        st.plotly_chart(vmod.fig_scalar_map(mdl, conf, f"Độ tin cậy trung bình (xác suất lớn nhất) – lớp {zsel}",
                                            colorscale="Blues", zmin=0, zmax=1, wells_xy=wxy, label="P max"),
                        width="stretch")
        st.caption("Vùng xa giếng có độ tin cậy thấp: facies ở đó chỉ phản ánh xu hướng chung, không nên coi là chắc chắn.")

        # ---------------- xuất
        if st.checkbox("Chuẩn bị file xuất mô hình (CSV nén .gz)", value=False, key="fm_exp"):
            df = f3.model_to_dataframe(mdl, realization=Fv)
            import io, gzip
            buf = io.BytesIO()
            with gzip.GzipFile(fileobj=buf, mode="wb") as z:
                z.write(df.to_csv(index=False).encode())
            st.download_button(f"⬇️ Tải mô hình ({len(df):,} ô)", buf.getvalue(), file_name="facies_model_cells.csv.gz",
                               mime="application/gzip", key="fm_dl")

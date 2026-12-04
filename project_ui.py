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
import viz3d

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


def _sources_ui():
    st.markdown("**Nguồn file dự án**")
    how = st.radio("Cách nạp", ["Đọc từ thư mục trên máy", "Upload nhiều file"], key="pj_how", horizontal=True,
                   label_visibility="collapsed")
    if how.startswith("Đọc"):
        folder = st.text_input("Đường dẫn thư mục chứa LAS, Well head, bản đồ", value=st.session_state.get("pj_folder", ""),
                               placeholder=r"D:\Downloads\GeoAI\data", key="pj_folder")
        if not folder:
            st.info("Nhập đường dẫn thư mục (khuyến nghị: nhanh hơn upload vì bản đồ mỗi file ~90 MB).")
            return None, None
        folder = folder.strip().strip('"')
        if not os.path.isdir(folder):
            st.error("Thư mục không tồn tại.")
            return None, None
        srcs = pl.sources_from_folder(folder)
        sig = ("folder", folder, tuple((s.name, s.size, int(os.path.getmtime(os.path.join(folder, s.name)))) for s in srcs))
        return sig, srcs
    ups = st.file_uploader("Chọn tất cả file: *.las, Well head, các bản đồ (bỏ qua *_crsmeta.xml)",
                           accept_multiple_files=True, type=None, key="pj_ups")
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
            labels = {int(k): f"{int(k)} – {viz3d.FACIES_DEFAULT.get(int(k), ('Facies',))[0]}  ({int(v)} mẫu)"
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
        t1, t2, t3, t4, t5, t6 = st.tabs(["QC giếng", "Bản đồ mặt", "Curve", "Bảng dữ liệu & tải xuống",
                                          "🧊 Giếng & mặt 3D", "📐 Mặt cắt giếng"])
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

        _viz_tabs(proj, wells, facies_col, t5, t6)

    meta = {"format": "PROJECT", "null_val": -999.0,
            "well_name": f"Dự án {len(wells)} giếng – {zone_sel if level == LEVEL_2D else '3D'}"}
    return raw_df, meta


def _viz_tabs(proj, wells, facies_col, t3d, tsec):
    """Tab 3D giếng/mặt và mặt cắt giếng (kiểu Petrel)."""
    if not facies_col:
        with t3d:
            st.info("Cần một curve facies (rời rạc) để tô màu.")
        return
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

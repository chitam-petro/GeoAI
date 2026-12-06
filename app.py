"""
app.py - PyGeoStat Pro: Ứng dụng Địa thống kê Dầu khí & Mô phỏng Vỉa 2D/3D (hỗ trợ 1D LAS/GSLIB)
Chạy:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy import stats

import geostat_core as gc
try:  # chế độ 'Dự án nhiều giếng' là tuỳ chọn: thiếu module thì chế độ cũ vẫn chạy bình thường
    import project_ui as pui
    _PUI_ERR = None
except Exception as _e:  # noqa: BLE001
    pui, _PUI_ERR = None, f"{type(_e).__name__}: {_e}"
import report_generator as rg

st.set_page_config(page_title="PyGeoStat Pro – Petroleum Geostatistics 3D", layout="wide")
st.title("PyGeoStat Pro – Địa thống kê Dầu khí & Mô phỏng Vỉa 3D")

TRANSFORM_LABEL = {
    "none": "Không biến đổi",
    "log": "Logarit",
    "sqrt": "Căn bậc hai",
    "boxcox": "Box-Cox",
    "nscore": "Normal score",
}

COLORSCALES_3D = [
    "Jet", "Turbo", "Viridis", "Plasma", "Inferno", "Portland", "Cividis", "RdYlBu_r", "Spectral_r"
]

LIGHTING_PRESETS = {
    "Nổi khối sắc nét (giống mẫu)": dict(ambient=0.48, diffuse=0.88, specular=0.50, roughness=0.35, fresnel=0.30),
    "Tương phản cao": dict(ambient=0.35, diffuse=0.94, specular=0.65, roughness=0.25, fresnel=0.45),
    "Mềm dịu": dict(ambient=0.72, diffuse=0.68, specular=0.18, roughness=0.68, fresnel=0.12),
}

CAMERA_PRESETS = {
    "Phối cảnh Isometric": dict(eye=dict(x=1.65, y=1.65, z=1.15)),
    "Góc nghiêng thấp": dict(eye=dict(x=1.95, y=1.35, z=0.55)),
    "Nhìn từ trên (XY)": dict(eye=dict(x=0.01, y=0.01, z=2.45)),
    "Mặt cắt chính diện (XZ)": dict(eye=dict(x=0.01, y=-2.35, z=0.25)),
    "Mặt cắt bên (YZ)": dict(eye=dict(x=2.35, y=0.01, z=0.25)),
}


# ---------------------------------------------------------------- cache các phép tính nặng
@st.cache_data(show_spinner=False)
def run_fit_and_cv(xy, z, lags, gam, counts, max_dist, neighbors, az=0.0, aniso_ratio=1.0):
    return gc.fit_and_validate_models(
        xy, z, lags, gam, counts, max_dist, neighbors,
        azimuth_deg=az, aniso_ratio=aniso_ratio,
        minimum_cv_improvement=0.01,
    )


@st.cache_data(show_spinner=False)
def run_kriging(xy, z, model, params, nx, ny, pad, neighbors, mask_dist, az, aniso_ratio):
    gx, gy, T = gc.make_grid(xy, nx, ny, pad)
    est, var = gc.ordinary_kriging(xy, z, T, model, params, neighbors, az, aniso_ratio)
    if mask_dist:
        out = ~gc.distance_mask(xy, T, mask_dist)
        est[out], var[out] = np.nan, np.nan
    return gx, gy, est.reshape(ny, nx), var.reshape(ny, nx)


@st.cache_data(show_spinner=False, max_entries=4)
def run_kriging_3d(xyz, values, model, params, nx, ny, nz, neighbors, az, h_ratio, v_ratio, mask_dist=None):
    """Tạo lưới XYZ từ miền mẫu thực và nội suy Ordinary Kriging 3D có dị hướng hình học."""
    xyz = np.asarray(xyz, dtype=float)
    values = np.asarray(values, dtype=float)
    gx = np.linspace(float(xyz[:, 0].min()), float(xyz[:, 0].max()), int(nx))
    gy = np.linspace(float(xyz[:, 1].min()), float(xyz[:, 1].max()), int(ny))
    gz = np.linspace(float(xyz[:, 2].min()), float(xyz[:, 2].max()), int(nz))
    XX, YY, ZZ = np.meshgrid(gx, gy, gz, indexing="xy")
    targets = np.column_stack((XX.ravel(), YY.ravel(), ZZ.ravel()))
    estimate, variance = gc.ordinary_kriging_3d(
        xyz, values, targets, model, params, neighbors=int(neighbors),
        azimuth_deg=float(az), horizontal_aniso_ratio=float(h_ratio),
        vertical_aniso_ratio=float(v_ratio), mask_dist=mask_dist,
    )
    shape = (len(gy), len(gx), len(gz))
    return gx, gy, gz, estimate.reshape(shape), variance.reshape(shape)


@st.cache_data(show_spinner=False, max_entries=4)
def run_cv_3d(xyz, values, model, params, neighbors, az, h_ratio, v_ratio):
    return gc.cross_validation_3d(
        xyz, values, model, params, neighbors=int(neighbors),
        azimuth_deg=float(az), horizontal_aniso_ratio=float(h_ratio),
        vertical_aniso_ratio=float(v_ratio),
    )


# ---------------------------------------------------------------- SIDEBAR: NẠP DỮ LIỆU
with st.sidebar:
    st.header("1. Dữ liệu đầu vào")
    src_mode = st.radio(
        "Nguồn dữ liệu",
        ["Một file (LAS / CSV / GSLIB …)", "Dự án nhiều giếng (LAS + Well head + Bản đồ)"],
        key="src_mode",
    )
    project_mode = src_mode.startswith("Dự án")
    up, use_demo = None, False
    if not project_mode:
        up = st.file_uploader(
            "Upload file (.las / .dat / .csv / .txt / GSLIB / không có đuôi)",
            type=None,
        )
        use_demo = st.checkbox("Dùng dữ liệu demo dầu khí (2D/3D + Địa chấn)", value=(up is None))

meta = {"format": "DEMO", "null_val": -999.0, "well_name": "Reservoir Block A"}
if project_mode:
    if pui is None:
        st.error("Chưa dùng được chế độ 'Dự án nhiều giếng' vì không nạp được module: " + str(_PUI_ERR)
                 + ". Hãy chép đủ project_loader.py, project_ui.py, viz3d.py vào cùng thư mục với app.py "
                   "(chạy `python check_install.py` để xem file nào thiếu).")
        st.stop()
    raw_df, meta = pui.render_project_loader()
elif up is not None:
    try:
        raw_df, meta = gc.read_table_with_meta(up.getvalue())
    except Exception as e:
        st.error(f"Không đọc được file: {e}")
        st.stop()
elif use_demo:
    raw_df = gc.demo_data()
else:
    st.info("⬅️ Hãy upload file dữ liệu (kể cả file LAS từ Petrel, GSLIB hoặc file không có đuôi) hoặc tick 'Dùng dữ liệu demo'.")
    st.stop()

if raw_df.shape[1] < 2:
    st.error("File cần tối thiểu 2 cột số (vd Độ sâu + Biến cần phân tích).")
    st.stop()

default_proj = meta["well_name"] if meta.get("well_name") else (up.name if up else "Reservoir Study")
with st.sidebar:
    project_name = st.text_input("Tên dự án / Giếng", value=default_proj)
    st.caption(f"Định dạng nhận diện: **{meta['format']}** ({len(raw_df)} dòng, {raw_df.shape[1]} cột)")
    null_val = st.number_input("Giá trị null cần loại", value=float(meta["null_val"]), format="%.2f")

auto_mode, dx, dy, dv, dz, ds = gc.detect_columns(raw_df, null_val=null_val)
cols = list(raw_df.columns)

with st.sidebar:
    mode_opts = ["1D (Theo độ sâu – 1 giếng)", "2D / 3D (Bản đồ nhiều giếng)"]
    if raw_df.shape[1] < 3:
        mode = "1D"
        st.info("Tự động chạy chế độ **1D theo độ sâu** (file có 2 cột).")
    else:
        mode_sel = st.radio(
            "Chế độ phân tích",
            mode_opts,
            index=0 if auto_mode == "1D" else 1,
        )
        mode = "1D" if mode_sel.startswith("1D") else "2D"

    st.header("2. Chọn cột & Tham số")
    if mode == "1D":
        d_idx = cols.index(dz) if dz in cols else 0
        dcol = st.selectbox("Cột độ sâu (DEPT / Depth)", cols, index=d_idx)
        vopts = [c for c in cols if c != dcol]
        vcol = st.selectbox("Biến mục tiêu (V)", vopts, index=vopts.index(dv) if dv in vopts else 0)
        collapse_steps = st.checkbox(
            "Gộp bậc thang Petrel về trung điểm (khuyên dùng cho file STEP=0)",
            value=(meta["format"] == "LAS"),
        )
        drop_zeros = st.checkbox("Loại các dòng có giá trị bằng 0.0", value=False)
    else:
        xcol = st.selectbox("Cột X", cols, index=cols.index(dx) if dx in cols else 0)
        ycol = st.selectbox("Cột Y", cols, index=cols.index(dy) if dy in cols else (1 if len(cols) > 1 else 0))
        vopts = [c for c in cols if c not in (xcol, ycol)]
        vcol = st.selectbox("Biến mục tiêu (V)", vopts, index=vopts.index(dv) if dv in vopts else 0)

        z_opts = ["(Không có)"] + [c for c in cols if c not in (xcol, ycol, vcol)]
        zcol_sel = st.selectbox("Cột độ sâu Z (cho Variogram 3D & Mô phỏng 3D)", z_opts,
                                index=z_opts.index(dz) if dz in z_opts else 0)
        zcol = None if zcol_sel == "(Không có)" else zcol_sel

        s_opts = ["(Không có)"] + [c for c in cols if c not in (xcol, ycol, vcol, zcol)]
        scol_sel = st.selectbox("Biến phụ / Địa chấn (KED / Co-Kriging)", s_opts,
                                index=s_opts.index(ds) if ds in s_opts else 0)
        scol = None if scol_sel == "(Không có)" else scol_sel

    nb = st.number_input("Số lân cận tối đa (0 = toàn bộ)", 0, 500, 0, step=5)
    neighbors = int(nb) if nb > 0 else None


# =====================================================================
# LUỒNG 1: CHẾ ĐỘ 1D THEO ĐỘ SÂU (LAS / CORE 1 GIẾNG)
# =====================================================================
if mode == "1D":
    data_1d, info = gc.clean_data_1d(raw_df, dcol, vcol, null_val,
                                     collapse_steps=collapse_steps, drop_zeros=drop_zeros)
    if info["n"] < 10:
        st.error(
            f"Cột **{vcol}** chỉ còn **{info['n']}** điểm hợp lệ sau khi lọc `{null_val}`. "
            "Hãy chọn cột khác có dữ liệu thực."
        )
        st.stop()

    depth = data_1d["DEPTH"].values
    z_raw = data_1d["V"].values
    xy_1d = np.column_stack([depth, np.zeros_like(depth)])

    t1, t2, t3, t4, t5, t6 = st.tabs([
        "📄 Dữ liệu 1D & Log",
        "📊 Thống kê & Chuẩn hóa",
        "📈 Variogram 1D (Phương đứng)",
        "🧮 Mô hình & CV",
        "📉 Nội suy Kriging 1D",
        "📑 Xuất Báo cáo (VI / EN)",
    ])

    with t1:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Số dòng gốc", info["n_raw"])
        c2.metric("Bị loại (null / 0)", info["n_removed"])
        c3.metric("Bậc thang đã gộp", info["n_step_merged"])
        c4.metric("Số điểm 1D dùng", info["n"])

        col_log, col_tbl = st.columns([1.3, 1])
        fig_log = go.Figure(go.Scatter(
            x=z_raw, y=depth, mode="lines+markers",
            line=dict(color="#1B365D", width=1.8), marker=dict(size=5),
        ))
        fig_log.update_yaxes(autorange="reversed", title=dcol)
        fig_log.update_xaxes(title=vcol)
        fig_log.update_layout(title=f"Đường cong giếng khoan: {vcol} theo {dcol}", height=480)
        col_log.plotly_chart(fig_log, width="stretch")
        col_tbl.dataframe(data_1d, width="stretch", height=480)

    with t2:
        st.subheader(f"Thống kê mô tả 1D: {vcol}")
        st.dataframe(pd.DataFrame(gc.describe(z_raw), index=["Giá trị"]).T.style.format("{:.5g}"),
                     width="content")
        nm = gc.normality(z_raw)
        st.write(
            f"**Shapiro-Wilk:** W = {nm['W']:.4f}, p = {nm['p']:.4g} → "
            + ("✅ xấp xỉ phân phối chuẩn" if nm["is_normal"] else "⚠️ **không** phân phối chuẩn")
            + f" (skewness = {nm['skew']:.2f})"
        )
        auto_name, auto_tab = gc.auto_transform(z_raw)
        choice = st.radio(
            "Biến đổi dữ liệu", ["auto"] + list(TRANSFORM_LABEL), horizontal=True,
            format_func=lambda k: f"Tự động (đề xuất: {TRANSFORM_LABEL[auto_name]})" if k == "auto"
            else TRANSFORM_LABEL[k],
        )
        tname = auto_name if choice == "auto" else choice
        tr = gc.Transformer(tname, z_raw)
        z = tr.y
        nm2 = gc.normality(z)
        with st.expander("So sánh các phép biến đổi"):
            st.dataframe(auto_tab.style.format({"W": "{:.4f}", "p-value": "{:.3g}", "Skew": "{:.3f}"}),
                         hide_index=True)
        st.success(f"Đang dùng: **{TRANSFORM_LABEL[tname]}** → W = {nm2['W']:.4f}, p = {nm2['p']:.3g}")

        fig = make_subplots(rows=1, cols=3, subplot_titles=(
            "Histogram gốc", "Histogram sau biến đổi", "Q-Q plot (sau biến đổi)"
        ))
        fig.add_histogram(x=z_raw, nbinsx=20, row=1, col=1, marker_color="#4C78A8")
        fig.add_histogram(x=z, nbinsx=20, row=1, col=2, marker_color="#54A24B")
        (osm, osr), (slope, icpt, _) = stats.probplot(z, dist="norm")
        fig.add_scatter(x=osm, y=osr, mode="markers", row=1, col=3, marker=dict(size=5))
        fig.add_scatter(x=[osm.min(), osm.max()], y=[icpt + slope * osm.min(), icpt + slope * osm.max()],
                        mode="lines", row=1, col=3, line=dict(color="red"))
        fig.update_layout(height=340, showlegend=False)
        st.plotly_chart(fig, width="stretch")

    with t3:
        d_span = float(np.ptp(depth))
        c1, c2, c3 = st.columns(3)
        max_dist = c1.number_input("Khoảng cách độ sâu tối đa (lag max)",
                                   value=float(round(d_span * 0.5, 2)), min_value=1e-4)
        n_lags = c2.slider("Số lag", 4, 30, 12)
        min_pairs = c3.slider("Số cặp tối thiểu mỗi lag", 1, 50, 5)
        lags, gam, counts = gc.experimental_variogram(xy_1d, z, n_lags, max_dist, min_pairs)
        if len(lags) < 3:
            st.error("Quá ít lag hợp lệ. Hãy giảm số lag / số cặp tối thiểu hoặc tăng lag max.")
            st.stop()

        fig_v = go.Figure(go.Scatter(
            x=lags, y=gam, mode="markers+text", text=[str(c) for c in counts],
            textposition="top center", marker=dict(size=9, color="#2E7D32"), name="Thực nghiệm 1D",
        ))
        fig_v.add_hline(y=float(np.var(z, ddof=1)), line_dash="dot", line_color="gray",
                        annotation_text="Phương sai mẫu")
        fig_v.update_layout(title=f"Semivariogram phương đứng 1D ({vcol})", height=420,
                            xaxis_title=f"Khoảng cách Δ{dcol}", yaxis_title="γ(h)", yaxis_rangemode="tozero")
        st.plotly_chart(fig_v, width="stretch")
        st.dataframe(pd.DataFrame({"Lag (ΔDepth)": lags, "γ(h)": gam, "Số cặp": counts}),
                     hide_index=True, height=200)

    with t4:
        with st.spinner("Đang khớp mô hình 1D & chạy Leave-One-Out Cross-Validation…"):
            fit_tab, fit_params, fit_cv = run_fit_and_cv(xy_1d, z, lags, gam, counts, max_dist, neighbors)
        if fit_tab.empty:
            st.error("Không khớp được mô hình nào.")
            st.stop()
        best = str(fit_tab.loc[fit_tab["Đề xuất"] == "CÓ", "Mô hình"].iloc[0])
        st.markdown(f"🏆 **Mô hình đề xuất (1D): {best}**")
        if best == "Pure Nugget":
            st.warning("Không tìm thấy mô hình cấu trúc cải thiện CV RMSE ≥ 1% so với Pure Nugget.")
        else:
            st.success("Mô hình cấu trúc được chấp nhận vì cải thiện CV RMSE so với Pure Nugget và Range đạt điều kiện nhận dạng.")
        show = fit_tab.drop(columns=["|MSDR-1|"]).set_index("Mô hình")
        st.dataframe(show.style.format({
            "Nugget": "{:.4g}", "Partial sill": "{:.4g}", "Sill": "{:.4g}", "Range": "{:.2f}",
            "Nugget/Sill (%)": "{:.1f}", "R²": "{:.3f}", "RSS": "{:.4g}", "WLS": "{:.4g}",
            "Variogram RMSE": "{:.4g}", "AIC": "{:.3f}", "BIC": "{:.3f}",
            "CV ME": "{:.4g}", "CV RMSE": "{:.4g}", "CV MAE": "{:.4g}", "MSDR": "{:.3f}", "CV R²": "{:.3f}",
        }, na_rep="N/A"), width="stretch")

        model = st.selectbox("Chọn mô hình dùng cho Kriging 1D", list(show.index), index=list(show.index).index(best))
        cL, cR = st.columns(2)
        hh = np.linspace(1e-6, max_dist, 250)
        fig_m = go.Figure(go.Scatter(x=lags, y=gam, mode="markers", name="Thực nghiệm", marker=dict(size=9, color="black")))
        for name, p_val in fit_params.items():
            fig_m.add_scatter(x=hh, y=gc.gamma_model(name, p_val, hh), mode="lines", name=name,
                              line=dict(width=4 if name == best else 2))
        fig_m.update_layout(title="Khớp mô hình Variogram 1D", height=380,
                            xaxis_title=f"Δ{dcol}", yaxis_title="γ(h)", yaxis_rangemode="tozero")
        cL.plotly_chart(fig_m, width="stretch")

        pred, _ = fit_cv[model]
        zmin, zmax = float(min(z.min(), pred.min())), float(max(z.max(), pred.max()))
        fig_cv = go.Figure(go.Scatter(x=z, y=pred, mode="markers", marker=dict(size=6, opacity=0.75)))
        fig_cv.add_scatter(x=[zmin, zmax], y=[zmin, zmax], mode="lines", line=dict(color="red", dash="dash"))
        fig_cv.update_layout(title=f"Cross-Validation ({model})", height=380, showlegend=False,
                             xaxis_title="Thực đo (đã biến đổi)", yaxis_title="Dự báo")
        cR.plotly_chart(fig_cv, width="stretch")

    with t5:
        p = tuple(float(v) for v in fit_params[model])
        n_pts = st.slider("Số điểm nội suy dọc theo độ sâu", 50, 500, 200, step=25)
        d_grid = np.linspace(depth.min(), depth.max(), n_pts)
        tg_1d = np.column_stack([d_grid, np.zeros_like(d_grid)])
        est_tr, var_1d = gc.ordinary_kriging(xy_1d, z, tg_1d, model, p, neighbors)
        std_1d = np.sqrt(var_1d)
        est_orig = tr.inverse(est_tr, var_1d if tname == "log" else None)
        hi_orig = tr.inverse(est_tr + 1.96 * std_1d)
        lo_orig = tr.inverse(est_tr - 1.96 * std_1d)

        st.session_state["krig_1d"] = {
            "depth": d_grid, "estimate": est_orig, "low": lo_orig, "high": hi_orig, "std": std_1d, "model": model,
        }

        fig_k1 = go.Figure()
        fig_k1.add_scatter(x=hi_orig, y=d_grid, mode="lines", line=dict(width=0), showlegend=False)
        fig_k1.add_scatter(x=lo_orig, y=d_grid, mode="lines", line=dict(width=0),
                           fill="tonextx", fillcolor="rgba(27,54,93,0.18)", name="Khoảng tin cậy 95%")
        fig_k1.add_scatter(x=est_orig, y=d_grid, mode="lines",
                           line=dict(color="#1B365D", width=2.2), name=f"Kriging 1D ({model})")
        fig_k1.add_scatter(x=z_raw, y=depth, mode="markers",
                           marker=dict(color="crimson", size=6), name="Mẫu đo thực")
        fig_k1.update_yaxes(autorange="reversed", title=dcol)
        fig_k1.update_xaxes(title=vcol)
        fig_k1.update_layout(title=f"Hồ sơ nội suy Ordinary Kriging 1D – {vcol}", height=520)
        st.plotly_chart(fig_k1, width="stretch")

        out_1d = pd.DataFrame({
            dcol: d_grid, f"{vcol}_OK": est_orig,
            "CI95_Low": lo_orig, "CI95_High": hi_orig, "Krig_Std_Transformed": std_1d,
        })
        st.download_button("⬇️ Tải kết quả Kriging 1D (CSV)", out_1d.to_csv(index=False).encode(),
                           f"kriging_1d_{vcol}.csv", "text/csv")

    with t6:
        st.subheader("Xuất Báo cáo Phân tích Địa thống kê 1D (.docx) – 2 Phiên bản (VI / EN)")
        ctx_1d = {
            "analysis_mode": "1D",
            "project_name": f"{project_name} (1D Vertical Analysis)",
            "vcol": vcol, "info": info, "xy": xy_1d, "z_raw": z_raw, "z_tr": z,
            "tname": TRANSFORM_LABEL[tname], "nm_raw": nm, "nm_tr": nm2, "auto_tab": auto_tab,
            "declust": None, "lags": lags, "gam": gam, "counts": counts,
            "fit_tab": fit_tab, "fit_params": fit_params, "fit_cv": fit_cv,
            "best_model": best, "selected_model": model, "max_dist": max_dist,
            "aniso": None, "v3d": None, "krig": None, "krig_1d": st.session_state.get("krig_1d"),
            "sec_krig": None, "sgs": None, "vol": None, "krig3d": None,
            "coordinate_names": [dcol],
        }
        if st.button("⚙️ Tạo đồng thời 2 bản Báo cáo Word (VI + EN)", type="primary"):
            with st.spinner("Đang biên soạn 2 file .docx…"):
                st.session_state["docx_vi_1d"] = rg.build_report_docx(ctx_1d, lang="vi")
                st.session_state["docx_en_1d"] = rg.build_report_docx(ctx_1d, lang="en")
            st.success("Đã tạo xong cả 2 phiên bản báo cáo!")
        if "docx_vi_1d" in st.session_state and "docx_en_1d" in st.session_state:
            b1, b2 = st.columns(2)
            b1.download_button("⬇️ Tải Báo cáo Tiếng Việt (.docx)", st.session_state["docx_vi_1d"],
                               rg.build_report_filename(ctx_1d, lang="vi"), rg.DOCX_MIME, width="stretch")
            b2.download_button("⬇️ Download English Report (.docx)", st.session_state["docx_en_1d"],
                               rg.build_report_filename(ctx_1d, lang="en"), rg.DOCX_MIME, width="stretch")

    st.stop()


# =====================================================================
# LUỒNG 2: CHẾ ĐỘ 2D / 3D (BẢN ĐỒ NHIỀU GIẾNG)
# =====================================================================
data_2d, data_3d, info = gc.clean_data(raw_df, xcol, ycol, vcol, null_val, zcol=zcol, scol=scol)
if info["n"] < 15:
    st.error(f"Chỉ còn {info['n']} điểm hợp lệ – quá ít để phân tích 2D. Nếu đây là file 1 giếng, hãy chuyển sang chế độ **1D** ở thanh bên trái.")
    st.stop()

xy = data_2d[["X", "Y"]].values
z_raw = data_2d["V"].values

xyzv_signature = None
if "Z" in data_3d.columns:
    xyzv = data_3d[["X", "Y", "Z", "V"]].to_numpy(dtype=float)
    xyzv_signature = (
        len(data_3d),
        *np.round(np.sum(xyzv, axis=0), 8).tolist(),
        *np.round(np.sum(xyzv ** 2, axis=0), 8).tolist(),
    )
data_sig = (
    xcol, ycol, vcol, zcol, scol, null_val, len(xy),
    float(z_raw.sum()), float(np.square(xy).sum()), xyzv_signature,
)
if st.session_state.get("data_sig") != data_sig:
    for k in ("krig", "sec_krig", "sgs", "vol", "vol_params", "aniso", "v3d", "krig3d", "docx_vi", "docx_en"):
        st.session_state.pop(k, None)
    st.session_state["data_sig"] = data_sig

tabs = st.tabs([
    "📄 Dữ liệu & Declustering",
    "📊 Thống kê & Chuẩn hóa",
    "📈 Variogram (Iso/Dị hướng/3D)",
    "🧮 Mô hình & CV",
    "🗺️ Ordinary Kriging",
    "🛰️ KED & Co-Kriging",
    "🎲 SGS & Trữ lượng P10/P50/P90",
    "🌐 Mô phỏng 3D vỉa",
    "📑 Xuất Báo cáo (VI / EN)",
])

# TAB 1: DỮ LIỆU & DECLUSTERING
with tabs[0]:
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Số dòng gốc", info["n_raw"])
    c2.metric("Bị loại (NaN/null)", info["n_removed"])
    c3.metric("Trùng tọa độ (đã gộp)", info["n_dup_merged"])
    c4.metric("Số điểm 2D hợp lệ", info["n"])

    st.subheader("Cell Declustering (Hiệu chỉnh lệch mẫu cụm giếng)")
    dc1, dc2, dc3 = st.columns([1.2, 1, 1])
    use_declust = dc1.checkbox("Áp dụng Cell Declustering", value=True)
    d_mode = dc2.radio("Giếng tập trung ở vùng:", ["min", "max"], horizontal=True,
                       format_func=lambda m: "Giá trị CAO (tối thiểu hóa Mean)" if m == "min"
                       else "Giá trị THẤP (tối đa hóa Mean)")
    n_offsets = dc3.slider("Số lần dịch gốc lưới", 1, 10, 5)

    declust = None
    if use_declust:
        declust = gc.cell_declustering(xy, z_raw, n_sizes=25, n_offsets=n_offsets, mode=d_mode)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Kích thước ô tối ưu (L)", f"{declust['opt_size']:.1f}")
        m2.metric("Mean gốc (Naive)", f"{declust['naive_mean']:.4g}")
        delta_pct = (declust["declust_mean"] - declust["naive_mean"]) / (abs(declust["naive_mean"]) or 1) * 100
        m3.metric("Mean sau Declustering", f"{declust['declust_mean']:.4g}", f"{delta_pct:+.2f}%")
        m4.metric("Std sau Declustering", f"{declust['declust_std']:.4g}")

    col_map, col_cur = st.columns(2)
    fig_loc = go.Figure(go.Scatter(
        x=data_2d["X"], y=data_2d["Y"], mode="markers",
        marker=dict(color=data_2d["V"], colorscale="Viridis", size=9, showscale=True,
                    colorbar=dict(title=vcol), line=dict(width=0.5, color="black")),
    ))
    fig_loc.update_layout(title="Vị trí các giếng mẫu thực", height=420, yaxis=dict(scaleanchor="x"),
                          xaxis_title=xcol, yaxis_title=ycol)
    col_map.plotly_chart(fig_loc, width="stretch")

    if declust is not None:
        fig_dc = go.Figure()
        fig_dc.add_scatter(x=declust["cell_sizes"], y=declust["means"], mode="lines+markers",
                           name="Declustered Mean", line=dict(color="#1B365D"))
        fig_dc.add_vline(x=declust["opt_size"], line_dash="dash", line_color="crimson",
                         annotation_text=f"Opt L={declust['opt_size']:.1f}")
        fig_dc.add_hline(y=declust["naive_mean"], line_dash="dot", line_color="gray",
                         annotation_text="Naive Mean")
        fig_dc.update_layout(title="Đường cong tối ưu kích thước ô (Cell Declustering)", height=420,
                             xaxis_title="Kích thước ô (L)", yaxis_title="Trung bình có trọng số")
        col_cur.plotly_chart(fig_dc, width="stretch")

    with st.expander("Xem bảng dữ liệu sạch (200 dòng đầu)"):
        st.dataframe(data_2d.head(200), width="stretch", height=240)

# TAB 2: THỐNG KÊ & CHUẨN HÓA
with tabs[1]:
    st.subheader(f"Thống kê mô tả: {vcol}")
    weights = declust["weights"] if declust is not None else None
    st.dataframe(pd.DataFrame(gc.describe(z_raw, weights), index=["Giá trị"]).T.style.format("{:.5g}"),
                 width="content")
    nm = gc.normality(z_raw)
    st.write(
        f"**Shapiro-Wilk:** W = {nm['W']:.4f}, p = {nm['p']:.4g} → "
        + ("✅ xấp xỉ phân phối chuẩn" if nm["is_normal"] else "⚠️ **không** phân phối chuẩn")
        + f" (skewness = {nm['skew']:.2f})"
    )

    auto_name, auto_tab = gc.auto_transform(z_raw, weights)
    choice = st.radio(
        "Biến đổi dữ liệu", ["auto"] + list(TRANSFORM_LABEL), horizontal=True,
        format_func=lambda k: f"Tự động (đề xuất: {TRANSFORM_LABEL[auto_name]})" if k == "auto"
        else TRANSFORM_LABEL[k],
    )
    tname = auto_name if choice == "auto" else choice
    tr = gc.Transformer(tname, z_raw, weights if tname == "nscore" else None)
    z = tr.y
    nm2 = gc.normality(z)
    with st.expander("So sánh các phép biến đổi"):
        st.dataframe(auto_tab.style.format({"W": "{:.4f}", "p-value": "{:.3g}", "Skew": "{:.3f}"}),
                     hide_index=True)
    st.success(f"Đang dùng: **{TRANSFORM_LABEL[tname]}** → W = {nm2['W']:.4f}, p = {nm2['p']:.3g}, "
               f"mean = {z.mean():.4g}, std = {z.std(ddof=1):.4g}")

    fig = make_subplots(rows=1, cols=3, subplot_titles=(
        "Histogram gốc", "Histogram sau biến đổi", "Q-Q plot (sau biến đổi)"
    ))
    fig.add_histogram(x=z_raw, nbinsx=25, row=1, col=1, marker_color="#4C78A8")
    fig.add_histogram(x=z, nbinsx=25, row=1, col=2, marker_color="#54A24B")
    (osm, osr), (slope, icpt, _) = stats.probplot(z, dist="norm")
    fig.add_scatter(x=osm, y=osr, mode="markers", row=1, col=3, marker=dict(size=5))
    fig.add_scatter(x=[osm.min(), osm.max()], y=[icpt + slope * osm.min(), icpt + slope * osm.max()],
                    mode="lines", row=1, col=3, line=dict(color="red"))
    fig.update_layout(height=350, showlegend=False)
    st.plotly_chart(fig, width="stretch")

# TAB 3: VARIOGRAM
with tabs[2]:
    diag = float(np.hypot(*np.ptp(xy, axis=0)))
    sub_iso, sub_aniso, sub_3d = st.tabs(["Đẳng hướng (Isotropic)", "Dị hướng 2D (Directional)", "Variogram 3D (Ngang/Đứng)"])

    with sub_iso:
        c1, c2, c3 = st.columns(3)
        max_dist = c1.number_input("Khoảng cách tối đa (lag max)", value=float(round(diag / 2, 1)), min_value=1e-6)
        n_lags = c2.slider("Số lag", 5, 40, 15)
        min_pairs = c3.slider("Số cặp tối thiểu mỗi lag", 1, 100, 8)
        lags, gam, counts = gc.experimental_variogram(xy, z, n_lags, max_dist, min_pairs)
        if len(lags) < 4:
            st.error("Quá ít lag hợp lệ. Hãy giảm số lag / số cặp tối thiểu hoặc tăng lag max.")
            st.stop()
        fig = go.Figure(go.Scatter(
            x=lags, y=gam, mode="markers+text", text=[str(c) for c in counts],
            textposition="top center", marker=dict(size=9, color="#4C78A8"), name="Thực nghiệm",
        ))
        fig.add_hline(y=float(np.var(z, ddof=1)), line_dash="dot", line_color="gray", annotation_text="Phương sai mẫu")
        fig.update_layout(title="Semivariogram thực nghiệm đẳng hướng", height=420,
                          xaxis_title="h", yaxis_title="γ(h)", yaxis_rangemode="tozero")
        st.plotly_chart(fig, width="stretch")

    with sub_aniso:
        ac1, ac2, ac3, ac4 = st.columns(4)
        az = ac1.slider("Góc phương vị chính (Azimuth °, 0=Bắc, 90=Đông)", 0, 175, 45, step=5)
        tol = ac2.slider("Dung sai góc (±°)", 10, 45, 22, step=1)
        bw = ac3.number_input("Bandwidth (0 = không giới hạn)", value=0.0, min_value=0.0, step=100.0)
        aniso_mod = ac4.selectbox("Mô hình khớp dị hướng", list(gc.STRUCTURAL_MODELS), index=0)

        ml, mg, mc = gc.directional_variogram(xy, z, az, tol, n_lags, max_dist, bw if bw > 0 else None, max(3, min_pairs // 2))
        nl, ng, nc = gc.directional_variogram(xy, z, (az + 90) % 180, tol, n_lags, max_dist, bw if bw > 0 else None, max(3, min_pairs // 2))
        p_maj = gc.fit_model(aniso_mod, ml, mg, mc, max_dist) if len(ml) >= 3 else None
        p_min = gc.fit_model(aniso_mod, nl, ng, nc, max_dist) if len(nl) >= 3 else None

        fig_a = go.Figure()
        hh = np.linspace(1e-6, max_dist, 200)
        fig_a.add_scatter(x=ml, y=mg, mode="markers", name=f"Phương chính ({az}°)", marker=dict(size=9, color="#1B365D"))
        if p_maj is not None:
            fig_a.add_scatter(x=hh, y=gc.gamma_model(aniso_mod, p_maj, hh), mode="lines",
                              name=f"Khớp chính (a={p_maj[2]:.1f})", line=dict(color="#1B365D", width=2.5))
        fig_a.add_scatter(x=nl, y=ng, mode="markers", name=f"Phương phụ ({(az+90)%180}°)", marker=dict(size=9, color="#D9534F", symbol="square"))
        if p_min is not None:
            fig_a.add_scatter(x=hh, y=gc.gamma_model(aniso_mod, p_min, hh), mode="lines",
                              name=f"Khớp phụ (a={p_min[2]:.1f})", line=dict(color="#D9534F", width=2.5, dash="dash"))
        fig_a.update_layout(title="Variogram dị hướng 2D (Phương chính vs Phương phụ)", height=420,
                            xaxis_title="h", yaxis_title="γ(h)", yaxis_rangemode="tozero")
        st.plotly_chart(fig_a, width="stretch")

        use_aniso_krig = False
        aniso_ratio = 1.0
        if p_maj is not None and p_min is not None:
            ratio_est = max(p_maj[2] / max(p_min[2], 1e-6), 1.0)
            st.info(f"Range chính = **{p_maj[2]:.1f}** | Range phụ = **{p_min[2]:.1f}** → Tỉ số dị hướng = **{ratio_est:.2f}**")
            use_aniso_krig = st.checkbox("Áp dụng thông số dị hướng này cho Kriging & SGS", value=True)
            aniso_ratio = ratio_est if use_aniso_krig else 1.0
            st.session_state["aniso"] = dict(
                azimuth=az, tol=tol, model=aniso_mod, max_dist=max_dist,
                maj_lags=ml, maj_gam=mg, maj_p=p_maj,
                min_lags=nl, min_gam=ng, min_p=p_min,
                a_maj=float(p_maj[2]), a_min=float(p_min[2]), ratio=float(ratio_est),
                applied=bool(use_aniso_krig),
            )
        else:
            st.warning("Chưa đủ cặp điểm ở một trong hai phương. Hãy tăng dung sai góc hoặc giảm số cặp tối thiểu.")

    with sub_3d:
        if zcol is None or "Z" not in data_3d.columns:
            st.info("Hãy chọn **Cột độ sâu Z** ở thanh bên trái để chạy Variogram 3D (Ngang & Đứng).")
        else:
            xyz_3d = data_3d[["X", "Y", "Z"]].values
            tr_3d = gc.Transformer(tname, data_3d["V"].values)
            z_3d = tr_3d.y
            z_span = float(np.ptp(xyz_3d[:, 2])) or 10.0

            vc1, vc2, vc3, vc4, vc5 = st.columns(5)
            dz_tol = vc1.number_input("Dung sai đứng cho phương ngang (|Δz|)", value=float(round(z_span * 0.25, 2)), min_value=0.01)
            dxy_tol = vc2.number_input("Dung sai ngang cho phương đứng (h_xy)", value=float(round(diag * 0.25, 1)), min_value=0.1)
            n_lags_v = vc3.slider("Số lag đứng", 4, 25, 10)
            max_dist_v = vc4.number_input(
                "Lag max đứng", value=float(max(round(z_span * 0.9, 2), 1.0)),
                min_value=0.01, format="%.3f",
            )
            mod_3d = vc5.selectbox("Mô hình khớp 3D", list(gc.STRUCTURAL_MODELS), index=0)

            res3d = gc.variogram_3d(
                xyz_3d, z_3d, n_lags_h=n_lags, max_dist_h=max_dist,
                dz_tol=dz_tol, n_lags_v=n_lags_v, max_dist_v=max_dist_v,
                dxy_tol=dxy_tol, min_pairs=3,
            )
            hl, hg, hc = res3d["horiz"]
            vl, vg, vc = res3d["vert"]
            p_h = gc.fit_model(mod_3d, hl, hg, hc, res3d["max_dist_h"]) if len(hl) >= 3 else None
            p_v = gc.fit_model(mod_3d, vl, vg, vc, res3d["max_dist_v"]) if len(vl) >= 3 else None

            col_h, col_v = st.columns(2)
            fig_h = go.Figure(go.Scatter(x=hl, y=hg, mode="markers", name="Ngang", marker=dict(size=9, color="#1B365D")))
            if p_h is not None:
                hh_h = np.linspace(1e-6, res3d["max_dist_h"], 200)
                fig_h.add_scatter(x=hh_h, y=gc.gamma_model(mod_3d, p_h, hh_h), mode="lines", name=f"a_h={p_h[2]:.1f}")
            fig_h.update_layout(title="Variogram 3D – Phương ngang", height=380, xaxis_title="h_xy", yaxis_title="γ(h)", yaxis_rangemode="tozero")
            col_h.plotly_chart(fig_h, width="stretch")

            fig_v = go.Figure(go.Scatter(x=vl, y=vg, mode="markers", name="Đứng", marker=dict(size=9, color="#2E7D32")))
            if p_v is not None:
                hh_v = np.linspace(1e-6, res3d["max_dist_v"], 200)
                fig_v.add_scatter(x=hh_v, y=gc.gamma_model(mod_3d, p_v, hh_v), mode="lines", name=f"a_v={p_v[2]:.2f}")
            fig_v.update_layout(title="Variogram 3D – Phương đứng", height=380, xaxis_title="h_z", yaxis_title="γ(h)", yaxis_rangemode="tozero")
            col_v.plotly_chart(fig_v, width="stretch")

            if p_h is not None and p_v is not None:
                st.success(f"Range ngang **a_h = {p_h[2]:.1f}** | Range đứng **a_v = {p_v[2]:.2f}** → Tỉ số **a_h / a_v = {p_h[2]/p_v[2]:.1f}**")
            st.session_state["v3d"] = {**res3d, "model": mod_3d, "p_h": p_h, "p_v": p_v}

# TAB 4: MÔ HÌNH & CV
with tabs[3]:
    az_use = az if use_aniso_krig else 0.0
    ar_use = aniso_ratio if use_aniso_krig else 1.0
    with st.spinner("Đang khớp mô hình & chạy Leave-One-Out Cross-Validation…"):
        fit_tab, fit_params, fit_cv = run_fit_and_cv(xy, z, lags, gam, counts, max_dist, neighbors, az_use, ar_use)
    if fit_tab.empty:
        st.error("Không khớp được mô hình nào.")
        st.stop()
    best = str(fit_tab.loc[fit_tab["Đề xuất"] == "CÓ", "Mô hình"].iloc[0])
    st.markdown(f"🏆 **Mô hình đề xuất: {best}**")
    if best == "Pure Nugget":
        st.warning("Các mô hình cấu trúc không cải thiện CV RMSE ≥ 1% so với Pure Nugget hoặc Range chưa đủ tin cậy.")
    else:
        st.success("Mô hình cấu trúc được chấp nhận vì cải thiện CV RMSE so với Pure Nugget và Range đạt điều kiện nhận dạng.")
    show = fit_tab.drop(columns=["|MSDR-1|"]).set_index("Mô hình")
    st.dataframe(show.style.format({
        "Nugget": "{:.4g}", "Partial sill": "{:.4g}", "Sill": "{:.4g}", "Range": "{:.1f}",
        "Nugget/Sill (%)": "{:.1f}", "R²": "{:.3f}", "RSS": "{:.4g}", "WLS": "{:.4g}",
        "Variogram RMSE": "{:.4g}", "AIC": "{:.3f}", "BIC": "{:.3f}",
        "CV ME": "{:.4g}", "CV RMSE": "{:.4g}", "CV MAE": "{:.4g}", "MSDR": "{:.3f}", "CV R²": "{:.3f}",
    }, na_rep="N/A"), width="stretch")

    model = st.selectbox("Chọn mô hình dùng cho Kriging & SGS", list(show.index), index=list(show.index).index(best))
    c_left, c_right = st.columns(2)
    hh = np.linspace(1e-9, max_dist, 300)
    fig_m = go.Figure(go.Scatter(x=lags, y=gam, mode="markers", name="Thực nghiệm", marker=dict(size=9, color="black")))
    for name, p_val in fit_params.items():
        fig_m.add_scatter(x=hh, y=gc.gamma_model(name, p_val, hh), mode="lines", name=name,
                          line=dict(width=4 if name == best else 2))
    fig_m.update_layout(title="Các mô hình khớp Variogram", height=400, xaxis_title="h", yaxis_title="γ(h)", yaxis_rangemode="tozero")
    c_left.plotly_chart(fig_m, width="stretch")

    pred, _ = fit_cv[model]
    zmin, zmax = float(min(z.min(), pred.min())), float(max(z.max(), pred.max()))
    fig_cv = go.Figure(go.Scatter(x=z, y=pred, mode="markers", marker=dict(size=6, opacity=0.75)))
    fig_cv.add_scatter(x=[zmin, zmax], y=[zmin, zmax], mode="lines", line=dict(color="red", dash="dash"))
    fig_cv.update_layout(title=f"Cross-Validation ({model}): Thực đo vs Dự báo", height=400, showlegend=False,
                         xaxis_title="Thực đo (đã biến đổi)", yaxis_title="Dự báo")
    c_right.plotly_chart(fig_cv, width="stretch")

# TAB 5: ORDINARY KRIGING
with tabs[4]:
    p = tuple(float(v) for v in fit_params[model])
    range_text = f"{p[2]:.1f}" if np.isfinite(p[2]) else "Không xác định (Pure Nugget)"
    st.write(f"Mô hình: **{model}** | Nugget={p[0]:.4g}, Partial sill={p[1]:.4g}, Range={range_text} | "
             f"Dị hướng: Azimuth={az_use}°, Ratio={ar_use:.2f}")
    c1, c2, c3, c4 = st.columns(4)
    nx = c1.slider("Số ô X", 20, 150, 70)
    ny = c2.slider("Số ô Y", 20, 150, 70)
    pad = c3.slider("Mở rộng biên (%)", 0, 30, 0) / 100
    use_mask = c4.checkbox("Ẩn ô xa mẫu hơn Range", value=(model != "Pure Nugget"), disabled=(model == "Pure Nugget"))

    if st.button("▶️ Chạy Ordinary Kriging", type="primary"):
        with st.spinner("Đang nội suy Ordinary Kriging…"):
            gx, gy, E_tr, V = run_kriging(xy, z, model, p, nx, ny, pad, neighbors,
                                          p[2] if (use_mask and np.isfinite(p[2])) else None, az_use, ar_use)
            E_orig = tr.inverse(E_tr, V if tname == "log" else None)
        st.session_state["krig"] = dict(gx=gx, gy=gy, E=E_orig, V=V, model=model)

    if "krig" in st.session_state:
        k = st.session_state["krig"]
        cA, cB = st.columns(2)
        fig = go.Figure(go.Heatmap(x=k["gx"], y=k["gy"], z=k["E"], colorscale="Viridis", colorbar=dict(title=vcol)))
        fig.add_contour(x=k["gx"], y=k["gy"], z=k["E"], contours_coloring="none", line=dict(color="white", width=0.6), showscale=False)
        fig.add_scatter(x=xy[:, 0], y=xy[:, 1], mode="markers", marker=dict(size=6, color="white", line=dict(width=1, color="black")))
        fig.update_layout(title=f"Bản đồ Ordinary Kriging – {vcol}", height=480, yaxis=dict(scaleanchor="x"), showlegend=False)
        cA.plotly_chart(fig, width="stretch")

        fig2 = go.Figure(go.Heatmap(x=k["gx"], y=k["gy"], z=np.sqrt(k["V"]), colorscale="YlOrRd", colorbar=dict(title="Std")))
        fig2.add_scatter(x=xy[:, 0], y=xy[:, 1], mode="markers", marker=dict(size=5, color="white", line=dict(width=1, color="black")))
        fig2.update_layout(title="Độ lệch chuẩn Kriging", height=480, yaxis=dict(scaleanchor="x"), showlegend=False)
        cB.plotly_chart(fig2, width="stretch")

        XX, YY = np.meshgrid(k["gx"], k["gy"])
        out_df = pd.DataFrame({"X": XX.ravel(), "Y": YY.ravel(), f"{vcol}_OK": k["E"].ravel(),
                               "Krig_Std": np.sqrt(k["V"]).ravel()}).dropna()
        st.download_button("⬇️ Tải lưới OK (CSV)", out_df.to_csv(index=False).encode(), "ok_result.csv", "text/csv")

# TAB 6: KED & CO-KRIGING
with tabs[5]:
    if scol is None or "S" not in data_2d.columns:
        st.info("Hãy chọn **Biến phụ / Địa chấn** ở thanh bên trái để chạy KED hoặc Co-Kriging.")
    else:
        s_obs = data_2d["S"].values
        rho = float(np.corrcoef(z, s_obs)[0, 1])
        st.write(f"Biến phụ: **{scol}** | Hệ số tương quan Pearson với {vcol} (đã biến đổi): **r = {rho:.3f}**")

        sc1, sc2, sc3 = st.columns(3)
        sec_method = sc1.radio("Phương pháp tích hợp", ["Kriging with External Drift (KED)", "Collocated Co-Kriging (MM1)"])
        nx_s = sc2.slider("Số ô X (KED/CK)", 20, 120, 60)
        ny_s = sc3.slider("Số ô Y (KED/CK)", 20, 120, 60)

        if st.button("▶️ Chạy nội suy tích hợp địa chấn", type="primary"):
            with st.spinner("Đang nội suy trường địa chấn nền và chạy KED / Co-Kriging…"):
                gx_s, gy_s, T_s = gc.make_grid(xy, nx_s, ny_s, 0.0)
                sl, sg, scnt = gc.experimental_variogram(xy, s_obs, n_lags, max_dist, min_pairs)
                ps = gc.fit_model("Spherical", sl, sg, scnt, max_dist)
                if ps is None:
                    ps = (0.05 * np.var(s_obs), 0.95 * np.var(s_obs), max_dist * 0.5)
                s_grid, _ = gc.ordinary_kriging(xy, s_obs, T_s, "Spherical", ps, neighbors=20,
                                                azimuth_deg=az_use, aniso_ratio=ar_use)

                if "KED" in sec_method:
                    est_tr, var_s = gc.kriging_external_drift(xy, z, s_obs, T_s, s_grid, model, p,
                                                              neighbors, az_use, ar_use)
                else:
                    est_tr, var_s, rho = gc.collocated_cokriging(xy, z, s_obs, T_s, s_grid, model, p,
                                                                 neighbors or 20, az_use, ar_use)
                E_sec = tr.inverse(est_tr.reshape(ny_s, nx_s), var_s.reshape(ny_s, nx_s) if tname == "log" else None)
                st.session_state["sec_krig"] = dict(
                    gx=gx_s, gy=gy_s, E=E_sec, V=var_s.reshape(ny_s, nx_s),
                    method=sec_method, scol=scol, rho=rho,
                )

        if "sec_krig" in st.session_state:
            sk = st.session_state["sec_krig"]
            cA, cB = st.columns(2)
            fig = go.Figure(go.Heatmap(x=sk["gx"], y=sk["gy"], z=sk["E"], colorscale="Viridis", colorbar=dict(title=vcol)))
            fig.add_scatter(x=xy[:, 0], y=xy[:, 1], mode="markers", marker=dict(size=6, color="white", line=dict(width=1, color="black")))
            fig.update_layout(title=f"{sk['method']} – {vcol}", height=480, yaxis=dict(scaleanchor="x"), showlegend=False)
            cA.plotly_chart(fig, width="stretch")

            fig2 = go.Figure(go.Heatmap(x=sk["gx"], y=sk["gy"], z=np.sqrt(sk["V"]), colorscale="YlOrRd", colorbar=dict(title="Std")))
            fig2.add_scatter(x=xy[:, 0], y=xy[:, 1], mode="markers", marker=dict(size=5, color="white", line=dict(width=1, color="black")))
            fig2.update_layout(title="Độ lệch chuẩn ước lượng", height=480, yaxis=dict(scaleanchor="x"), showlegend=False)
            cB.plotly_chart(fig2, width="stretch")

# TAB 7: SGS & TRỮ LƯỢNG
with tabs[6]:
    st.subheader("Sequential Gaussian Simulation (SGS) & Đánh giá trữ lượng STOIIP (SPE-PRMS)")
    g1, g2, g3, g4 = st.columns(4)
    nx_sim = g1.slider("Lưới mô phỏng X", 15, 60, 35)
    ny_sim = g2.slider("Lưới mô phỏng Y", 15, 60, 35)
    n_real = g3.slider("Số realization (N)", 10, 150, 30, step=10)
    k_sim = g4.slider("Lân cận tối đa SGS", 6, 24, 12)

    st.markdown("**Thông số tính trữ lượng dầu tại chỗ (STOIIP):**")
    v1, v2, v3, v4 = st.columns(4)
    area_auto = float(np.ptp(xy[:, 0]) * np.ptp(xy[:, 1]))
    thickness = v1.number_input("Chiều dày vỉa h (m)", value=25.0, min_value=0.1)
    ntg = v2.number_input("Tỉ số Net-to-Gross (NTG)", value=0.75, min_value=0.01, max_value=1.0)
    sw = v3.number_input("Độ bão hòa nước Sw", value=0.25, min_value=0.0, max_value=0.95)
    bo = v4.number_input("Hệ số thể tích dầu Bo (rm³/sm³)", value=1.25, min_value=0.5)

    if st.button("▶️ Chạy mô phỏng SGS & Tính P90/P50/P10", type="primary"):
        gx_q, gy_q, T_q = gc.make_grid(xy, nx_sim, ny_sim, 0.0)
        tr_ns = gc.Transformer("nscore", z_raw, weights)
        l_ns, g_ns, c_ns = gc.experimental_variogram(xy, tr_ns.y, n_lags, max_dist, min_pairs)
        p_ns = gc.fit_model(model, l_ns, g_ns, c_ns, max_dist)
        if p_ns is None:
            p_ns = (0.1, 0.9, max_dist * 0.5)

        bar = st.progress(0.0, text="Đang chạy SGS…")
        sgs_out = gc.sequential_gaussian_simulation(
            xy, z_raw, T_q, model, p_ns, n_realizations=n_real, max_neighbors=k_sim,
            azimuth_deg=az_use, aniso_ratio=ar_use, weights=weights,
            progress_cb=lambda f: bar.progress(f, text=f"Đang mô phỏng SGS: {int(f*100)}%"),
        )
        bar.empty()

        st.session_state["sgs"] = {
            "gx": gx_q, "gy": gy_q, "n_real": n_real,
            "etype": sgs_out["etype"].reshape(ny_sim, nx_sim),
            "std": sgs_out["std"].reshape(ny_sim, nx_sim),
            "p90_map": sgs_out["p90_map"].reshape(ny_sim, nx_sim),
            "p50_map": sgs_out["p50_map"].reshape(ny_sim, nx_sim),
            "p10_map": sgs_out["p10_map"].reshape(ny_sim, nx_sim),
            "real0": sgs_out["realizations"][0].reshape(ny_sim, nx_sim),
        }
        st.session_state["vol"] = gc.compute_stoiip_distribution(
            sgs_out["realizations"], area_auto, thickness, ntg, sw, bo
        )
        st.session_state["vol_params"] = {
            "area": area_auto, "thickness": thickness, "ntg": ntg, "sw": sw, "bo": bo,
        }

    if "sgs" in st.session_state and "vol" in st.session_state:
        sgs = st.session_state["sgs"]
        vol = st.session_state["vol"]
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("P90 (Tin cậy 90%)", f"{vol['P90_mmstb']:.2f} MMSTB", f"{vol['P90_m3']/1e6:.2f} M m³")
        m2.metric("P50 (Trung vị)", f"{vol['P50_mmstb']:.2f} MMSTB", f"{vol['P50_m3']/1e6:.2f} M m³")
        m3.metric("P10 (Lạc quan 10%)", f"{vol['P10_mmstb']:.2f} MMSTB", f"{vol['P10_m3']/1e6:.2f} M m³")
        m4.metric("Kỳ vọng (Mean)", f"{vol['Mean_mmstb']:.2f} MMSTB", f"P10/P90 = {vol['P10_mmstb']/max(vol['P90_mmstb'],1e-9):.2f}")

        rA, rB = st.columns(2)
        fig_e = go.Figure(go.Heatmap(x=sgs["gx"], y=sgs["gy"], z=sgs["etype"], colorscale="Viridis", colorbar=dict(title=vcol)))
        fig_e.update_layout(title=f"Bản đồ E-type Mean ({sgs['n_real']} realizations)", height=400, yaxis=dict(scaleanchor="x"))
        rA.plotly_chart(fig_e, width="stretch")

        fig_r0 = go.Figure(go.Heatmap(x=sgs["gx"], y=sgs["gy"], z=sgs["real0"], colorscale="Viridis", colorbar=dict(title=vcol)))
        fig_r0.update_layout(title="Minh họa Realization #1", height=400, yaxis=dict(scaleanchor="x"))
        rB.plotly_chart(fig_r0, width="stretch")

        fig_vol = go.Figure(go.Histogram(x=vol["stoiip_mmstb"], nbinsx=20, marker_color="#2B6CB0"))
        fig_vol.add_vline(x=vol["P90_mmstb"], line_dash="dash", line_color="crimson", annotation_text="P90")
        fig_vol.add_vline(x=vol["P50_mmstb"], line_color="black", annotation_text="P50")
        fig_vol.add_vline(x=vol["P10_mmstb"], line_dash="dash", line_color="green", annotation_text="P10")
        fig_vol.update_layout(title="Phân bố xác suất trữ lượng STOIIP (MMSTB)", height=360, xaxis_title="STOIIP (MMSTB)", yaxis_title="Tần suất")
        st.plotly_chart(fig_vol, width="stretch")

# TAB 8: MÔ PHỎNG 3D VỈA (ISOSURFACE, VOLUME, LÁT CẮT Z CÓ ĐƯỜNG ĐỒNG MỨC, KRIGING 3D + CV 3D)
with tabs[7]:
    st.subheader("Mô phỏng không gian vỉa 3D – Ordinary Kriging 3D, Isosurface, Volume & Lát cắt Z")
    if zcol is None or "Z" not in data_3d.columns:
        st.info(
            "Để dựng mô hình 3D thực, hãy chọn cột **Z / Depth / TVD** ở thanh bên trái. "
            "Ứng dụng tuyệt đối không tự thêm điểm đo hoặc giếng giả khi dữ liệu thiếu tọa độ Z."
        )
    elif len(data_3d) < 5:
        st.warning(f"Chỉ có {len(data_3d)} vị trí XYZ hợp lệ. Cần tối thiểu 5 vị trí 3D thực để nội suy và kiểm định Kriging 3D.")
    else:
        xyz_3d = data_3d[["X", "Y", "Z"]].to_numpy(dtype=float)
        values_3d_raw = data_3d["V"].to_numpy(dtype=float)
        z_name = str(zcol)
        depth_axis_default = any(tok in z_name.lower() for tok in ("depth", "dept", "tvd", "tvdss", "md"))

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Số mẫu XYZ thực", f"{len(data_3d):,}")
        m2.metric("Biên độ X", f"{np.ptp(xyz_3d[:, 0]):.3g}")
        m3.metric("Biên độ Y", f"{np.ptp(xyz_3d[:, 1]):.3g}")
        m4.metric(f"Biên độ {z_name}", f"{np.ptp(xyz_3d[:, 2]):.3g}")

        st.markdown("#### 1. Cấu hình & Chạy thuật toán Ordinary Kriging 3D")
        v3d_state = st.session_state.get("v3d")
        if not v3d_state:
            st.warning(
                "Chưa có kết quả Variogram 3D. Mở tab **Variogram (Iso/Dị hướng/3D) → Variogram 3D** "
                "để khớp Range ngang (aₕ) và Range đứng (aᵥ) trước khi chạy Kriging 3D."
            )
        else:
            p_h = v3d_state.get("p_h")
            p_v = v3d_state.get("p_v")
            model_3d = v3d_state.get("model", "Spherical")
            h_lags_3d = np.asarray(v3d_state.get("horiz", ([], [], []))[0], dtype=float)
            v_lags_3d = np.asarray(v3d_state.get("vert", ([], [], []))[0], dtype=float)
            base_ranges_valid = (
                p_h is not None and p_v is not None
                and len(p_h) >= 3 and len(p_v) >= 3
                and np.isfinite(p_h[2]) and np.isfinite(p_v[2])
                and float(p_h[2]) > 0 and float(p_v[2]) > 0
            )
            h_range_valid = (
                len(h_lags_3d) >= 3 and np.isfinite(h_lags_3d).all()
                and base_ranges_valid and float(p_h[2]) >= float(np.min(h_lags_3d))
                and float(p_h[2]) <= 1.5 * float(np.max(h_lags_3d))
            )
            v_range_valid = (
                len(v_lags_3d) >= 3 and np.isfinite(v_lags_3d).all()
                and base_ranges_valid and float(p_v[2]) >= float(np.min(v_lags_3d))
                and float(p_v[2]) <= 1.5 * float(np.max(v_lags_3d))
            )
            if not (base_ranges_valid and h_range_valid and v_range_valid):
                st.warning(
                    "Range ngang/đứng chưa đạt điều kiện nhận dạng trong miền lag thực nghiệm "
                    "(cần ≥ 3 lag hợp lệ và Range nằm từ lag đầu đến 1,5 lần lag cuối). "
                    "Hãy điều chỉnh tham số trong tab Variogram 3D."
                )
            else:
                a_h = float(p_h[2])
                a_v = float(p_v[2])
                vertical_ratio = a_h / a_v
                aniso_2d_state = st.session_state.get("aniso")
                if aniso_2d_state and aniso_2d_state.get("applied", True) and np.isfinite(aniso_2d_state.get("ratio", np.nan)) and aniso_2d_state["ratio"] > 0:
                    az_3d = float(aniso_2d_state.get("azimuth", 0.0))
                    h_ratio_3d = float(aniso_2d_state.get("ratio", 1.0))
                    aniso_note = f"Dị hướng ngang 2D: Azimuth {az_3d:.0f}°, Ratio {h_ratio_3d:.2f}"
                else:
                    az_3d, h_ratio_3d = 0.0, 1.0
                    aniso_note = "Ngang đẳng hướng"

                st.info(
                    f"Mô hình **{model_3d}** | Range ngang **aₕ = {a_h:.3g}** | "
                    f"Range đứng **aᵥ = {a_v:.3g}** | Tỉ số **aₕ/aᵥ = {vertical_ratio:.3g}** | {aniso_note}."
                )

                g1, g2, g3, g4, g5 = st.columns(5)
                nx_3d = g1.slider("Số nút X", 10, 32, 18)
                ny_3d = g2.slider("Số nút Y", 10, 32, 18)
                nz_3d = g3.slider("Số lớp Z", 6, 24, 12)
                neighbors_3d = g4.slider("Mẫu lân cận 3D", 4, min(40, len(data_3d)), min(16, len(data_3d)))
                use_mask_3d = g5.checkbox("Ẩn voxel xa > 1.5×aₕ", value=False)
                st.caption(f"Kích thước lưới 3D: {nx_3d} × {ny_3d} × {nz_3d} = {nx_3d * ny_3d * nz_3d:,} nút (chỉ dùng {len(data_3d):,} mẫu thực, không thêm giếng giả).")

                if st.button("▶️ Chạy Ordinary Kriging 3D & Kiểm định CV 3D", type="primary", key="run_kriging_3d"):
                    try:
                        tr_3d_ok = gc.Transformer(tname, values_3d_raw)
                        p_h_tuple = tuple(float(v) for v in p_h)
                        with st.spinner("Đang nội suy Ordinary Kriging 3D & chạy LOO Cross-Validation 3D…"):
                            gx3, gy3, gz3, est_tr3, var_tr3 = run_kriging_3d(
                                xyz_3d, tr_3d_ok.y, model_3d, p_h_tuple,
                                nx_3d, ny_3d, nz_3d, neighbors_3d,
                                az_3d, h_ratio_3d, vertical_ratio,
                                mask_dist=(1.5 * a_h if use_mask_3d else None),
                            )
                            est_orig3 = tr_3d_ok.inverse(
                                est_tr3, var_tr3 if tname == "log" else None
                            )
                            pred_cv3, var_cv3, metrics_cv3 = run_cv_3d(
                                xyz_3d, tr_3d_ok.y, model_3d, p_h_tuple,
                                neighbors_3d, az_3d, h_ratio_3d, vertical_ratio,
                            )
                        st.session_state["krig3d"] = {
                            "gx": gx3, "gy": gy3, "gz": gz3,
                            "E": est_orig3, "V": var_tr3,
                            "model": model_3d, "a_h": a_h, "a_v": a_v,
                            "azimuth": az_3d, "h_ratio": h_ratio_3d,
                            "v_ratio": vertical_ratio, "neighbors": neighbors_3d,
                            "cv3d": {"obs": tr_3d_ok.y, "pred": pred_cv3, "var": var_cv3, "metrics": metrics_cv3},
                            "colorscale": "Jet",
                            "reverse_depth": depth_axis_default,
                            "slice_idx": len(gz3) // 2,
                        }
                        st.success("Đã hoàn thành nội suy thể tích Ordinary Kriging 3D và kiểm định LOO-CV 3D!")
                    except Exception as exc:
                        st.error(f"Không thể chạy Kriging 3D: {exc}")

        # Hiển thị kết quả mô phỏng 3D nếu đã chạy
        if "krig3d" in st.session_state:
            k3 = st.session_state["krig3d"]
            gx3, gy3, gz3 = k3["gx"], k3["gy"], k3["gz"]
            est3 = np.asarray(k3["E"], dtype=float)
            std3 = np.sqrt(np.maximum(np.asarray(k3["V"], dtype=float), 0.0))
            XX3, YY3, ZZ3 = np.meshgrid(gx3, gy3, gz3, indexing="xy")

            # Bảng kiểm định thuật toán Ordinary Kriging 3D (LOO-CV 3D)
            cv3d = k3.get("cv3d")
            if cv3d:
                st.markdown("#### 2. Kiểm tra thuật toán Ordinary Kriging 3D (LOO Cross-Validation)")
                m3 = cv3d["metrics"]
                c_m1, c_m2, c_m3, c_m4, c_m5 = st.columns(5)
                c_m1.metric("3D CV RMSE", f"{m3['CV RMSE']:.4g}")
                c_m2.metric("3D CV ME", f"{m3['CV ME']:.4g}")
                c_m3.metric("3D MSDR", f"{m3['MSDR']:.3f}")
                c_m4.metric("3D CV R²", f"{m3['CV R²']:.3f}")
                c_m5.metric("Skill vs Pure Nugget", f"{m3['CV Skill vs Pure Nugget (%)']:+.1f}%")

            st.divider()
            st.markdown("#### 3. Trực quan hóa 3D (Bề mặt nổi khối có đường đồng mức, Isosurface nhiều lớp & Volume bán trong suốt)")

            # Bảng điều khiển hiển thị 3D: kiểu dựng, thang màu, ánh sáng, camera, nền tối
            ctl1, ctl2, ctl3, ctl4 = st.columns(4)
            render_mode = ctl1.selectbox(
                "Kiểu dựng 3D",
                [
                    "Bề mặt 3D nổi khối (Surface + Contour)",
                    "Isosurface nhiều lớp",
                    "Volume bán trong suốt",
                    "Kết hợp Volume + Isosurface",
                ],
                index=0, key="k3d_render_mode",
            )
            colorscale_3d = ctl2.selectbox("Thang màu", COLORSCALES_3D, index=0, key="k3d_cmap")
            lighting_name = ctl3.selectbox("Ánh sáng 3D", list(LIGHTING_PRESETS.keys()), index=0, key="k3d_light")
            camera_name = ctl4.selectbox("Góc camera", list(CAMERA_PRESETS.keys()), index=0, key="k3d_cam")

            opt1, opt2, opt3, opt4, opt5 = st.columns(5)
            dark_theme_3d = opt1.checkbox("Nền tối nổi khối (Dark 3D)", value=True, key="k3d_dark_theme")
            n_iso = opt2.slider(
                "Số mức đường đồng mức / lớp mặt", 4, 20,
                10 if render_mode.startswith("Bề mặt") else (7 if "Isosurface" in render_mode else 14),
                key="k3d_niso",
            )
            vol_opacity = opt3.slider(
                "Độ mờ (Opacity)", 0.05, 1.00,
                1.00 if render_mode.startswith("Bề mặt") else (0.50 if render_mode == "Isosurface nhiều lớp" else 0.16),
                0.05, key="k3d_opac",
            )
            z_exag = opt4.slider("Tỉ lệ hiển thị trục Z", 0.25, 2.0, 0.72, 0.05, key="k3d_zscale")
            reverse_depth = opt5.checkbox(
                "Đảo trục Z (độ sâu)",
                value=(False if render_mode.startswith("Bề mặt") else depth_axis_default),
                key="k3d_revz",
            )

            finite_vals = est3[np.isfinite(est3)]
            p_lo, p_hi = st.slider(
                f"Ngưỡng hiển thị giá trị {vcol} (theo phân vị %)",
                0, 100, (2, 98) if render_mode.startswith("Bề mặt") else (10, 95),
                key="k3d_pct_range",
            )
            lo3 = float(np.nanpercentile(finite_vals, p_lo))
            hi3 = float(np.nanpercentile(finite_vals, p_hi))
            if hi3 <= lo3:
                hi3 = lo3 + 1e-9

            sl_top1, sl_top2 = st.columns([2.2, 1.0])
            slice_idx = sl_top1.slider(
                f"Chọn lớp lát cắt ngang {z_name}",
                0, len(gz3) - 1, len(gz3) // 2, key="k3d_slice_idx",
            )
            if render_mode.startswith("Bề mặt"):
                surface_src = sl_top2.radio(
                    "Nguồn bề mặt 3D",
                    ["Lát cắt Z đang chọn", "Trung bình toàn khối theo Z"],
                    horizontal=False, key="k3d_surf_src",
                )
                show_slice_in_3d = False
            else:
                surface_src = "Lát cắt Z đang chọn"
                show_slice_in_3d = sl_top2.checkbox("Hiện mặt cắt Z trong 3D", value=False, key="k3d_show_slice")

            # Cập nhật lại session_state để báo cáo Word lấy đúng cấu hình người dùng đang xem
            k3["colorscale"] = colorscale_3d
            k3["isomin"] = lo3
            k3["isomax"] = hi3
            k3["reverse_depth"] = reverse_depth
            k3["slice_idx"] = slice_idx
            k3["dark_theme"] = dark_theme_3d
            k3["render_mode"] = render_mode
            k3["surface_src"] = surface_src

            lighting_cfg = LIGHTING_PRESETS[lighting_name]
            light_pos = dict(x=120, y=180, z=320)
            fig_3d = go.Figure()

            if render_mode.startswith("Bề mặt"):
                surf_vals = est3[:, :, slice_idx] if surface_src == "Lát cắt Z đang chọn" else np.nanmean(est3, axis=2)
                c_step = max((hi3 - lo3) / max(int(n_iso), 2), 1e-9)
                fig_3d.add_trace(go.Surface(
                    x=gx3, y=gy3, z=surf_vals,
                    surfacecolor=surf_vals,
                    colorscale=colorscale_3d, cmin=lo3, cmax=hi3,
                    opacity=vol_opacity,
                    lighting=lighting_cfg, lightposition=light_pos,
                    contours=dict(
                        z=dict(
                            show=True,
                            start=lo3,
                            end=hi3,
                            size=c_step,
                            usecolormap=False,
                            color="rgba(40, 40, 40, 0.85)",
                            width=1,
                            highlight=True,
                            highlightcolor="rgba(255, 255, 255, 0.7)",
                            project=dict(z=True),
                        ),
                    ),
                    colorbar=dict(
                        title=dict(text=vcol, font=dict(color="#cbd5e1" if dark_theme_3d else "#1e293b")),
                        tickfont=dict(color="#cbd5e1" if dark_theme_3d else "#1e293b"),
                        thickness=18, len=0.78,
                    ),
                    hovertemplate=f"{xcol}=%{{x:.2f}}<br>{ycol}=%{{y:.2f}}<br>{vcol}=%{{z:.4g}}<extra></extra>",
                    name=f"Bề mặt 3D – {vcol}",
                ))
                z_axis_title_3d = vcol
                z_axis_autorange_3d = True
            else:
                common_kw = dict(
                    x=XX3.ravel(), y=YY3.ravel(), z=ZZ3.ravel(), value=est3.ravel(),
                    isomin=lo3, isomax=hi3, colorscale=colorscale_3d,
                    colorbar=dict(
                        title=dict(text=vcol, font=dict(color="#cbd5e1" if dark_theme_3d else "#1e293b")),
                        tickfont=dict(color="#cbd5e1" if dark_theme_3d else "#1e293b"),
                        thickness=18, len=0.78,
                    ),
                    caps=dict(x_show=False, y_show=False, z_show=False),
                    lighting=lighting_cfg, lightposition=light_pos,
                )
                if render_mode == "Isosurface nhiều lớp":
                    fig_3d.add_trace(go.Isosurface(
                        **common_kw, opacity=vol_opacity, surface_count=n_iso,
                        name=f"Isosurface – {vcol}",
                    ))
                elif render_mode == "Volume bán trong suốt":
                    fig_3d.add_trace(go.Volume(
                        **common_kw, opacity=vol_opacity, surface_count=n_iso,
                        name=f"Volume – {vcol}",
                    ))
                else:
                    fig_3d.add_trace(go.Volume(
                        **common_kw, opacity=min(vol_opacity, 0.14), surface_count=max(n_iso, 12),
                        showscale=False, name=f"Volume – {vcol}",
                    ))
                    fig_3d.add_trace(go.Isosurface(
                        **common_kw, opacity=max(vol_opacity, 0.45), surface_count=min(n_iso, 6),
                        name=f"Isosurface – {vcol}",
                    ))

                if show_slice_in_3d:
                    XX_sl, YY_sl = np.meshgrid(gx3, gy3, indexing="xy")
                    ZZ_sl = np.full_like(XX_sl, gz3[slice_idx])
                    fig_3d.add_trace(go.Surface(
                        x=XX_sl, y=YY_sl, z=ZZ_sl,
                        surfacecolor=est3[:, :, slice_idx],
                        colorscale=colorscale_3d, cmin=lo3, cmax=hi3,
                        opacity=0.88, showscale=False,
                        name=f"Lát cắt {z_name}={gz3[slice_idx]:.4g}",
                    ))
                z_axis_title_3d = z_name
                z_axis_autorange_3d = "reversed" if reverse_depth else True

            # Không vẽ các chấm điểm mẫu lên không gian 3D để bề mặt/thể tích sạch và rõ nét
            bg_hex = "#080d22" if dark_theme_3d else "#ffffff"
            grid_rgba = "rgba(185, 205, 230, 0.38)" if dark_theme_3d else "rgba(180, 190, 205, 0.65)"
            tick_hex = "#8fa5c4" if dark_theme_3d else "#334155"
            title_hex = "#e2e8f0" if dark_theme_3d else "#0f172a"

            dx_span = max(float(np.ptp(gx3)), 1e-9)
            dy_span = max(float(np.ptp(gy3)), 1e-9)
            max_xy = max(dx_span, dy_span)
            fig_3d.update_layout(
                title=dict(
                    text=f"Mô phỏng 3D ({render_mode}) – {vcol} | {k3['model']}",
                    font=dict(color=title_hex, size=15),
                ),
                height=740,
                paper_bgcolor=bg_hex,
                plot_bgcolor=bg_hex,
                uirevision="krig3d_scene",
                scene=dict(
                    bgcolor=bg_hex,
                    xaxis=dict(
                        title=dict(text=xcol, font=dict(color=tick_hex)),
                        tickfont=dict(color=tick_hex),
                        backgroundcolor=bg_hex, showbackground=True,
                        gridcolor=grid_rgba, zerolinecolor=grid_rgba, linecolor=grid_rgba,
                    ),
                    yaxis=dict(
                        title=dict(text=ycol, font=dict(color=tick_hex)),
                        tickfont=dict(color=tick_hex),
                        backgroundcolor=bg_hex, showbackground=True,
                        gridcolor=grid_rgba, zerolinecolor=grid_rgba, linecolor=grid_rgba,
                    ),
                    zaxis=dict(
                        title=dict(text=z_axis_title_3d, font=dict(color=tick_hex)),
                        tickfont=dict(color=tick_hex),
                        autorange=z_axis_autorange_3d,
                        backgroundcolor=bg_hex, showbackground=True,
                        gridcolor=grid_rgba, zerolinecolor=grid_rgba, linecolor=grid_rgba,
                    ),
                    aspectmode="manual",
                    aspectratio=dict(x=dx_span / max_xy, y=dy_span / max_xy, z=z_exag),
                    camera=CAMERA_PRESETS[camera_name],
                    dragmode="orbit",
                ),
                margin=dict(l=0, r=0, t=55, b=0),
                showlegend=False,
            )
            st.plotly_chart(
                fig_3d, width="stretch",
                config={"displaylogo": False, "scrollZoom": True, "toImageButtonOptions": {"format": "png", "scale": 2}},
            )

            st.markdown(f"#### 4. Mặt cắt ngang XY theo {z_name} = {gz3[slice_idx]:.4g} (có đường đồng mức)")
            sl_c1, sl_c2 = st.columns([1, 1])
            n_contours = sl_c1.slider("Số mức đường đồng mức", 4, 20, 10, key="k3d_ncontours")
            show_contour_labels = sl_c2.checkbox("Hiện nhãn số trên đường đồng mức", value=True, key="k3d_clabels")

            dz_step = float(abs(gz3[1] - gz3[0])) if len(gz3) > 1 else 1.0
            near_mask = np.abs(xyz_3d[:, 2] - gz3[slice_idx]) <= 0.75 * dz_step

            col_sl1, col_sl2 = st.columns(2)
            fig_sl = go.Figure(go.Heatmap(
                x=gx3, y=gy3, z=est3[:, :, slice_idx],
                colorscale=colorscale_3d, zmin=lo3, zmax=hi3,
                colorbar=dict(title=vcol),
            ))
            fig_sl.add_trace(go.Contour(
                x=gx3, y=gy3, z=est3[:, :, slice_idx],
                ncontours=n_contours,
                contours=dict(coloring="none", showlabels=show_contour_labels,
                              labelfont=dict(size=10, color="white")),
                line=dict(color="white", width=0.9),
                showscale=False, hoverinfo="skip", name="Đường đồng mức",
            ))
            fig_sl.add_scatter(
                x=xyz_3d[:, 0], y=xyz_3d[:, 1], mode="markers",
                marker=dict(size=5, color="rgba(235,235,235,0.7)", line=dict(width=0.7, color="#333333")),
                name="Hình chiếu mẫu thực",
            )
            if np.any(near_mask):
                fig_sl.add_scatter(
                    x=xyz_3d[near_mask, 0], y=xyz_3d[near_mask, 1], mode="markers",
                    marker=dict(size=8, color="#FFD700", line=dict(width=1.1, color="#111111")),
                    name="Mẫu thực sát lát cắt Z",
                )
            fig_sl.update_layout(
                title=f"Lát cắt XY tại {z_name} = {gz3[slice_idx]:.4g} (có đường đồng mức)",
                height=460, xaxis_title=xcol, yaxis_title=ycol, yaxis=dict(scaleanchor="x"),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            col_sl1.plotly_chart(fig_sl, width="stretch")

            fig_sl_std = go.Figure(go.Heatmap(
                x=gx3, y=gy3, z=std3[:, :, slice_idx],
                colorscale="YlOrRd", colorbar=dict(title="Kriging Std"),
            ))
            fig_sl_std.add_trace(go.Contour(
                x=gx3, y=gy3, z=std3[:, :, slice_idx],
                ncontours=8, contours=dict(coloring="none", showlabels=True, labelfont=dict(size=9, color="#222")),
                line=dict(color="#222222", width=0.7), showscale=False, hoverinfo="skip",
            ))
            fig_sl_std.add_scatter(
                x=xyz_3d[:, 0], y=xyz_3d[:, 1], mode="markers",
                marker=dict(size=5, color="white", line=dict(width=0.8, color="black")),
                showlegend=False,
            )
            fig_sl_std.update_layout(
                title=f"Độ lệch chuẩn Kriging 3D tại {z_name} = {gz3[slice_idx]:.4g}",
                height=460, xaxis_title=xcol, yaxis_title=ycol, yaxis=dict(scaleanchor="x"),
            )
            col_sl2.plotly_chart(fig_sl_std, width="stretch")

            grid_df3 = pd.DataFrame({
                "X": XX3.ravel(), "Y": YY3.ravel(), z_name: ZZ3.ravel(),
                f"{vcol}_OK3D": est3.ravel(),
                "Kriging3D_Std_Transformed": std3.ravel(),
            }).dropna()
            st.download_button(
                "⬇️ Tải lưới thể tích Ordinary Kriging 3D (CSV)",
                data=grid_df3.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"Kriging_3D_{vcol}.csv", mime="text/csv",
            )

# TAB 9: XUẤT BÁO CÁO SONG NGỮ ĐẦY ĐỦ TẤT CẢ CÁC TAB
with tabs[8]:
    st.subheader("Xuất Báo cáo Word Kỹ thuật Đầy đủ (.docx) – Tiếng Việt & Tiếng Anh")
    st.caption("Báo cáo lấy đúng kết quả đã chạy trong từng tab, kèm bảng thông số, biểu đồ, hình thể tích 3D & lát cắt Z; không tạo nội dung giả cho tab chưa chạy.")

    # Bảng trạng thái thực thi trước khi xuất
    status_preview = pd.DataFrame([
        {"Nội dung / Tab": "Dữ liệu đầu vào & QC", "Trạng thái": "✅ Đã chạy"},
        {"Nội dung / Tab": "Declustering", "Trạng thái": "✅ Đã chạy" if declust is not None else "⬜ Chưa chạy"},
        {"Nội dung / Tab": "Thống kê & Chuẩn hóa", "Trạng thái": "✅ Đã chạy"},
        {"Nội dung / Tab": "Variogram 2D đẳng hướng", "Trạng thái": "✅ Đã chạy"},
        {"Nội dung / Tab": "Variogram 2D dị hướng", "Trạng thái": "✅ Đã chạy" if st.session_state.get("aniso") else "⬜ Chưa chạy"},
        {"Nội dung / Tab": "Variogram 3D", "Trạng thái": "✅ Đã chạy" if st.session_state.get("v3d") else "⬜ Chưa chạy"},
        {"Nội dung / Tab": "Khớp mô hình & Cross-validation", "Trạng thái": "✅ Đã chạy"},
        {"Nội dung / Tab": "Ordinary Kriging (2D)", "Trạng thái": "✅ Đã chạy" if st.session_state.get("krig") else "⬜ Chưa chạy"},
        {"Nội dung / Tab": "KED & Co-Kriging", "Trạng thái": "✅ Đã chạy" if st.session_state.get("sec_krig") else "⬜ Chưa chạy"},
        {"Nội dung / Tab": "SGS & P10/P50/P90", "Trạng thái": "✅ Đã chạy" if st.session_state.get("sgs") else "⬜ Chưa chạy"},
        {"Nội dung / Tab": "Mô phỏng Kriging 3D + Hình thể tích 3D & Lát cắt Z", "Trạng thái": "✅ Đã chạy" if st.session_state.get("krig3d") else "⬜ Chưa chạy"},
    ])
    st.dataframe(status_preview, hide_index=True, width="content")

    xyz_ctx = data_3d[["X", "Y", "Z"]].to_numpy(dtype=float) if (zcol is not None and "Z" in data_3d.columns) else None
    ctx = {
        "analysis_mode": "2D/3D",
        "project_name": project_name, "vcol": vcol, "info": info,
        "xy": xy, "xyz": xyz_ctx, "z_name": str(zcol) if zcol else "Z",
        "coordinate_names": [xcol, ycol, str(zcol) if zcol else "Z"],
        "z_raw": z_raw, "z_tr": z, "tname": TRANSFORM_LABEL[tname],
        "nm_raw": nm, "nm_tr": nm2, "auto_tab": auto_tab,
        "declust": declust, "lags": lags, "gam": gam, "counts": counts,
        "fit_tab": fit_tab, "fit_params": fit_params, "fit_cv": fit_cv,
        "best_model": best, "selected_model": model, "max_dist": max_dist,
        "aniso": st.session_state.get("aniso"), "v3d": st.session_state.get("v3d"),
        "krig": st.session_state.get("krig"), "sec_krig": st.session_state.get("sec_krig"),
        "sgs": st.session_state.get("sgs"), "vol": st.session_state.get("vol"),
        "vol_params": st.session_state.get("vol_params"),
        "krig3d": st.session_state.get("krig3d"),
    }

    if st.button("⚙️ Tạo đồng thời 2 bản Báo cáo Word (Tiếng Việt + Tiếng Anh)", type="primary"):
        with st.spinner("Đang vẽ biểu đồ 260 DPI, hình thể tích 3D & biên soạn 2 file .docx…"):
            st.session_state["docx_vi"] = rg.build_report_docx(ctx, lang="vi")
            st.session_state["docx_en"] = rg.build_report_docx(ctx, lang="en")
            st.session_state["docx_vi_name"] = rg.build_report_filename(ctx, lang="vi")
            st.session_state["docx_en_name"] = rg.build_report_filename(ctx, lang="en")
        st.success("Đã tạo xong đồng thời cả 2 phiên bản Báo cáo Tiếng Việt và Tiếng Anh!")

    if "docx_vi" in st.session_state and "docx_en" in st.session_state:
        b1, b2 = st.columns(2)
        b1.download_button(
            "⬇️ Tải Báo cáo Tiếng Việt (.docx)",
            data=st.session_state["docx_vi"],
            file_name=st.session_state.get("docx_vi_name", f"BaoCao_DiaThongKe_{vcol}_VI.docx"),
            mime=rg.DOCX_MIME, width="stretch",
        )
        b2.download_button(
            "⬇️ Download English Report (.docx)",
            data=st.session_state["docx_en"],
            file_name=st.session_state.get("docx_en_name", f"Geostatistical_Report_{vcol}_EN.docx"),
            mime=rg.DOCX_MIME, width="stretch",
        )

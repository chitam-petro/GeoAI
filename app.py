"""
app.py - PyGeoStat Pro: Ứng dụng Địa thống kê Dầu khí
Chạy:  streamlit run app.py
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy import stats

import geostat_core as gc
import report_generator as rg

st.set_page_config(page_title="PyGeoStat Pro – Petroleum Geostatistics", layout="wide")
st.title("PyGeoStat Pro – Địa thống kê Dầu khí & Mô hình hóa Vỉa")

TRANSFORM_LABEL = {
    "none": "Không biến đổi",
    "log": "Logarit",
    "sqrt": "Căn bậc hai",
    "boxcox": "Box-Cox",
    "nscore": "Normal score",
}


# ---------------------------------------------------------------- cache các phép tính nặng
@st.cache_data(show_spinner=False)
def run_fit_and_cv(xy, z, lags, gam, counts, max_dist, neighbors, az=0.0, aniso_ratio=1.0):
    rows, params, cvs = [], {}, {}
    for name in gc.MODELS:
        p = gc.fit_model(name, lags, gam, counts, max_dist)
        if p is None:
            continue
        met = gc.fit_metrics(name, p, lags, gam, counts)
        pred, var, cv = gc.cross_validation(xy, z, name, p, neighbors, az, aniso_ratio)
        params[name], cvs[name] = p, (pred, var)
        rows.append({"Mô hình": name, **met, **cv})
    tab = pd.DataFrame(rows)
    if not tab.empty:
        tab["|MSDR-1|"] = (tab["MSDR"] - 1.0).abs()
        tab = tab.sort_values(["CV RMSE", "|MSDR-1|"]).reset_index(drop=True)
    return tab, params, cvs


@st.cache_data(show_spinner=False)
def run_kriging(xy, z, model, params, nx, ny, pad, neighbors, mask_dist, az, aniso_ratio):
    gx, gy, T = gc.make_grid(xy, nx, ny, pad)
    est, var = gc.ordinary_kriging(xy, z, T, model, params, neighbors, az, aniso_ratio)
    if mask_dist:
        out = ~gc.distance_mask(xy, T, mask_dist)
        est[out], var[out] = np.nan, np.nan
    return gx, gy, est.reshape(ny, nx), var.reshape(ny, nx)


# ---------------------------------------------------------------- SIDEBAR: NẠP DỮ LIỆU
with st.sidebar:
    st.header("1. Dữ liệu đầu vào")
    project_name = st.text_input("Tên dự án / Vỉa", value="Reservoir Block A – Porosity Study")
    up = st.file_uploader("Upload .csv / .dat / .txt (hỗ trợ GSLIB)",
                          type=["csv", "dat", "txt", "gslib", "out"])
    use_demo = st.checkbox("Dùng dữ liệu demo dầu khí (3D + Địa chấn)", value=True if up is None else False)
    null_val = st.number_input("Giá trị null cần loại (vd -999)", value=-999.0)

if up is not None:
    try:
        raw_df = gc.read_table(up.getvalue())
    except Exception as e:
        st.error(f"Không đọc được file: {e}")
        st.stop()
elif use_demo:
    raw_df = gc.demo_data()
else:
    st.info("⬅️ Upload file dữ liệu hoặc tick 'Dùng dữ liệu demo dầu khí' ở thanh bên trái.")
    st.stop()

if raw_df.shape[1] < 3:
    st.error("Cần tối thiểu 3 cột số: X, Y và biến cần nội suy.")
    st.stop()

dx, dy, dv, dz, ds = gc.detect_columns(raw_df)
cols = list(raw_df.columns)

with st.sidebar:
    st.caption("Cột nhận dạng tự động:")
    xcol = st.selectbox("Cột X", cols, index=cols.index(dx))
    ycol = st.selectbox("Cột Y", cols, index=cols.index(dy))
    vopts = [c for c in cols if c not in (xcol, ycol)]
    vcol = st.selectbox("Biến mục tiêu (V)", vopts, index=vopts.index(dv) if dv in vopts else 0)

    z_opts = ["(Không có)"] + [c for c in cols if c not in (xcol, ycol, vcol)]
    z_idx = z_opts.index(dz) if dz in z_opts else 0
    zcol_sel = st.selectbox("Cột độ sâu Z (cho 3D Variogram)", z_opts, index=z_idx)
    zcol = None if zcol_sel == "(Không có)" else zcol_sel

    s_opts = ["(Không có)"] + [c for c in cols if c not in (xcol, ycol, vcol, zcol)]
    s_idx = s_opts.index(ds) if ds in s_opts else 0
    scol_sel = st.selectbox("Biến phụ / Địa chấn (KED / Co-Kriging)", s_opts, index=s_idx)
    scol = None if scol_sel == "(Không có)" else scol_sel

    st.header("2. Tham số Kriging")
    nb = st.number_input("Số lân cận tối đa (0 = toàn bộ)", 0, 500, 0, step=5)
    neighbors = int(nb) if nb > 0 else None

data_2d, data_3d, info = gc.clean_data(raw_df, xcol, ycol, vcol, null_val, zcol=zcol, scol=scol)
if info["n"] < 15:
    st.error(f"Chỉ còn {info['n']} điểm hợp lệ – quá ít để phân tích địa thống kê.")
    st.stop()

xy = data_2d[["X", "Y"]].values
z_raw = data_2d["V"].values

# Tự động xóa cache bản đồ cũ nếu đổi dữ liệu / cột
data_sig = (xcol, ycol, vcol, zcol, scol, null_val, len(xy), float(z_raw.sum()))
if st.session_state.get("data_sig") != data_sig:
    for k in ("krig", "sec_krig", "sgs", "vol", "aniso", "v3d"):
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
    "📑 Xuất Báo cáo (VI / EN)",
])

# =====================================================================
# TAB 1: DỮ LIỆU & CELL DECLUSTERING
# =====================================================================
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
    fig_loc.update_layout(title="Vị trí các giếng mẫu", height=420, yaxis=dict(scaleanchor="x"),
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

# =====================================================================
# TAB 2: THỐNG KÊ & CHUẨN HÓA
# =====================================================================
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

# =====================================================================
# TAB 3: VARIOGRAM (ĐẲNG HƯỚNG / DỊ HƯỚNG 2D / 3D NGANG-ĐỨNG)
# =====================================================================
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
        aniso_mod = ac4.selectbox("Mô hình khớp dị hướng", list(gc.MODELS), index=0)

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
            )
        else:
            st.warning("Chưa đủ cặp điểm ở một trong hai phương. Hãy tăng dung sai góc (tolerance) hoặc giảm số cặp tối thiểu.")

    with sub_3d:
        if zcol is None or "Z" not in data_3d.columns:
            st.info("Hãy chọn **Cột độ sâu Z** ở thanh bên trái để chạy Variogram 3D (Ngang & Đứng).")
        else:
            xyz_3d = data_3d[["X", "Y", "Z"]].values
            tr_3d = gc.Transformer(tname, data_3d["V"].values)
            z_3d = tr_3d.y
            z_span = float(np.ptp(xyz_3d[:, 2])) or 10.0

            vc1, vc2, vc3, vc4 = st.columns(4)
            dz_tol = vc1.number_input("Dung sai đứng cho phương ngang (|Δz|)", value=float(round(z_span * 0.25, 2)), min_value=0.01)
            dxy_tol = vc2.number_input("Dung sai ngang cho phương đứng (h_xy)", value=float(round(diag * 0.25, 1)), min_value=0.1)
            n_lags_v = vc3.slider("Số lag đứng", 4, 25, 10)
            mod_3d = vc4.selectbox("Mô hình khớp 3D", list(gc.MODELS), index=0)

            res3d = gc.variogram_3d(xyz_3d, z_3d, n_lags_h=n_lags, max_dist_h=max_dist,
                                    dz_tol=dz_tol, n_lags_v=n_lags_v, dxy_tol=dxy_tol, min_pairs=3)
            hl, hg, hc = res3d["horiz"]
            vl, vg, vc = res3d["vert"]
            p_h = gc.fit_model(mod_3d, hl, hg, hc, res3d["max_dist_h"]) if len(hl) >= 3 else None
            p_v = gc.fit_model(mod_3d, vl, vg, vc, res3d["max_dist_v"]) if len(vl) >= 3 else None

            col_h, col_v = st.columns(2)
            fig_h = go.Figure(go.Scatter(x=hl, y=hg, mode="markers", name="Ngang", marker=dict(size=9, color="#1B365D")))
            if p_h is not None:
                hh_h = np.linspace(1e-6, res3d["max_dist_h"], 200)
                fig_h.add_scatter(x=hh_h, y=gc.gamma_model(mod_3d, p_h, hh_h), mode="lines", name=f"a_h={p_h[2]:.1f}")
            fig_h.update_layout(title="Variogram 3D – Phương ngang (Horizontal)", height=380, xaxis_title="h_xy", yaxis_title="γ(h)", yaxis_rangemode="tozero")
            col_h.plotly_chart(fig_h, width="stretch")

            fig_v = go.Figure(go.Scatter(x=vl, y=vg, mode="markers", name="Đứng", marker=dict(size=9, color="#2E7D32")))
            if p_v is not None:
                hh_v = np.linspace(1e-6, res3d["max_dist_v"], 200)
                fig_v.add_scatter(x=hh_v, y=gc.gamma_model(mod_3d, p_v, hh_v), mode="lines", name=f"a_v={p_v[2]:.2f}")
            fig_v.update_layout(title="Variogram 3D – Phương đứng (Vertical)", height=380, xaxis_title="h_z", yaxis_title="γ(h)", yaxis_rangemode="tozero")
            col_v.plotly_chart(fig_v, width="stretch")

            if p_h is not None and p_v is not None:
                st.success(f"Range ngang **a_h = {p_h[2]:.1f}** | Range đứng **a_v = {p_v[2]:.2f}** → Tỉ số ngang/đứng **a_h / a_v = {p_h[2]/p_v[2]:.1f}**")
            st.session_state["v3d"] = {**res3d, "model": mod_3d, "p_h": p_h, "p_v": p_v}

# =====================================================================
# TAB 4: KHỚP MÔ HÌNH & CROSS-VALIDATION
# =====================================================================
with tabs[3]:
    az_use = az if use_aniso_krig else 0.0
    ar_use = aniso_ratio if use_aniso_krig else 1.0
    with st.spinner("Đang khớp mô hình & chạy Leave-One-Out Cross-Validation…"):
        fit_tab, fit_params, fit_cv = run_fit_and_cv(xy, z, lags, gam, counts, max_dist, neighbors, az_use, ar_use)
    if fit_tab.empty:
        st.error("Không khớp được mô hình nào.")
        st.stop()
    best = fit_tab.loc[0, "Mô hình"]
    st.markdown(f"🏆 **Mô hình đề xuất: {best}** (CV RMSE thấp nhất; MSDR ≈ 1 là tốt)")
    show = fit_tab.drop(columns=["|MSDR-1|"]).set_index("Mô hình")
    st.dataframe(show.style.format({
        "Nugget": "{:.4g}", "Partial sill": "{:.4g}", "Sill": "{:.4g}", "Range": "{:.1f}",
        "Nugget/Sill (%)": "{:.1f}", "R²": "{:.3f}", "RSS": "{:.4g}", "Cressie WLS": "{:.4g}",
        "CV ME": "{:.4g}", "CV RMSE": "{:.4g}", "CV MAE": "{:.4g}", "MSDR": "{:.3f}", "CV R²": "{:.3f}",
    }), width="stretch")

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

# =====================================================================
# TAB 5: ORDINARY KRIGING (HỖ TRỢ DỊ HƯỚNG)
# =====================================================================
with tabs[4]:
    p = tuple(float(v) for v in fit_params[model])
    st.write(f"Mô hình: **{model}** | Nugget={p[0]:.4g}, Partial sill={p[1]:.4g}, Range={p[2]:.1f} | "
             f"Dị hướng: Azimuth={az_use}°, Ratio={ar_use:.2f}")
    c1, c2, c3, c4 = st.columns(4)
    nx = c1.slider("Số ô X", 20, 150, 70)
    ny = c2.slider("Số ô Y", 20, 150, 70)
    pad = c3.slider("Mở rộng biên (%)", 0, 30, 0) / 100
    use_mask = c4.checkbox("Ẩn ô xa mẫu hơn Range", value=True)

    if st.button("▶️ Chạy Ordinary Kriging", type="primary"):
        with st.spinner("Đang nội suy Ordinary Kriging…"):
            gx, gy, E_tr, V = run_kriging(xy, z, model, p, nx, ny, pad, neighbors,
                                          p[2] if use_mask else None, az_use, ar_use)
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

# =====================================================================
# TAB 6: KED & COLLOCATED CO-KRIGING (TÍCH HỢP ĐỊA CHẤN)
# =====================================================================
with tabs[5]:
    if scol is None or "S" not in data_2d.columns:
        st.info("Hãy chọn **Biến phụ / Địa chấn** ở thanh bên trái (vd `SEISMIC_AI` trong dữ liệu demo) để chạy KED hoặc Co-Kriging.")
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
                # Nội suy lưới nền cho biến địa chấn bằng OK mượt (nếu chưa có lưới địa chấn riêng)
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

# =====================================================================
# TAB 7: SEQUENTIAL GAUSSIAN SIMULATION (SGS) & TRỮ LƯỢNG P10/P50/P90
# =====================================================================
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
        # Tự động khớp variogram trong không gian Normal Score để SGS chính xác tuyệt đối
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
        fig_r0.update_layout(title="Minh họa Realization #1 (giữ nguyên biến thiên thực)", height=400, yaxis=dict(scaleanchor="x"))
        rB.plotly_chart(fig_r0, width="stretch")

        fig_vol = go.Figure(go.Histogram(x=vol["stoiip_mmstb"], nbinsx=20, marker_color="#2B6CB0"))
        fig_vol.add_vline(x=vol["P90_mmstb"], line_dash="dash", line_color="crimson", annotation_text="P90")
        fig_vol.add_vline(x=vol["P50_mmstb"], line_color="black", annotation_text="P50")
        fig_vol.add_vline(x=vol["P10_mmstb"], line_dash="dash", line_color="green", annotation_text="P10")
        fig_vol.update_layout(title="Phân bố xác suất trữ lượng STOIIP (MMSTB)", height=360, xaxis_title="STOIIP (MMSTB)", yaxis_title="Tần suất")
        st.plotly_chart(fig_vol, width="stretch")

# =====================================================================
# TAB 8: XUẤT BÁO CÁO PHÂN TÍCH ĐỊA THỐNG KÊ SONG NGỮ (VI & EN)
# =====================================================================
with tabs[7]:
    st.subheader("Xuất Báo cáo Kỹ thuật Địa thống kê (.docx) – 2 Phiên bản (Tiếng Việt & Tiếng Anh)")
    st.write(
        "Báo cáo tự động tổng hợp toàn bộ bảng biểu, biểu đồ 300 DPI và nhận xét kỹ thuật từ các bước bạn đã chạy "
        "(Declustering, Thống kê, Variogram Đẳng hướng/Dị hướng/3D, Cross-Validation, Ordinary Kriging, KED/Co-Kriging và SGS P90/P50/P10)."
    )

    ctx = {
        "project_name": project_name,
        "vcol": vcol,
        "info": info,
        "xy": xy,
        "z_raw": z_raw,
        "z_tr": z,
        "tname": TRANSFORM_LABEL[tname],
        "nm_raw": nm,
        "nm_tr": nm2,
        "declust": declust,
        "lags": lags,
        "gam": gam,
        "fit_tab": fit_tab,
        "fit_params": fit_params,
        "best_model": best,
        "max_dist": max_dist,
        "aniso": st.session_state.get("aniso"),
        "v3d": st.session_state.get("v3d"),
        "krig": st.session_state.get("krig"),
        "sec_krig": st.session_state.get("sec_krig"),
        "sgs": st.session_state.get("sgs"),
        "vol": st.session_state.get("vol"),
    }

    if st.button("⚙️ Tạo đồng thời 2 bản Báo cáo Word (VI + EN)", type="primary"):
        with st.spinner("Đang vẽ biểu đồ 300 DPI và biên soạn 2 file .docx…"):
            st.session_state["docx_vi"] = rg.build_report_docx(ctx, lang="vi")
            st.session_state["docx_en"] = rg.build_report_docx(ctx, lang="en")
        st.success("Đã tạo xong cả 2 phiên bản báo cáo!")

    if "docx_vi" in st.session_state and "docx_en" in st.session_state:
        b1, b2 = st.columns(2)
        b1.download_button(
            "⬇️ Tải Báo cáo Tiếng Việt (.docx)",
            data=st.session_state["docx_vi"],
            file_name=f"BaoCao_DiaThongKe_{vcol}_VI.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            width="stretch",
        )
        b2.download_button(
            "⬇️ Download English Report (.docx)",
            data=st.session_state["docx_en"],
            file_name=f"Geostatistical_Report_{vcol}_EN.docx",
            mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            width="stretch",
        )
"""
viz3d.py - Hiển thị 3D giếng + mặt địa tầng + mặt cắt giếng (kiểu Petrel) bằng Plotly.
Không phụ thuộc Streamlit; nhận project_loader.Project.
"""
import numpy as np
import pandas as pd
import plotly.graph_objects as go

import project_loader as pl

# Tên/màu facies theo legend Petrel của người dùng. LƯU Ý: thứ tự mã 1..11 = thứ tự legend là SUY LUẬN
# (code 3 hiếm = Coral, code 11 chỉ có ở LK02 = Granite) và cần được xác nhận; sửa được trong giao diện.
FACIES_DEFAULT = {
    1: ("Sandy Gravel", "#FFD27F"),
    2: ("Gravelly Sand", "#F2E52A"),
    3: ("Coral", "#FF5F0A"),
    4: ("Slightly Gravelly Sand", "#FFEA00"),
    5: ("Gravelly Muddy Sand", "#D4A19A"),
    6: ("Slightly Gravelly Muddy Sand", "#C9D08E"),
    7: ("Silty Sand", "#DAFA14"),
    8: ("Sand", "#FFFF00"),
    9: ("Slightly Gravelly Mud", "#78D282"),
    10: ("Gravelly Mud", "#B4FA14"),
    11: ("Granite", "#FF14B4"),
}
SURF_COLORS = ["#4C9BE8", "#7FB3A5", "#C9B458", "#D98E5F", "#B05A5A", "#8E7CC3"]
ZONE_FILL = ["rgba(76,155,232,0.18)", "rgba(127,179,165,0.18)", "rgba(201,180,88,0.18)",
             "rgba(217,142,95,0.18)", "rgba(176,90,90,0.18)"]


def mapping_df(codes, base=None):
    base = base or FACIES_DEFAULT
    rows = []
    for c in codes:
        n, col = base.get(int(c), (f"Facies {int(c)}", "#999999"))
        rows.append({"Mã": int(c), "Tên facies": n, "Màu": col})
    return pd.DataFrame(rows)


def mapping_from_df(df):
    return {int(r["Mã"]): (str(r["Tên facies"]), str(r["Màu"])) for _, r in df.iterrows()}


def _dark(fig, dark):
    if dark:
        fig.update_layout(paper_bgcolor="#000000", font=dict(color="#e6e6e6"), legend=dict(bgcolor="rgba(0,0,0,0)"))
    return fig


def facies_samples(proj, wells, facies_col):
    """DataFrame Well, X, Y, Depth, Facies (chỉ các mẫu có facies)."""
    parts = []
    for w in wells:
        df = proj.logs[w]
        if facies_col not in df:
            continue
        h = proj.head[proj.head["Well"] == w].iloc[0]
        d = df[["DEPT", facies_col]].dropna()
        if d.empty:
            continue
        parts.append(pd.DataFrame({"Well": w, "X": h["X"], "Y": h["Y"], "Depth": d["DEPT"].values,
                                   "Facies": d[facies_col].astype(int).values}))
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["Well", "X", "Y", "Depth", "Facies"])


# =====================================================================
# 3D: giếng tô màu facies + các mặt
# =====================================================================
def fig_wells_3d(proj, wells, facies_col, mapping, vexag=150.0, show_surfaces=True, surface_names=None,
                 surface_opacity=0.35, point_size=3.5, show_labels=True, dark=True, max_surf_cells=90):
    S = facies_samples(proj, wells, facies_col)
    fig = go.Figure()
    xs_all, ys_all, zs_all = [S["X"].values], [S["Y"].values], [S["Depth"].values]

    if show_surfaces:
        for i, s in enumerate(proj.surfaces):
            if surface_names is not None and s["name"] not in surface_names:
                continue
            xs, ys, Z = pl.preview_surface(s, max_cells=max_surf_cells)
            col = SURF_COLORS[i % len(SURF_COLORS)]
            fig.add_trace(go.Surface(x=xs, y=ys, z=Z, name=s["name"], showscale=False, opacity=surface_opacity,
                                     colorscale=[[0, col], [1, col]], hovertemplate=s["name"] + "<br>Depth %{z:.1f} m<extra></extra>",
                                     showlegend=True, lighting=dict(ambient=0.6, diffuse=0.8, specular=0.2)))
            xs_all.append(np.array([xs.min(), xs.max()]))
            ys_all.append(np.array([ys.min(), ys.max()]))
            zs_all.append(np.array([np.nanmin(Z), np.nanmax(Z)]))

    # đường thân giếng
    lx, ly, lz = [], [], []
    for w, g in S.groupby("Well"):
        lx += [g["X"].iloc[0], g["X"].iloc[0], None]
        ly += [g["Y"].iloc[0], g["Y"].iloc[0], None]
        lz += [g["Depth"].min(), g["Depth"].max(), None]
    fig.add_trace(go.Scatter3d(x=lx, y=ly, z=lz, mode="lines", line=dict(color="#888888", width=2),
                               hoverinfo="skip", showlegend=False))
    # mẫu log theo facies
    for code in sorted(S["Facies"].unique()):
        name, col = mapping.get(int(code), (f"Facies {code}", "#999999"))
        g = S[S["Facies"] == code]
        fig.add_trace(go.Scatter3d(
            x=g["X"], y=g["Y"], z=g["Depth"], mode="markers", name=f"{int(code)} – {name}",
            marker=dict(size=point_size, color=col, symbol="square", opacity=1.0),
            text=g["Well"], hovertemplate="%{text}<br>Depth %{z:.2f} m<br>" + name + "<extra></extra>"))
    if show_labels:
        t = S.groupby("Well").agg(X=("X", "first"), Y=("Y", "first"), top=("Depth", "min")).reset_index()
        fig.add_trace(go.Scatter3d(x=t["X"], y=t["Y"], z=t["top"] - 1.0, mode="text", text=t["Well"],
                                   textfont=dict(size=10, color="#ffffff" if dark else "#222222"),
                                   hoverinfo="skip", showlegend=False))

    X = np.concatenate(xs_all)
    Y = np.concatenate(ys_all)
    Zd = np.concatenate(zs_all)
    xl, yl, zl = np.ptp(X) or 1.0, np.ptp(Y) or 1.0, np.ptp(Zd) or 1.0
    ar = dict(x=1.0, y=float(np.clip(yl / xl, 0.15, 1.0)), z=float(np.clip(zl / xl * vexag, 0.04, 0.9)))
    ax = dict(backgroundcolor="#000000" if dark else "#ffffff", gridcolor="#444444" if dark else "#cccccc",
              zerolinecolor="#444444", showbackground=True)
    fig.update_layout(
        height=720, margin=dict(l=0, r=0, t=30, b=0),
        title=f"Giếng & mặt địa tầng 3D – độ phóng đại thẳng đứng ×{vexag:g}",
        scene=dict(aspectmode="manual", aspectratio=ar,
                   xaxis=dict(title="X (m)", **ax), yaxis=dict(title="Y (m)", **ax),
                   zaxis=dict(title="Độ sâu (m)", autorange="reversed", **ax),
                   camera=dict(eye=dict(x=1.5, y=-1.6, z=0.9))),
        legend=dict(itemsizing="constant"))
    if dark:
        fig.update_layout(scene_bgcolor="#000000")
    return _dark(fig, dark)


# =====================================================================
# Mặt cắt giếng (fence) dọc đường nối các giếng
# =====================================================================
def _runs(depth, fac):
    """Gộp các mẫu liên tiếp cùng facies thành đoạn (top, base, code)."""
    order = np.argsort(depth)
    d, f = depth[order], fac[order]
    step = np.median(np.diff(d)) if len(d) > 1 else 0.1
    out, start = [], 0
    for i in range(1, len(d) + 1):
        if i == len(d) or f[i] != f[start] or d[i] - d[i - 1] > 2.5 * step:
            out.append((d[start] - step / 2, d[i - 1] + step / 2, int(f[start])))
            start = i
    return out


def fig_section(proj, wells_in_order, facies_col, mapping, vexag=100.0, bar_frac=0.025, dark=False, n_prof=250):
    if len(wells_in_order) < 2:
        raise ValueError("Chọn ít nhất 2 giếng theo thứ tự dọc đường mặt cắt.")
    H = proj.head.set_index("Well")
    P = np.array([[H.loc[w, "X"], H.loc[w, "Y"]] for w in wells_in_order], float)
    seg = np.r_[0.0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]
    L = seg[-1] or 1.0
    t = np.linspace(0, L, n_prof)
    px, py = np.interp(t, seg, P[:, 0]), np.interp(t, seg, P[:, 1])

    fig = go.Figure()
    prof = []
    for i, s in enumerate(proj.surfaces):
        z = pl.sample_surface(s, px, py)
        prof.append(z)
    prof = np.maximum.accumulate(np.vstack(prof), axis=0) if prof else []
    for i, s in enumerate(proj.surfaces):
        z = prof[i]
        zname = proj.zone_names.get(i, "")  # lớp nằm dưới mặt i-1 và trên mặt i -> tên của mặt i (i>=1)
        fig.add_trace(go.Scatter(
            x=t, y=z, mode="lines", name=s["name"] if i == 0 else f"{s['name']}  (lớp {zname})",
            line=dict(color=SURF_COLORS[i % len(SURF_COLORS)], width=1.5), connectgaps=False,
            fill=None if i == 0 else "tonexty",
            fillcolor=ZONE_FILL[(i - 1) % len(ZONE_FILL)] if i > 0 else None,
            hovertemplate=s["name"] + "<br>%{y:.1f} m<extra></extra>"))

    shapes, ann, present = [], [], set()
    half = bar_frac * L / 2
    for w, d0 in zip(wells_in_order, seg):
        df = proj.logs[w]
        if facies_col not in df:
            continue
        g = df[["DEPT", facies_col]].dropna()
        if g.empty:
            continue
        for top, base, code in _runs(g["DEPT"].values, g[facies_col].astype(int).values):
            present.add(code)
            shapes.append(dict(type="rect", xref="x", yref="y", x0=d0 - half, x1=d0 + half, y0=top, y1=base,
                               fillcolor=mapping.get(code, ("", "#999999"))[1], line=dict(width=0), layer="above"))
        ann.append(dict(x=d0, y=g["DEPT"].min(), text=f"<b>{w}</b>", showarrow=False, yshift=14,
                        font=dict(size=11, color="#ffffff" if dark else "#222222")))
    for code in sorted(present):
        name, col = mapping.get(code, (f"Facies {code}", "#999999"))
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=f"{code} – {name}",
                                 marker=dict(size=11, color=col, symbol="square")))
    ymin = float(np.nanmin(prof)) - 3 if len(prof) else 0
    ymax = float(np.nanmax(prof)) + 3 if len(prof) else 50
    fig.update_layout(
        height=520, margin=dict(l=50, r=10, t=40, b=40), shapes=shapes, annotations=ann,
        title=f"Mặt cắt giếng: {' → '.join(wells_in_order)}  (×{vexag:g} thẳng đứng)",
        xaxis=dict(title="Khoảng cách dọc mặt cắt (m)", range=[-0.04 * L, 1.04 * L]),
        yaxis=dict(title="Độ sâu (m)", range=[ymax, ymin], scaleanchor="x", scaleratio=vexag, constrain="domain"),
        plot_bgcolor="#000000" if dark else "#ffffff", legend=dict(itemsizing="constant"))
    return _dark(fig, dark)

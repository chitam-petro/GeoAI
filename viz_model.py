"""
viz_model.py - Hiển thị mô hình facies 3D (facies3d.FaciesModel): mặt cắt 2D, cảnh 3D (fence + lát layer), bản đồ.
"""
import numpy as np
import plotly.graph_objects as go
from scipy import ndimage
from scipy.spatial import cKDTree

import viz3d


def _colors(model, mapping):
    return [mapping.get(c, ("", "#999999"))[1] for c in model.codes]


def _names(model, mapping):
    return [mapping.get(c, (f"Facies {c}", ""))[0] for c in model.codes]


def _scale(cols):
    n = len(cols)
    out = []
    for i, c in enumerate(cols):
        out += [[i / n, c], [(i + 1) / n, c]]
    return out


def line_points(xy, n):
    xy = np.asarray(xy, float)
    seg = np.r_[0.0, np.cumsum(np.hypot(*np.diff(xy, axis=0).T))]
    t = np.linspace(0, seg[-1], n)
    return t, np.interp(t, seg, xy[:, 0]), np.interp(t, seg, xy[:, 1])


def _along(model, xy, n=None):
    L = float(np.hypot(*np.diff(np.asarray(xy, float), axis=0).T).sum())
    n = n or int(np.clip(L / (model.cell * 0.6), 120, 450))
    t, px, py = line_points(xy, n)
    fx, fy = (px - model.gx[0]) / model.cell, (py - model.gy[0]) / model.cell
    nx, ny = len(model.gx), len(model.gy)
    ix, iy = np.clip(np.rint(fx), 0, nx - 1).astype(int), np.clip(np.rint(fy), 0, ny - 1).astype(int)
    Sl = np.stack([ndimage.map_coordinates(s, [fy, fx], order=1, mode="constant", cval=np.nan, prefilter=False)
                   for s in model.S])
    ok = model.col_active[iy, ix] & np.isfinite(Sl).all(0)
    Sl[:, ~ok] = np.nan
    return t, px, py, ix, iy, Sl


def _dark(fig, dark):
    if dark:
        fig.update_layout(paper_bgcolor="#000000", font=dict(color="#e6e6e6"), legend=dict(bgcolor="rgba(0,0,0,0)"))
    return fig


def fig_section_model(model, line_xy, mapping, F=None, vexag=100.0, dz=0.25, proj=None, well_tol=1500.0,
                      dark=False, title=None):
    F = model.F if F is None else F
    t, px, py, ix, iy, Sl = _along(model, line_xy)
    nz, nl, nf = model.nz, model.nl, len(model.codes)
    top, base = np.nanmin(Sl[0]), np.nanmax(Sl[-1])
    if not np.isfinite(top):
        raise ValueError("Đường mặt cắt nằm ngoài vùng có mô hình. Chọn đường đi qua vùng có giếng.")
    zg = np.arange(top - 0.5, base + 0.5, dz)
    img = np.full((len(zg), len(t)), np.nan)
    code = np.full((len(zg), len(t)), np.nan)
    codes = np.array(model.codes, float)
    for i in range(len(t)):
        s = Sl[:, i]
        if np.isnan(s).any():
            continue
        k = np.searchsorted(s, zg, side="right") - 1
        ok = (k >= 0) & (k < nz)
        kk = np.clip(k, 0, nz - 1)
        th = s[kk + 1] - s[kk]
        j = np.floor((zg - s[kk]) / np.where(th > 0, th, 1.0) * nl).astype(int).clip(0, nl - 1)
        v = F[kk * nl + j, iy[i], ix[i]]
        good = ok & (th > 0) & (v >= 0)
        img[:, i] = np.where(good, v + 0.5, np.nan)
        code[:, i] = np.where(good, codes[np.clip(v, 0, nf - 1)], np.nan)

    cols, names = _colors(model, mapping), _names(model, mapping)
    fig = go.Figure(go.Heatmap(x=t, y=zg, z=img, zmin=0, zmax=nf, colorscale=_scale(cols), showscale=False,
                               customdata=code, hovertemplate="Dist %{x:.0f} m<br>Depth %{y:.1f} m<br>Facies %{customdata:.0f}<extra></extra>",
                               zsmooth=False))
    for i, nm in enumerate(model.surf_names):
        fig.add_trace(go.Scatter(x=t, y=Sl[i], mode="lines", name=nm, line=dict(color="#222222" if not dark else "#dddddd", width=1),
                                 showlegend=False, hoverinfo="skip"))
    shapes, ann = [], []
    if proj is not None:
        pts = np.c_[px, py]
        H = proj.head.set_index("Well")
        half = 0.012 * t[-1]
        for w in model.params["wells"]:
            d, ii = cKDTree(pts).query([H.loc[w, "X"], H.loc[w, "Y"]])
            if d > well_tol or w not in proj.logs or model.params["facies_col"] not in proj.logs[w]:
                continue
            g = proj.logs[w][["DEPT", model.params["facies_col"]]].dropna()
            for tp, bs, c in viz3d._runs(g["DEPT"].values, g[model.params["facies_col"]].astype(int).values):
                shapes.append(dict(type="rect", xref="x", yref="y", x0=t[ii] - half, x1=t[ii] + half, y0=tp, y1=bs,
                                   fillcolor=mapping.get(c, ("", "#999999"))[1], line=dict(color="#000000", width=0.6),
                                   layer="above"))
            ann.append(dict(x=t[ii], y=g["DEPT"].min(), text=f"<b>{w}</b>", showarrow=False, yshift=14,
                            font=dict(size=11, color="#ffffff" if dark else "#111111")))
    for c, nm, col in zip(model.codes, names, cols):
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=f"{c} – {nm}",
                                 marker=dict(size=11, color=col, symbol="square")))
    fig.update_layout(
        height=560, margin=dict(l=50, r=10, t=40, b=40), shapes=shapes, annotations=ann,
        title=title or f"Mặt cắt mô hình facies (×{vexag:g} thẳng đứng)",
        xaxis=dict(title="Khoảng cách dọc mặt cắt (m)"),
        yaxis=dict(title="Độ sâu (m)", range=[base + 0.5, top - 0.5], scaleanchor="x", scaleratio=vexag, constrain="domain"),
        plot_bgcolor="#000000" if dark else "#ffffff", legend=dict(itemsizing="constant"))
    return _dark(fig, dark)


def _fence_mesh(model, line_xy, F, n=None):
    t, px, py, ix, iy, Sl = _along(model, line_xy, n)
    nz, nl = model.nz, model.nl
    Z, C = [], []
    for k in range(nz):
        for j in range(nl):
            top = Sl[k] + j / nl * (Sl[k + 1] - Sl[k])
            bot = Sl[k] + (j + 1) / nl * (Sl[k + 1] - Sl[k])
            c = F[k * nl + j, iy, ix].astype(float)
            c = np.where(c >= 0, c + 0.5, np.nan)
            thick = (bot - top) > 1e-3
            c = np.where(thick, c, np.nan)
            Z += [np.where(np.isnan(c), np.nan, top), np.where(np.isnan(c), np.nan, bot)]
            C += [c, c]
    Z, C = np.array(Z), np.array(C)
    return np.tile(px, (len(Z), 1)), np.tile(py, (len(Z), 1)), Z, C


def fig_model_3d(model, mapping, fences, F=None, layer=None, vexag=120.0, dark=True, proj=None, show_logs=True,
                 show_surfaces=False):
    """fences: danh sách đường (mảng Nx2 toạ độ XY). layer: (k, j) để vẽ lát bám theo layer; None = không vẽ."""
    F = model.F if F is None else F
    cols, names = _colors(model, mapping), _names(model, mapping)
    cs, nf = _scale(cols), len(cols)
    fig = go.Figure()
    xs, ys, zs = [], [], []
    light = dict(ambient=1.0, diffuse=0.0, specular=0.0, roughness=1.0, fresnel=0.0)
    for line in fences:
        X, Y, Z, C = _fence_mesh(model, line, F)
        fig.add_trace(go.Surface(x=X, y=Y, z=Z, surfacecolor=C, cmin=0, cmax=nf, colorscale=cs, showscale=False,
                                 lighting=light, hoverinfo="skip", showlegend=False))
        xs.append(X[np.isfinite(Z)]); ys.append(Y[np.isfinite(Z)]); zs.append(Z[np.isfinite(Z)])
    if layer is not None:
        k, j = layer
        L = k * model.nl + j
        z = model.layer_depth(k, j)
        c = np.where(F[L] >= 0, F[L] + 0.5, np.nan)
        z = np.where(np.isnan(c), np.nan, z)
        XX, YY = np.meshgrid(model.gx, model.gy)
        fig.add_trace(go.Surface(x=XX, y=YY, z=z, surfacecolor=c, cmin=0, cmax=nf, colorscale=cs, showscale=False,
                                 lighting=light, hoverinfo="skip", showlegend=False))
        m = np.isfinite(z)
        xs.append(XX[m]); ys.append(YY[m]); zs.append(z[m])
    if show_surfaces:
        for i, nm in enumerate(model.surf_names):
            XX, YY = np.meshgrid(model.gx, model.gy)
            fig.add_trace(go.Surface(x=XX, y=YY, z=model.S[i], showscale=False, opacity=0.18, name=nm,
                                     colorscale=[[0, viz3d.SURF_COLORS[i % 6]], [1, viz3d.SURF_COLORS[i % 6]]],
                                     hoverinfo="skip", showlegend=False))
    if show_logs and proj is not None:
        S = viz3d.facies_samples(proj, model.params["wells"], model.params["facies_col"])
        S = S.iloc[::3]
        for c, nm, col in zip(model.codes, names, cols):
            g = S[S["Facies"] == c]
            fig.add_trace(go.Scatter3d(x=g["X"], y=g["Y"], z=g["Depth"], mode="markers", name=f"{c} – {nm}",
                                       marker=dict(size=2.5, color=col, symbol="square"), text=g["Well"],
                                       hovertemplate="%{text}<br>Depth %{z:.1f} m<extra></extra>"))
        t = S.groupby("Well").agg(X=("X", "first"), Y=("Y", "first"), top=("Depth", "min")).reset_index()
        fig.add_trace(go.Scatter3d(x=t["X"], y=t["Y"], z=t["top"] - 1.0, mode="text", text=t["Well"],
                                   textfont=dict(size=9, color="#ffffff" if dark else "#222222"), hoverinfo="skip",
                                   showlegend=False))
        xs.append(S["X"].values); ys.append(S["Y"].values); zs.append(S["Depth"].values)
    X, Y, Zd = np.concatenate(xs), np.concatenate(ys), np.concatenate(zs)
    xl, yl, zl = np.ptp(X) or 1.0, np.ptp(Y) or 1.0, np.ptp(Zd) or 1.0
    ar = dict(x=1.0, y=float(np.clip(yl / xl, 0.15, 1.0)), z=float(np.clip(zl / xl * vexag, 0.04, 0.9)))
    ax = dict(backgroundcolor="#000000" if dark else "#ffffff", gridcolor="#444444" if dark else "#cccccc", showbackground=True)
    fig.update_layout(height=720, margin=dict(l=0, r=0, t=30, b=0),
                      title=f"Mô hình facies 3D bám theo địa tầng – ×{vexag:g} thẳng đứng",
                      scene=dict(aspectmode="manual", aspectratio=ar, xaxis=dict(title="X (m)", **ax),
                                 yaxis=dict(title="Y (m)", **ax), zaxis=dict(title="Độ sâu (m)", autorange="reversed", **ax),
                                 camera=dict(eye=dict(x=1.4, y=-1.7, z=0.9)), bgcolor="#000000" if dark else "#ffffff"),
                      legend=dict(itemsizing="constant"))
    return _dark(fig, dark)


def fig_layer_map(model, mapping, k, j, F=None, wells_xy=None, dark=False):
    F = model.F if F is None else F
    L = k * model.nl + j
    cols, names = _colors(model, mapping), _names(model, mapping)
    c = np.where(F[L] >= 0, F[L] + 0.5, np.nan)
    fig = go.Figure(go.Heatmap(x=model.gx, y=model.gy, z=c, zmin=0, zmax=len(cols), colorscale=_scale(cols),
                               showscale=False, hovertemplate="X %{x:.0f}<br>Y %{y:.0f}<extra></extra>"))
    if wells_xy is not None:
        fig.add_trace(go.Scatter(x=wells_xy["X"], y=wells_xy["Y"], mode="markers+text", text=wells_xy["Well"],
                                 textposition="top center", textfont=dict(size=8),
                                 marker=dict(size=6, color="white", line=dict(width=1, color="black")), showlegend=False))
    for cd, nm, col in zip(model.codes, names, cols):
        fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=f"{cd} – {nm}",
                                 marker=dict(size=10, color=col, symbol="square")))
    fig.update_layout(height=520, yaxis=dict(scaleanchor="x"), xaxis_title="X (m)", yaxis_title="Y (m)",
                      title=f"Bản đồ facies – lớp {model.zone_names[k]}, layer {j + 1}/{model.nl}",
                      plot_bgcolor="#000000" if dark else "#ffffff")
    return fig


def fig_scalar_map(model, A, title, colorscale="Viridis", zmin=None, zmax=None, wells_xy=None, label=""):
    fig = go.Figure(go.Heatmap(x=model.gx, y=model.gy, z=A, colorscale=colorscale, zmin=zmin, zmax=zmax,
                               colorbar=dict(title=label)))
    if wells_xy is not None:
        fig.add_trace(go.Scatter(x=wells_xy["X"], y=wells_xy["Y"], mode="markers",
                                 marker=dict(size=6, color="white", line=dict(width=1, color="black")), showlegend=False))
    fig.update_layout(height=460, yaxis=dict(scaleanchor="x"), xaxis_title="X (m)", yaxis_title="Y (m)", title=title)
    return fig

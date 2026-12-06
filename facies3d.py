"""
facies3d.py - Mô hình facies 3D bám theo các mặt địa tầng (nội suy giữa các giếng).

Quy trình (tương tự bước "Facies modelling" trong Petrel, bản đơn giản hoá):
  1. Lưới địa tầng: mỗi lớp (zone) chia thành `nl` layer tỉ lệ giữa hai mặt -> các cột địa tầng ở mọi giếng
     được "ghép" với nhau theo layer, kể cả khi độ dày lớp thay đổi.
  2. Upscale log facies về từng layer tại giếng (facies chiếm ưu thế trong ô).
  3. Variogram indicator gộp (P[facies khác nhau]) theo phương ngang/đứng -> khoảng tương quan a_h, a_v.
  4. Simple indicator kriging (median IK: dùng chung 1 bộ trọng số cho mọi facies) -> xác suất từng facies cho
     MỌI ô; facies khả dĩ nhất = argmax. Ô chứa giếng được gán đúng facies đã đo.
  5. (Tuỳ chọn) một thực hiện ngẫu nhiên: vẽ facies từ xác suất bằng trường ngẫu nhiên có tương quan không gian.
  6. Kiểm định bỏ từng giếng (leave-one-well-out).
Lưu ý: bước 5 là xấp xỉ (không phải SIS tuần tự đầy đủ).
"""
import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.stats import norm

import geostat_core as gc


# =====================================================================
# Lưới & bề mặt
# =====================================================================
def _surface_at(s, X, Y):
    fx = (np.asarray(X, float) - s["x0"]) / s["dx"]
    fy = (np.asarray(Y, float) - s["y0"]) / s["dy"]
    return ndimage.map_coordinates(s["Z"], [fy, fx], order=1, mode="constant", cval=np.nan, prefilter=False)


@dataclass
class FaciesModel:
    gx: np.ndarray
    gy: np.ndarray
    cell: float
    nl: int
    nz: int
    zone_names: list
    surf_names: list
    S: np.ndarray            # (nsurf, ny, nx) độ sâu mặt tại tâm cột (NaN = ngoài vùng)
    col_active: np.ndarray   # (ny, nx)
    Tmean: np.ndarray        # (nz,) độ dày trung bình lớp
    codes: list              # mã facies (theo thứ tự trục xác suất)
    P: np.ndarray            # (nz*nl, ny, nx, nf) xác suất (float32)
    F: np.ndarray            # (nz*nl, ny, nx) chỉ số facies khả dĩ nhất (-1 = ô không dùng)
    ups: pd.DataFrame        # dữ liệu giếng đã upscale
    params: dict = field(default_factory=dict)
    vario: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)

    @property
    def shape(self):
        return self.F.shape

    def layer_depth(self, k, j, which="center"):
        """Độ sâu (ny, nx) của layer j trong lớp k."""
        frac = {"top": j, "center": j + 0.5, "base": j + 1}[which] / self.nl
        return self.S[k] + frac * (self.S[k + 1] - self.S[k])


def upscale_wells(proj, wells, facies_col, nl, min_thick=0.05):
    """Facies chiếm ưu thế của từng (giếng, lớp, layer)."""
    surfs = [s["name"] for s in proj.surfaces]
    H = proj.head.set_index("Well")
    rows = []
    for w in wells:
        df = proj.logs[w]
        if facies_col not in df:
            continue
        sd = proj.well_surf.loc[w, surfs].values.astype(float)
        if np.isnan(sd).any():
            continue
        sd = np.maximum.accumulate(sd)
        d = df[["DEPT", facies_col]].dropna()
        if d.empty:
            continue
        dep, fac = d["DEPT"].values, d[facies_col].astype(int).values
        for k in range(1, len(sd)):
            top, base = sd[k - 1], sd[k]
            if base - top < min_thick:
                continue
            m = (dep >= top) & (dep < base)
            if not m.any():
                continue
            j = np.floor((dep[m] - top) / (base - top) * nl).astype(int).clip(0, nl - 1)
            t = pd.DataFrame({"j": j, "f": fac[m]})
            mode = t.groupby("j")["f"].agg(lambda s: s.value_counts().idxmax())
            for jj, f in mode.items():
                rows.append((w, H.loc[w, "X"], H.loc[w, "Y"], k, int(jj), int(f)))
    return pd.DataFrame(rows, columns=["Well", "X", "Y", "zone", "j", "facies"])


# =====================================================================
# Variogram indicator gộp
# =====================================================================
def pooled_indicator_variogram(ups, Tmean, nl, n_lags=12, max_h=30000.0):
    """γ(h) = P[facies(x) ≠ facies(x+h)] (tổng các variogram indicator), chuẩn hoá bởi sill = 1 - Σp²."""
    H, V = [], []
    for k, u in ups.groupby("zone"):
        X, Y, J, F, W = u.X.values, u.Y.values, u.j.values, u.facies.values, u.Well.values
        i, jj = np.triu_indices(len(u), 1)
        same = W[i] == W[jj]
        m = (~same) & (np.abs(J[i] - J[jj]) <= 1)
        H.append(np.c_[np.hypot(X[i][m] - X[jj][m], Y[i][m] - Y[jj][m]), (F[i][m] != F[jj][m])])
        V.append(np.c_[np.abs(J[i][same] - J[jj][same]) * Tmean[k - 1] / nl, (F[i][same] != F[jj][same])])
    H, V = np.vstack(H), np.vstack(V)
    p = ups["facies"].value_counts(normalize=True).values
    sill = float(1 - (p ** 2).sum())

    def binned(a, edges):
        b = np.searchsorted(edges, a[:, 0], side="right") - 1
        ok = (b >= 0) & (b < len(edges) - 1)
        cnt = np.bincount(b[ok], minlength=len(edges) - 1)
        sd = np.bincount(b[ok], weights=a[ok, 0], minlength=len(edges) - 1)
        sg = np.bincount(b[ok], weights=a[ok, 1], minlength=len(edges) - 1)
        k = cnt >= 10
        return sd[k] / cnt[k], sg[k] / cnt[k] / sill, cnt[k]

    eh = np.linspace(0, max_h, n_lags + 1)
    ev = np.linspace(0, float(np.nanmax(Tmean)) * 0.7, 9)
    return {"h": binned(H, eh), "v": binned(V, ev), "sill": sill, "max_h": max_h, "max_v": ev[-1]}


def estimate_ranges(vario, nn_spacing, Tmean, nl):
    """Khớp spherical; nếu range không nhận dạng được thì dùng giá trị mặc định (có ghi chú)."""
    out = {"notes": []}
    lh, gh, ch = vario["h"]
    ph = gc.fit_model("Spherical", lh, gh, ch, vario["max_h"]) if len(lh) >= 4 else None
    lv, gv, cv = vario["v"]
    pv = gc.fit_model("Spherical", lv, gv, cv, vario["max_v"]) if len(lv) >= 4 else None
    dflt_h = float(np.clip(1.5 * nn_spacing, 3000.0, 15000.0))
    dflt_v = float(2.0 * np.nanmean(Tmean) / nl)
    if ph is not None and lh[0] < ph[2] <= 1.5 * lh[-1]:
        out["a_h"], out["nug_h"] = float(ph[2]), float(ph[0] / max(ph[0] + ph[1], 1e-9))
    else:
        out["a_h"], out["nug_h"] = dflt_h, 0.2
        out["notes"].append(f"range ngang không nhận dạng được từ dữ liệu → dùng mặc định {dflt_h:,.0f} m")
    if pv is not None and lv[0] < pv[2] <= 1.5 * lv[-1]:
        out["a_v"], out["nug_v"] = float(pv[2]), float(pv[0] / max(pv[0] + pv[1], 1e-9))
    else:
        out["a_v"], out["nug_v"] = dflt_v, 0.2
        out["notes"].append(f"range đứng không nhận dạng được → dùng mặc định {dflt_v:.1f} m")
    out["fit_h"], out["fit_v"] = ph, pv
    return out


# =====================================================================
# Simple indicator kriging theo lô (batched)
# =====================================================================
def _cov(D, a, nug):
    r = np.minimum(D / a, 1.0)
    return (1.0 - nug) * (1.0 - 1.5 * r + 0.5 * r ** 3) * (D < a)


def sk_probs(pts, I, prior, targets, a, nug, K=24, chunk=2500):
    """Xác suất facies tại `targets` từ dữ liệu `pts` (n,3) với ma trận chỉ thị I (n,nf)."""
    n, nf = I.shape
    Kq = min(K, n)
    tree = cKDTree(pts)
    ptsx = np.vstack([pts, np.full((1, 3), 1e9)])
    Ix = np.vstack([I, np.zeros((1, nf))])
    out = np.empty((len(targets), nf), np.float32)
    eye = np.eye(Kq)
    for s in range(0, len(targets), chunk):
        t = targets[s:s + chunk]
        d, idx = tree.query(t, k=Kq, distance_upper_bound=a)
        if Kq == 1:
            d, idx = d[:, None], idx[:, None]
        valid = np.isfinite(d)
        Pn = ptsx[idx]
        diff = Pn[:, :, None, :] - Pn[:, None, :, :]
        C = _cov(np.sqrt((diff ** 2).sum(-1)), a, nug)
        C = np.where(valid[:, :, None] & valid[:, None, :], C, 0.0)
        C[:, np.arange(Kq), np.arange(Kq)] = 1.0
        r = np.where(valid, _cov(np.where(valid, d, a), a, nug), 0.0)
        w = np.linalg.solve(C + 1e-8 * eye, r[..., None])[..., 0]
        p = prior + np.einsum("ck,ckf->cf", w, Ix[idx] - prior)
        p = np.clip(p, 0.0, None)
        sm = p.sum(1, keepdims=True)
        p = np.where(sm > 1e-12, p / np.where(sm > 1e-12, sm, 1.0), prior)
        out[s:s + chunk] = p
    return out


def _prior_and_I(u, codes):
    cidx = {c: i for i, c in enumerate(codes)}
    fi = u["facies"].map(cidx).values
    I = np.zeros((len(u), len(codes)))
    I[np.arange(len(u)), fi] = 1.0
    prior = I.mean(0) if len(u) else np.full(len(codes), 1.0 / len(codes))
    return I, prior


def _pts(u, nl, Tm, ratio):
    return np.c_[u["X"].values, u["Y"].values, (u["j"].values + 0.5) / nl * Tm * ratio]


# =====================================================================
# Xây mô hình
# =====================================================================
def build_model(proj, wells, facies_col, cell=500.0, nl=10, max_dist=9000.0, pad=2000.0, K=24,
                a_h=None, a_v=None, nugget=None, min_thick=0.05, validate=True, progress=None):
    t0 = time.time()
    surfs = proj.surfaces
    ns, nz = len(surfs), len(surfs) - 1
    H = proj.head.set_index("Well").loc[list(wells)]
    wxy = H[["X", "Y"]].values

    xmin = max(wxy[:, 0].min() - pad, min(s["x0"] for s in surfs))
    xmax = min(wxy[:, 0].max() + pad, max(s["x0"] + s["ncol"] * s["dx"] for s in surfs))
    ymin = max(wxy[:, 1].min() - pad, min(s["y0"] for s in surfs))
    ymax = min(wxy[:, 1].max() + pad, max(s["y0"] + s["nrow"] * s["dy"] for s in surfs))
    gx = np.arange(xmin + cell / 2, xmax, cell)
    gy = np.arange(ymin + cell / 2, ymax, cell)
    XX, YY = np.meshgrid(gx, gy)
    S = np.stack([_surface_at(s, XX.ravel(), YY.ravel()).reshape(XX.shape) for s in surfs]).astype(np.float64)
    valid = np.isfinite(S).all(axis=0)
    Sf = np.where(valid[None], S, 0.0)
    Sf = np.maximum.accumulate(Sf, axis=0)
    S = np.where(valid[None], Sf, np.nan)
    dist, _ = cKDTree(wxy).query(np.c_[XX.ravel(), YY.ravel()])
    col_active = valid & (dist.reshape(XX.shape) <= max_dist)
    T = np.diff(S, axis=0)
    cell_ok = col_active[None] & (T >= min_thick)
    Tmean = np.array([np.nanmean(T[k][col_active]) if col_active.any() else np.nan for k in range(nz)])
    if not col_active.any():
        raise ValueError("Không có cột nào nằm trong vùng phủ bản đồ và gần giếng. Tăng 'khoảng cách tối đa tới giếng'.")

    ups = upscale_wells(proj, wells, facies_col, nl, min_thick)
    if ups.empty:
        raise ValueError("Không có dữ liệu facies hợp lệ để upscale.")
    codes = sorted(ups["facies"].unique().tolist())
    nf = len(codes)

    # variogram + range
    nn = cKDTree(wxy).query(wxy, k=2)[0][:, 1] if len(wxy) > 1 else np.array([5000.0])
    vario = pooled_indicator_variogram(ups, np.nan_to_num(Tmean, nan=np.nanmean(Tmean)), nl)
    est = estimate_ranges(vario, float(np.median(nn)), Tmean, nl)
    ah = float(a_h) if a_h else est["a_h"]
    av = float(a_v) if a_v else est["a_v"]
    nug = float(np.clip(nugget if nugget is not None else (est["nug_h"] + est["nug_v"]) / 2, 0.0, 0.7))
    ratio = ah / av

    P = np.zeros((nz * nl, len(gy), len(gx), nf), np.float32)
    Fm = np.full((nz * nl, len(gy), len(gx)), -1, np.int16)
    for k in range(nz):
        u = ups[ups["zone"] == k + 1]
        iy, ix = np.nonzero(cell_ok[k])
        if len(iy) == 0:
            continue
        if len(u) == 0:
            prior = np.bincount(ups["facies"].map({c: i for i, c in enumerate(codes)}), minlength=nf) / len(ups)
            for j in range(nl):
                P[k * nl + j, iy, ix] = prior
            continue
        I, prior = _prior_and_I(u, codes)
        pts = _pts(u, nl, Tmean[k], ratio)
        for j in range(nl):
            tg = np.c_[gx[ix], gy[iy], np.full(len(ix), (j + 0.5) / nl * Tmean[k] * ratio)]
            P[k * nl + j, iy, ix] = sk_probs(pts, I, prior, tg, ah, nug, K)
            if progress:
                progress((k * nl + j + 1) / (nz * nl))

    # gán đúng facies đo được tại ô chứa giếng
    cidx = {c: i for i, c in enumerate(codes)}
    for _, r in ups.iterrows():
        ixw, iyw = int(round((r.X - gx[0]) / cell)), int(round((r.Y - gy[0]) / cell))
        zi = (int(r.zone) - 1) * nl + int(r.j)
        if 0 <= ixw < len(gx) and 0 <= iyw < len(gy) and cell_ok[int(r.zone) - 1, iyw, ixw]:
            P[zi, iyw, ixw] = 0.0
            P[zi, iyw, ixw, cidx[int(r.facies)]] = 1.0
    act = np.repeat(cell_ok, nl, axis=0)
    Fm[act] = P.argmax(-1)[act]
    names = [proj.zone_names.get(k, str(k)) for k in range(1, nz + 1)]
    model = FaciesModel(gx, gy, cell, nl, nz, names, [s["name"] for s in surfs], S, col_active, Tmean, codes, P, Fm,
                        ups, params=dict(a_h=ah, a_v=av, nugget=nug, K=K, cell=cell, nl=nl, max_dist=max_dist,
                                         wells=list(wells), facies_col=facies_col, est=est),
                        vario=vario)
    model.metrics["n_cells"] = int(act.sum())
    model.metrics["n_columns"] = int(col_active.sum())
    if validate:
        model.metrics.update(leave_one_well_out(model))
    model.metrics["seconds"] = time.time() - t0
    return model


# =====================================================================
# Kiểm định bỏ từng giếng
# =====================================================================
def leave_one_well_out(model):
    ups, codes, nl = model.ups, model.codes, model.nl
    cidx = {c: i for i, c in enumerate(codes)}
    ratio = model.params["a_h"] / model.params["a_v"]
    hit_m, hit_p, ll, n, rows = 0, 0, 0.0, 0, []
    for w in ups["Well"].unique():
        te = ups[ups["Well"] == w]
        for k in te["zone"].unique():
            tr = ups[(ups["Well"] != w) & (ups["zone"] == k)]
            t = te[te["zone"] == k]
            if len(tr) < 5:
                continue
            I, prior = _prior_and_I(tr, codes)
            p = sk_probs(_pts(tr, model.nl, model.Tmean[k - 1], ratio), I, prior,
                         _pts(t, model.nl, model.Tmean[k - 1], ratio), model.params["a_h"], model.params["nugget"],
                         model.params["K"])
            y = t["facies"].map(cidx).values
            hit_m += int((p.argmax(1) == y).sum())
            hit_p += int((prior.argmax() == y).sum())
            ll += float(-np.log(np.clip(p[np.arange(len(y)), y], 1e-3, 1)).sum())
            n += len(y)
    if n == 0:
        return {}
    pri = ups["facies"].value_counts(normalize=True)
    ll_prior = float(-ups["facies"].map(pri).clip(lower=1e-3).apply(np.log).mean())
    return {"loo_n": n, "loo_acc_model": hit_m / n, "loo_acc_prior": hit_p / n, "loo_logloss": ll / n,
            "loo_logloss_prior": ll_prior}


# =====================================================================
# Một thực hiện ngẫu nhiên có điều kiện (xấp xỉ)
# =====================================================================
def realize(model, seed=0):
    rng = np.random.default_rng(seed)
    nzt, ny, nx = model.F.shape
    nl, ah, av, cell = model.nl, model.params["a_h"], model.params["a_v"], model.cell
    U = np.empty((nzt, ny, nx))
    for k in range(model.nz):
        W = rng.standard_normal((nl, ny, nx))
        dz = max(model.Tmean[k] / nl, 1e-3)
        sg = (max(av / (3.46 * dz), 0.3), max(ah / (3.46 * cell), 0.3), max(ah / (3.46 * cell), 0.3))
        G = ndimage.gaussian_filter(W, sigma=sg, mode="nearest")
        U[k * nl:(k + 1) * nl] = (G - G.mean()) / (G.std() + 1e-12)
    u = norm.cdf(U)
    cum = np.cumsum(model.P, axis=-1)
    idx = (u[..., None] > cum).sum(-1).clip(0, len(model.codes) - 1)
    return np.where(model.F >= 0, idx, -1).astype(np.int16)


# =====================================================================
# Tiện ích sản phẩm
# =====================================================================
def ntg_map(model, sand_codes, zone=None):
    """NTG kỳ vọng (ny, nx) = Σ P(cát)·độ dày layer / độ dày; zone=None: toàn cột."""
    sidx = [i for i, c in enumerate(model.codes) if c in set(sand_codes)]
    if not sidx:
        return np.full(model.F.shape[1:], np.nan)
    num = np.zeros(model.F.shape[1:])
    den = np.zeros(model.F.shape[1:])
    for k in range(model.nz):
        if zone is not None and k != zone:
            continue
        T = (model.S[k + 1] - model.S[k]) / model.nl
        for j in range(model.nl):
            f = model.F[k * model.nl + j] >= 0
            ps = model.P[k * model.nl + j][..., sidx].sum(-1)
            num += np.where(f, ps * T, 0.0)
            den += np.where(f, T, 0.0)
    return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def model_to_dataframe(model, field="F", realization=None):
    """Bảng ô (X, Y, Z, Zone, Layer, Facies, Pmax) để xuất sang phần mềm khác."""
    F = model.F if realization is None else realization
    nzt, ny, nx = F.shape
    rows = []
    for L in range(nzt):
        k, j = divmod(L, model.nl)
        ii = np.nonzero(F[L] >= 0)
        if len(ii[0]) == 0:
            continue
        z = model.layer_depth(k, j)[ii]
        rows.append(pd.DataFrame({
            "X": model.gx[ii[1]], "Y": model.gy[ii[0]], "Z": z, "Zone": model.zone_names[k], "Layer": j + 1,
            "Facies": np.array(model.codes)[F[L][ii]], "Pmax": model.P[L][ii].max(-1)}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()

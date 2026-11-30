"""
geostat_core.py - Lõi địa thống kê dầu khí (không phụ thuộc giao diện)
Tính năng:
  - Đọc dữ liệu (.csv/.txt/.dat/GSLIB), làm sạch, dữ liệu demo 3D + Địa chấn
  - Cell Declustering (đa dịch gốc, tối ưu kích thước ô)
  - Thống kê mô tả, kiểm định chuẩn, biến đổi (Log/Sqrt/Box-Cox/Normal Score)
  - Variogram đẳng hướng, dị hướng 2D (Azimuth/Tolerance/Bandwidth), và 3D (Ngang/Đứng)
  - Khớp mô hình WLS + Cross-Validation nhanh (Dubrule LOO)
  - Ordinary Kriging (hỗ trợ dị hướng), KED (External Drift) & Collocated Co-Kriging (MM1)
  - Sequential Gaussian Simulation (SGS) & tính trữ lượng STOIIP (P90 / P50 / P10)
"""
import io
import numpy as np
import pandas as pd
from scipy import stats
from scipy.linalg import solve
from scipy.optimize import curve_fit
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist, pdist


# =====================================================================
# 1. ĐỌC DỮ LIỆU & DỮ LIỆU DEMO DẦU KHÍ (3D + CLUSTERED + SEISMIC)
# =====================================================================
def _parse_gslib(text):
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if len(lines) < 4:
        return None
    parts = lines[1].split()
    if len(parts) != 1 or not parts[0].isdigit():
        return None
    nvar = int(parts[0])
    if nvar < 2 or len(lines) < 2 + nvar + 1:
        return None
    names = lines[2:2 + nvar]
    try:
        arr = np.array([l.split() for l in lines[2 + nvar:]], dtype=float)
    except ValueError:
        return None
    if arr.ndim != 2 or arr.shape[1] != nvar:
        return None
    return pd.DataFrame(arr, columns=[n.strip() for n in names])


def _read_text(text, header):
    df = pd.read_csv(io.StringIO(text), sep=None, engine="python", header=header)
    if df.shape[1] == 1:
        df = pd.read_csv(io.StringIO(text), sep=r"\s+", engine="python", header=header)
    return df


def _is_number(s):
    try:
        float(str(s))
        return True
    except ValueError:
        return False


def read_table(raw: bytes) -> pd.DataFrame:
    text = raw.decode("utf-8-sig", errors="ignore")
    df = _parse_gslib(text)
    if df is None:
        df = _read_text(text, header=0)
        if all(_is_number(c) for c in df.columns):
            df = _read_text(text, header=None)
            df.columns = [f"Col{i + 1}" for i in range(df.shape[1])]
    df.columns = [str(c).strip() for c in df.columns]
    # Xử lý trùng tên cột nếu có
    seen, new_cols = {}, []
    for c in df.columns:
        if c in seen:
            seen[c] += 1
            new_cols.append(f"{c}_{seen[c]}")
        else:
            seen[c] = 0
            new_cols.append(c)
    df.columns = new_cols

    keep = {}
    for c in df.columns:
        s = pd.to_numeric(df[c], errors="coerce")
        if s.notna().mean() >= 0.8:
            keep[c] = s
    return pd.DataFrame(keep)


def detect_columns(df):
    cols = list(df.columns)
    low = {c: c.lower().replace("_", "").replace(" ", "") for c in cols}
    xk = ["x", "easting", "east", "xcoord", "lon", "long", "longitude", "xutm", "e"]
    yk = ["y", "northing", "north", "ycoord", "lat", "latitude", "yutm", "n"]
    zk = ["z", "depth", "tvd", "tvdss", "md", "elev", "elevation"]
    sk = ["seismic", "ai", "acoustic", "impedance", "seis", "drift", "secondary"]
    vk = ["poro", "phi", "por", "perm", "k", "ntg", "value", "sw", "vsh", "top"]

    x = next((c for c in cols if low[c] in xk), None)
    y = next((c for c in cols if low[c] in yk and c != x), None)
    if x is None or y is None:
        if len(cols) >= 2:
            x, y = cols[0], cols[1]
    rest = [c for c in cols if c not in (x, y)]
    zcol = next((c for c in rest if low[c] in zk), None)
    scol = next((c for c in rest if any(k in low[c] for k in sk) and c != zcol), None)
    v_cand = [c for c in rest if c not in (zcol, scol)]
    v = next((c for c in v_cand if any(k in low[c] for k in vk)),
             v_cand[0] if v_cand else (rest[0] if rest else None))
    return x, y, v, zcol, scol


def clean_data(df, xcol, ycol, vcol, null_value=None, zcol=None, scol=None):
    """Làm sạch NaN/null, giữ thêm cột Z (3D) và S (địa chấn) nếu có."""
    pick = [xcol, ycol, vcol]
    ren = [xcol, ycol, vcol]
    extra_names = []
    if zcol and zcol in df.columns and zcol not in pick:
        pick.append(zcol)
        extra_names.append("Z")
    if scol and scol in df.columns and scol not in pick:
        pick.append(scol)
        extra_names.append("S")

    d = df[pick].copy()
    d.columns = ["X", "Y", "V"] + extra_names
    n_raw = len(d)
    if null_value is not None:
        d = d[~np.isclose(d["V"], null_value)]
        if "S" in d.columns:
            d = d[~np.isclose(d["S"], null_value)]
    d = d.replace([np.inf, -np.inf], np.nan).dropna()
    n_valid = len(d)

    # Nếu không dùng 3D thì gộp trùng (X, Y); nếu có Z thì gộp trùng (X, Y, Z)
    grp = ["X", "Y", "Z"] if "Z" in d.columns else ["X", "Y"]
    d_3d = d.groupby(grp, as_index=False).mean()
    # Bảng 2D (trung bình theo giếng tại mỗi X, Y) cho bản đồ 2D
    d_2d = d.groupby(["X", "Y"], as_index=False).mean()

    info = {
        "n_raw": n_raw,
        "n_removed": n_raw - n_valid,
        "n_dup_merged": n_valid - len(d_2d),
        "n": len(d_2d),
        "n_3d": len(d_3d),
    }
    return d_2d.reset_index(drop=True), d_3d.reset_index(drop=True), info


def demo_data(n_wells=140, seed=42):
    """
    Dữ liệu dầu khí mô phỏng:
    - Kênh trầm tích dị hướng theo phương NE-SW (Azimuth = 45°), Range chính ~1800m, phụ ~700m
    - Giếng tập trung (clustered) ở vùng độ rỗng cao (sweet spot) để minh họa Declustering
    - Có cột Z (độ sâu tầng vỉa) và SEISMIC (Trở kháng âm AI nghịch biến với PORO)
    """
    rng = np.random.default_rng(seed)
    # 60% giếng phân bố đều, 40% cụm quanh vùng triển vọng (X~3200, Y~2600)
    n_u = int(n_wells * 0.6)
    n_c = n_wells - n_u
    X = np.concatenate([rng.uniform(0, 5000, n_u), np.clip(rng.normal(3200, 650, n_c), 100, 4900)])
    Y = np.concatenate([rng.uniform(0, 4000, n_u), np.clip(rng.normal(2600, 550, n_c), 100, 3900)])
    Z = rng.uniform(2500.0, 2560.0, n_wells)

    # Xoay trục theo Azimuth 45° (đông bắc - tây nam)
    th = np.deg2rad(45.0)
    u = X * np.sin(th) + Y * np.cos(th)
    v = X * np.cos(th) - Y * np.sin(th)

    # Trường Gaussian dị hướng bằng Random Fourier Features (tương quan dọc theo u mạnh hơn v)
    K = 80
    wu = rng.normal(0, 1.0 / 1600.0, K)
    wv = rng.normal(0, 1.0 / 600.0, K)
    wz = rng.normal(0, 1.0 / 18.0, K)
    ph = rng.uniform(0, 2 * np.pi, K)

    # Xu hướng vùng triển vọng + cấu trúc không gian
    sweet = 0.8 * np.exp(-(((X - 3200) / 1400) ** 2 + ((Y - 2600) / 1100) ** 2))
    field = np.sqrt(2 / K) * np.cos(np.outer(u, wu) + np.outer(v, wv) + np.outer(Z, wz) + ph).sum(1)
    poro = np.clip(0.15 + 0.045 * sweet + 0.032 * field + rng.normal(0, 0.006, n_wells), 0.03, 0.34)
    perm = np.exp(2.8 + 1.7 * (poro - 0.17) / 0.035 + rng.normal(0, 0.25, n_wells))
    # Acoustic Impedance (g/cc * m/s): nghịch biến với độ rỗng (r ≈ -0.82)
    seismic_ai = 9500.0 - 14000.0 * poro + rng.normal(0, 260.0, n_wells)

    return pd.DataFrame({
        "X": X.round(1),
        "Y": Y.round(1),
        "Z": Z.round(2),
        "PORO": poro.round(4),
        "PERM": perm.round(2),
        "SEISMIC_AI": seismic_ai.round(1),
    })


# =====================================================================
# 2. CELL DECLUSTERING (HIỆU CHỈNH LỆCH MẪU CỤM GIẾNG)
# =====================================================================
def cell_declustering(xy, z, n_sizes=25, n_offsets=5, mode="min"):
    """
    Cell Declustering (Deutsch, 1989):
      - Thử nhiều kích thước ô vuông L từ ~1/20 đến ~1/2 kích thước vùng
      - Dịch chuyển gốc lưới n_offsets lần để tránh nhạy cảm vị trí biên
      - mode='min': giếng tập trung ở vùng giá trị CAO -> chọn L làm trung bình nhỏ nhất
      - mode='max': giếng tập trung ở vùng giá trị THẤP -> chọn L làm trung bình lớn nhất
    """
    xy = np.asarray(xy, float)
    z = np.asarray(z, float)
    n = len(z)
    span = max(np.ptp(xy[:, 0]), np.ptp(xy[:, 1]))
    l_min = max(span / 40.0, 1e-6)
    l_max = span * 0.6
    sizes = np.linspace(l_min, l_max, n_sizes)

    xmin, ymin = xy.min(0)
    means = np.empty(n_sizes)
    all_weights = []

    for idx, L in enumerate(sizes):
        w_acc = np.zeros(n)
        for o in range(n_offsets):
            shift = (o / n_offsets) * L
            ix = np.floor((xy[:, 0] - (xmin - shift)) / L).astype(int)
            iy = np.floor((xy[:, 1] - (ymin - shift)) / L).astype(int)
            # Mã hóa cặp (ix, iy) thành số nguyên duy nhất
            keys = ix * 1_000_003 + iy
            _, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
            n_cells = len(counts)
            w_acc += 1.0 / (n_cells * counts[inv])
        w = w_acc / n_offsets
        w = w / w.sum()
        means[idx] = float(np.sum(w * z))
        all_weights.append(w)

    best_idx = int(np.argmin(means)) if mode == "min" else int(np.argmax(means))
    w_opt = all_weights[best_idx]
    d_mean = float(np.sum(w_opt * z))
    d_var = float(np.sum(w_opt * (z - d_mean) ** 2))

    return {
        "cell_sizes": sizes,
        "means": means,
        "opt_size": float(sizes[best_idx]),
        "weights": w_opt,
        "naive_mean": float(z.mean()),
        "naive_std": float(z.std(ddof=1)),
        "declust_mean": d_mean,
        "declust_std": float(np.sqrt(max(d_var, 0.0))),
    }


# =====================================================================
# 3. THỐNG KÊ MÔ TẢ + KIỂM TRA PHÂN PHỐI CHUẨN + BIẾN ĐỔI
# =====================================================================
def describe(z, weights=None):
    z = np.asarray(z, float)
    out = {
        "N": len(z),
        "Mean": float(z.mean()),
        "Std": float(z.std(ddof=1)),
        "CV": float(z.std(ddof=1) / z.mean()) if z.mean() else np.nan,
        "Min": float(z.min()),
        "Q1": float(np.percentile(z, 25)),
        "Median": float(np.median(z)),
        "Q3": float(np.percentile(z, 75)),
        "Max": float(z.max()),
        "Skewness": float(stats.skew(z)),
        "Kurtosis(excess)": float(stats.kurtosis(z)),
    }
    if weights is not None:
        w = np.asarray(weights, float)
        w = w / w.sum()
        wm = float(np.sum(w * z))
        ws = float(np.sqrt(max(np.sum(w * (z - wm) ** 2), 0.0)))
        out["Declustered Mean"] = wm
        out["Declustered Std"] = ws
    return out


def normality(z, alpha=0.05):
    zz = np.asarray(z, float)
    if len(zz) > 5000:
        zz = np.random.default_rng(0).choice(zz, 5000, replace=False)
    w, p = stats.shapiro(zz)
    return {"W": float(w), "p": float(p), "is_normal": bool(p > alpha), "skew": float(stats.skew(z))}


class Transformer:
    """Biến đổi về phân phối chuẩn và biến đổi ngược. Hỗ trợ trọng số declustering cho nscore."""

    def __init__(self, name, z, weights=None):
        z = np.asarray(z, float)
        self.name, self.shift, self.lam = name, 0.0, None
        if name in ("log", "sqrt", "boxcox") and z.min() <= 0:
            rng = (z.max() - z.min()) or 1.0
            self.shift = -z.min() + 1e-3 * rng
        if name == "none":
            self.y = z.copy()
        elif name == "log":
            self.y = np.log(z + self.shift)
        elif name == "sqrt":
            self.y = np.sqrt(z + self.shift)
        elif name == "boxcox":
            self.y, self.lam = stats.boxcox(z + self.shift)
        elif name == "nscore":
            order = np.argsort(z, kind="mergesort")
            z_sorted = z[order]
            if weights is not None:
                w = np.asarray(weights, float)[order]
                w = w / w.sum()
                cdf = np.cumsum(w) - 0.5 * w
            else:
                cdf = (np.arange(len(z)) + 0.5) / len(z)
            cdf = np.clip(cdf, 1e-6, 1.0 - 1e-6)
            y_sorted = stats.norm.ppf(cdf)
            self.y = np.empty_like(z)
            self.y[order] = y_sorted
            self.zs, self.ys = z_sorted, y_sorted
        else:
            raise ValueError(name)

    def inverse(self, y, krig_var=None):
        y = np.asarray(y, float)
        if self.name == "none":
            return y
        if self.name == "log":
            if krig_var is not None:
                return np.exp(y + 0.5 * np.maximum(krig_var, 0.0)) - self.shift
            return np.exp(y) - self.shift
        if self.name == "sqrt":
            return np.maximum(y, 0.0) ** 2 - self.shift
        if self.name == "boxcox":
            if abs(self.lam) < 1e-9:
                return np.exp(y) - self.shift
            return np.maximum(self.lam * y + 1.0, 1e-12) ** (1.0 / self.lam) - self.shift
        return np.interp(y, self.ys, self.zs)


def auto_transform(z, weights=None):
    z = np.asarray(z, float)
    rows = {}
    for name in ["none", "log", "sqrt", "boxcox", "nscore"]:
        try:
            nm = normality(Transformer(name, z, weights if name == "nscore" else None).y)
            rows[name] = nm
        except Exception:
            continue
    tab = pd.DataFrame([
        {"Biến đổi": k, "W": v["W"], "p-value": v["p"], "Skew": v["skew"]}
        for k, v in rows.items()
    ])
    n0 = rows["none"]
    if n0["p"] > 0.05 or (n0["W"] > 0.95 and abs(n0["skew"]) < 0.5):
        return "none", tab
    cand = {k: v for k, v in rows.items() if k in ("log", "sqrt", "boxcox")}
    if cand:
        k = max(cand, key=lambda q: cand[q]["W"])
        if cand[k]["W"] >= 0.95:
            return k, tab
    return "nscore", tab


# =====================================================================
# 4. VARIOGRAM: ĐẲNG HƯỚNG, DỊ HƯỚNG 2D, VÀ 3D (NGANG / ĐỨNG)
# =====================================================================
def experimental_variogram(xy, z, n_lags, max_dist, min_pairs=5):
    d = pdist(xy)
    i, j = np.triu_indices(len(z), k=1)
    sq = (z[i] - z[j]) ** 2
    edges = np.linspace(0, max_dist, n_lags + 1)
    b = np.searchsorted(edges, d, side="right") - 1
    ok = (d < max_dist) & (b >= 0)
    cnt = np.bincount(b[ok], minlength=n_lags)
    sd = np.bincount(b[ok], weights=d[ok], minlength=n_lags)
    sg = np.bincount(b[ok], weights=sq[ok], minlength=n_lags)
    keep = cnt >= min_pairs
    return sd[keep] / cnt[keep], 0.5 * sg[keep] / cnt[keep], cnt[keep]


def directional_variogram(xy, z, azimuth_deg, tol_deg, n_lags, max_dist,
                          bandwidth=None, min_pairs=5):
    """
    Variogram dị hướng 2D theo góc phương vị (Azimuth: 0° = Bắc/+Y, 90° = Đông/+X).
    """
    xy = np.asarray(xy, float)
    z = np.asarray(z, float)
    i, j = np.triu_indices(len(z), k=1)
    dx = xy[j, 0] - xy[i, 0]
    dy = xy[j, 1] - xy[i, 1]
    d = np.hypot(dx, dy)
    # Góc phương vị [0, 180)
    ang = np.degrees(np.arctan2(dx, dy)) % 180.0
    az = azimuth_deg % 180.0
    diff = np.abs(ang - az)
    diff = np.minimum(diff, 180.0 - diff)

    mask = (d > 0) & (d < max_dist) & (diff <= tol_deg)
    if bandwidth is not None and bandwidth > 0:
        perp = d * np.sin(np.radians(diff))
        mask &= (perp <= bandwidth)

    d_f = d[mask]
    sq_f = (z[i[mask]] - z[j[mask]]) ** 2
    edges = np.linspace(0, max_dist, n_lags + 1)
    b = np.searchsorted(edges, d_f, side="right") - 1
    ok = (b >= 0) & (b < n_lags)
    cnt = np.bincount(b[ok], minlength=n_lags)
    sd = np.bincount(b[ok], weights=d_f[ok], minlength=n_lags)
    sg = np.bincount(b[ok], weights=sq_f[ok], minlength=n_lags)
    keep = cnt >= min_pairs
    return sd[keep] / cnt[keep], 0.5 * sg[keep] / cnt[keep], cnt[keep]


def variogram_3d(xyz, z, n_lags_h=12, max_dist_h=None, dz_tol=5.0,
                 n_lags_v=10, max_dist_v=None, dxy_tol=250.0, min_pairs=5):
    """
    Variogram 3D tách 2 phương:
      - Phương ngang (Horizontal): |Δz| <= dz_tol, tính theo khoảng cách ngang h_xy
      - Phương đứng (Vertical): h_xy <= dxy_tol, tính theo khoảng cách đứng |Δz|
    """
    xyz = np.asarray(xyz, float)
    z = np.asarray(z, float)
    i, j = np.triu_indices(len(z), k=1)
    h_xy = np.hypot(xyz[j, 0] - xyz[i, 0], xyz[j, 1] - xyz[i, 1])
    h_z = np.abs(xyz[j, 2] - xyz[i, 2])
    sq = (z[i] - z[j]) ** 2

    if max_dist_h is None:
        max_dist_h = float(np.hypot(np.ptp(xyz[:, 0]), np.ptp(xyz[:, 1])) / 2.0)
    if max_dist_v is None:
        max_dist_v = float(max(np.ptp(xyz[:, 2]) * 0.6, 1.0))

    def _bin(dist, mask, n_lags, max_d):
        df = dist[mask]
        sf = sq[mask]
        edges = np.linspace(0, max_d, n_lags + 1)
        b = np.searchsorted(edges, df, side="right") - 1
        ok = (b >= 0) & (b < n_lags)
        cnt = np.bincount(b[ok], minlength=n_lags)
        sd = np.bincount(b[ok], weights=df[ok], minlength=n_lags)
        sg = np.bincount(b[ok], weights=sf[ok], minlength=n_lags)
        keep = cnt >= min_pairs
        return sd[keep] / cnt[keep], 0.5 * sg[keep] / cnt[keep], cnt[keep]

    h_mask = (h_xy > 0) & (h_xy < max_dist_h) & (h_z <= dz_tol)
    v_mask = (h_z > 0) & (h_z < max_dist_v) & (h_xy <= dxy_tol)

    return {
        "horiz": _bin(h_xy, h_mask, n_lags_h, max_dist_h),
        "vert": _bin(h_z, v_mask, n_lags_v, max_dist_v),
        "max_dist_h": max_dist_h,
        "max_dist_v": max_dist_v,
    }


def transform_anisotropy_coords(xy, azimuth_deg=0.0, aniso_ratio=1.0):
    """
    Biến đổi tọa độ 2D về không gian đẳng hướng tương đương.
    aniso_ratio = range_major / range_minor >= 1.0.
    Sau khi biến đổi, dùng trực tiếp mô hình đẳng hướng với range = range_major.
    """
    if abs(aniso_ratio - 1.0) < 1e-6:
        return np.asarray(xy, float)
    xy = np.asarray(xy, float)
    th = np.radians(azimuth_deg)
    u = xy[:, 0] * np.sin(th) + xy[:, 1] * np.cos(th)
    v = xy[:, 0] * np.cos(th) - xy[:, 1] * np.sin(th)
    return np.column_stack([u, v * aniso_ratio])


# =====================================================================
# 5. MÔ HÌNH VARIOGRAM & KHỚP WLS
# =====================================================================
def _sph(h, c0, c, a):
    r = np.minimum(h / a, 1.0)
    return c0 + c * (1.5 * r - 0.5 * r ** 3)


def _exp(h, c0, c, a):
    return c0 + c * (1.0 - np.exp(-3.0 * h / a))


def _gau(h, c0, c, a):
    return c0 + c * (1.0 - np.exp(-3.0 * (h / a) ** 2))


MODELS = {"Spherical": _sph, "Exponential": _exp, "Gaussian": _gau}


def gamma_model(name, params, h):
    h = np.asarray(h, float)
    return np.where(h > 0, MODELS[name](h, *params), 0.0)


def fit_model(name, lags, gam, counts, max_dist):
    if len(lags) < 3:
        return None
    f = MODELS[name]
    gmax = float(np.max(gam))
    if gmax <= 0:
        return None
    best, best_cost = None, np.inf
    sigma = 1.0 / np.sqrt(np.maximum(counts, 1))
    for a0 in (0.2, 0.5, 0.8):
        c00 = min(gam[0] * 0.5, gmax)
        p0 = [c00, max(float(np.mean(gam[-max(2, len(gam) // 3):])) - c00, 1e-6 * gmax), a0 * max_dist]
        try:
            p, _ = curve_fit(
                f, lags, gam, p0=p0, sigma=sigma,
                bounds=([0, 1e-9 * gmax, max_dist / 1000.0], [2 * gmax, 3 * gmax, 3 * max_dist]),
                maxfev=20000,
            )
            cost = float(np.sum(((gam - f(lags, *p)) / sigma) ** 2))
            if cost < best_cost:
                best, best_cost = p, cost
        except Exception:
            continue
    return best


def fit_metrics(name, params, lags, gam, counts):
    pred = MODELS[name](lags, *params)
    rss = float(np.sum((gam - pred) ** 2))
    denom = float(np.sum((gam - gam.mean()) ** 2))
    r2 = 1.0 - rss / denom if denom > 0 else np.nan
    cressie = float(np.sum(counts * ((gam - pred) / np.maximum(pred, 1e-12)) ** 2))
    c0, c, a = params
    ratio = c0 / (c0 + c) * 100.0
    dep = "Mạnh" if ratio < 25 else ("Trung bình" if ratio <= 75 else "Yếu")
    return {
        "Nugget": float(c0), "Partial sill": float(c), "Sill": float(c0 + c), "Range": float(a),
        "Nugget/Sill (%)": float(ratio), "Phụ thuộc không gian": dep,
        "R²": float(r2), "RSS": rss, "Cressie WLS": cressie,
    }


# =====================================================================
# 6. ORDINARY KRIGING (HỖ TRỢ DỊ HƯỚNG) & CROSS-VALIDATION NHANH
# =====================================================================
def _solve(A, b):
    try:
        return solve(A, b, assume_a="gen")
    except Exception:
        return np.linalg.lstsq(A, b, rcond=None)[0]


def ordinary_kriging(xy, z, targets, model, params, neighbors=None,
                     azimuth_deg=0.0, aniso_ratio=1.0, chunk=4000):
    xy_t = transform_anisotropy_coords(xy, azimuth_deg, aniso_ratio)
    tg_t = transform_anisotropy_coords(targets, azimuth_deg, aniso_ratio)
    z = np.asarray(z, float)
    n, m = len(z), len(tg_t)
    est, var = np.empty(m), np.empty(m)
    g = lambda h: gamma_model(model, params, h)

    if neighbors is None or neighbors >= n:
        A = np.ones((n + 1, n + 1))
        A[:n, :n] = g(cdist(xy_t, xy_t))
        A[n, n] = 0.0
        for s in range(0, m, chunk):
            t = tg_t[s:s + chunk]
            gt = g(cdist(xy_t, t))
            sol = _solve(A, np.vstack([gt, np.ones(len(t))]))
            w, mu = sol[:n], sol[n]
            est[s:s + chunk] = w.T @ z
            var[s:s + chunk] = np.sum(w * gt, axis=0) + mu
    else:
        k = max(2, min(int(neighbors), n))
        _, idx = cKDTree(xy_t).query(tg_t, k=k)
        idx = idx.reshape(m, k)
        for q in range(m):
            ii = idx[q]
            P = xy_t[ii]
            A = np.ones((k + 1, k + 1))
            A[:k, :k] = g(cdist(P, P))
            A[k, k] = 0.0
            gt = g(np.linalg.norm(P - tg_t[q], axis=1))
            sol = _solve(A, np.append(gt, 1.0))
            est[q] = sol[:k] @ z[ii]
            var[q] = sol[:k] @ gt + sol[k]
    return est, np.maximum(var, 0.0)


def cross_validation(xy, z, model, params, neighbors=None, azimuth_deg=0.0, aniso_ratio=1.0):
    """Leave-one-out CV: dùng công thức Dubrule (1983) cho Global OK (nhanh hơn >30x)."""
    xy_t = transform_anisotropy_coords(xy, azimuth_deg, aniso_ratio)
    z = np.asarray(z, float)
    n = len(z)
    g = lambda h: gamma_model(model, params, h)

    used_fast = False
    if neighbors is None or neighbors >= n:
        A = np.ones((n + 1, n + 1))
        A[:n, :n] = g(cdist(xy_t, xy_t))
        A[n, n] = 0.0
        try:
            B = np.linalg.inv(A)
            z_ext = np.append(z, 0.0)
            Bz = B @ z_ext
            diag = B[:n, :n].diagonal()
            if np.all(diag < -1e-12):
                pred = z - Bz[:n] / diag
                var = -1.0 / diag
                used_fast = True
        except np.linalg.LinAlgError:
            used_fast = False

    if not used_fast:
        k = max(2, min(int(neighbors) if neighbors else n - 1, n - 1))
        _, idx_all = cKDTree(xy_t).query(xy_t, k=k + 1)
        pred, var = np.empty(n), np.empty(n)
        for i in range(n):
            ii = idx_all[i]
            ii = ii[ii != i][:k]
            P = xy_t[ii]
            A = np.ones((k + 1, k + 1))
            A[:k, :k] = g(cdist(P, P))
            A[k, k] = 0.0
            gt = g(np.linalg.norm(P - xy_t[i], axis=1))
            sol = _solve(A, np.append(gt, 1.0))
            pred[i] = sol[:k] @ z[ii]
            var[i] = max(float(sol[:k] @ gt + sol[k]), 0.0)

    err = pred - z
    std_err = err / np.sqrt(np.maximum(var, 1e-12))
    r = np.corrcoef(pred, z)[0, 1] if np.std(pred) > 0 and np.std(z) > 0 else 0.0
    metrics = {
        "CV ME": float(err.mean()),
        "CV RMSE": float(np.sqrt((err ** 2).mean())),
        "CV MAE": float(np.abs(err).mean()),
        "MSDR": float((std_err ** 2).mean()),
        "CV R²": float(r ** 2),
    }
    return pred, np.maximum(var, 0.0), metrics


# =====================================================================
# 7. KRIGING WITH EXTERNAL DRIFT (KED) & COLLOCATED CO-KRIGING (MM1)
# =====================================================================
def kriging_external_drift(xy, z, s_obs, targets, s_targets, model, params,
                           neighbors=None, azimuth_deg=0.0, aniso_ratio=1.0):
    """
    Kriging with External Drift (KED): kết hợp dữ liệu giếng (z) với thuộc tính địa chấn (s).
    Chuẩn hóa s nội bộ để đảm bảo ổn định số học.
    """
    xy_t = transform_anisotropy_coords(xy, azimuth_deg, aniso_ratio)
    tg_t = transform_anisotropy_coords(targets, azimuth_deg, aniso_ratio)
    z = np.asarray(z, float)
    s_obs = np.asarray(s_obs, float)
    s_targets = np.asarray(s_targets, float)

    sm, ss = float(s_obs.mean()), float(s_obs.std(ddof=1)) or 1.0
    sn_obs = (s_obs - sm) / ss
    sn_tg = (s_targets - sm) / ss

    n, m = len(z), len(tg_t)
    est, var = np.empty(m), np.empty(m)
    g = lambda h: gamma_model(model, params, h)

    if neighbors is None or neighbors >= n:
        A = np.zeros((n + 2, n + 2))
        A[:n, :n] = g(cdist(xy_t, xy_t))
        A[:n, n] = 1.0
        A[n, :n] = 1.0
        A[:n, n + 1] = sn_obs
        A[n + 1, :n] = sn_obs
        for q in range(0, m, 2000):
            t = tg_t[q:q + 2000]
            st = sn_tg[q:q + 2000]
            gt = g(cdist(xy_t, t))
            rhs = np.vstack([gt, np.ones(len(t)), st])
            sol = _solve(A, rhs)
            w, mu0, mu1 = sol[:n], sol[n], sol[n + 1]
            est[q:q + 2000] = w.T @ z
            var[q:q + 2000] = np.sum(w * gt, axis=0) + mu0 + mu1 * st
    else:
        k = max(4, min(int(neighbors), n))
        _, idx = cKDTree(xy_t).query(tg_t, k=k)
        idx = idx.reshape(m, k)
        for q in range(m):
            ii = idx[q]
            P = xy_t[ii]
            A = np.zeros((k + 2, k + 2))
            A[:k, :k] = g(cdist(P, P))
            A[:k, k] = 1.0
            A[k, :k] = 1.0
            A[:k, k + 1] = sn_obs[ii]
            A[k + 1, :k] = sn_obs[ii]
            gt = g(np.linalg.norm(P - tg_t[q], axis=1))
            rhs = np.concatenate([gt, [1.0, sn_tg[q]]])
            sol = _solve(A, rhs)
            est[q] = sol[:k] @ z[ii]
            var[q] = sol[:k] @ gt + sol[k] + sol[k + 1] * sn_tg[q]
    return est, np.maximum(var, 0.0)


def collocated_cokriging(xy, z, s_obs, targets, s_targets, model, params,
                         neighbors=20, azimuth_deg=0.0, aniso_ratio=1.0):
    """
    Simple Collocated Co-Kriging (Markov Model 1 - GSLIB):
    Dùng hệ số tương quan Pearson ρ giữa biến giếng và biến phụ (địa chấn).
    Ma trận luôn xác định dương với |ρ| < 1.
    """
    xy_t = transform_anisotropy_coords(xy, azimuth_deg, aniso_ratio)
    tg_t = transform_anisotropy_coords(targets, azimuth_deg, aniso_ratio)
    z = np.asarray(z, float)
    s_obs = np.asarray(s_obs, float)
    s_targets = np.asarray(s_targets, float)

    mz, sz = float(z.mean()), float(z.std(ddof=1)) or 1.0
    ms, ss = float(s_obs.mean()), float(s_obs.std(ddof=1)) or 1.0
    u_obs = (z - mz) / sz
    v_obs = (s_obs - ms) / ss
    v_tg = (s_targets - ms) / ss
    rho = float(np.clip(np.corrcoef(u_obs, v_obs)[0, 1], -0.99, 0.99))

    sill = float(params[0] + params[1])
    cov = lambda h: np.maximum(1.0 - gamma_model(model, params, h) / sill, 0.0)

    n, m = len(z), len(tg_t)
    k = n if (neighbors is None or neighbors >= n) else max(2, min(int(neighbors), n))
    est, var = np.empty(m), np.empty(m)

    _, idx = cKDTree(xy_t).query(tg_t, k=k)
    idx = idx.reshape(m, k)
    for q in range(m):
        ii = idx[q]
        P = xy_t[ii]
        C_uu = cov(cdist(P, P))
        np.fill_diagonal(C_uu, 1.0)
        c_u0 = cov(np.linalg.norm(P - tg_t[q], axis=1))

        A = np.zeros((k + 1, k + 1))
        A[:k, :k] = C_uu
        A[:k, k] = rho * c_u0
        A[k, :k] = rho * c_u0
        A[k, k] = 1.0
        rhs = np.append(c_u0, rho)

        w = _solve(A, rhs)
        u_hat = w[:k] @ u_obs[ii] + w[k] * v_tg[q]
        v_hat = max(1.0 - float(w[:k] @ c_u0 + w[k] * rho), 0.0)
        est[q] = mz + sz * u_hat
        var[q] = (sz ** 2) * v_hat

    return est, var, rho


# =====================================================================
# 8. SEQUENTIAL GAUSSIAN SIMULATION (SGS) & TRỮ LƯỢNG P10 / P50 / P90
# =====================================================================
def sequential_gaussian_simulation(xy, z_raw, targets, model, params_nscore,
                                   n_realizations=30, max_neighbors=12,
                                   azimuth_deg=0.0, aniso_ratio=1.0,
                                   weights=None, seed=42, progress_cb=None):
    """
    Sequential Gaussian Simulation (SGS) trong không gian Normal Score:
      - Simple Kriging (mean = 0, sill chuẩn hóa = 1)
      - Mỗi realization sinh theo đường đi ngẫu nhiên trên lưới mục tiêu
      - Biến đổi ngược về đơn vị gốc -> tính E-type, Std, P90/P50/P10
    """
    tr = Transformer("nscore", z_raw, weights=weights)
    y_obs = tr.y
    xy_t = transform_anisotropy_coords(xy, azimuth_deg, aniso_ratio)
    tg_t = transform_anisotropy_coords(targets, azimuth_deg, aniso_ratio)

    n_obs = len(y_obs)
    m = len(tg_t)
    sill = float(params_nscore[0] + params_nscore[1])
    cov = lambda h: np.maximum(1.0 - gamma_model(model, params_nscore, h) / sill, 0.0)

    rng = np.random.default_rng(seed)
    reals_raw = np.empty((n_realizations, m), dtype=float)

    # Cấp phát sẵn bộ nhớ cho tập điểm điều kiện (obs + các điểm đã mô phỏng)
    cond_xy = np.empty((n_obs + m, 2), dtype=float)
    cond_y = np.empty(n_obs + m, dtype=float)
    cond_xy[:n_obs] = xy_t
    cond_y[:n_obs] = y_obs

    for r in range(n_realizations):
        path = rng.permutation(m)
        y_sim = np.empty(m, dtype=float)
        n_cond = n_obs

        for step, node in enumerate(path):
            pt = tg_t[node]
            # Tìm k lân cận gần nhất (vectorized argpartition nhanh hơn rebuild KDTree)
            diff = cond_xy[:n_cond] - pt
            d2 = diff[:, 0] ** 2 + diff[:, 1] ** 2
            k = min(max_neighbors, n_cond)
            if k < n_cond:
                ii = np.argpartition(d2, k)[:k]
            else:
                ii = np.arange(n_cond)

            P = cond_xy[ii]
            d_pt = np.sqrt(d2[ii])
            if np.any(d_pt < 1e-9):
                val = float(cond_y[ii[np.argmin(d_pt)]])
            else:
                C_kk = cov(cdist(P, P))
                np.fill_diagonal(C_kk, 1.0 + 1e-7)
                c_k0 = cov(d_pt)
                w = _solve(C_kk, c_k0)
                mu = float(w @ cond_y[ii])
                var = max(1.0 - float(w @ c_k0), 0.0)
                val = mu + np.sqrt(var) * float(rng.standard_normal())

            y_sim[node] = val
            cond_xy[n_cond] = pt
            cond_y[n_cond] = val
            n_cond += 1

        reals_raw[r] = tr.inverse(y_sim)
        if progress_cb is not None:
            progress_cb((r + 1) / n_realizations)

    return {
        "realizations": reals_raw,
        "etype": np.mean(reals_raw, axis=0),
        "std": np.std(reals_raw, axis=0, ddof=1),
        "p90_map": np.percentile(reals_raw, 10, axis=0),  # SPE-PRMS: P90 = 10th percentile
        "p50_map": np.percentile(reals_raw, 50, axis=0),
        "p10_map": np.percentile(reals_raw, 90, axis=0),  # SPE-PRMS: P10 = 90th percentile
    }


def compute_stoiip_distribution(reals_poro, area_m2, thickness_m, ntg, sw, bo):
    """
    Tính phân bố trữ lượng dầu tại chỗ STOIIP (m³ và MMSTB) từ các realization độ rỗng.
    Quy ước SPE-PRMS:
      - P90 (10th percentile): mức tin cậy 90% (trữ lượng thực tế >= P90)
      - P50 (50th percentile): ước lượng tốt nhất (trung vị)
      - P10 (90th percentile): mức lạc quan 10%
    """
    mean_phi = np.nanmean(reals_poro, axis=1)
    # Nếu người dùng nhập độ rỗng theo % (> 1), tự đổi sang phân số
    scale = 0.01 if np.nanmedian(mean_phi) > 1.0 else 1.0
    stoiip_m3 = (area_m2 * thickness_m * ntg * (mean_phi * scale) * (1.0 - sw)) / bo
    stoiip_mmstb = stoiip_m3 * 6.28981 / 1e6
    return {
        "stoiip_m3": stoiip_m3,
        "stoiip_mmstb": stoiip_mmstb,
        "mean_phi": mean_phi,
        "P90_m3": float(np.percentile(stoiip_m3, 10)),
        "P50_m3": float(np.percentile(stoiip_m3, 50)),
        "P10_m3": float(np.percentile(stoiip_m3, 90)),
        "Mean_m3": float(np.mean(stoiip_m3)),
        "P90_mmstb": float(np.percentile(stoiip_mmstb, 10)),
        "P50_mmstb": float(np.percentile(stoiip_mmstb, 50)),
        "P10_mmstb": float(np.percentile(stoiip_mmstb, 90)),
        "Mean_mmstb": float(np.mean(stoiip_mmstb)),
    }


# =====================================================================
# 9. LƯỚI NỘI SUY & MẶT NẠ KHOẢNG CÁCH
# =====================================================================
def make_grid(xy, nx, ny, pad_frac=0.0):
    (xmin, ymin), (xmax, ymax) = xy.min(0), xy.max(0)
    px, py = (xmax - xmin) * pad_frac, (ymax - ymin) * pad_frac
    gx = np.linspace(xmin - px, xmax + px, nx)
    gy = np.linspace(ymin - py, ymax + py, ny)
    XX, YY = np.meshgrid(gx, gy)
    return gx, gy, np.column_stack([XX.ravel(), YY.ravel()])


def distance_mask(xy, targets, max_d):
    d, _ = cKDTree(xy).query(targets)
    return d <= max_d
"""
geostat_core.py - Lõi địa thống kê dầu khí (2D / 3D / 1D theo độ sâu)
Hỗ trợ đọc trực tiếp:
  - File LAS 1.2 / 2.0 (Petrel, IP, Techlog), tự nhận giá trị NULL (-999.25)
  - File GSLIB (.dat), CSV, TXT và file KHÔNG có đuôi mở rộng
Tính năng:
  - Chế độ 1D theo độ sâu (gộp bậc thang Petrel, Variogram đứng 1D, Kriging 1D)
  - Chế độ 2D/3D: Cell Declustering, Variogram Đẳng hướng / Dị hướng 2D / 3D,
    LOO Cross-Validation nhanh (Dubrule), Ordinary Kriging, KED & Co-Kriging (MM1),
    Sequential Gaussian Simulation (SGS) & tính trữ lượng STOIIP (P90/P50/P10).
"""
import io
import re
import numpy as np
import pandas as pd
from scipy import stats
from scipy.linalg import solve
from scipy.optimize import curve_fit
from scipy.spatial import cKDTree
from scipy.spatial.distance import cdist, pdist


# =====================================================================
# 1. ĐỌC DỮ LIỆU (LAS 1.2/2.0, GSLIB, CSV/TXT, FILE KHÔNG ĐUÔI)
# =====================================================================
def _make_unique_names(names):
    seen, out = {}, []
    for raw in names:
        c = " ".join(str(raw).strip().split())
        if not c:
            c = "Col"
        if c in seen:
            seen[c] += 1
            out.append(f"{c}_{seen[c]}")
        else:
            seen[c] = 0
            out.append(c)
    return out


def _parse_las(text):
    """Đọc file LAS 1.2 / 2.0 (hỗ trợ cả WRAP = YES/NO, tự lấy NULL và WELL)."""
    lines = text.splitlines()
    has_v = any(l.strip().lower().startswith("~v") for l in lines[:80])
    has_a = any(l.strip().lower().startswith("~a") for l in lines)
    if not (has_v and has_a):
        return None, None

    section = None
    curves = []
    null_val = -999.25
    well_name = ""
    ascii_tokens = []

    for line in lines:
        s = line.strip()
        if not s:
            continue
        if s.startswith("~"):
            sec_char = s[1:2].lower()
            section = sec_char
            continue
        if s.startswith("#"):
            continue

        if section == "w":
            # VD: NULL . -999.250000 :   hoặc   WELL. Proposed 4 : WELL
            head = s.split(":", 1)[0]
            if "." in head:
                mnem, rest = head.split(".", 1)
                mnem = mnem.strip().upper()
                # Bỏ phần đơn vị dính sau dấu chấm (nếu có)
                rest_parts = rest.strip().split(None, 1)
                if mnem == "NULL":
                    # Lấy số cuối cùng trước dấu :
                    nums = re.findall(r"[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?", rest)
                    if nums:
                        null_val = float(nums[-1])
                elif mnem == "WELL":
                    well_name = rest.strip()
        elif section == "c":
            head = s.split(":", 1)[0].strip()
            if head:
                cname = head.split(".", 1)[0].strip()
                if cname:
                    curves.append(cname)
        elif section == "a":
            ascii_tokens.extend(s.split())

    if not curves or not ascii_tokens:
        return None, None

    n_cols = len(curves)
    n_rows = len(ascii_tokens) // n_cols
    if n_rows < 2:
        return None, None
    try:
        arr = np.array(ascii_tokens[:n_rows * n_cols], dtype=float).reshape(n_rows, n_cols)
    except ValueError:
        return None, None

    df = pd.DataFrame(arr, columns=_make_unique_names(curves))
    meta = {"format": "LAS", "null_val": float(null_val), "well_name": well_name}
    return df, meta


def _parse_gslib(text):
    """GSLIB: dòng 1 = tiêu đề, dòng 2 = số biến, tiếp theo = tên biến, sau đó là số liệu."""
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    if len(lines) < 4:
        return None, None
    parts = lines[1].split()
    if len(parts) != 1 or not parts[0].isdigit():
        return None, None
    nvar = int(parts[0])
    if nvar < 2 or len(lines) < 2 + nvar + 1:
        return None, None
    names = _make_unique_names(lines[2:2 + nvar])
    try:
        arr = np.array([l.split() for l in lines[2 + nvar:]], dtype=float)
    except ValueError:
        return None, None
    if arr.ndim != 2 or arr.shape[1] != nvar:
        return None, None
    meta = {"format": "GSLIB", "null_val": -999.0, "well_name": lines[0]}
    return pd.DataFrame(arr, columns=names), meta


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


def read_table_with_meta(raw: bytes):
    """Tự nhận dạng LAS, GSLIB, CSV/TXT (kể cả file không có đuôi mở rộng)."""
    text = raw.decode("utf-8-sig", errors="ignore")

    df, meta = _parse_las(text)
    if df is None:
        df, meta = _parse_gslib(text)
    if df is None:
        df = _read_text(text, header=0)
        if all(_is_number(c) for c in df.columns):
            df = _read_text(text, header=None)
            df.columns = [f"Col{i + 1}" for i in range(df.shape[1])]
        df.columns = _make_unique_names(df.columns)
        meta = {"format": "TABLE", "null_val": -999.0, "well_name": ""}

    keep = {}
    for c in df.columns:
        s = pd.to_numeric(df[c], errors="coerce")
        if s.notna().mean() >= 0.8:
            keep[c] = s
    return pd.DataFrame(keep), meta


def read_table(raw: bytes) -> pd.DataFrame:
    df, _ = read_table_with_meta(raw)
    return df


def _norm_colname(c):
    """Chuẩn hóa tên cột: bỏ đơn vị trong ngoặc (ft), (m), (md), khoảng trắng, gạch dưới."""
    s = re.sub(r"\([^)]*\)", "", str(c)).lower()
    return re.sub(r"[^a-z0-9]", "", s)


def detect_columns(df, null_val=None):
    """
    Trả về (mode, x, y, v, zcol, scol):
      - mode = "1D" nếu không có cột X, Y (vd file LAS hoặc core 1 giếng)
      - mode = "2D" nếu có đủ X, Y
      - Tự ưu tiên chọn biến V có dữ liệu hợp lệ (bỏ qua cột toàn -999.25).
    """
    cols = list(df.columns)
    low = {c: _norm_colname(c) for c in cols}

    xk = ["x", "easting", "east", "xcoord", "lon", "long", "longitude", "xutm", "e"]
    yk = ["y", "northing", "north", "ycoord", "lat", "latitude", "yutm", "n"]
    zk = ["z", "dept", "depth", "tvd", "tvdss", "md", "elev", "elevation"]
    sk = ["seismic", "ai", "acoustic", "impedance", "seis", "drift", "secondary"]
    vk = ["poro", "phi", "por", "perm", "k", "ntg", "value", "sw", "vsh", "top"]

    def _valid_count(col):
        s = df[col].dropna().values
        if null_val is not None and len(s) > 0:
            s = s[~np.isclose(s, null_val)]
        return len(s)

    x = next((c for c in cols if low[c] in xk), None)
    y = next((c for c in cols if low[c] in yk and c != x), None)
    zcol = next((c for c in cols if low[c] in zk and c not in (x, y)), None)

    # Xác định chế độ 1D hay 2D
    if x is not None and y is not None:
        mode = "2D"
        rest = [c for c in cols if c not in (x, y)]
    elif zcol is not None or len(cols) == 2:
        mode = "1D"
        if zcol is None:
            zcol = cols[0]
        x, y = None, None
        rest = [c for c in cols if c != zcol]
    else:
        mode = "2D"
        x, y = cols[0], cols[1]
        rest = cols[2:]

    scol = next((c for c in rest if any(k in low[c] for k in sk) and c != zcol), None)
    v_cand = [c for c in rest if c not in (zcol, scol)]
    # Ưu tiên cột có ít nhất 5 giá trị hợp lệ (khác null_val)
    v_nonempty = [c for c in v_cand if _valid_count(c) >= 5] or v_cand or rest
    v = next((c for c in v_nonempty if any(k in low[c] for k in vk)),
             v_nonempty[0] if v_nonempty else None)

    return mode, x, y, v, zcol, scol


def clean_data_1d(df, dcol, vcol, null_value=None, collapse_steps=False, drop_zeros=False):
    """
    Làm sạch dữ liệu giếng 1D theo độ sâu:
      - Loại null_value (-999.25 / -999), NaN, Inf
      - Tùy chọn loại giá trị 0.0 (vd đáy giếng core không có mẫu)
      - Tùy chọn gộp các cặp đỉnh-đáy bậc thang Petrel (STEP=0) về trung điểm độ sâu
    """
    d = df[[dcol, vcol]].copy()
    d.columns = ["DEPTH", "V"]
    n_raw = len(d)
    if null_value is not None:
        d = d[~np.isclose(d["V"], null_value)]
    if drop_zeros:
        d = d[~np.isclose(d["V"], 0.0)]
    d = d.replace([np.inf, -np.inf], np.nan).dropna()
    n_valid = len(d)
    d = d.sort_values("DEPTH").reset_index(drop=True)

    n_step_merged = 0
    if collapse_steps and len(d) > 1:
        vals = d["V"].values
        depths = d["DEPTH"].values
        # Đánh dấu nhóm liên tiếp có cùng giá trị V
        new_grp = np.concatenate([[True], ~np.isclose(vals[1:], vals[:-1], rtol=1e-6, atol=1e-9)])
        grp_id = np.cumsum(new_grp)
        d = pd.DataFrame({"DEPTH": depths, "V": vals, "_g": grp_id})
        d = d.groupby("_g", as_index=False).agg({"DEPTH": "mean", "V": "first"})[["DEPTH", "V"]]
        n_step_merged = n_valid - len(d)

    # Gộp trùng chính xác độ sâu (nếu còn)
    before_dup = len(d)
    d = d.groupby("DEPTH", as_index=False)["V"].mean().sort_values("DEPTH").reset_index(drop=True)

    info = {
        "n_raw": n_raw,
        "n_removed": n_raw - n_valid,
        "n_step_merged": n_step_merged,
        "n_dup_merged": before_dup - len(d),
        "n": len(d),
    }
    return d, info


def clean_data(df, xcol, ycol, vcol, null_value=None, zcol=None, scol=None):
    """Làm sạch dữ liệu 2D/3D."""
    pick = [xcol, ycol, vcol]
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

    grp = ["X", "Y", "Z"] if "Z" in d.columns else ["X", "Y"]
    d_3d = d.groupby(grp, as_index=False).mean()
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
    rng = np.random.default_rng(seed)
    n_u = int(n_wells * 0.6)
    n_c = n_wells - n_u
    X = np.concatenate([rng.uniform(0, 5000, n_u), np.clip(rng.normal(3200, 650, n_c), 100, 4900)])
    Y = np.concatenate([rng.uniform(0, 4000, n_u), np.clip(rng.normal(2600, 550, n_c), 100, 3900)])
    Z = rng.uniform(2500.0, 2560.0, n_wells)

    th = np.deg2rad(45.0)
    u = X * np.sin(th) + Y * np.cos(th)
    v = X * np.cos(th) - Y * np.sin(th)

    K = 80
    wu = rng.normal(0, 1.0 / 1600.0, K)
    wv = rng.normal(0, 1.0 / 600.0, K)
    wz = rng.normal(0, 1.0 / 18.0, K)
    ph = rng.uniform(0, 2 * np.pi, K)

    sweet = 0.8 * np.exp(-(((X - 3200) / 1400) ** 2 + ((Y - 2600) / 1100) ** 2))
    field = np.sqrt(2 / K) * np.cos(np.outer(u, wu) + np.outer(v, wv) + np.outer(Z, wz) + ph).sum(1)
    poro = np.clip(0.15 + 0.045 * sweet + 0.032 * field + rng.normal(0, 0.006, n_wells), 0.03, 0.34)
    perm = np.exp(2.8 + 1.7 * (poro - 0.17) / 0.035 + rng.normal(0, 0.25, n_wells))
    seismic_ai = 9500.0 - 14000.0 * poro + rng.normal(0, 260.0, n_wells)

    return pd.DataFrame({
        "X": X.round(1), "Y": Y.round(1), "Z": Z.round(2),
        "PORO": poro.round(4), "PERM": perm.round(2), "SEISMIC_AI": seismic_ai.round(1),
    })


# =====================================================================
# 2. CELL DECLUSTERING
# =====================================================================
def cell_declustering(xy, z, n_sizes=25, n_offsets=5, mode="min"):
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
            keys = ix * 1_000_003 + iy
            _, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
            w_acc += 1.0 / (len(counts) * counts[inv])
        w = w_acc / n_offsets
        w = w / w.sum()
        means[idx] = float(np.sum(w * z))
        all_weights.append(w)

    best_idx = int(np.argmin(means)) if mode == "min" else int(np.argmax(means))
    w_opt = all_weights[best_idx]
    d_mean = float(np.sum(w_opt * z))
    d_var = float(np.sum(w_opt * (z - d_mean) ** 2))

    return {
        "cell_sizes": sizes, "means": means, "opt_size": float(sizes[best_idx]),
        "weights": w_opt, "naive_mean": float(z.mean()), "naive_std": float(z.std(ddof=1)),
        "declust_mean": d_mean, "declust_std": float(np.sqrt(max(d_var, 0.0))),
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
# 4. VARIOGRAM: 1D / 2D ĐẲNG HƯỚNG / 2D DỊ HƯỚNG / 3D (NGANG-ĐỨNG)
# =====================================================================
def experimental_variogram(xy, z, n_lags, max_dist, min_pairs=5):
    """Dùng được cho cả 2D (N, 2) và 1D (N, 2) với cột Y = 0."""
    d = pdist(xy)
    i, j = np.triu_indices(len(z), k=1)
    sq = (z[i] - z[j]) ** 2
    edges = np.linspace(0, max_dist, n_lags + 1)
    b = np.searchsorted(edges, d, side="right") - 1
    ok = (d > 0) & (d < max_dist) & (b >= 0) & (b < n_lags)
    cnt = np.bincount(b[ok], minlength=n_lags)
    sd = np.bincount(b[ok], weights=d[ok], minlength=n_lags)
    sg = np.bincount(b[ok], weights=sq[ok], minlength=n_lags)
    keep = cnt >= min_pairs
    return sd[keep] / cnt[keep], 0.5 * sg[keep] / cnt[keep], cnt[keep]


def directional_variogram(xy, z, azimuth_deg, tol_deg, n_lags, max_dist,
                          bandwidth=None, min_pairs=5):
    xy = np.asarray(xy, float)
    z = np.asarray(z, float)
    i, j = np.triu_indices(len(z), k=1)
    dx = xy[j, 0] - xy[i, 0]
    dy = xy[j, 1] - xy[i, 1]
    d = np.hypot(dx, dy)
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
    h = np.asarray(h, dtype=float)
    r = np.minimum(np.maximum(h, 0.0) / max(float(a), 1e-12), 1.0)
    return c0 + c * (1.5 * r - 0.5 * r ** 3)


def _exp(h, c0, c, a):
    h = np.asarray(h, dtype=float)
    return c0 + c * (1.0 - np.exp(-3.0 * np.maximum(h, 0.0) / max(float(a), 1e-12)))


def _gau(h, c0, c, a):
    h = np.asarray(h, dtype=float)
    return c0 + c * (1.0 - np.exp(-3.0 * (np.maximum(h, 0.0) / max(float(a), 1e-12)) ** 2))


def _pure_nugget(h, c0, c=0.0, a=np.nan):
    """Pure Nugget: semivariance is constant for every non-zero separation."""
    h = np.asarray(h, dtype=float)
    return np.full_like(h, float(c0), dtype=float)


STRUCTURAL_MODELS = {
    "Spherical": _sph,
    "Exponential": _exp,
    "Gaussian": _gau,
}
MODELS = {"Pure Nugget": _pure_nugget, **STRUCTURAL_MODELS}


def gamma_model(name, params, h):
    h = np.asarray(h, dtype=float)
    if name not in MODELS:
        raise ValueError(f"Unknown variogram model: {name}")
    if name == "Pure Nugget":
        return np.where(h > 0.0, float(params[0]), 0.0)
    return np.where(h > 0.0, MODELS[name](h, *params), 0.0)


def fit_model(name, lags, gam, counts, max_dist):
    """Fit a variogram model by pair-count weighted least squares.

    Parameter convention is kept compatible with the existing application:
    (nugget, partial_sill, practical_range). Pure Nugget uses
    (total_sill, 0, NaN), so callers can keep using params[0:3].
    """
    h = np.asarray(lags, dtype=float)
    g = np.asarray(gam, dtype=float)
    n_pairs = np.asarray(counts, dtype=float)
    valid = np.isfinite(h) & np.isfinite(g) & np.isfinite(n_pairs) & (h > 0) & (n_pairs > 0)
    h, g, n_pairs = h[valid], g[valid], n_pairs[valid]
    if len(h) < 3 or not np.isfinite(max_dist) or max_dist <= 0:
        return None
    if np.any(g < 0):
        return None

    # Pure Nugget is the explicit no-spatial-structure reference model.
    nugget_level = float(np.average(g, weights=n_pairs))
    if not np.isfinite(nugget_level) or nugget_level <= 0:
        nugget_level = max(float(np.var(g)), 1e-12)
    if name == "Pure Nugget":
        return (nugget_level, 0.0, float("nan"))
    if name not in STRUCTURAL_MODELS:
        raise ValueError(f"Unknown variogram model: {name}")

    f = STRUCTURAL_MODELS[name]
    gmax = max(float(np.max(g)), float(np.average(g, weights=n_pairs)), 1e-12)
    min_h = max(float(np.min(h[h > 0])) * 0.05, 1e-9)
    max_h = max(float(np.max(h)), float(max_dist))
    sigma = 1.0 / np.sqrt(np.maximum(n_pairs, 1.0))
    best, best_cost = None, np.inf

    for nugget_fraction in (0.0, 0.15, 0.35, 0.60):
        c0 = min(max(nugget_fraction * float(np.min(g)), 0.0), 0.95 * gmax)
        partial0 = max(float(np.average(g, weights=n_pairs)) - c0, 0.05 * gmax, 1e-10)
        for range_fraction in (0.20, 0.45, 0.75, 1.10):
            p0 = [c0, partial0, min(max(range_fraction * max_h, min_h * 1.01), 2.9 * max_h)]
            try:
                p, _ = curve_fit(
                    f, h, g, p0=p0, sigma=sigma,
                    bounds=([0.0, 1e-10 * gmax, min_h],
                            [3.0 * gmax, 5.0 * gmax, 3.0 * max_h]),
                    maxfev=30000,
                )
                cost = float(np.sum(n_pairs * (g - f(h, *p)) ** 2))
                if np.isfinite(cost) and cost < best_cost:
                    best, best_cost = p, cost
            except (RuntimeError, ValueError, FloatingPointError):
                continue

    if best is None:
        return None
    return tuple(float(v) for v in best)


def fit_metrics(name, params, lags, gam, counts):
    h = np.asarray(lags, dtype=float)
    g = np.asarray(gam, dtype=float)
    n_pairs = np.asarray(counts, dtype=float)
    pred = MODELS[name](h, *params)
    residual = g - pred
    rss = float(np.sum(residual ** 2))
    wss = float(np.sum(n_pairs * residual ** 2))
    denom = float(np.sum((g - np.mean(g)) ** 2))
    r2 = 1.0 - rss / denom if denom > 0 else np.nan
    rmse = float(np.sqrt(np.mean(residual ** 2)))
    n = max(len(g), 1)
    k = 1 if name == "Pure Nugget" else 3
    safe_wss = max(wss / n, 1e-30)
    aic = float(n * np.log(safe_wss) + 2 * k)
    bic = float(n * np.log(safe_wss) + k * np.log(n))

    if name == "Pure Nugget":
        c0, c, a = float(params[0]), 0.0, float("nan")
        ratio = 100.0
        range_reliable = False
        dependency = "Không phát hiện cấu trúc không gian (Pure Nugget)"
    else:
        c0, c, a = map(float, params)
        sill = c0 + c
        ratio = c0 / sill * 100.0 if sill > 0 else 100.0
        # A practical range is weakly identified if structure is negligible or
        # the fitted range lies well beyond the sampled lag support.
        range_reliable = bool(
            (c / sill >= 0.05)
            and (a >= float(np.min(h)))
            and (a <= 1.5 * float(np.max(h)))
        ) if sill > 0 else False
        dependency = "Mạnh" if ratio < 25 else ("Trung bình" if ratio <= 75 else "Yếu")

    return {
        "Nugget": c0,
        "Partial sill": c,
        "Sill": c0 + c,
        "Range": a,
        "Nugget/Sill (%)": ratio,
        "Phụ thuộc không gian": dependency,
        "R²": float(r2),
        "RSS": rss,
        "WLS": wss,
        "Variogram RMSE": rmse,
        "AIC": aic,
        "BIC": bic,
        "Range đáng tin cậy": range_reliable,
    }


# =====================================================================
# 6. ORDINARY KRIGING (1D / 2D) & CROSS-VALIDATION NHANH (DUBRULE)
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


def transform_anisotropy_coords_3d(xyz, azimuth_deg=0.0,
                                  horizontal_aniso_ratio=1.0,
                                  vertical_aniso_ratio=1.0):
    """Transform XYZ coordinates to an equivalent-isotropic 3D metric.

    The major horizontal direction is defined by ``azimuth_deg``. The minor
    horizontal and vertical axes are scaled by their practical-range ratios
    relative to the major horizontal range.
    """
    xyz = np.asarray(xyz, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("xyz phải là mảng có dạng (N, 3).")
    if not np.isfinite(xyz).all():
        raise ValueError("xyz chứa NaN hoặc giá trị vô hạn.")
    h_ratio = float(horizontal_aniso_ratio)
    v_ratio = float(vertical_aniso_ratio)
    if not np.isfinite(h_ratio) or h_ratio <= 0:
        raise ValueError("horizontal_aniso_ratio phải là số dương hữu hạn.")
    if not np.isfinite(v_ratio) or v_ratio <= 0:
        raise ValueError("vertical_aniso_ratio phải là số dương hữu hạn.")

    theta = np.radians(float(azimuth_deg))
    x, y, z = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    major = x * np.sin(theta) + y * np.cos(theta)
    minor = x * np.cos(theta) - y * np.sin(theta)
    return np.column_stack((major, minor * h_ratio, z * v_ratio))


def ordinary_kriging_3d(xyz, values, targets, model, params, neighbors=20,
                        azimuth_deg=0.0, horizontal_aniso_ratio=1.0,
                        vertical_aniso_ratio=1.0, chunk=512, mask_dist=None):
    """Ordinary Kriging on XYZ coordinates with geometric 3D anisotropy.

    ``params`` follows the existing convention (nugget, partial sill, range)
    and is normally taken from the horizontal 3D variogram fit. The vertical
    anisotropy ratio is computed as horizontal_range / vertical_range.
    Exact interpolation is enforced at coincident sample locations.
    """
    xyz = np.asarray(xyz, dtype=float)
    values = np.asarray(values, dtype=float).reshape(-1)
    targets = np.asarray(targets, dtype=float)
    if xyz.ndim != 2 or xyz.shape[1] != 3:
        raise ValueError("xyz phải có dạng (N, 3).")
    if targets.ndim != 2 or targets.shape[1] != 3:
        raise ValueError("targets phải có dạng (M, 3).")
    if len(xyz) != len(values):
        raise ValueError("Số tọa độ XYZ phải bằng số giá trị mẫu.")
    if len(xyz) < 4:
        raise ValueError("Kriging 3D cần tối thiểu 4 điểm mẫu XYZ.")
    if len(targets) == 0:
        return np.array([], dtype=float), np.array([], dtype=float)
    if not np.isfinite(xyz).all() or not np.isfinite(targets).all() or not np.isfinite(values).all():
        raise ValueError("Dữ liệu XYZ, giá trị mẫu và điểm đích phải hữu hạn.")
    if model == "Pure Nugget":
        # Independent samples contain no spatial continuity to support a map.
        return (np.full(len(targets), float(np.mean(values))),
                np.full(len(targets), max(float(params[0]), 0.0)))
    if not np.isfinite(float(params[2])) or float(params[2]) <= 0:
        raise ValueError("Range của mô hình 3D phải là số dương hữu hạn.")

    xyz_t = transform_anisotropy_coords_3d(
        xyz, azimuth_deg, horizontal_aniso_ratio, vertical_aniso_ratio
    )
    targets_t = transform_anisotropy_coords_3d(
        targets, azimuth_deg, horizontal_aniso_ratio, vertical_aniso_ratio
    )
    n, m = len(values), len(targets_t)
    estimate = np.empty(m, dtype=float)
    variance = np.empty(m, dtype=float)
    gamma = lambda h: gamma_model(model, params, h)

    # Check coincident sample locations for exact interpolation
    tree_all = cKDTree(xyz_t)
    d_nearest, idx_nearest = tree_all.query(targets_t, k=1)
    coincident = d_nearest <= 1e-12

    if neighbors is None or int(neighbors) >= n:
        A = np.ones((n + 1, n + 1), dtype=float)
        A[:n, :n] = gamma(cdist(xyz_t, xyz_t))
        A[n, n] = 0.0
        block = max(1, int(chunk))
        for start in range(0, m, block):
            stop = min(start + block, m)
            g_target = gamma(cdist(xyz_t, targets_t[start:stop]))
            solution = _solve(A, np.vstack((g_target, np.ones(stop - start))))
            weights = solution[:n]
            estimate[start:stop] = weights.T @ values
            variance[start:stop] = np.sum(weights * g_target, axis=0) + solution[n]
    else:
        k = max(4, min(int(neighbors), n))
        dists, indices = tree_all.query(targets_t, k=k)
        dists = np.asarray(dists, dtype=float).reshape(m, k)
        indices = np.asarray(indices, dtype=int).reshape(m, k)
        for q in range(m):
            if coincident[q]:
                estimate[q] = values[idx_nearest[q]]
                variance[q] = 0.0
                continue
            idx = indices[q]
            points = xyz_t[idx]
            A = np.ones((k + 1, k + 1), dtype=float)
            A[:k, :k] = gamma(cdist(points, points))
            A[k, k] = 0.0
            g_target = gamma(dists[q])
            solution = _solve(A, np.append(g_target, 1.0))
            estimate[q] = solution[:k] @ values[idx]
            variance[q] = solution[:k] @ g_target + solution[k]

    if np.any(coincident):
        estimate[coincident] = values[idx_nearest[coincident]]
        variance[coincident] = 0.0

    variance = np.maximum(variance, 0.0)
    if mask_dist is not None and np.isfinite(float(mask_dist)) and float(mask_dist) > 0:
        out = d_nearest > float(mask_dist)
        estimate[out] = np.nan
        variance[out] = np.nan
    return estimate, variance


def cross_validation_3d(xyz, values, model, params, neighbors=20,
                        azimuth_deg=0.0, horizontal_aniso_ratio=1.0,
                        vertical_aniso_ratio=1.0):
    """Leave-One-Out Cross-Validation for 3D Ordinary Kriging."""
    xyz = np.asarray(xyz, dtype=float)
    values = np.asarray(values, dtype=float).reshape(-1)
    n = len(values)
    if n < 5:
        raise ValueError("Cross-Validation 3D cần tối thiểu 5 điểm mẫu XYZ.")

    xyz_t = transform_anisotropy_coords_3d(
        xyz, azimuth_deg, horizontal_aniso_ratio, vertical_aniso_ratio
    )
    g = lambda h: gamma_model(model, params, h)

    used_fast = False
    if (neighbors is None or int(neighbors) >= n) and n <= 800:
        A = np.ones((n + 1, n + 1), dtype=float)
        A[:n, :n] = g(cdist(xyz_t, xyz_t))
        A[n, n] = 0.0
        try:
            B = np.linalg.inv(A)
            z_ext = np.append(values, 0.0)
            Bz = B @ z_ext
            diag = B[:n, :n].diagonal()
            if np.all(diag < -1e-12):
                pred = values - Bz[:n] / diag
                var = -1.0 / diag
                used_fast = True
        except np.linalg.LinAlgError:
            used_fast = False

    if not used_fast:
        k = max(4, min(int(neighbors) if neighbors else n - 1, n - 1))
        _, idx_all = cKDTree(xyz_t).query(xyz_t, k=k + 1)
        pred = np.empty(n, dtype=float)
        var = np.empty(n, dtype=float)
        for i in range(n):
            ii = idx_all[i]
            ii = ii[ii != i][:k]
            P = xyz_t[ii]
            A = np.ones((len(ii) + 1, len(ii) + 1), dtype=float)
            A[:len(ii), :len(ii)] = g(cdist(P, P))
            A[len(ii), len(ii)] = 0.0
            gt = g(np.linalg.norm(P - xyz_t[i], axis=1))
            sol = _solve(A, np.append(gt, 1.0))
            pred[i] = sol[:len(ii)] @ values[ii]
            var[i] = max(float(sol[:len(ii)] @ gt + sol[len(ii)]), 0.0)

    var = np.maximum(var, 0.0)
    err = pred - values
    std_err = err / np.sqrt(np.maximum(var, 1e-12))
    r = float(np.corrcoef(pred, values)[0, 1]) if np.std(pred) > 0 and np.std(values) > 0 else 0.0

    # Pure Nugget LOO baseline (mean of remaining n-1 points)
    total_sum = float(np.sum(values))
    pn_pred = (total_sum - values) / (n - 1)
    pn_rmse = float(np.sqrt(np.mean((pn_pred - values) ** 2)))
    cv_rmse = float(np.sqrt(np.mean(err ** 2)))
    skill = 100.0 * (1.0 - cv_rmse / max(pn_rmse, 1e-12))

    metrics = {
        "CV ME": float(err.mean()),
        "CV RMSE": cv_rmse,
        "CV MAE": float(np.abs(err).mean()),
        "MSDR": float((std_err ** 2).mean()),
        "CV R²": float("nan") if model == "Pure Nugget" else float(r ** 2),
        "CV NSE": float(1.0 - np.sum(err ** 2) / max(np.sum((values - values.mean()) ** 2), 1e-300)),
        "CV RMSE Pure Nugget": pn_rmse,
        "CV Skill vs Pure Nugget (%)": float(skill),
    }
    return pred, var, metrics


def cross_validation(xy, z, model, params, neighbors=None, azimuth_deg=0.0, aniso_ratio=1.0):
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
        "CV R²": float("nan") if model == "Pure Nugget" else float(r ** 2),
        "CV NSE": float(1.0 - np.sum(err ** 2) / max(np.sum((z - z.mean()) ** 2), 1e-300)),
    }
    return pred, np.maximum(var, 0.0), metrics


def fit_and_validate_models(xy, z, lags, gam, counts, max_dist, neighbors=None,
                            azimuth_deg=0.0, aniso_ratio=1.0,
                            minimum_cv_improvement=0.01):
    """Fit candidate variograms and select only against a Pure Nugget baseline.

    A structural model is recommended only when its LOO CV RMSE improves on
    Pure Nugget by the configured relative threshold and its range is
    identifiable from the sampled lag support.
    """
    rows, params, cvs = [], {}, {}
    for name in MODELS:
        p = fit_model(name, lags, gam, counts, max_dist)
        if p is None:
            continue
        fit = fit_metrics(name, p, lags, gam, counts)
        pred, var, cv = cross_validation(
            xy, z, name, p, neighbors, azimuth_deg, aniso_ratio
        )
        params[name] = p
        cvs[name] = (pred, var)
        rows.append({"Mô hình": name, **fit, **cv})

    tab = pd.DataFrame(rows)
    if tab.empty or "Pure Nugget" not in params:
        return pd.DataFrame(), params, cvs

    pure_row = tab.loc[tab["Mô hình"] == "Pure Nugget"]
    pure_rmse = float(pure_row.iloc[0]["CV RMSE"])
    tab["|MSDR-1|"] = (tab["MSDR"] - 1.0).abs()
    tab["CV Skill vs Pure Nugget (%)"] = 100.0 * (
        1.0 - tab["CV RMSE"] / max(pure_rmse, 1e-12)
    )

    structural = tab[
        (tab["Mô hình"] != "Pure Nugget")
        & tab["Range đáng tin cậy"].astype(bool)
    ]
    recommended = "Pure Nugget"
    if not structural.empty:
        candidate = structural.sort_values(
            ["CV RMSE", "|MSDR-1|"], ascending=[True, True]
        ).iloc[0]
        if float(candidate["CV RMSE"]) < pure_rmse * (1.0 - minimum_cv_improvement):
            recommended = str(candidate["Mô hình"])

    tab["Đề xuất"] = np.where(tab["Mô hình"] == recommended, "CÓ", "")
    tab["CV RMSE Pure Nugget"] = pure_rmse
    tab = tab.sort_values(
        ["Đề xuất", "CV RMSE", "|MSDR-1|"],
        ascending=[False, True, True],
    ).reset_index(drop=True)
    return tab, params, cvs


# =====================================================================
# 7. KED & COLLOCATED CO-KRIGING (MM1)
# =====================================================================
def kriging_external_drift(xy, z, s_obs, targets, s_targets, model, params,
                           neighbors=None, azimuth_deg=0.0, aniso_ratio=1.0):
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

    cond_xy = np.empty((n_obs + m, 2), dtype=float)
    cond_y = np.empty(n_obs + m, dtype=float)
    cond_xy[:n_obs] = xy_t
    cond_y[:n_obs] = y_obs

    for r in range(n_realizations):
        path = rng.permutation(m)
        y_sim = np.empty(m, dtype=float)
        n_cond = n_obs

        for node in path:
            pt = tg_t[node]
            diff = cond_xy[:n_cond] - pt
            d2 = diff[:, 0] ** 2 + diff[:, 1] ** 2
            k = min(max_neighbors, n_cond)
            ii = np.argpartition(d2, k)[:k] if k < n_cond else np.arange(n_cond)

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
        "p90_map": np.percentile(reals_raw, 10, axis=0),
        "p50_map": np.percentile(reals_raw, 50, axis=0),
        "p10_map": np.percentile(reals_raw, 90, axis=0),
    }


def compute_stoiip_distribution(reals_poro, area_m2, thickness_m, ntg, sw, bo):
    mean_phi = np.nanmean(reals_poro, axis=1)
    scale = 0.01 if np.nanmedian(mean_phi) > 1.0 else 1.0
    stoiip_m3 = (area_m2 * thickness_m * ntg * (mean_phi * scale) * (1.0 - sw)) / bo
    stoiip_mmstb = stoiip_m3 * 6.28981 / 1e6
    return {
        "stoiip_m3": stoiip_m3, "stoiip_mmstb": stoiip_mmstb, "mean_phi": mean_phi,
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

def distance_mask_3d(xyz, targets, max_d, azimuth_deg=0.0,
                     horizontal_aniso_ratio=1.0, vertical_aniso_ratio=1.0):
    xyz_t = transform_anisotropy_coords_3d(
        xyz, azimuth_deg, horizontal_aniso_ratio, vertical_aniso_ratio
    )
    tg_t = transform_anisotropy_coords_3d(
        targets, azimuth_deg, horizontal_aniso_ratio, vertical_aniso_ratio
    )
    d, _ = cKDTree(xyz_t).query(tg_t)
    return d <= float(max_d)

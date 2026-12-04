"""
project_loader.py - Nạp dự án nhiều giếng cho PyGeoStat
=======================================================
Đọc đồng thời:
  * N file LAS (xuất từ Petrel, mỗi giếng một file)
  * 1 file Well head (Petrel well head: tên giếng, X, Y, datum)
  * M bản đồ mặt (Petrel "scattered data": x y z col row)
Sau đó:
  * ghép giếng LAS với toạ độ, kiểm tra chất lượng (QC)
  * lấy độ sâu các mặt tại giếng (nội suy song tuyến tính) -> chia mẫu log theo lớp
  * xuất bảng số (mẫu log / tóm tắt theo giếng-lớp) để đưa vào luồng 2D/3D hiện có.

Nhận diện file theo NỘI DUNG (không phụ thuộc đuôi file) nên dùng được cho file không có phần mở rộng.
"""
import glob
import io
import os
import re
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

DISCRETE_HINTS = ("facies", "zone", "discrete")
SAFE = re.compile(r"[^0-9A-Za-z]+")


def safe_name(s):
    return SAFE.sub("_", str(s)).strip("_")


# =====================================================================
# 1. NGUỒN FILE (từ thư mục hoặc từ Streamlit uploader)
# =====================================================================
@dataclass
class Source:
    name: str
    size: int
    head: bytes
    _reader: object = field(repr=False, default=None)

    def read(self) -> bytes:
        return self._reader()


def _read_file(path):
    with open(path, "rb") as f:
        return f.read()


def source_from_path(path):
    with open(path, "rb") as f:
        head = f.read(4096)
    return Source(os.path.basename(path), os.path.getsize(path), head, lambda p=path: _read_file(p))


def source_from_bytes(name, data: bytes):
    return Source(name, len(data), data[:4096], lambda d=data: d)


def sources_from_folder(folder):
    paths = [p for p in sorted(glob.glob(os.path.join(folder, "*"))) if os.path.isfile(p)]
    return [source_from_path(p) for p in paths]


def classify(src: Source):
    """'las' | 'wellhead' | 'surface' | 'ignore' - dựa trên nội dung."""
    if src.size == 0 or src.name.lower().endswith((".xml", ".pyc", ".py", ".md", ".docx", ".png")):
        return "ignore"
    t = src.head.decode("latin-1", errors="ignore")
    if re.search(r"^\s*~\s*V", t, re.M | re.I):
        return "las"
    if "BEGIN HEADER" in t or t.lstrip().lower().startswith("# petrel well head"):
        return "wellhead"
    if re.search(r"#\s*Type:\s*scattered data", t[:1000], re.I):
        return "surface"
    return "ignore"


# =====================================================================
# 2. LAS
# =====================================================================
def parse_las(text, fallback_name=""):
    lines = text.replace("\r", "").split("\n")
    sec, well, null, curves, data_start = None, None, -999.25, [], None
    for i, l in enumerate(lines):
        s = l.strip()
        if s.startswith("~"):
            sec = s[1:2].upper()
            if sec == "A":
                data_start = i + 1
                break
            continue
        if not s or s.startswith("#"):
            continue
        if sec == "W":
            m = re.match(r"^(\w+)\s*\.\S*\s+(.*?)\s*:", s)
            if m:
                key, val = m.group(1).upper(), m.group(2).strip()
                if key == "WELL" and val:
                    well = val
                elif key == "NULL":
                    try:
                        null = float(val)
                    except ValueError:
                        pass
        elif sec == "C":
            m = re.match(r"^\s*([^.]+?)\s*\.", s)
            if m:
                curves.append(m.group(1).strip())
    if data_start is None or not curves:
        raise ValueError("Không phải LAS hợp lệ (thiếu ~Curve hoặc ~Ascii)")
    vals = np.array(" ".join(lines[data_start:]).split(), dtype=float)
    nc = len(curves)
    vals = vals[: (len(vals) // nc) * nc].reshape(-1, nc)
    vals[np.isclose(vals, null)] = np.nan
    names, seen = [], {}
    for c in curves:
        seen[c] = seen.get(c, 0) + 1
        names.append(c if seen[c] == 1 else f"{c}#{seen[c]}")
    df = pd.DataFrame(vals, columns=names)
    df = df.rename(columns={names[0]: "DEPT"})
    # bỏ curve toàn NaN và curve trùng hệt curve trước đó
    keep, dropped = ["DEPT"], []
    for c in df.columns[1:]:
        col = df[c].values
        if np.isnan(col).all():
            dropped.append((c, "rỗng"))
            continue
        dup = next((k for k in keep[1:] if np.allclose(df[k].values, col, equal_nan=True)), None)
        if dup is not None:
            dropped.append((c, f"trùng {dup}"))
            continue
        keep.append(c)
    df = df[keep].copy()
    # tên curve '#2' (trùng tên nhưng khác dữ liệu) -> giữ, nhưng gọi gọn
    return {"well": (well or fallback_name).strip(), "df": df, "null": null, "dropped": dropped}


# =====================================================================
# 3. WELL HEAD (Petrel)
# =====================================================================
_WH = re.compile(
    r'^"([^"]*)"\s+"[^"]*"\s+\S+\s+(-?[\d.]+)\s+(-?[\d.]+)\s+\S+\s+\S+\s+"[^"]*"\s+"([^"]*)"\s+(-?[\d.]+)'
)


def parse_wellhead(raw: bytes):
    for enc in ("utf-8", "cp1252", "latin-1"):
        try:
            text = raw.decode(enc)
            break
        except UnicodeDecodeError:
            continue
    rows, bad = [], 0
    for l in text.replace("\r", "").split("\n"):
        if l.startswith('"'):
            m = _WH.match(l)
            if m:
                rows.append((m.group(1), float(m.group(2)), float(m.group(3)), m.group(4), float(m.group(5))))
            else:
                bad += 1
    df = pd.DataFrame(rows, columns=["Well", "X", "Y", "Datum", "DatumValue"])
    crs = re.search(r"Coordinate reference system X, Y:\s*(.+)", text)
    return df, {"crs": crs.group(1).strip() if crs else "", "unparsed": bad}


# =====================================================================
# 4. BẢN ĐỒ MẶT (Petrel scattered data x y z col row)
# =====================================================================
def read_surface(raw: bytes, name="surface"):
    df = pd.read_csv(
        io.BytesIO(raw), comment="#", header=None, sep=r"\s+", usecols=[0, 1, 2, 3, 4],
        dtype={0: np.float64, 1: np.float64, 2: np.float32, 3: np.int32, 4: np.int32},
    )
    x, y, z = df[0].values, df[1].values, df[2].values
    col, row = df[3].values, df[4].values
    i0, i1 = int(np.argmin(col)), int(np.argmax(col))
    j0, j1 = int(np.argmin(row)), int(np.argmax(row))
    dx = (x[i1] - x[i0]) / max(col[i1] - col[i0], 1)
    dy = (y[j1] - y[j0]) / max(row[j1] - row[j0], 1)
    x0 = x[i0] - (col[i0] - 1) * dx
    y0 = y[j0] - (row[j0] - 1) * dy
    ncol, nrow = int(col.max()), int(row.max())
    Z = np.full((nrow, ncol), np.nan, dtype=np.float32)
    Z[row - 1, col - 1] = z
    return {"name": name, "x0": float(x0), "y0": float(y0), "dx": float(dx), "dy": float(dy),
            "ncol": ncol, "nrow": nrow, "Z": Z, "mean": float(np.nanmean(Z)),
            "coverage": float(np.isfinite(Z).mean())}


def sample_surface(s, X, Y):
    """Nội suy song tuyến tính; nếu thiếu góc thì lấy node hợp lệ gần nhất; ngoài vùng phủ = NaN."""
    X, Y = np.atleast_1d(np.asarray(X, float)), np.atleast_1d(np.asarray(Y, float))
    fx, fy = (X - s["x0"]) / s["dx"], (Y - s["y0"]) / s["dy"]
    i0, j0 = np.floor(fx).astype(int), np.floor(fy).astype(int)
    tx, ty = fx - i0, fy - j0
    Z, out = s["Z"], np.full(len(X), np.nan)
    for k in range(len(X)):
        i, j = i0[k], j0[k]
        if i < 0 or j < 0 or i + 1 >= s["ncol"] or j + 1 >= s["nrow"]:
            continue
        c = np.array([Z[j, i], Z[j, i + 1], Z[j + 1, i], Z[j + 1, i + 1]], float)
        w = np.array([(1 - tx[k]) * (1 - ty[k]), tx[k] * (1 - ty[k]), (1 - tx[k]) * ty[k], tx[k] * ty[k]])
        if np.isfinite(c).all():
            out[k] = float((c * w).sum())
        elif np.isfinite(c).any():
            out[k] = float(c[np.nanargmax(np.where(np.isfinite(c), w, -1))])
    return out


def preview_surface(s, max_cells=120):
    st = max(1, int(max(s["ncol"], s["nrow"]) / max_cells))
    Z = s["Z"][::st, ::st]
    xs = s["x0"] + np.arange(0, s["ncol"], st) * s["dx"]
    ys = s["y0"] + np.arange(0, s["nrow"], st) * s["dy"]
    return xs[: Z.shape[1]], ys[: Z.shape[0]], Z


# =====================================================================
# 5. PROJECT
# =====================================================================
@dataclass
class Project:
    logs: dict            # well -> DataFrame (DEPT + curves)
    head: pd.DataFrame    # Well, X, Y, ...
    surfaces: list        # sắp xếp nông -> sâu
    notes: list           # cảnh báo khi nạp
    meta: dict
    zone_names: dict      # {1: 'mQ21', ...}; 0 = 'ALL'
    well_surf: pd.DataFrame = None  # độ sâu các mặt tại từng giếng (index = Well)


def _norm(s):
    return str(s).strip().lower()


def load_project(sources):
    notes, logs, dropped, heads, surfaces, meta = [], {}, {}, [], [], {}
    for src in sources:
        kind = classify(src)
        if kind == "ignore":
            if src.size == 0:
                notes.append(f"Bỏ qua file rỗng (0 byte): {src.name}")
            continue
        try:
            if kind == "las":
                r = parse_las(src.read().decode("utf-8-sig", errors="ignore"), os.path.splitext(src.name)[0])
                logs[r["well"]] = r["df"]
                if r["dropped"]:
                    dropped[r["well"]] = r["dropped"]
            elif kind == "wellhead":
                h, m = parse_wellhead(src.read())
                heads.append(h)
                meta.update(m)
                if m["unparsed"]:
                    notes.append(f"Well head: {m['unparsed']} dòng không đọc được")
            elif kind == "surface":
                surfaces.append(read_surface(src.read(), os.path.splitext(src.name)[0]))
        except Exception as e:
            notes.append(f"Lỗi đọc {src.name}: {e}")
    if not logs:
        raise ValueError("Không tìm thấy file LAS hợp lệ.")
    if not heads:
        raise ValueError("Không tìm thấy file Well head (cần có toạ độ X, Y).")
    head = pd.concat(heads, ignore_index=True).drop_duplicates("Well")
    surfaces.sort(key=lambda s: s["mean"])
    zone_names = {0: "ALL"}
    for i, s in enumerate(surfaces[1:], start=1):
        zone_names[i] = re.sub(r"^(base|top)[_\- ]*", "", s["name"], flags=re.I)

    # ghép tên (không phân biệt hoa/thường)
    hmap = {_norm(w): w for w in head["Well"]}
    logs2 = {}
    for w, df in logs.items():
        key = _norm(w)
        if key in hmap:
            logs2[hmap[key]] = df
        else:
            notes.append(f"Giếng LAS '{w}' không có trong Well head -> bị loại.")
    miss = [w for w in head["Well"] if w not in logs2]
    if miss:
        notes.append(f"Well head có {len(miss)} giếng chưa có LAS: {', '.join(miss[:8])}")
    head = head[head["Well"].isin(logs2)].reset_index(drop=True)

    proj = Project(logs2, head, surfaces, notes, meta, zone_names)
    if len(surfaces) >= 2:
        d = {s["name"]: sample_surface(s, head["X"].values, head["Y"].values) for s in surfaces}
        ws = pd.DataFrame(d, index=head["Well"].values)
        proj.well_surf = ws
    else:
        notes.append("Cần ≥ 2 bản đồ mặt để chia lớp; chỉ xuất bảng theo độ sâu.")
    proj.meta["dropped_curves"] = dropped
    return proj


def is_discrete(name):
    n = name.lower()
    return any(h in n for h in DISCRETE_HINTS)


def curve_catalog(proj):
    """Bảng curve: số giếng có dữ liệu, số mẫu, loại (rời rạc / liên tục)."""
    rows = {}
    for w, df in proj.logs.items():
        for c in df.columns[1:]:
            n = int(df[c].notna().sum())
            if n:
                r = rows.setdefault(c, {"Curve": c, "Số giếng": 0, "Số mẫu": 0})
                r["Số giếng"] += 1
                r["Số mẫu"] += n
    cat = pd.DataFrame(rows.values())
    if not cat.empty:
        cat["Loại"] = ["Rời rạc" if is_discrete(c) else "Liên tục" for c in cat["Curve"]]
        cat = cat.sort_values(["Loại", "Số mẫu"], ascending=[True, False]).reset_index(drop=True)
    return cat


def facies_codes(proj, facies_col):
    vals = []
    for df in proj.logs.values():
        if facies_col in df:
            vals.append(df[facies_col].dropna().values)
    if not vals:
        return pd.Series(dtype=int)
    v = np.concatenate(vals).astype(int)
    return pd.Series(v).value_counts().sort_index()


# =====================================================================
# 6. QC
# =====================================================================
def build_qc(proj):
    rows = []
    surfs = [s["name"] for s in proj.surfaces]
    for _, h in proj.head.iterrows():
        w = h["Well"]
        df = proj.logs[w]
        ac = df.columns[1:]
        ok = df[ac].notna().any(axis=1).values
        top, base = (df["DEPT"].values[ok].min(), df["DEPT"].values[ok].max()) if ok.any() else (np.nan, np.nan)
        r = {"Well": w, "X": h["X"], "Y": h["Y"], "Log top": top, "Log base": base, "N mẫu": int(ok.sum()),
             "Có địa chấn": any(c in ac and df[c].notna().any() for c in ("RMS", "RAI", "Envelope")),
             "Cảnh báo": []}
        if proj.well_surf is not None:
            sd = proj.well_surf.loc[w, surfs].values.astype(float)
            if np.isnan(sd).any():
                r["Cảnh báo"].append("ngoài vùng phủ bản đồ")
            else:
                sd = np.maximum.accumulate(sd)
                if abs(top - sd[0]) > 1.0:
                    r["Cảnh báo"].append(f"đỉnh log lệch Sea_Bed {top - sd[0]:+.1f} m")
                if base > sd[-1] + 1.0:
                    r["Cảnh báo"].append(f"log sâu hơn mặt đáy {base - sd[-1]:.1f} m")
                th = np.diff(sd)
                for k, t in enumerate(th, start=1):
                    if t < 0.05:
                        r["Cảnh báo"].append(f"lớp {proj.zone_names.get(k, k)} vát nhọn")
            for n, v in zip(surfs, proj.well_surf.loc[w, surfs].values):
                r[n] = v
        rows.append(r)
    qc = pd.DataFrame(rows)
    qc["Cảnh báo"] = qc["Cảnh báo"].apply(lambda L: "; ".join(L))
    qc["Mặc định dùng"] = ~qc["Cảnh báo"].str.contains("ngoài vùng phủ|sâu hơn mặt đáy", regex=True) & (qc["N mẫu"] > 0)
    return qc


# =====================================================================
# 7. BẢNG DỮ LIỆU
# =====================================================================
def build_samples(proj, wells, facies_col=None, sand_codes=(), curves=None):
    """
    Bảng mẫu log: mỗi dòng là một mẫu độ sâu. Cột số (Zone_id=0 là ngoài các lớp).
    Cột: Well, X, Y, Depth, Zone_id, Zone_top, Zone_base, Zone_thick, Z_rel, Z_flat, SAND, <curves...>
    """
    surfs = [s["name"] for s in proj.surfaces]
    parts = []
    for w in wells:
        df = proj.logs[w]
        h = proj.head[proj.head["Well"] == w].iloc[0]
        use = [c for c in df.columns[1:] if (curves is None or c in curves)]
        d = df[["DEPT"] + use].copy()
        d = d[d[use].notna().any(axis=1)].rename(columns={"DEPT": "Depth"})
        if d.empty:
            continue
        d.insert(0, "Well", w)
        d.insert(1, "X", h["X"])
        d.insert(2, "Y", h["Y"])
        if proj.well_surf is not None:
            sd = proj.well_surf.loc[w, surfs].values.astype(float)
            if np.isnan(sd).any():
                zid = np.zeros(len(d), int)
                top = base = np.full(len(d), np.nan)
            else:
                sd = np.maximum.accumulate(sd)
                idx = np.searchsorted(sd, d["Depth"].values, side="right")
                valid = (idx >= 1) & (idx <= len(sd) - 1)
                zid = np.where(valid, idx, 0)
                top = np.where(valid, sd[np.clip(idx - 1, 0, len(sd) - 1)], np.nan)
                base = np.where(valid, sd[np.clip(idx, 0, len(sd) - 1)], np.nan)
        else:
            zid, top, base = np.zeros(len(d), int), np.full(len(d), np.nan), np.full(len(d), np.nan)
        d["Zone_id"], d["Zone_top"], d["Zone_base"] = zid, top, base
        d["Zone_thick"] = d["Zone_base"] - d["Zone_top"]
        d["Z_rel"] = (d["Depth"] - d["Zone_top"]) / d["Zone_thick"].where(d["Zone_thick"] > 0)
        parts.append(d)
    if not parts:
        raise ValueError("Không có mẫu log hợp lệ cho các giếng đã chọn.")
    S = pd.concat(parts, ignore_index=True)
    mean_th = S[S["Zone_id"] > 0].groupby("Zone_id")["Zone_thick"].mean()
    S["Z_flat"] = S["Z_rel"] * S["Zone_id"].map(mean_th)
    if facies_col and facies_col in S and len(sand_codes) > 0:
        f = S[facies_col]
        S["SAND"] = np.where(f.notna(), f.isin(list(sand_codes)).astype(float), np.nan)
    return S


def resample_samples(S, step):
    """Gộp mẫu theo bin `step` (m) trong từng giếng-lớp: trung bình các cột số. step<=0: giữ nguyên."""
    if not step or step <= 0:
        return S
    d = S.copy()
    d["_bin"] = np.floor((d["Depth"] - d.groupby(["Well", "Zone_id"])["Depth"].transform("min")) / step).astype(int)
    num = d.select_dtypes(include=[np.number]).columns.difference(["_bin"])
    g = d.groupby(["Well", "Zone_id", "_bin"], as_index=False)
    out = g[list(num)].mean()
    return out.drop(columns="_bin")


def build_zone_summary(proj, S, facies_col=None, min_cover=0.6, min_thick=0.5):
    """
    Tóm tắt theo (giếng, lớp): thickness, NTG (tỉ lệ cát), tỉ lệ từng facies, trung bình các curve liên tục.
    Zone_id = 0 -> toàn bộ cột (từ mặt nông nhất đến mặt sâu nhất).
    """
    surfs = [s["name"] for s in proj.surfaces]
    cont = [c for c in S.columns if c not in ("Well", "X", "Y", "Depth", "Zone_id", "Zone_top", "Zone_base",
                                              "Zone_thick", "Z_rel", "Z_flat", "SAND") and not is_discrete(c)]
    codes = sorted(S[facies_col].dropna().astype(int).unique()) if facies_col and facies_col in S else []
    steps = [np.median(np.diff(df["DEPT"].values)) for df in proj.logs.values() if len(df) > 2]
    step = float(np.median(steps)) if steps else 0.1
    rows = []
    for w, g in S.groupby("Well"):
        gin = g[g["Zone_id"] > 0]
        if gin.empty:
            continue
        sd = proj.well_surf.loc[w, surfs].values.astype(float)
        sd = np.maximum.accumulate(sd)
        units = [(k, gin[gin["Zone_id"] == k], float(sd[k] - sd[k - 1]), float(sd[k - 1]), float(sd[k]))
                 for k in range(1, len(sd))]
        units.append((0, gin, float(sd[-1] - sd[0]), float(sd[0]), float(sd[-1])))
        for k, gg, th, top, base in units:
            if th < min_thick or len(gg) == 0:
                continue
            cover = min(len(gg) * step / th, 1.0)
            if cover < min_cover - 0.01:  # dung sai 1%: độ phủ thực tế thường 0.997–0.999 chứ không đúng 1.0
                continue
            r = {"Well": w, "X": gg["X"].iloc[0], "Y": gg["Y"].iloc[0], "Zone_id": k,
                 "Zone": proj.zone_names.get(k, str(k)), "Z_mid": 0.5 * (top + base),
                 "Thickness": th, "N_samples": len(gg), "Coverage": cover}
            if "SAND" in gg:
                r["NTG"] = float(gg["SAND"].mean())
            for c in codes:
                r[f"P_facies_{c}"] = float((gg[facies_col] == c).sum() / max(gg[facies_col].notna().sum(), 1))
            for c in cont:
                r[f"{safe_name(c)}_mean"] = float(gg[c].mean())
            rows.append(r)
    cols = ["Well", "X", "Y", "Zone_id", "Zone", "Z_mid", "Thickness", "N_samples", "Coverage"]
    return pd.DataFrame(rows) if rows else pd.DataFrame(columns=cols)


def numeric_table(df):
    """Bỏ cột chữ để đưa vào luồng số của app."""
    return df.select_dtypes(include=[np.number]).copy()

"""
report_generator.py - Xuất báo cáo phân tích địa thống kê dầu khí chuyên nghiệp (.docx)
Hỗ trợ 2 ngôn ngữ độc lập: Tiếng Việt ("vi") và Tiếng Anh ("en").
Định dạng: Times New Roman, bảng biểu chuẩn kỹ thuật, hình ảnh 300 DPI nhúng trực tiếp.
"""
import io
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Cm, Inches, Pt, RGBColor

import geostat_core as gc

NAVY = RGBColor(0x1B, 0x36, 0x5D)
SLATE = RGBColor(0x4A, 0x55, 0x68)
DARK = RGBColor(0x1A, 0x20, 0x2C)

TEXTS = {
    "vi": {
        "title": "BÁO CÁO PHÂN TÍCH ĐỊA THỐNG KÊ VÀ MÔ HÌNH HÓA VỈA",
        "subtitle": "Hệ thống PyGeoStat – Đánh giá cấu trúc không gian, Nội suy & Mô phỏng trữ lượng",
        "meta_project": "Dự án / Bộ dữ liệu",
        "meta_var": "Biến mục tiêu",
        "meta_date": "Ngày lập báo cáo",
        "meta_samples": "Số điểm mẫu hợp lệ (2D)",
        "meta_model": "Mô hình Variogram chính",
        "sec1": "1. TỔNG QUAN DỮ LIỆU & HIỆU CHỈNH CỤM MẪU (CELL DECLUSTERING)",
        "sec2": "2. THỐNG KÊ MÔ TẢ & CHUẨN HÓA PHÂN PHỐI",
        "sec3": "3. PHÂN TÍCH VARIOGRAM (ĐẲNG HƯỚNG, DỊ HƯỚNG 2D & 3D)",
        "sec4": "4. KHỚP MÔ HÌNH & ĐÁNH GIÁ CHÉO (LEAVE-ONE-OUT CROSS-VALIDATION)",
        "sec5": "5. BẢN ĐỒ NỘI SUY KHÔNG GIAN (ORDINARY KRIGING & TÍCH HỢP ĐỊA CHẤN)",
        "sec6": "6. MÔ PHỎNG NGẪU NHIÊN (SGS) & ĐÁNH GIÁ TRỮ LƯỢNG (P90 / P50 / P10)",
        "sec7": "7. KẾT LUẬN KỸ THUẬT & KHUYẾN NGHỊ",
        "tbl_stat_h": ["Thông số thống kê", "Giá trị"],
        "tbl_decl_h": ["Chỉ tiêu", "Chưa hiệu chỉnh (Naive)", "Sau Declustering", "Chênh lệch (%)"],
        "tbl_vol_h": ["Cấp trữ lượng (SPE-PRMS)", "Trữ lượng (m³)", "Trữ lượng (MMSTB)", "Ý nghĩa xác suất"],
        "p90_desc": "Tin cậy 90% (thực tế ≥ giá trị này)",
        "p50_desc": "Ước lượng tốt nhất (Trung vị)",
        "p10_desc": "Lạc quan 10% (thực tế ≥ giá trị này)",
        "mean_desc": "Giá trị kỳ vọng trung bình",
        "fig_loc": "Hình 1. Bản đồ vị trí mẫu và đường cong Cell Declustering.",
        "fig_hist": "Hình 2. Biểu đồ tần suất (trước/sau biến đổi) và đồ thị Q-Q Plot.",
        "fig_vario": "Hình 3. Semivariogram thực nghiệm và các mô hình lý thuyết.",
        "fig_aniso": "Hình 4. So sánh Variogram dị hướng 2D (Phương chính vs Phương phụ).",
        "fig_3d": "Hình 5. Variogram 3D theo phương ngang và phương đứng.",
        "fig_ok": "Hình 6. Bản đồ ước lượng Ordinary Kriging và độ lệch chuẩn bất định.",
        "fig_sec": "Hình 7. Bản đồ nội suy tích hợp thuộc tính địa chấn (KED / Co-Kriging).",
        "fig_sgs": "Hình 8. Kết quả mô phỏng SGS (E-type, P90, P50, P10) và phân bố trữ lượng STOIIP.",
        "footer": "PyGeoStat – Báo cáo Địa thống kê Dầu khí",
    },
    "en": {
        "title": "GEOSTATISTICAL ANALYSIS & RESERVOIR MODELING REPORT",
        "subtitle": "PyGeoStat Platform – Spatial Continuity, Estimation & Probabilistic Volumetrics",
        "meta_project": "Project / Dataset",
        "meta_var": "Target Property",
        "meta_date": "Report Date",
        "meta_samples": "Valid Sample Count (2D)",
        "meta_model": "Selected Variogram Model",
        "sec1": "1. DATA OVERVIEW & CELL DECLUSTERING",
        "sec2": "2. EXPLORATORY STATISTICS & NORMALITY TRANSFORMATION",
        "sec3": "3. VARIOGRAM ANALYSIS (ISOTROPIC, 2D ANISOTROPIC & 3D)",
        "sec4": "4. MODEL FITTING & LEAVE-ONE-OUT CROSS-VALIDATION",
        "sec5": "5. SPATIAL ESTIMATION (ORDINARY KRIGING & SEISMIC INTEGRATION)",
        "sec6": "6. SEQUENTIAL GAUSSIAN SIMULATION (SGS) & VOLUMETRICS (P90 / P50 / P10)",
        "sec7": "7. ENGINEERING CONCLUSIONS & RECOMMENDATIONS",
        "tbl_stat_h": ["Statistic", "Value"],
        "tbl_decl_h": ["Metric", "Naive (Unweighted)", "Declustered", "Difference (%)"],
        "tbl_vol_h": ["SPE-PRMS Category", "STOIIP (m³)", "STOIIP (MMSTB)", "Probability Meaning"],
        "p90_desc": "90% probability that actual volume ≥ value",
        "p50_desc": "Best Estimate (Median)",
        "p10_desc": "10% probability that actual volume ≥ value",
        "mean_desc": "Expected Arithmetic Mean",
        "fig_loc": "Figure 1. Sample location map and Cell Declustering optimization curve.",
        "fig_hist": "Figure 2. Original vs. transformed histograms and Normal Q-Q plot.",
        "fig_vario": "Figure 3. Experimental semivariogram and fitted theoretical models.",
        "fig_aniso": "Figure 4. 2D Directional (Anisotropic) variograms: Major vs. Minor axes.",
        "fig_3d": "Figure 5. 3D Variogram analysis: Horizontal vs. Vertical continuity.",
        "fig_ok": "Figure 6. Ordinary Kriging estimation map and Kriging standard deviation.",
        "fig_sec": "Figure 7. Seismic-integrated estimation map (KED / Collocated Co-Kriging).",
        "fig_sgs": "Figure 8. SGS maps (E-type, P90, P50, P10) and STOIIP volumetric distribution.",
        "footer": "PyGeoStat – Petroleum Geostatistics Report",
    },
}


# =====================================================================
# TIỆN ÍCH ĐỊNH DẠNG WORD
# =====================================================================
def _set_cell_bg(cell, hex_color):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{hex_color}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def _set_table_borders(table):
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="6" w:space="0" w:color="1B365D"/>'
        '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="1B365D"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="CBD5E0"/>'
        '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        '</w:tblBorders>'
    )
    tblPr.append(borders)


def _add_page_number(run):
    fldChar1 = OxmlElement("w:fldChar")
    fldChar1.set(qn("w:fldCharType"), "begin")
    instrText = OxmlElement("w:instrText")
    instrText.set(qn("xml:space"), "preserve")
    instrText.text = "PAGE"
    fldChar2 = OxmlElement("w:fldChar")
    fldChar2.set(qn("w:fldCharType"), "end")
    run._r.append(fldChar1)
    run._r.append(instrText)
    run._r.append(fldChar2)


def _style_doc(doc, lang):
    for sec in doc.sections:
        sec.top_margin = Cm(2.0)
        sec.bottom_margin = Cm(2.0)
        sec.left_margin = Cm(2.5)
        sec.right_margin = Cm(2.0)
        # Footer
        fp = sec.footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r1 = fp.add_run(f"{TEXTS[lang]['footer']}  |  ")
        r1.font.name = "Times New Roman"
        r1.font.size = Pt(9.5)
        r1.font.color.rgb = SLATE
        r2 = fp.add_run()
        r2.font.name = "Times New Roman"
        r2.font.size = Pt(9.5)
        r2.font.color.rgb = SLATE
        _add_page_number(r2)

    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(12)
    normal.font.color.rgb = DARK
    normal.paragraph_format.line_spacing = 1.15
    normal.paragraph_format.space_after = Pt(6)


def _add_heading(doc, text):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    run.bold = True
    run.font.name = "Times New Roman"
    run.font.size = Pt(13)
    run.font.color.rgb = NAVY
    # Đường kẻ mảnh dưới tiêu đề
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="6" w:space="3" w:color="1B365D"/></w:pBdr>'
    )
    p._p.get_or_add_pPr().append(pBdr)
    return p


def _add_table(doc, headers, rows):
    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    _set_table_borders(tbl)

    # Header
    hdr_cells = tbl.rows[0].cells
    for i, h in enumerate(headers):
        _set_cell_bg(hdr_cells[i], "1B365D")
        p = hdr_cells[i].paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(3)
        p.paragraph_format.space_after = Pt(3)
        r = p.add_run(str(h))
        r.bold = True
        r.font.name = "Times New Roman"
        r.font.size = Pt(10.5)
        r.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)

    # Body
    for r_idx, row in enumerate(rows):
        cells = tbl.rows[r_idx + 1].cells
        bg = "F7FAFC" if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, val in enumerate(row):
            _set_cell_bg(cells[c_idx], bg)
            p = cells[c_idx].paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.RIGHT
            p.paragraph_format.space_before = Pt(2.5)
            p.paragraph_format.space_after = Pt(2.5)
            r = p.add_run(str(val))
            r.font.name = "Times New Roman"
            r.font.size = Pt(10.5)
    doc.add_paragraph().paragraph_format.space_after = Pt(2)


def _fig_to_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=220, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    buf.seek(0)
    return buf


def _add_figure(doc, fig, caption, width_in=6.2):
    buf = _fig_to_bytes(fig)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(buf, width=Inches(width_in))

    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.paragraph_format.space_after = Pt(10)
    r = cp.add_run(caption)
    r.italic = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(10.5)
    r.font.color.rgb = SLATE


# =====================================================================
# VẼ BIỂU ĐỒ MATPLOTLIB (300 DPI SẠCH ĐẸP)
# =====================================================================
def _plot_loc_declust(xy, z_raw, declust, vcol, lang):
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.0))
    sc = axes[0].scatter(xy[:, 0], xy[:, 1], c=z_raw, cmap="viridis", s=26, edgecolors="k", lw=0.4)
    plt.colorbar(sc, ax=axes[0], label=vcol)
    axes[0].set_title("Vị trí mẫu" if lang == "vi" else "Sample Locations", fontsize=10, fontweight="bold")
    axes[0].set_xlabel("X")
    axes[0].set_ylabel("Y")
    axes[0].set_aspect("equal", adjustable="box")

    if declust is not None:
        axes[1].plot(declust["cell_sizes"], declust["means"], "-o", ms=4, color="#1B365D")
        axes[1].axvline(declust["opt_size"], color="crimson", ls="--",
                        label=f"Opt L = {declust['opt_size']:.1f}")
        axes[1].axhline(declust["naive_mean"], color="gray", ls=":",
                        label=f"Naive = {declust['naive_mean']:.4g}")
        axes[1].set_title("Cell Declustering", fontsize=10, fontweight="bold")
        axes[1].set_xlabel("Kích thước ô (L)" if lang == "vi" else "Cell Size (L)")
        axes[1].set_ylabel("Trung bình trọng số" if lang == "vi" else "Declustered Mean")
        axes[1].legend(fontsize=8)
        axes[1].grid(alpha=0.3)
    else:
        axes[1].axis("off")
    fig.tight_layout()
    return fig


def _plot_hist_qq(z_raw, z_tr, vcol, lang):
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4))
    axes[0].hist(z_raw, bins=22, color="#4C78A8", edgecolor="white")
    axes[0].set_title(("Phân bố gốc" if lang == "vi" else "Raw Histogram") + f" ({vcol})", fontsize=9.5)
    axes[1].hist(z_tr, bins=22, color="#54A24B", edgecolor="white")
    axes[1].set_title("Sau biến đổi" if lang == "vi" else "Transformed Histogram", fontsize=9.5)
    (osm, osr), (sl, ic, _) = stats.probplot(z_tr, dist="norm")
    axes[2].scatter(osm, osr, s=14, color="#1B365D", alpha=0.75)
    axes[2].plot([osm.min(), osm.max()], [ic + sl * osm.min(), ic + sl * osm.max()], "r-", lw=1.4)
    axes[2].set_title("Normal Q-Q Plot", fontsize=9.5)
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def _plot_vario(lags, gam, fit_params, best_model, max_dist, z_var, lang):
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    ax.scatter(lags, gam, color="black", s=38, zorder=5,
               label="Thực nghiệm" if lang == "vi" else "Experimental")
    hh = np.linspace(1e-6, max_dist, 250)
    for name, p in fit_params.items():
        lw = 2.5 if name == best_model else 1.3
        ax.plot(hh, gc.gamma_model(name, p, hh), lw=lw, label=name)
    ax.axhline(z_var, color="gray", ls=":", label="Phương sai mẫu" if lang == "vi" else "Sample Variance")
    ax.set_xlabel("Khoảng cách (h)" if lang == "vi" else "Lag Distance (h)")
    ax.set_ylabel("γ(h)")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def _plot_aniso(aniso, lang):
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    hh = np.linspace(1e-6, aniso["max_dist"], 200)
    ax.scatter(aniso["maj_lags"], aniso["maj_gam"], color="#1B365D", s=36,
               label=f"Major ({aniso['azimuth']}°)")
    if aniso["maj_p"] is not None:
        ax.plot(hh, gc.gamma_model(aniso["model"], aniso["maj_p"], hh), color="#1B365D", lw=2)
    ax.scatter(aniso["min_lags"], aniso["min_gam"], color="#D9534F", s=36, marker="s",
               label=f"Minor ({(aniso['azimuth'] + 90) % 180}°)")
    if aniso["min_p"] is not None:
        ax.plot(hh, gc.gamma_model(aniso["model"], aniso["min_p"], hh), color="#D9534F", lw=2, ls="--")
    ax.set_xlabel("Khoảng cách (h)" if lang == "vi" else "Lag Distance (h)")
    ax.set_ylabel("γ(h)")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=9)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def _plot_3d(v3d, lang):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    hl, hg, _ = v3d["horiz"]
    vl, vg, _ = v3d["vert"]
    axes[0].scatter(hl, hg, color="#1B365D", s=35)
    if v3d.get("p_h") is not None:
        hh = np.linspace(1e-6, v3d["max_dist_h"], 200)
        axes[0].plot(hh, gc.gamma_model(v3d["model"], v3d["p_h"], hh), color="#1B365D", lw=2)
    axes[0].set_title("Phương ngang (Horizontal)" if lang == "vi" else "Horizontal Variogram", fontsize=10)
    axes[0].set_xlabel("h_xy")
    axes[0].set_ylabel("γ(h)")
    axes[0].set_ylim(bottom=0)
    axes[0].grid(alpha=0.3)

    axes[1].scatter(vl, vg, color="#2E7D32", s=35)
    if v3d.get("p_v") is not None:
        hv = np.linspace(1e-6, v3d["max_dist_v"], 200)
        axes[1].plot(hv, gc.gamma_model(v3d["model"], v3d["p_v"], hv), color="#2E7D32", lw=2)
    axes[1].set_title("Phương đứng (Vertical)" if lang == "vi" else "Vertical Variogram", fontsize=10)
    axes[1].set_xlabel("h_z")
    axes[1].set_ylabel("γ(h)")
    axes[1].set_ylim(bottom=0)
    axes[1].grid(alpha=0.3)
    fig.tight_layout()
    return fig


def _plot_maps(gx, gy, E, V, xy, vcol, title_l, title_r):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    im0 = axes[0].pcolormesh(gx, gy, E, shading="auto", cmap="viridis")
    axes[0].scatter(xy[:, 0], xy[:, 1], c="white", edgecolors="k", s=14, lw=0.5)
    plt.colorbar(im0, ax=axes[0], label=vcol)
    axes[0].set_title(title_l, fontsize=10, fontweight="bold")
    axes[0].set_aspect("equal", adjustable="box")

    im1 = axes[1].pcolormesh(gx, gy, np.sqrt(np.maximum(V, 0)), shading="auto", cmap="YlOrRd")
    axes[1].scatter(xy[:, 0], xy[:, 1], c="white", edgecolors="k", s=12, lw=0.5)
    plt.colorbar(im1, ax=axes[1], label="Std")
    axes[1].set_title(title_r, fontsize=10, fontweight="bold")
    axes[1].set_aspect("equal", adjustable="box")
    fig.tight_layout()
    return fig


def _plot_sgs(sgs_res, vol_res, vcol, lang):
    gx, gy = sgs_res["gx"], sgs_res["gy"]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.6))
    panels = [
        (sgs_res["etype"], "E-type Mean"),
        (sgs_res["p90_map"], "P90 Map (Conservative)"),
        (sgs_res["p10_map"], "P10 Map (Optimistic)"),
    ]
    for ax, (Z, tt) in zip(axes.ravel()[:3], panels):
        im = ax.pcolormesh(gx, gy, Z, shading="auto", cmap="viridis")
        plt.colorbar(im, ax=ax, label=vcol)
        ax.set_title(tt, fontsize=9.5, fontweight="bold")
        ax.set_aspect("equal", adjustable="box")

    ax_h = axes[1, 1]
    if vol_res is not None:
        vals = vol_res["stoiip_mmstb"]
        ax_h.hist(vals, bins=18, color="#2B6CB0", edgecolor="white", alpha=0.85)
        ax_h.axvline(vol_res["P90_mmstb"], color="#D9534F", ls="--", lw=1.6,
                     label=f"P90 = {vol_res['P90_mmstb']:.2f}")
        ax_h.axvline(vol_res["P50_mmstb"], color="#1A202C", ls="-", lw=1.8,
                     label=f"P50 = {vol_res['P50_mmstb']:.2f}")
        ax_h.axvline(vol_res["P10_mmstb"], color="#2E7D32", ls="--", lw=1.6,
                     label=f"P10 = {vol_res['P10_mmstb']:.2f}")
        ax_h.set_title("Phân bố STOIIP (MMSTB)" if lang == "vi" else "STOIIP Distribution (MMSTB)",
                       fontsize=9.5, fontweight="bold")
        ax_h.set_xlabel("MMSTB")
        ax_h.legend(fontsize=8)
        ax_h.grid(alpha=0.25)
    else:
        im = ax_h.pcolormesh(gx, gy, sgs_res["std"], shading="auto", cmap="YlOrRd")
        plt.colorbar(im, ax=ax_h, label="SGS Std")
        ax_h.set_title("SGS Standard Deviation", fontsize=9.5, fontweight="bold")
        ax_h.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    return fig


# =====================================================================
# HÀM CHÍNH TẠO FILE DOCX (TRẢ VỀ BYTES)
# =====================================================================
def build_report_docx(ctx: dict, lang: str = "vi") -> bytes:
    """
    ctx chứa toàn bộ kết quả từ phiên làm việc Streamlit:
      project_name, vcol, info, xy, z_raw, z_tr, tname, nm_raw, nm_tr,
      declust (optional), lags, gam, fit_tab, fit_params, best_model, max_dist,
      aniso (optional), v3d (optional), krig (optional), sec_krig (optional),
      sgs (optional), vol (optional)
    """
    T = TEXTS[lang]
    doc = Document()
    _style_doc(doc, lang)

    # --- TIÊU ĐỀ ---
    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_after = Pt(3)
    r = p_title.add_run(T["title"])
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(16)
    r.font.color.rgb = NAVY

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_after = Pt(12)
    rs = p_sub.add_run(T["subtitle"])
    rs.italic = True
    rs.font.name = "Times New Roman"
    rs.font.size = Pt(11)
    rs.font.color.rgb = SLATE

    # Bảng thông tin chung
    meta_rows = [
        [T["meta_project"], ctx.get("project_name", "Reservoir Study")],
        [T["meta_var"], ctx["vcol"]],
        [T["meta_date"], datetime.now().strftime("%d/%m/%Y %H:%M")],
        [T["meta_samples"], f"{ctx['info']['n']} (Raw: {ctx['info']['n_raw']}, Removed: {ctx['info']['n_removed']})"],
        [T["meta_model"], ctx["best_model"]],
    ]
    _add_table(doc, ["Thông tin" if lang == "vi" else "Parameter",
                     "Chi tiết" if lang == "vi" else "Details"], meta_rows)

    # --- MỤC 1: DỮ LIỆU & DECLUSTERING ---
    _add_heading(doc, T["sec1"])
    decl = ctx.get("declust")
    if decl is not None:
        diff_m = (decl["declust_mean"] - decl["naive_mean"]) / (abs(decl["naive_mean"]) or 1.0) * 100
        diff_s = (decl["declust_std"] - decl["naive_std"]) / (abs(decl["naive_std"]) or 1.0) * 100
        if lang == "vi":
            doc.add_paragraph(
                f"Để giảm sai lệch thống kê do mật độ giếng tập trung không đều, phương pháp Cell Declustering "
                f"(đa dịch gốc) đã xác định kích thước ô tối ưu L = {decl['opt_size']:.1f}. "
                f"Giá trị trung bình hiệu chỉnh thay đổi từ {decl['naive_mean']:.4g} sang {decl['declust_mean']:.4g} "
                f"({diff_m:+.2f}%)."
            )
        else:
            doc.add_paragraph(
                f"To mitigate preferential sampling bias from clustered wells, multi-origin Cell Declustering "
                f"identified an optimal cell size of L = {decl['opt_size']:.1f}. "
                f"The declustered mean shifted from {decl['naive_mean']:.4g} to {decl['declust_mean']:.4g} "
                f"({diff_m:+.2f}%)."
            )
        _add_table(doc, T["tbl_decl_h"], [
            ["Mean", f"{decl['naive_mean']:.5g}", f"{decl['declust_mean']:.5g}", f"{diff_m:+.2f}%"],
            ["Std Dev", f"{decl['naive_std']:.5g}", f"{decl['declust_std']:.5g}", f"{diff_s:+.2f}%"],
        ])
    else:
        doc.add_paragraph(
            "Dữ liệu mẫu đã được làm sạch giá trị khuyết và gộp các điểm trùng tọa độ." if lang == "vi"
            else "Sample data was cleaned for null values and merged at duplicate coordinates."
        )
    _add_figure(doc, _plot_loc_declust(ctx["xy"], ctx["z_raw"], decl, ctx["vcol"], lang), T["fig_loc"])

    # --- MỤC 2: THỐNG KÊ & CHUẨN HÓA ---
    _add_heading(doc, T["sec2"])
    desc = gc.describe(ctx["z_raw"], decl["weights"] if decl else None)
    stat_rows = [[k, f"{v:.5g}" if isinstance(v, float) else str(v)] for k, v in desc.items()]
    _add_table(doc, T["tbl_stat_h"], stat_rows)

    nm1, nm2 = ctx["nm_raw"], ctx["nm_tr"]
    if lang == "vi":
        doc.add_paragraph(
            f"Kiểm định Shapiro-Wilk dữ liệu gốc: W = {nm1['W']:.4f}, p = {nm1['p']:.4g}, Skewness = {nm1['skew']:.3f}. "
            f"Phép biến đổi áp dụng: {ctx['tname']} (sau biến đổi: W = {nm2['W']:.4f}, p = {nm2['p']:.4g})."
        )
    else:
        doc.add_paragraph(
            f"Shapiro-Wilk test on raw data: W = {nm1['W']:.4f}, p = {nm1['p']:.4g}, Skewness = {nm1['skew']:.3f}. "
            f"Applied transformation: {ctx['tname']} (post-transform: W = {nm2['W']:.4f}, p = {nm2['p']:.4g})."
        )
    _add_figure(doc, _plot_hist_qq(ctx["z_raw"], ctx["z_tr"], ctx["vcol"], lang), T["fig_hist"])

    # --- MỤC 3: VARIOGRAM ---
    _add_heading(doc, T["sec3"])
    _add_figure(
        doc,
        _plot_vario(ctx["lags"], ctx["gam"], ctx["fit_params"], ctx["best_model"],
                    ctx["max_dist"], float(np.var(ctx["z_tr"], ddof=1)), lang),
        T["fig_vario"], width_in=5.8,
    )

    aniso = ctx.get("aniso")
    if aniso is not None:
        if lang == "vi":
            doc.add_paragraph(
                f"Phân tích dị hướng 2D theo góc phương vị chính {aniso['azimuth']}° (tolerance ±{aniso['tol']}°): "
                f"Range phương chính a_max = {aniso['a_maj']:.1f}, phương phụ a_min = {aniso['a_min']:.1f}, "
                f"tỉ số dị hướng = {aniso['ratio']:.2f}."
            )
        else:
            doc.add_paragraph(
                f"2D Directional analysis at major azimuth {aniso['azimuth']}° (tolerance ±{aniso['tol']}°): "
                f"Major range a_max = {aniso['a_maj']:.1f}, Minor range a_min = {aniso['a_min']:.1f}, "
                f"Anisotropy ratio = {aniso['ratio']:.2f}."
            )
        _add_figure(doc, _plot_aniso(aniso, lang), T["fig_aniso"], width_in=5.8)

    v3d = ctx.get("v3d")
    if v3d is not None:
        ah = v3d["p_h"][2] if v3d.get("p_h") is not None else np.nan
        av = v3d["p_v"][2] if v3d.get("p_v") is not None else np.nan
        rat3d = ah / av if (np.isfinite(ah) and np.isfinite(av) and av > 0) else np.nan
        if lang == "vi":
            doc.add_paragraph(
                f"Phân tích Variogram 3D: Range phương ngang a_h = {ah:.1f}, Range phương đứng a_v = {av:.2f}, "
                f"tỉ số bất đẳng hướng ngang/đứng (a_h/a_v) = {rat3d:.1f}."
            )
        else:
            doc.add_paragraph(
                f"3D Variogram analysis: Horizontal range a_h = {ah:.1f}, Vertical range a_v = {av:.2f}, "
                f"Horizontal-to-Vertical anisotropy ratio (a_h/a_v) = {rat3d:.1f}."
            )
        _add_figure(doc, _plot_3d(v3d, lang), T["fig_3d"])

    # --- MỤC 4: KHỚP MÔ HÌNH & CROSS-VALIDATION ---
    _add_heading(doc, T["sec4"])
    ft = ctx["fit_tab"]
    cols_show = ["Mô hình", "Nugget", "Sill", "Range", "Nugget/Sill (%)", "R²", "CV RMSE", "MSDR"]
    hdr_show = cols_show if lang == "vi" else ["Model", "Nugget", "Sill", "Range", "Nugget/Sill (%)", "R²", "CV RMSE", "MSDR"]
    rows_cv = []
    for _, r in ft.iterrows():
        rows_cv.append([
            str(r["Mô hình"]), f"{r['Nugget']:.4g}", f"{r['Sill']:.4g}", (f"{r['Range']:.1f}" if np.isfinite(r["Range"]) else "N/A"),
            f"{r['Nugget/Sill (%)']:.1f}%", f"{r['R²']:.3f}", f"{r['CV RMSE']:.4g}", f"{r['MSDR']:.3f}",
        ])
    _add_table(doc, hdr_show, rows_cv)

    # --- MỤC 5: BẢN ĐỒ KRIGING & ĐỊA CHẤN ---
    _add_heading(doc, T["sec5"])
    krig = ctx.get("krig")
    if krig is not None:
        _add_figure(
            doc,
            _plot_maps(krig["gx"], krig["gy"], krig["E"], krig["V"], ctx["xy"], ctx["vcol"],
                       f"Ordinary Kriging ({krig['model']})",
                       "Độ lệch chuẩn Kriging" if lang == "vi" else "Kriging Std Dev"),
            T["fig_ok"],
        )
    else:
        doc.add_paragraph(
            "Chưa chạy bước nội suy Ordinary Kriging trong phiên làm việc." if lang == "vi"
            else "Ordinary Kriging was not executed in this session."
        )

    sec_k = ctx.get("sec_krig")
    if sec_k is not None:
        if lang == "vi":
            doc.add_paragraph(
                f"Nội suy tích hợp thuộc tính phụ ({sec_k['scol']}) bằng phương pháp {sec_k['method']} "
                f"(hệ số tương quan Pearson r = {sec_k['rho']:.3f})."
            )
        else:
            doc.add_paragraph(
                f"Secondary attribute ({sec_k['scol']}) integrated via {sec_k['method']} "
                f"(Pearson correlation r = {sec_k['rho']:.3f})."
            )
        _add_figure(
            doc,
            _plot_maps(sec_k["gx"], sec_k["gy"], sec_k["E"], sec_k["V"], ctx["xy"], ctx["vcol"],
                       f"{sec_k['method']} ({sec_k['scol']})",
                       "Độ lệch chuẩn ước lượng" if lang == "vi" else "Estimation Std Dev"),
            T["fig_sec"],
        )

    # --- MỤC 6: SGS & TRỮ LƯỢNG ---
    sgs = ctx.get("sgs")
    vol = ctx.get("vol")
    if sgs is not None:
        _add_heading(doc, T["sec6"])
        if lang == "vi":
            doc.add_paragraph(
                f"Đã thực hiện {sgs['n_real']} mô phỏng Sequential Gaussian Simulation (SGS) trong không gian Normal Score "
                f"nhằm định lượng độ bất định không gian của {ctx['vcol']}."
            )
        else:
            doc.add_paragraph(
                f"Executed {sgs['n_real']} equiprobable Sequential Gaussian Simulation (SGS) realizations in Normal Score "
                f"space to quantify spatial uncertainty of {ctx['vcol']}."
            )
        if vol is not None:
            _add_table(doc, T["tbl_vol_h"], [
                ["P90 (Proved / Low)", f"{vol['P90_m3']:,.0f}", f"{vol['P90_mmstb']:.3f}", T["p90_desc"]],
                ["P50 (Best Estimate)", f"{vol['P50_m3']:,.0f}", f"{vol['P50_mmstb']:.3f}", T["p50_desc"]],
                ["P10 (Optimistic / High)", f"{vol['P10_m3']:,.0f}", f"{vol['P10_mmstb']:.3f}", T["p10_desc"]],
                ["Mean", f"{vol['Mean_m3']:,.0f}", f"{vol['Mean_mmstb']:.3f}", T["mean_desc"]],
            ])
        _add_figure(doc, _plot_sgs(sgs, vol, ctx["vcol"], lang), T["fig_sgs"])

    # --- MỤC 7: KẾT LUẬN TỰ ĐỘNG ---
    _add_heading(doc, T["sec7"])
    best_row = ft.iloc[0]
    ns_ratio = best_row["Nugget/Sill (%)"]
    msdr = best_row["MSDR"]
    bullets = []
    if lang == "vi":
        dep_txt = "mạnh (<25%)" if ns_ratio < 25 else ("trung bình (25–75%)" if ns_ratio <= 75 else "yếu (>75%)")
        if best_row["Mô hình"] == "Pure Nugget":
            bullets.append(
                f"Cấu trúc không gian: Pure Nugget được chọn làm mô hình cơ sở (CV RMSE = {best_row['CV RMSE']:.4g}). "
                "Các mô hình cấu trúc không cải thiện đủ năng lực dự báo so với mô hình cơ sở; vì vậy chưa có bằng chứng đáng tin cậy về tính liên tục không gian trong phạm vi dữ liệu và cấu hình phân tích hiện tại. Range không được xác định."
            )
        else:
            bullets.append(
                f"Cấu trúc không gian: Mô hình {best_row['Mô hình']} được chấp nhận sau khi cải thiện so với Pure Nugget "
                f"(CV RMSE = {best_row['CV RMSE']:.4g}, MSDR = {msdr:.3f}). Tỉ lệ Nugget/Sill = {ns_ratio:.1f}% "
                f"cho thấy tính phụ thuộc không gian ở mức {dep_txt}."
            )
        if aniso is not None and aniso["ratio"] >= 1.3:
            bullets.append(
                f"Dị hướng trầm tích: Tỉ số dị hướng {aniso['ratio']:.2f} theo phương {aniso['azimuth']}° "
                f"phản ánh rõ hướng phát triển ưu thế của tướng vỉa; cần giữ nguyên tham số dị hướng khi đặt giếng khai thác."
            )
        if vol is not None:
            u_ratio = vol["P10_mmstb"] / max(vol["P90_mmstb"], 1e-9)
            bullets.append(
                f"Bất định trữ lượng: STOIIP dao động từ P90 = {vol['P90_mmstb']:.2f} MMSTB đến P10 = {vol['P10_mmstb']:.2f} MMSTB "
                f"(P50 = {vol['P50_mmstb']:.2f} MMSTB, tỉ số P10/P90 = {u_ratio:.2f})."
            )
    else:
        dep_txt = "strong (<25%)" if ns_ratio < 25 else ("moderate (25–75%)" if ns_ratio <= 75 else "weak (>75%)")
        if best_row["Mô hình"] == "Pure Nugget":
            bullets.append(
                f"Spatial Structure: Pure Nugget was retained as the baseline model (CV RMSE = {best_row['CV RMSE']:.4g}). "
                "The structural models did not provide sufficient predictive improvement over the baseline; therefore, the current data and analysis settings do not provide reliable evidence of spatial continuity. Range is not defined."
            )
        else:
            bullets.append(
                f"Spatial Continuity: The {best_row['Mô hình']} model was accepted after improving on the Pure Nugget baseline "
                f"(CV RMSE = {best_row['CV RMSE']:.4g}, MSDR = {msdr:.3f}). A Nugget/Sill ratio of {ns_ratio:.1f}% "
                f"indicates {dep_txt} spatial dependence."
            )
        if aniso is not None and aniso["ratio"] >= 1.3:
            bullets.append(
                f"Sedimentary Anisotropy: An anisotropy ratio of {aniso['ratio']:.2f} along azimuth {aniso['azimuth']}° "
                f"confirms directional reservoir continuity; directional parameters should be retained for well placement."
            )
        if vol is not None:
            u_ratio = vol["P10_mmstb"] / max(vol["P90_mmstb"], 1e-9)
            bullets.append(
                f"Volumetric Uncertainty: Estimated STOIIP ranges from P90 = {vol['P90_mmstb']:.2f} MMSTB to "
                f"P10 = {vol['P10_mmstb']:.2f} MMSTB (P50 = {vol['P50_mmstb']:.2f} MMSTB, P10/P90 ratio = {u_ratio:.2f})."
            )

    for b in bullets:
        p = doc.add_paragraph(b, style="List Bullet")
        p.paragraph_format.space_after = Pt(4)

    out = io.BytesIO()
    doc.save(out)
    out.seek(0)
    return out.getvalue()
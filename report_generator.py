"""Academic & Technical DOCX reporting for PyGeoStat Pro petroleum geostatistics workflows.

Evidence-led bilingual (Vietnamese / English) Word report covering all workflow tabs:
  1. Input Data & QC
  2. Cell Declustering
  3. Exploratory Statistics & Normalization
  4. 2D Isotropic Variogram
  5. 2D Directional (Anisotropic) Variogram
  6. 3D Variogram (Horizontal / Vertical)
  7. Model Fitting & Leave-One-Out Cross-Validation
  8. Ordinary Kriging (2D / 1D)
  9. KED & Collocated Co-Kriging
 10. Sequential Gaussian Simulation (SGS) & STOIIP (P90/P50/P10)
 11. 3D Ordinary Kriging Simulation & 3D Cross-Validation
 12. 3D Volume Visualization & Z-Level Contour Slices
 13. Technical Discussion, Conclusions & Recommendations

Strict rule: Only executed tabs populate quantitative tables, figures, and conclusions.
Unexecuted tabs are explicitly documented as not executed without fabricating results.
"""
from __future__ import annotations

import io
import re
import unicodedata
from datetime import datetime
from zoneinfo import ZoneInfo

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import numpy as np
import pandas as pd
from scipy import stats

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Inches, Pt, RGBColor

import geostat_core as gc

# -----------------------------------------------------------------------------
# Visual identity
# -----------------------------------------------------------------------------
NAVY = RGBColor(0x16, 0x32, 0x4F)
BLUE = RGBColor(0x1F, 0x5A, 0x85)
TEAL = RGBColor(0x1D, 0x7A, 0x78)
SLATE = RGBColor(0x5B, 0x68, 0x75)
DARK = RGBColor(0x22, 0x2B, 0x35)
PALE = "EAF1F6"
PALE_ALT = "F5F8FA"
WHITE = "FFFFFF"
BORDER = "CFD8E0"

FONT = "Times New Roman"
DOCX_MIME = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
REPORT_TIMEZONE = ZoneInfo("Asia/Ho_Chi_Minh")

PLOTLY_TO_MPL_CMAP = {
    "Viridis": "viridis",
    "Turbo": "turbo",
    "Plasma": "plasma",
    "Inferno": "inferno",
    "Jet": "jet",
    "Cividis": "cividis",
    "Portland": "RdYlBu_r",
    "RdYlBu_r": "RdYlBu_r",
    "Spectral_r": "Spectral_r",
}


def _mpl_cmap(name: str | None) -> str:
    if not name:
        return "viridis"
    return PLOTLY_TO_MPL_CMAP.get(str(name), "viridis")


def _report_now() -> datetime:
    return datetime.now(REPORT_TIMEZONE)


TEXTS = {
    "vi": {
        "title": "BÁO CÁO PHÂN TÍCH ĐỊA THỐNG KÊ ỨNG DỤNG",
        "subtitle": "TRONG KỸ THUẬT DẦU KHÍ VÀ MÔ HÌNH HÓA VỈA 2D/3D",
        "doc_type": "BÁO CÁO KỸ THUẬT – HỌC THUẬT ĐẦY ĐỦ",
        "abstract": "TÓM TẮT ĐIỀU HÀNH",
        "exec_status": "TỔNG HỢP TRẠNG THÁI THỰC THI CÁC TAB",
        "sec_1": "1. DỮ LIỆU ĐẦU VÀO VÀ KIỂM SOÁT CHẤT LƯỢNG (QC)",
        "sec_2": "2. HIỆU CHỈNH LỆCH MẪU CỤM GIẾNG (CELL DECLUSTERING)",
        "sec_3": "3. THỐNG KÊ MÔ TẢ VÀ CHUẨN HÓA DỮ LIỆU",
        "sec_4": "4. VARIOGRAM 2D ĐẲNG HƯỚNG (ISOTROPIC)",
        "sec_4_1d": "4. VARIOGRAM 1D THEO PHƯƠNG ĐỨNG",
        "sec_5": "5. VARIOGRAM 2D DỊ HƯỚNG (DIRECTIONAL / ANISOTROPIC)",
        "sec_6": "6. VARIOGRAM 3D (PHƯƠNG NGANG VÀ PHƯƠNG ĐỨNG)",
        "sec_7": "7. KHỚP MÔ HÌNH VARIOGRAM VÀ KIỂM ĐỊNH CROSS-VALIDATION",
        "sec_8": "8. NỘI SUY ORDINARY KRIGING",
        "sec_9": "9. TÍCH HỢP BIẾN PHỤ / ĐỊA CHẤN (KED & CO-KRIGING)",
        "sec_10": "10. MÔ PHỎNG SGS VÀ ĐÁNH GIÁ TRỮ LƯỢNG P10 / P50 / P90",
        "sec_11": "11. MÔ PHỎNG ORDINARY KRIGING 3D VÀ KIỂM ĐỊNH 3D",
        "sec_12": "12. HÌNH THỂ TÍCH 3D VÀ LÁT CẮT NGANG XY THEO Z",
        "sec_13": "13. NHẬN XÉT KỸ THUẬT, DIỄN GIẢI, KẾT LUẬN VÀ GIỚI HẠN",
        "sec_refs": "TÀI LIỆU THAM KHẢO PHƯƠNG PHÁP",
        "meta_project": "Dự án / bộ dữ liệu",
        "meta_property": "Thuộc tính phân tích",
        "meta_mode": "Chiều phân tích",
        "meta_samples": "Số mẫu hợp lệ",
        "meta_model": "Mô hình đề xuất (CV)",
        "meta_date": "Ngày lập báo cáo",
        "tbl_info": ["Thông số", "Giá trị"],
        "tbl_status": ["Hạng mục / Tab", "Trạng thái", "Ghi chú thực tế"],
        "tbl_stats": ["Đại lượng thống kê", "Giá trị", "Đơn vị / ghi chú"],
        "tbl_decl": ["Chỉ tiêu", "Thống kê gốc (Naive)", "Sau Declustering", "Thay đổi (%)"],
        "tbl_cv": ["Mô hình", "Nugget", "Partial sill", "Sill", "Range", "R²", "CV RMSE", "CV ME", "MSDR", "Đề xuất"],
        "tbl_volume": ["Phân vị", "STOIIP (m³)", "STOIIP (MMSTB)", "Diễn giải xác suất"],
        "footer": "PyGeoStat Pro | Địa thống kê ứng dụng trong kỹ thuật dầu khí",
        "not_run": "Tab / bước phân tích này chưa được chạy trong phiên làm việc hiện tại. Báo cáo không tự tạo số liệu, biểu đồ hay kết luận giả cho mục chưa chạy.",
        "ran": "Đã chạy",
        "not_ran": "Chưa chạy",
        "na_1d": "Không áp dụng (chế độ 1D)",
        "no_evidence": "Chưa có đủ bằng chứng thống kê để kết luận có cấu trúc tương quan không gian tin cậy ở thang đo đã khảo sát (Pure Nugget được giữ làm mô hình cơ sở).",
    },
    "en": {
        "title": "APPLIED GEOSTATISTICAL ANALYSIS REPORT",
        "subtitle": "PETROLEUM ENGINEERING AND 2D/3D RESERVOIR MODELING",
        "doc_type": "COMPREHENSIVE TECHNICAL & ACADEMIC REPORT",
        "abstract": "EXECUTIVE SUMMARY",
        "exec_status": "WORKFLOW EXECUTION STATUS BY TAB",
        "sec_1": "1. INPUT DATA AND QUALITY CONTROL (QC)",
        "sec_2": "2. CELL DECLUSTERING",
        "sec_3": "3. EXPLORATORY STATISTICS AND NORMALIZATION",
        "sec_4": "4. 2D ISOTROPIC VARIOGRAM",
        "sec_4_1d": "4. 1D VERTICAL VARIOGRAM",
        "sec_5": "5. 2D DIRECTIONAL (ANISOTROPIC) VARIOGRAM",
        "sec_6": "6. 3D VARIOGRAM (HORIZONTAL AND VERTICAL)",
        "sec_7": "7. VARIOGRAM MODEL FITTING AND CROSS-VALIDATION",
        "sec_8": "8. ORDINARY KRIGING ESTIMATION",
        "sec_9": "9. SECONDARY ATTRIBUTE INTEGRATION (KED & CO-KRIGING)",
        "sec_10": "10. SEQUENTIAL GAUSSIAN SIMULATION (SGS) AND P10/P50/P90",
        "sec_11": "11. 3D ORDINARY KRIGING SIMULATION AND 3D VALIDATION",
        "sec_12": "12. 3D VOLUME VISUALIZATION AND Z-LEVEL XY SLICES",
        "sec_13": "13. TECHNICAL INTERPRETATION, CONCLUSIONS AND LIMITATIONS",
        "sec_refs": "METHODOLOGICAL REFERENCES",
        "meta_project": "Project / dataset",
        "meta_property": "Target property",
        "meta_mode": "Analysis dimension",
        "meta_samples": "Valid samples",
        "meta_model": "Recommended model (CV)",
        "meta_date": "Report date",
        "tbl_info": ["Parameter", "Value"],
        "tbl_status": ["Workflow Section / Tab", "Status", "Session Details"],
        "tbl_stats": ["Statistic", "Value", "Unit / note"],
        "tbl_decl": ["Metric", "Unweighted (Naive)", "Declustered", "Change (%)"],
        "tbl_cv": ["Model", "Nugget", "Partial sill", "Sill", "Range", "R²", "CV RMSE", "CV ME", "MSDR", "Rec."],
        "tbl_volume": ["Quantile", "STOIIP (m³)", "STOIIP (MMSTB)", "Probability interpretation"],
        "footer": "PyGeoStat Pro | Applied Petroleum Geostatistics",
        "not_run": "This workflow tab was not executed in the current session. No synthetic metrics, charts, or conclusions are fabricated for unexecuted sections.",
        "ran": "Executed",
        "not_ran": "Not executed",
        "na_1d": "N/A (1D mode)",
        "no_evidence": "The available data and tested configuration do not provide sufficient statistical evidence of spatial continuity at the investigated scale (Pure Nugget retained as baseline).",
    },
}


# -----------------------------------------------------------------------------
# Generic DOCX formatting helpers
# -----------------------------------------------------------------------------
def _set_run_font(run, size=10.8, bold=False, italic=False, color=DARK):
    run.font.name = FONT
    run._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = color
    return run


def _set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    old = tc_pr.find(qn("w:shd"))
    if old is not None:
        tc_pr.remove(old)
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def _set_cell_border(cell, color=BORDER, size="4"):
    tc = cell._tc
    tc_pr = tc.get_or_add_tcPr()
    borders = tc_pr.first_child_found_in("w:tcBorders")
    if borders is None:
        borders = OxmlElement("w:tcBorders")
        tc_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = "w:" + edge
        element = borders.find(qn(tag))
        if element is None:
            element = OxmlElement(tag)
            borders.append(element)
        element.set(qn("w:val"), "single")
        element.set(qn("w:sz"), size)
        element.set(qn("w:space"), "0")
        element.set(qn("w:color"), color)


def _repeat_table_header(row):
    tr_pr = row._tr.get_or_add_trPr()
    tbl_header = OxmlElement("w:tblHeader")
    tbl_header.set(qn("w:val"), "true")
    tr_pr.append(tbl_header)


def _prevent_row_split(row):
    tr_pr = row._tr.get_or_add_trPr()
    cant_split = OxmlElement("w:cantSplit")
    tr_pr.append(cant_split)


def _add_page_field(paragraph):
    run = paragraph.add_run()
    _set_run_font(run, size=8.5, color=SLATE)
    begin = OxmlElement("w:fldChar")
    begin.set(qn("w:fldCharType"), "begin")
    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = " PAGE "
    separate = OxmlElement("w:fldChar")
    separate.set(qn("w:fldCharType"), "separate")
    text = OxmlElement("w:t")
    text.text = "1"
    end = OxmlElement("w:fldChar")
    end.set(qn("w:fldCharType"), "end")
    run._r.extend([begin, instr, separate, text, end])


def _style_document(doc, lang):
    for sec in doc.sections:
        sec.page_width = Cm(21.0)
        sec.page_height = Cm(29.7)
        sec.top_margin = Cm(2.0)
        sec.bottom_margin = Cm(2.0)
        sec.left_margin = Cm(2.2)
        sec.right_margin = Cm(2.0)
        sec.header_distance = Cm(0.85)
        sec.footer_distance = Cm(0.85)

        header = sec.header.paragraphs[0]
        header.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        header.paragraph_format.space_after = Pt(2)
        _set_run_font(header.add_run("PyGeoStat Pro  |  PETROLEUM GEOSTATISTICS"), 8.5, bold=True, color=BLUE)
        ppr = header._p.get_or_add_pPr()
        p_bdr = OxmlElement("w:pBdr")
        bottom = OxmlElement("w:bottom")
        bottom.set(qn("w:val"), "single")
        bottom.set(qn("w:sz"), "6")
        bottom.set(qn("w:space"), "4")
        bottom.set(qn("w:color"), "1F5A85")
        p_bdr.append(bottom)
        ppr.append(p_bdr)

        footer = sec.footer.paragraphs[0]
        footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
        footer.paragraph_format.space_before = Pt(2)
        _set_run_font(footer.add_run(TEXTS[lang]["footer"] + "  |  Page "), 8.5, color=SLATE)
        _add_page_field(footer)

    styles = doc.styles
    normal = styles["Normal"]
    normal.font.name = FONT
    normal._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    normal.font.size = Pt(10.8)
    normal.font.color.rgb = DARK
    normal.paragraph_format.line_spacing = 1.16
    normal.paragraph_format.space_after = Pt(5.5)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY

    for style_name, size, color in (("Heading 1", 12.8, NAVY), ("Heading 2", 11.2, BLUE), ("Heading 3", 10.8, TEAL)):
        st = styles[style_name]
        st.font.name = FONT
        st._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        st.font.size = Pt(size)
        st.font.bold = True
        st.font.color.rgb = color
        st.paragraph_format.keep_with_next = True
        st.paragraph_format.space_before = Pt(11 if style_name == "Heading 1" else 7)
        st.paragraph_format.space_after = Pt(4.5)

    for name in ("List Bullet", "List Number"):
        st = styles[name]
        st.font.name = FONT
        st._element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
        st.font.size = Pt(10.4)


def _add_heading(doc, text, level=1):
    p = doc.add_paragraph(style=f"Heading {level}")
    p.paragraph_format.keep_with_next = True
    p.add_run(text)
    return p


def _add_body(doc, text, italic=False, align=None):
    p = doc.add_paragraph()
    if align is not None:
        p.alignment = align
    p.paragraph_format.widow_control = True
    if italic:
        p.paragraph_format.left_indent = Cm(0.25)
        p.paragraph_format.right_indent = Cm(0.25)
    _set_run_font(p.add_run(str(text)), 10.6, italic=italic, color=SLATE if italic else DARK)
    return p


def _add_callout(doc, title, body, tone="info"):
    fill = {"info": "EAF1F6", "warning": "FFF4DF", "success": "EAF4F1", "muted": "F2F4F7"}.get(tone, PALE)
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = table.cell(0, 0)
    _set_cell_shading(cell, fill)
    _set_cell_border(cell, color=BORDER, size="4")
    cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    title_p = cell.paragraphs[0]
    title_p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    title_p.paragraph_format.space_before = Pt(4)
    title_p.paragraph_format.space_after = Pt(2)
    title_p.paragraph_format.keep_with_next = True
    _set_run_font(title_p.add_run(title), 10.2, bold=True, color=NAVY)
    body_p = cell.add_paragraph()
    body_p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    body_p.paragraph_format.space_before = Pt(0)
    body_p.paragraph_format.space_after = Pt(4)
    _set_run_font(body_p.add_run(body), 10.0, color=DARK)
    doc.add_paragraph().paragraph_format.space_after = Pt(1)


def _add_table(doc, headers, rows, widths=None, font_size=9.0):
    if not rows:
        return None
    table = doc.add_table(rows=1, cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    table.style = "Table Grid"
    hdr = table.rows[0]
    _repeat_table_header(hdr)
    _prevent_row_split(hdr)
    for i, name in enumerate(headers):
        cell = hdr.cells[i]
        cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
        _set_cell_shading(cell, "16324F")
        _set_cell_border(cell, color="16324F", size="5")
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_before = Pt(3.5)
        p.paragraph_format.space_after = Pt(3.5)
        _set_run_font(p.add_run(str(name)), font_size, bold=True, color=RGBColor(255, 255, 255))
    for ri, row in enumerate(rows):
        cells = table.add_row().cells
        _prevent_row_split(table.rows[-1])
        for ci, val in enumerate(row):
            cell = cells[ci]
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            _set_cell_shading(cell, WHITE if ri % 2 == 0 else PALE_ALT)
            _set_cell_border(cell)
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(2.5)
            p.paragraph_format.space_after = Pt(2.5)
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if ci == 0 else WD_ALIGN_PARAGRAPH.CENTER
            _set_run_font(p.add_run(str(val)), font_size, color=DARK)
    if widths:
        for row in table.rows:
            for idx, width in enumerate(widths):
                row.cells[idx].width = Cm(width)
    doc.add_paragraph().paragraph_format.space_after = Pt(1)
    return table


def _fig_to_bytes(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=260, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    buf.seek(0)
    return buf


class _FigCounter:
    def __init__(self, lang: str):
        self.lang = lang
        self.n = 0

    def next_caption(self, text: str) -> str:
        self.n += 1
        prefix = "Hình" if self.lang == "vi" else "Figure"
        return f"{prefix} {self.n}. {text}"


def _add_figure(doc, fig, caption, width_in=6.2, note=None):
    buf = _fig_to_bytes(fig)
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_before = Pt(3)
    p.add_run().add_picture(buf, width=Inches(width_in))
    cp = doc.add_paragraph()
    cp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cp.paragraph_format.keep_with_next = note is not None
    cp.paragraph_format.space_after = Pt(2 if note else 7)
    _set_run_font(cp.add_run(caption), 9.2, italic=True, color=SLATE)
    if note:
        np_ = doc.add_paragraph()
        np_.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        np_.paragraph_format.left_indent = Cm(0.3)
        np_.paragraph_format.right_indent = Cm(0.3)
        np_.paragraph_format.space_after = Pt(7)
        _set_run_font(np_.add_run(("Ghi chú: " if "Hình" in caption else "Note: ") + note), 8.8, italic=True, color=SLATE)


def _fmt(value, digits=4):
    try:
        x = float(value)
        return "N/A" if not np.isfinite(x) else f"{x:,.{digits}g}"
    except (TypeError, ValueError):
        return str(value)


def _fmt_pct(value, digits=1):
    try:
        x = float(value)
        return "N/A" if not np.isfinite(x) else f"{x:.{digits}f}%"
    except (TypeError, ValueError):
        return "N/A"


def _safe_array(values):
    arr = np.asarray(values, dtype=float)
    return arr[np.isfinite(arr)]


def _mode(ctx):
    mode = str(ctx.get("analysis_mode", "")).upper()
    if mode:
        return mode
    name = str(ctx.get("project_name", "")).lower()
    if "1d" in name or "vertical analysis" in name:
        return "1D"
    return "2D/3D"


# -----------------------------------------------------------------------------
# Plotting functions
# -----------------------------------------------------------------------------
def _plot_data_support(ctx, lang):
    mode = _mode(ctx)
    xy = np.asarray(ctx["xy"], dtype=float)
    vals = np.asarray(ctx["z_raw"], dtype=float)
    cnames = ctx.get("coordinate_names", ["X", "Y", "Z"])
    if mode == "1D":
        fig, ax = plt.subplots(figsize=(7.8, 3.8))
        order = np.argsort(xy[:, 0])
        ax.plot(vals[order], xy[order, 0], color="#1F5A85", lw=1.5, alpha=0.85)
        ax.scatter(vals, xy[:, 0], c="#D97732", edgecolors="white", linewidths=0.45, s=22, zorder=3)
        ax.invert_yaxis()
        ax.set_xlabel(ctx["vcol"])
        ax.set_ylabel(str(cnames[0]) if cnames else ("Depth" if lang == "en" else "Độ sâu"))
        ax.set_title("Vertical well profile" if lang == "en" else "Đường cong thuộc tính theo độ sâu", fontweight="bold")
        ax.grid(alpha=0.25)
    else:
        fig, ax = plt.subplots(figsize=(7.0, 4.3))
        sc = ax.scatter(xy[:, 0], xy[:, 1], c=vals, s=34, cmap="viridis", edgecolors="white", linewidths=0.4)
        cbar = fig.colorbar(sc, ax=ax, shrink=0.88)
        cbar.set_label(ctx["vcol"])
        ax.set_xlabel(str(cnames[0]) if len(cnames) > 0 else "X")
        ax.set_ylabel(str(cnames[1]) if len(cnames) > 1 else "Y")
        ax.set_title("Spatial distribution of real samples" if lang == "en" else "Phân bố không gian các điểm mẫu thực", fontweight="bold")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.18)
    fig.tight_layout()
    return fig


def _plot_declustering(decl, lang):
    fig, ax = plt.subplots(figsize=(7.0, 3.4))
    ax.plot(decl["cell_sizes"], decl["means"], "o-", ms=4, lw=1.6, color="#1F5A85")
    opt_label = "Optimal L" if lang == "en" else "L tối ưu"
    mean_label = "Unweighted mean" if lang == "en" else "Trung bình gốc (Naive)"
    ax.axvline(decl["opt_size"], color="#C44E52", ls="--", lw=1.5, label=f"{opt_label} = {decl['opt_size']:.3g}")
    ax.axhline(decl["naive_mean"], color="#777777", ls=":", lw=1.3, label=mean_label)
    ax.set_xlabel("Cell size L" if lang == "en" else "Kích thước ô L")
    ax.set_ylabel("Declustered mean" if lang == "en" else "Trung bình sau Declustering")
    ax.set_title("Cell Declustering optimization curve" if lang == "en" else "Đường cong tối ưu Cell Declustering", fontweight="bold")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8.5)
    fig.tight_layout()
    return fig


def _plot_hist_qq(z_raw, z_tr, vcol, lang):
    raw = _safe_array(z_raw)
    tr = _safe_array(z_tr)
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.3))
    axes[0].hist(raw, bins="auto", color="#4C78A8", edgecolor="white", alpha=0.9)
    axes[0].set_title("Raw distribution" if lang == "en" else "Phân bố gốc", fontsize=9.5, fontweight="bold")
    axes[0].set_xlabel(vcol)
    axes[1].hist(tr, bins="auto", color="#2A8C82", edgecolor="white", alpha=0.9)
    axes[1].set_title("Transformed distribution" if lang == "en" else "Sau biến đổi", fontsize=9.5, fontweight="bold")
    axes[1].set_xlabel("Transformed" if lang == "en" else "Giá trị biến đổi")
    if len(tr) >= 3:
        (osm, osr), (slope, intercept, _) = stats.probplot(tr, dist="norm")
        axes[2].scatter(osm, osr, s=14, color="#1F5A85", alpha=0.75)
        axes[2].plot([osm.min(), osm.max()], [intercept + slope * osm.min(), intercept + slope * osm.max()], "r-", lw=1.3)
    axes[2].set_title("Normal Q–Q plot" if lang == "en" else "Đồ thị Q–Q chuẩn", fontsize=9.5, fontweight="bold")
    axes[2].set_xlabel("Theoretical quantiles" if lang == "en" else "Phân vị lý thuyết")
    axes[2].set_ylabel("Sample quantiles" if lang == "en" else "Phân vị mẫu")
    for ax in axes:
        ax.grid(alpha=0.22)
    fig.tight_layout()
    return fig


def _plot_vario_experimental(lags, gam, counts, z_tr, lang):
    fig, ax = plt.subplots(figsize=(7.0, 3.5))
    ax.scatter(lags, gam, color="#1F5A85", s=40, zorder=4, label="Experimental γ(h)" if lang == "en" else "Thực nghiệm γ(h)")
    if counts is not None:
        for h, g, c in zip(lags, gam, counts):
            ax.annotate(str(int(c)), (h, g), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.5, color="#444444")
    svar = float(np.var(z_tr, ddof=1)) if len(z_tr) > 1 else np.nan
    if np.isfinite(svar):
        ax.axhline(svar, color="#777777", ls=":", lw=1.3, label="Sample variance" if lang == "en" else "Phương sai mẫu")
    ax.set_xlabel("Lag distance h" if lang == "en" else "Khoảng cách lag h")
    ax.set_ylabel("Semivariance γ(h)" if lang == "en" else "Bán phương sai γ(h)")
    ax.set_title("Experimental Semivariogram (pair counts annotated)" if lang == "en" else "Semivariogram thực nghiệm (kèm số cặp mẫu)", fontweight="bold")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def _plot_vario_and_cv(lags, gam, fit_params, best_model, max_dist, z_tr, fit_cv, selected_model, lang):
    has_cv = fit_cv is not None and selected_model in fit_cv
    if has_cv:
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
        ax_v, ax_c = axes[0], axes[1]
    else:
        fig, ax_v = plt.subplots(figsize=(7.2, 3.8))
        ax_c = None

    ax_v.scatter(lags, gam, color="#202B36", s=34, zorder=5,
                 label="Experimental" if lang == "en" else "Thực nghiệm")
    hh = np.linspace(1e-6, float(max_dist), 260)
    for name, params in fit_params.items():
        try:
            values = gc.gamma_model(name, params, hh)
            ax_v.plot(hh, values, lw=2.5 if name == best_model else 1.3,
                      label=f"{name}" + ((" (rec.)" if lang == "en" else " (đề xuất)") if name == best_model else ""))
        except Exception:
            continue
    ax_v.set_xlabel("Lag distance h" if lang == "en" else "Khoảng cách lag h")
    ax_v.set_ylabel("Semivariance γ(h)" if lang == "en" else "Bán phương sai γ(h)")
    ax_v.set_title("Fitted Variogram Models" if lang == "en" else "Khớp mô hình Variogram", fontweight="bold")
    ax_v.set_ylim(bottom=0)
    ax_v.legend(fontsize=7.8, ncol=2)
    ax_v.grid(alpha=0.25)

    if ax_c is not None:
        pred, _ = fit_cv[selected_model]
        z_arr = np.asarray(z_tr, dtype=float)
        p_arr = np.asarray(pred, dtype=float)
        lo = float(min(np.nanmin(z_arr), np.nanmin(p_arr)))
        hi = float(max(np.nanmax(z_arr), np.nanmax(p_arr)))
        ax_c.scatter(z_arr, p_arr, s=22, color="#1F5A85", alpha=0.75, edgecolors="white", linewidths=0.3)
        ax_c.plot([lo, hi], [lo, hi], "r--", lw=1.4, label="1:1 line" if lang == "en" else "Đường 1:1")
        ax_c.set_xlabel("Observed (transformed)" if lang == "en" else "Thực đo (đã biến đổi)")
        ax_c.set_ylabel("LOO-CV Predicted" if lang == "en" else "Dự báo LOO-CV")
        ax_c.set_title(f"Cross-Validation ({selected_model})", fontweight="bold")
        ax_c.legend(fontsize=8.2)
        ax_c.grid(alpha=0.25)

    fig.tight_layout()
    return fig


def _plot_aniso(aniso, lang):
    fig, ax = plt.subplots(figsize=(7.0, 3.6))
    hh = np.linspace(1e-6, float(aniso["max_dist"]), 220)
    major_label = "Major" if lang == "en" else "Phương chính"
    minor_label = "Minor" if lang == "en" else "Phương phụ"
    ax.scatter(aniso["maj_lags"], aniso["maj_gam"], color="#1F5A85", s=32,
               label=f"{major_label} ({aniso['azimuth']}°)")
    if aniso.get("maj_p") is not None:
        ax.plot(hh, gc.gamma_model(aniso["model"], aniso["maj_p"], hh), color="#1F5A85", lw=2)
    ax.scatter(aniso["min_lags"], aniso["min_gam"], color="#C76E3B", s=32, marker="s",
               label=f"{minor_label} ({(aniso['azimuth'] + 90) % 180}°)")
    if aniso.get("min_p") is not None:
        ax.plot(hh, gc.gamma_model(aniso["model"], aniso["min_p"], hh), color="#C76E3B", lw=2, ls="--")
    ax.set_xlabel("Directional lag h" if lang == "en" else "Khoảng cách lag theo phương h")
    ax.set_ylabel("Semivariance γ(h)" if lang == "en" else "Bán phương sai γ(h)")
    ax.set_title("2D Directional Variogram" if lang == "en" else "Variogram 2D dị hướng", fontweight="bold")
    ax.set_ylim(bottom=0)
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def _plot_3d_variogram(v3d, lang):
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.5))
    hl, hg, _ = v3d["horiz"]
    vl, vg, _ = v3d["vert"]
    axes[0].scatter(hl, hg, color="#1F5A85", s=30, label="Experimental" if lang == "en" else "Thực nghiệm")
    if v3d.get("p_h") is not None:
        h = np.linspace(1e-6, float(v3d["max_dist_h"]), 220)
        axes[0].plot(h, gc.gamma_model(v3d["model"], v3d["p_h"], h), color="#1F5A85", lw=2, label=f"a_h = {v3d['p_h'][2]:.3g}")
    axes[0].set_title("Horizontal Variogram (XY)" if lang == "en" else "Variogram phương ngang (XY)", fontweight="bold")
    axes[0].set_xlabel("h_xy")
    axes[0].set_ylabel("γ(h)")
    axes[0].set_ylim(bottom=0)
    axes[0].legend(fontsize=8.2)
    axes[0].grid(alpha=0.25)

    axes[1].scatter(vl, vg, color="#2A8C62", s=30, label="Experimental" if lang == "en" else "Thực nghiệm")
    if v3d.get("p_v") is not None:
        h = np.linspace(1e-6, float(v3d["max_dist_v"]), 220)
        axes[1].plot(h, gc.gamma_model(v3d["model"], v3d["p_v"], h), color="#2A8C62", lw=2, label=f"a_v = {v3d['p_v'][2]:.3g}")
    axes[1].set_title("Vertical Variogram (Z)" if lang == "en" else "Variogram phương đứng (Z)", fontweight="bold")
    axes[1].set_xlabel("h_z")
    axes[1].set_ylabel("γ(h)")
    axes[1].set_ylim(bottom=0)
    axes[1].legend(fontsize=8.2)
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    return fig


def _plot_kriging_maps(gx, gy, estimate, variance, xy, vcol, lang, title_left=None):
    fig, axes = plt.subplots(1, 2, figsize=(10.4, 4.2))
    e = np.asarray(estimate, dtype=float)
    v = np.asarray(variance, dtype=float)
    im0 = axes[0].pcolormesh(gx, gy, e, shading="auto", cmap="viridis")
    try:
        cs = axes[0].contour(gx, gy, e, levels=8, colors="white", linewidths=0.65, alpha=0.85)
        axes[0].clabel(cs, inline=True, fontsize=6.8, fmt="%.3g")
    except Exception:
        pass
    axes[0].scatter(xy[:, 0], xy[:, 1], s=12, c="white", edgecolors="#202B36", linewidths=0.45)
    fig.colorbar(im0, ax=axes[0], shrink=0.85, label=vcol)
    axes[0].set_title(title_left or ("Ordinary Kriging estimate" if lang == "en" else "Bản đồ Ordinary Kriging"), fontweight="bold")
    axes[0].set_aspect("equal", adjustable="box")

    im1 = axes[1].pcolormesh(gx, gy, np.sqrt(np.maximum(v, 0)), shading="auto", cmap="YlOrRd")
    axes[1].scatter(xy[:, 0], xy[:, 1], s=10, c="white", edgecolors="#202B36", linewidths=0.4)
    fig.colorbar(im1, ax=axes[1], shrink=0.85, label="Kriging Std" if lang == "en" else "Độ lệch chuẩn Kriging")
    axes[1].set_title("Estimation standard deviation" if lang == "en" else "Độ lệch chuẩn ước lượng", fontweight="bold")
    axes[1].set_aspect("equal", adjustable="box")
    for ax in axes:
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.grid(alpha=0.12)
    fig.tight_layout()
    return fig


def _plot_kriging3d_volume(krig3d, xyz, vcol, z_name, lang):
    """3D relief surface (dark theme with contours) & clean multi-layer 3D volume, zero dots."""
    gx = np.asarray(krig3d["gx"], dtype=float)
    gy = np.asarray(krig3d["gy"], dtype=float)
    gz = np.asarray(krig3d["gz"], dtype=float)
    E = np.asarray(krig3d["E"], dtype=float)
    cmap = _mpl_cmap(krig3d.get("colorscale", "Jet"))
    reverse_z = bool(krig3d.get("reverse_depth", False))
    dark = bool(krig3d.get("dark_theme", True))

    XX, YY, ZZ = np.meshgrid(gx, gy, gz, indexing="xy")
    xf, yf, zf, vf = XX.ravel(), YY.ravel(), ZZ.ravel(), E.ravel()
    valid = np.isfinite(vf)
    xf, yf, zf, vf = xf[valid], yf[valid], zf[valid], vf[valid]

    vmin = float(krig3d.get("isomin", np.nanpercentile(vf, 2)))
    vmax = float(krig3d.get("isomax", np.nanpercentile(vf, 98)))
    if vmax <= vmin:
        vmin, vmax = float(np.nanmin(vf)), float(np.nanmax(vf)) + 1e-9

    sel_idx = max(0, min(int(krig3d.get("slice_idx", len(gz) // 2)), len(gz) - 1))
    surf_src = str(krig3d.get("surface_src", "Lát cắt Z đang chọn"))
    surf_z = E[:, :, sel_idx] if surf_src == "Lát cắt Z đang chọn" else np.nanmean(E, axis=2)
    XX2, YY2 = np.meshgrid(gx, gy, indexing="xy")

    bg = "#080d22" if dark else "#ffffff"
    fg = "#cbd5e1" if dark else "#1e293b"
    pane_rgba = (0.031, 0.051, 0.133, 1.0) if dark else (0.97, 0.98, 0.99, 1.0)

    fig = plt.figure(figsize=(10.8, 4.9), facecolor=bg)
    ax1 = fig.add_subplot(1, 2, 1, projection="3d", facecolor=bg)
    ax2 = fig.add_subplot(1, 2, 2, projection="3d", facecolor=bg)

    # Panel 1: Smooth 3D Relief Surface with draped dark contour lines (no dots)
    surf = ax1.plot_surface(
        XX2, YY2, surf_z, cmap=cmap, vmin=vmin, vmax=vmax,
        rstride=1, cstride=1, linewidth=0, antialiased=True, shade=True,
    )
    try:
        ax1.contour(XX2, YY2, surf_z, levels=10, colors="#222222", linewidths=0.75, alpha=0.85)
    except Exception:
        pass
    ax1.set_title(
        ("3D Relief Surface with Contours" if lang == "en" else "Bề mặt 3D nổi khối kèm đường đồng mức"),
        fontweight="bold", fontsize=9.8, color=fg, pad=8,
    )
    ax1.set_xlabel("X", fontsize=8.5, color=fg)
    ax1.set_ylabel("Y", fontsize=8.5, color=fg)
    ax1.set_zlabel(vcol, fontsize=8.5, color=fg)
    ax1.view_init(elev=32, azim=-62)

    # Panel 2: Multi-layer semi-transparent 3D volume / isosurface shells (no dots)
    q_levels = np.linspace(vmin, vmax, 5)
    alphas = [0.10, 0.22, 0.38, 0.62]
    sizes = [14, 20, 28, 36]
    for i in range(4):
        m_shell = (vf >= q_levels[i]) & (vf <= q_levels[i + 1])
        if np.any(m_shell):
            ax2.scatter(
                xf[m_shell], yf[m_shell], zf[m_shell], c=vf[m_shell], cmap=cmap,
                vmin=vmin, vmax=vmax, s=sizes[i], alpha=alphas[i], edgecolors="none",
            )
    ax2.set_title(
        ("Multi-Layer 3D Isosurface / Volume" if lang == "en" else "Thể tích 3D & Isosurface nhiều lớp"),
        fontweight="bold", fontsize=9.8, color=fg, pad=8,
    )
    ax2.set_xlabel("X", fontsize=8.5, color=fg)
    ax2.set_ylabel("Y", fontsize=8.5, color=fg)
    ax2.set_zlabel(z_name, fontsize=8.5, color=fg)
    ax2.view_init(elev=24, azim=-128)
    if reverse_z:
        ax2.invert_zaxis()

    for ax in (ax1, ax2):
        ax.tick_params(colors=fg, labelsize=7.5)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_pane_color(pane_rgba)
            axis._axinfo["grid"]["color"] = (0.72, 0.80, 0.90, 0.30) if dark else (0.75, 0.78, 0.82, 0.55)

    cbar = fig.colorbar(surf, ax=[ax1, ax2], shrink=0.72, pad=0.06)
    cbar.set_label(vcol, fontsize=9, color=fg)
    cbar.ax.yaxis.set_tick_params(color=fg, labelcolor=fg)
    return fig


def _plot_kriging3d_slices_with_contours(krig3d, xyz, vcol, z_name, lang):
    """Horizontal XY slices across Z with labeled contour lines and uncertainty map."""
    gx = np.asarray(krig3d["gx"], dtype=float)
    gy = np.asarray(krig3d["gy"], dtype=float)
    gz = np.asarray(krig3d["gz"], dtype=float)
    E = np.asarray(krig3d["E"], dtype=float)
    V = np.asarray(krig3d["V"], dtype=float)
    cmap = _mpl_cmap(krig3d.get("colorscale", "Viridis"))

    finite_e = E[np.isfinite(E)]
    vmin, vmax = np.nanpercentile(finite_e, [2, 98])
    if vmax <= vmin:
        vmax = vmin + 1e-9

    sel_idx = int(krig3d.get("slice_idx", len(gz) // 2))
    sel_idx = max(0, min(sel_idx, len(gz) - 1))
    candidates = [0, sel_idx, len(gz) - 1]
    indices = []
    for c in candidates:
        if c not in indices:
            indices.append(c)
    while len(indices) < min(3, len(gz)):
        for k in range(len(gz)):
            if k not in indices:
                indices.append(k)
                break

    fig, axes = plt.subplots(2, 2, figsize=(10.4, 7.2))
    im = None
    for ax, iz in zip(axes.flat[:3], indices):
        sl = E[:, :, iz]
        im = ax.pcolormesh(gx, gy, sl, shading="auto", cmap=cmap, vmin=vmin, vmax=vmax)
        try:
            cs = ax.contour(gx, gy, sl, levels=8, colors="white", linewidths=0.7, alpha=0.9)
            ax.clabel(cs, inline=True, fontsize=6.8, fmt="%.3g")
        except Exception:
            pass
        if xyz is not None and len(xyz):
            xyz_arr = np.asarray(xyz, dtype=float)
            dz_step = float(abs(gz[1] - gz[0])) if len(gz) > 1 else 1.0
            near = np.abs(xyz_arr[:, 2] - gz[iz]) <= 0.75 * dz_step
            ax.scatter(xyz_arr[:, 0], xyz_arr[:, 1], s=10, c="lightgray", edgecolors="#222222", linewidths=0.3, alpha=0.55)
            if np.any(near):
                ax.scatter(xyz_arr[near, 0], xyz_arr[near, 1], s=26, c="#FFD700", edgecolors="#111111", linewidths=0.6, zorder=4)
        ax.set_title(f"{z_name} = {gz[iz]:.4g}", fontweight="bold", fontsize=9.5)
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.10)

    std = np.sqrt(np.maximum(V[:, :, sel_idx], 0.0))
    im2 = axes.flat[3].pcolormesh(gx, gy, std, shading="auto", cmap="YlOrRd")
    try:
        cs2 = axes.flat[3].contour(gx, gy, std, levels=6, colors="#222222", linewidths=0.55, alpha=0.75)
        axes.flat[3].clabel(cs2, inline=True, fontsize=6.5, fmt="%.3g")
    except Exception:
        pass
    axes.flat[3].set_title(
        (f"Kriging 3D SD ({z_name}={gz[sel_idx]:.4g})" if lang == "en" else f"Độ lệch chuẩn 3D ({z_name}={gz[sel_idx]:.4g})"),
        fontweight="bold", fontsize=9.5,
    )
    axes.flat[3].set_xlabel("X")
    axes.flat[3].set_ylabel("Y")
    axes.flat[3].set_aspect("equal", adjustable="box")
    axes.flat[3].grid(alpha=0.10)

    fig.subplots_adjust(left=0.08, right=0.87, bottom=0.09, top=0.91, wspace=0.34, hspace=0.34)
    cax1 = fig.add_axes([0.895, 0.56, 0.018, 0.30])
    cax2 = fig.add_axes([0.895, 0.14, 0.018, 0.28])
    if im is not None:
        fig.colorbar(im, cax=cax1, label=vcol)
    fig.colorbar(im2, cax=cax2, label="SD (transformed)" if lang == "en" else "Std (thang biến đổi)")
    fig.suptitle(
        "Horizontal XY Slices with Contours (3D Ordinary Kriging)" if lang == "en"
        else "Lát cắt ngang XY theo Z có đường đồng mức (Ordinary Kriging 3D)",
        fontweight="bold", y=0.98,
    )
    return fig


def _plot_cv3d(cv3d, lang):
    obs = np.asarray(cv3d["obs"], dtype=float)
    pred = np.asarray(cv3d["pred"], dtype=float)
    lo = float(min(np.nanmin(obs), np.nanmin(pred)))
    hi = float(max(np.nanmax(obs), np.nanmax(pred)))
    fig, ax = plt.subplots(figsize=(5.6, 4.0))
    ax.scatter(obs, pred, s=22, color="#1F5A85", alpha=0.75, edgecolors="white", linewidths=0.3)
    ax.plot([lo, hi], [lo, hi], "r--", lw=1.4, label="1:1 line" if lang == "en" else "Đường 1:1")
    ax.set_xlabel("Observed 3D (transformed)" if lang == "en" else "Thực đo 3D (đã biến đổi)")
    ax.set_ylabel("3D LOO-CV Predicted" if lang == "en" else "Dự báo LOO-CV 3D")
    ax.set_title("3D Ordinary Kriging LOO Cross-Validation" if lang == "en" else "Kiểm định LOO Cross-Validation cho Kriging 3D", fontweight="bold")
    ax.legend(fontsize=8.5)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def _plot_sgs(sgs_res, vol_res, vcol, lang):
    gx, gy = sgs_res["gx"], sgs_res["gy"]
    fig, axes = plt.subplots(2, 2, figsize=(10.2, 7.0))
    panels = [
        (sgs_res.get("etype"), "E-type mean" if lang == "en" else "Bản đồ E-type Mean"),
        (sgs_res.get("p90_map"), "P90 map (low)" if lang == "en" else "Bản đồ P90 (thấp)"),
        (sgs_res.get("real0"), "Realization #1" if lang == "en" else "Minh họa Realization #1"),
    ]
    for ax, (arr, title) in zip(axes.flat[:3], panels):
        if arr is not None:
            im = ax.pcolormesh(gx, gy, arr, shading="auto", cmap="viridis")
            fig.colorbar(im, ax=ax, shrink=0.82, label=vcol)
        ax.set_title(title, fontsize=9.5, fontweight="bold")
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
    ax = axes.flat[3]
    if vol_res is not None:
        values = np.asarray(vol_res["stoiip_mmstb"], dtype=float)
        ax.hist(values[np.isfinite(values)], bins=18, color="#4C78A8", edgecolor="white", alpha=0.9)
        for key, color, style in (("P90_mmstb", "#C44E52", "--"), ("P50_mmstb", "#202B36", "-"), ("P10_mmstb", "#2A8C62", "--")):
            if key in vol_res:
                ax.axvline(float(vol_res[key]), color=color, ls=style, lw=1.5, label=f"{key.split('_')[0]} = {float(vol_res[key]):.2f}")
        ax.set_title("STOIIP probability distribution" if lang == "en" else "Phân bố xác suất STOIIP", fontweight="bold")
        ax.set_xlabel("STOIIP (MMSTB)")
        ax.set_ylabel("Frequency" if lang == "en" else "Tần suất")
        ax.legend(fontsize=8)
        ax.grid(alpha=0.2)
    else:
        ax.axis("off")
    fig.tight_layout()
    return fig


# -----------------------------------------------------------------------------
# Narrative helpers
# -----------------------------------------------------------------------------
def _normality_statement(nm, n, lang, alpha=0.05):
    p = float(nm.get("p", np.nan))
    w = float(nm.get("W", np.nan))
    skew = float(nm.get("skew", np.nan))
    n_test = min(int(n), 5000)
    if lang == "vi":
        verdict = (f"Ở mức ý nghĩa α = {alpha:.2f}, p = {p:.4g} > α nên chưa bác bỏ giả thuyết phân phối chuẩn."
                   if p > alpha else
                   f"Ở mức ý nghĩa α = {alpha:.2f}, p = {p:.4g} ≤ α nên bác bỏ giả thuyết phân phối chuẩn.")
        return f"Kiểm định Shapiro–Wilk (n = {n_test:,}): W = {w:.4f}, p = {p:.4g}, skewness = {skew:.3f}. {verdict}"
    verdict = (f"At α = {alpha:.2f}, p = {p:.4g} > α; normality is not rejected."
               if p > alpha else
               f"At α = {alpha:.2f}, p = {p:.4g} ≤ α; normality is rejected.")
    return f"Shapiro–Wilk test (n = {n_test:,}): W = {w:.4f}, p = {p:.4g}, skewness = {skew:.3f}. {verdict}"


def _best_model_row(fit_tab, best_model):
    if fit_tab is None or len(fit_tab) == 0:
        return None
    if "Đề xuất" in fit_tab.columns:
        chosen = fit_tab[fit_tab["Đề xuất"].astype(str).str.upper().eq("CÓ")]
        if len(chosen):
            return chosen.iloc[0]
    if "Mô hình" in fit_tab.columns:
        chosen = fit_tab[fit_tab["Mô hình"].astype(str).eq(str(best_model))]
        if len(chosen):
            return chosen.iloc[0]
    return fit_tab.iloc[0]


def _format_stat_rows(desc, lang):
    labels_vi = {
        "N": ("Số quan sát", "mẫu"), "Mean": ("Trung bình", "đơn vị thuộc tính"),
        "Std": ("Độ lệch chuẩn mẫu", "đơn vị thuộc tính"), "CV": ("Hệ số biến thiên (CV)", "không thứ nguyên"),
        "Min": ("Giá trị nhỏ nhất", "đơn vị thuộc tính"), "Q1": ("Tứ phân vị thứ nhất (Q1)", "đơn vị thuộc tính"),
        "Median": ("Trung vị (Median)", "đơn vị thuộc tính"), "Q3": ("Tứ phân vị thứ ba (Q3)", "đơn vị thuộc tính"),
        "Max": ("Giá trị lớn nhất", "đơn vị thuộc tính"), "Skewness": ("Độ lệch (Skewness)", "không thứ nguyên"),
        "Kurtosis(excess)": ("Độ nhọn dư (Excess Kurtosis)", "không thứ nguyên"),
        "Declustered Mean": ("Trung bình sau Declustering", "đơn vị thuộc tính"),
        "Declustered Std": ("Độ lệch chuẩn sau Declustering", "đơn vị thuộc tính"),
    }
    labels_en = {
        "N": ("Sample count (N)", "samples"), "Mean": ("Mean", "property units"),
        "Std": ("Standard deviation", "property units"), "CV": ("Coefficient of variation", "dimensionless"),
        "Min": ("Minimum", "property units"), "Q1": ("First quartile (Q1)", "property units"),
        "Median": ("Median", "property units"), "Q3": ("Third quartile (Q3)", "property units"),
        "Max": ("Maximum", "property units"), "Skewness": ("Skewness", "dimensionless"),
        "Kurtosis(excess)": ("Excess kurtosis", "dimensionless"),
        "Declustered Mean": ("Declustered mean", "property units"),
        "Declustered Std": ("Declustered std", "property units"),
    }
    labels = labels_vi if lang == "vi" else labels_en
    return [[labels.get(k, (str(k), ""))[0], _fmt(v, 5), labels.get(k, (str(k), ""))[1]] for k, v in desc.items()]


def _not_run_callout(doc, lang):
    title = "Trạng thái: Chưa thực hiện" if lang == "vi" else "Status: Not Executed"
    _add_callout(doc, title, TEXTS[lang]["not_run"], tone="muted")


# -----------------------------------------------------------------------------
# Main DOCX builder
# -----------------------------------------------------------------------------
def build_report_docx(ctx: dict, lang: str = "vi") -> bytes:
    """Build a complete, evidence-led bilingual technical DOCX report from the session context."""
    if lang not in TEXTS:
        raise ValueError("lang must be 'vi' or 'en'")
    T = TEXTS[lang]
    mode = _mode(ctx)
    doc = Document()
    _style_document(doc, lang)
    fc = _FigCounter(lang)

    info = ctx.get("info", {})
    n = int(info.get("n", len(ctx.get("z_raw", []))))
    vcol = str(ctx.get("vcol", "Target property"))
    fit_tab = ctx.get("fit_tab")
    best_row = _best_model_row(fit_tab, ctx.get("best_model", "N/A"))
    best_model = str(best_row.get("Mô hình", ctx.get("best_model", "N/A"))) if best_row is not None else str(ctx.get("best_model", "N/A"))
    selected_model = str(ctx.get("selected_model", best_model))

    decl = ctx.get("declust")
    aniso = ctx.get("aniso")
    v3d = ctx.get("v3d")
    krig = ctx.get("krig")
    krig1d = ctx.get("krig_1d")
    sec_k = ctx.get("sec_krig")
    sgs = ctx.get("sgs")
    vol = ctx.get("vol")
    krig3d = ctx.get("krig3d")
    xyz = ctx.get("xyz")
    z_name = str(ctx.get("z_name", "Z"))

    # -------------------- COVER PAGE --------------------
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(52)
    p.paragraph_format.space_after = Pt(10)
    _set_run_font(p.add_run("PYGEOSTAT PRO"), 14, bold=True, color=TEAL)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(4)
    _set_run_font(p.add_run(T["doc_type"]), 10, bold=True, color=SLATE)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(4)
    _set_run_font(p.add_run(T["title"]), 19.5, bold=True, color=NAVY)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(22)
    _set_run_font(p.add_run(T["subtitle"]), 12, bold=True, color=BLUE)

    cover_rows = [
        [T["meta_project"], ctx.get("project_name", "Reservoir Study")],
        [T["meta_property"], vcol],
        [T["meta_mode"], mode],
        [T["meta_samples"], f"{n:,}"],
        [T["meta_model"], best_model],
        [T["meta_date"], _report_now().strftime("%d/%m/%Y %H:%M")],
    ]
    _add_table(doc, T["tbl_info"], cover_rows, widths=[5.4, 11.4], font_size=10)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(44)
    _set_run_font(p.add_run("PyGeoStat Pro – Applied Petroleum Geostatistics"), 9.2, italic=True, color=SLATE)
    doc.add_page_break()

    # -------------------- EXECUTIVE SUMMARY & TAB EXECUTION STATUS --------------------
    _add_heading(doc, T["abstract"], level=1)
    rmse_txt = _fmt(best_row.get("CV RMSE", np.nan), 4) if best_row is not None else "N/A"
    if lang == "vi":
        _add_body(
            doc,
            f"Báo cáo tổng hợp kết quả phân tích địa thống kê thực tế cho dự án {ctx.get('project_name', 'Reservoir Study')}, "
            f"thuộc tính mục tiêu {vcol} ({n:,} mẫu hợp lệ, chế độ {mode}). Dữ liệu được chuẩn hóa bằng phương pháp {ctx.get('tname', 'N/A')}. "
            f"Mô hình variogram đề xuất qua LOO Cross-Validation là {best_model} (CV RMSE = {rmse_txt}). "
            "Mọi bảng thông số, biểu đồ, hình thể tích 3D và nhận xét kỹ thuật dưới đây đều trích xuất trực tiếp từ kết quả đã chạy trong phiên làm việc; "
            "những tab chưa chạy được ghi rõ trạng thái chưa thực hiện và không sinh dữ liệu giả.",
        )
    else:
        _add_body(
            doc,
            f"This report documents the executed geostatistical workflow for {ctx.get('project_name', 'Reservoir Study')}, "
            f"targeting {vcol} ({n:,} valid samples, {mode} mode). Data transformation applied: {ctx.get('tname', 'N/A')}. "
            f"The LOO Cross-Validation recommended variogram model is {best_model} (CV RMSE = {rmse_txt}). "
            "All parameter tables, plots, 3D figures, and engineering interpretations are extracted strictly from executed session results; "
            "unexecuted tabs are explicitly flagged without fabricating results.",
        )

    _add_heading(doc, T["exec_status"], level=2)
    def _st(flag, na=False):
        if na:
            return T["na_1d"]
        return T["ran"] if flag else T["not_ran"]

    is_1d = (mode == "1D")
    status_rows = [
        ["Dữ liệu đầu vào & QC" if lang == "vi" else "Input Data & QC", T["ran"], f"N = {n:,}"],
        ["Declustering", _st(decl is not None, is_1d), f"L = {_fmt(decl['opt_size'], 4)}" if decl else "—"],
        ["Thống kê & Chuẩn hóa" if lang == "vi" else "Statistics & Normalization", T["ran"], str(ctx.get("tname", "N/A"))],
        ["Variogram đẳng hướng" if lang == "vi" else "Isotropic Variogram", _st(ctx.get("lags") is not None), f"{len(ctx.get('lags', []))} lags"],
        ["Variogram 2D dị hướng" if lang == "vi" else "2D Directional Variogram", _st(aniso is not None, is_1d), f"Az={aniso['azimuth']}°, Ratio={_fmt(aniso['ratio'], 3)}" if aniso else "—"],
        ["Variogram 3D", _st(v3d is not None, is_1d), f"Model={v3d.get('model')}" if v3d else "—"],
        ["Khớp mô hình & Cross-Validation" if lang == "vi" else "Model Fitting & CV", _st(fit_tab is not None and len(fit_tab) > 0), f"Best={best_model}"],
        ["Ordinary Kriging", _st((krig1d is not None) if is_1d else (krig is not None)), f"Model={krig.get('model')}" if krig else ("1D OK" if krig1d else "—")],
        ["KED & Co-Kriging", _st(sec_k is not None, is_1d), str(sec_k.get("method")) if sec_k else "—"],
        ["SGS & P10/P50/P90", _st(sgs is not None, is_1d), f"N={sgs.get('n_real')} reals" if sgs else "—"],
        ["Mô phỏng Kriging 3D & Hình 3D / Lát cắt Z" if lang == "vi" else "3D Kriging & 3D Volume / Z Slices",
         _st(krig3d is not None, is_1d),
         f"{len(krig3d['gx'])}×{len(krig3d['gy'])}×{len(krig3d['gz'])}" if krig3d else "—"],
    ]
    _add_table(doc, T["tbl_status"], status_rows, widths=[6.6, 3.2, 7.0], font_size=8.6)

    # -------------------- 1. INPUT DATA & QC --------------------
    _add_heading(doc, T["sec_1"])
    qc_rows = [
        ["Số dòng dữ liệu gốc" if lang == "vi" else "Raw input rows", f"{info.get('n_raw', n):,}"],
        ["Số dòng bị loại (NaN / Null)" if lang == "vi" else "Removed rows (NaN / Null)", f"{info.get('n_removed', 0):,}"],
        ["Số điểm trùng tọa độ đã gộp" if lang == "vi" else "Merged duplicate coordinates", f"{info.get('n_dup_merged', 0):,}"],
        ["Số mẫu hợp lệ dùng phân tích" if lang == "vi" else "Valid samples used", f"{n:,}"],
    ]
    if not is_1d and "n_3d" in info:
        qc_rows.append(["Số mẫu 3D (XYZ) hợp lệ" if lang == "vi" else "Valid 3D (XYZ) samples", f"{info['n_3d']:,}"])
    if is_1d and "n_step_merged" in info:
        qc_rows.append(["Số bậc thang Petrel đã gộp" if lang == "vi" else "Merged Petrel step intervals", f"{info['n_step_merged']:,}"])
    _add_table(doc, T["tbl_info"], qc_rows, widths=[9.0, 7.8])

    if not is_1d and xyz is not None:
        xyz_arr = np.asarray(xyz, dtype=float)
        if xyz_arr.ndim == 2 and xyz_arr.shape[1] == 3 and len(xyz_arr):
            cnames = ctx.get("coordinate_names", ["X", "Y", z_name])
            c_rows = [
                [str(cnames[j]), _fmt(np.nanmin(xyz_arr[:, j]), 6), _fmt(np.nanmax(xyz_arr[:, j]), 6), _fmt(np.ptp(xyz_arr[:, j]), 6)]
                for j in range(3)
            ]
            _add_table(doc, ["Trục tọa độ" if lang == "vi" else "Axis", "Min", "Max", "Biên độ (Span)" if lang == "vi" else "Span"],
                       c_rows, widths=[4.2, 4.2, 4.2, 4.2])

    _add_figure(
        doc, _plot_data_support(ctx, lang),
        fc.next_caption("Phân bố mẫu thực trong miền khảo sát." if lang == "vi" else "Distribution of real sample locations within the study domain."),
        width_in=6.0,
    )
    _add_body(
        doc,
        ("Kiểm soát chất lượng cho thấy chỉ các điểm đo thực hợp lệ sau khi loại giá trị null và gộp trùng tọa độ mới được đưa vào phân tích; không có điểm đo hoặc giếng giả nào được sinh thêm."
         if lang == "vi" else
         "Quality control confirms that only valid real observations remaining after null removal and duplicate merging are used; no synthetic wells or artificial points were added."),
    )

    # -------------------- 2. CELL DECLUSTERING --------------------
    _add_heading(doc, T["sec_2"])
    if decl is not None:
        diff_m = (float(decl["declust_mean"]) - float(decl["naive_mean"])) / (abs(float(decl["naive_mean"])) or 1.0) * 100
        diff_s = (float(decl["declust_std"]) - float(decl["naive_std"])) / (abs(float(decl["naive_std"])) or 1.0) * 100
        decl_rows = [
            ["Kích thước ô tối ưu L" if lang == "vi" else "Optimal cell size L", "—", _fmt(decl["opt_size"], 5), "—"],
            ["Trung bình (Mean)" if lang == "vi" else "Mean", _fmt(decl["naive_mean"], 5), _fmt(decl["declust_mean"], 5), f"{diff_m:+.2f}%"],
            ["Độ lệch chuẩn (Std)" if lang == "vi" else "Std", _fmt(decl["naive_std"], 5), _fmt(decl["declust_std"], 5), f"{diff_s:+.2f}%"],
        ]
        _add_table(doc, T["tbl_decl"], decl_rows, widths=[5.0, 4.0, 4.0, 3.8])
        _add_figure(doc, _plot_declustering(decl, lang),
                    fc.next_caption("Đường cong tối ưu kích thước ô Cell Declustering." if lang == "vi" else "Cell Declustering cell-size optimization curve."),
                    width_in=5.8)
        _add_body(
            doc,
            (f"Cell Declustering đạt kích thước ô tối ưu L = {_fmt(decl['opt_size'], 4)}, làm trung bình thay đổi {diff_m:+.2f}% so với trung bình gốc. Điều này phản ánh mức độ lệch phân bố mẫu cụm giếng trên mặt bằng."
             if lang == "vi" else
             f"Cell Declustering identified an optimal cell size L = {_fmt(decl['opt_size'], 4)}, shifting the mean by {diff_m:+.2f}% relative to the naive mean and quantifying spatial clustering bias."),
        )
    else:
        _not_run_callout(doc, lang)

    # -------------------- 3. STATISTICS & NORMALIZATION --------------------
    _add_heading(doc, T["sec_3"])
    desc = gc.describe(ctx["z_raw"], decl["weights"] if decl is not None else None)
    _add_table(doc, T["tbl_stats"], _format_stat_rows(desc, lang), widths=[7.2, 4.2, 5.4])

    auto_tab = ctx.get("auto_tab")
    if isinstance(auto_tab, pd.DataFrame) and not auto_tab.empty:
        t_rows = [
            [str(r["Biến đổi"]), _fmt(r["W"], 4), _fmt(r["p-value"], 4), _fmt(r["Skew"], 3)]
            for _, r in auto_tab.iterrows()
        ]
        _add_table(doc, ["Phép biến đổi" if lang == "vi" else "Transform", "Shapiro-Wilk W", "p-value", "Skewness"],
                   t_rows, widths=[4.6, 4.0, 4.2, 4.0], font_size=8.8)

    nm1, nm2 = ctx.get("nm_raw", {}), ctx.get("nm_tr", {})
    if nm1 and nm2:
        _add_body(doc, _normality_statement(nm1, len(ctx.get("z_raw", [])), lang))
        _add_body(
            doc,
            (f"Phép biến đổi đang sử dụng: {ctx.get('tname', 'N/A')} → Shapiro-Wilk sau biến đổi: W = {float(nm2.get('W', np.nan)):.4f}, p = {float(nm2.get('p', np.nan)):.4g}, skewness = {float(nm2.get('skew', np.nan)):.3f}."
             if lang == "vi" else
             f"Applied transformation: {ctx.get('tname', 'N/A')} → Post-transform Shapiro-Wilk: W = {float(nm2.get('W', np.nan)):.4f}, p = {float(nm2.get('p', np.nan)):.4g}, skewness = {float(nm2.get('skew', np.nan)):.3f}."),
        )
        _add_figure(doc, _plot_hist_qq(ctx["z_raw"], ctx["z_tr"], vcol, lang),
                    fc.next_caption("Phân bố gốc, phân bố sau biến đổi và đồ thị Q–Q chuẩn." if lang == "vi" else "Raw distribution, transformed distribution, and normal Q–Q plot."),
                    width_in=6.3)

    # -------------------- 4. 2D ISOTROPIC (OR 1D) VARIOGRAM --------------------
    _add_heading(doc, T["sec_4_1d"] if is_1d else T["sec_4"])
    lags = ctx.get("lags")
    gam = ctx.get("gam")
    counts = ctx.get("counts")
    if lags is not None and gam is not None and len(lags) > 0:
        v_meta_rows = [
            ["Khoảng cách lag tối đa (Lag max)" if lang == "vi" else "Maximum lag distance", _fmt(ctx.get("max_dist", np.nan), 5)],
            ["Số lag hợp lệ" if lang == "vi" else "Valid lags", f"{len(lags)}"],
            ["Lag nhỏ nhất / lớn nhất" if lang == "vi" else "Min / Max lag", f"{_fmt(np.min(lags), 4)} / {_fmt(np.max(lags), 4)}"],
            ["Phương sai mẫu (thang biến đổi)" if lang == "vi" else "Sample variance (transformed)", _fmt(np.var(ctx["z_tr"], ddof=1), 4)],
        ]
        _add_table(doc, T["tbl_info"], v_meta_rows, widths=[9.0, 7.8])
        _add_figure(doc, _plot_vario_experimental(lags, gam, counts, ctx["z_tr"], lang),
                    fc.next_caption("Semivariogram thực nghiệm đẳng hướng kèm số cặp mẫu mỗi lag." if lang == "vi" else "Experimental isotropic semivariogram with pair counts per lag."),
                    width_in=5.9)
    else:
        _not_run_callout(doc, lang)

    # -------------------- 5. 2D DIRECTIONAL VARIOGRAM --------------------
    _add_heading(doc, T["sec_5"])
    if not is_1d and aniso is not None:
        a_rows = [
            ["Phương vị chính (Azimuth)" if lang == "vi" else "Major Azimuth", f"{float(aniso['azimuth']):.1f}°"],
            ["Dung sai góc (±)" if lang == "vi" else "Angular tolerance (±)", f"{float(aniso.get('tol', np.nan)):.1f}°"],
            ["Mô hình khớp dị hướng" if lang == "vi" else "Fitted directional model", str(aniso.get("model", "N/A"))],
            ["Range phương chính (a₁)" if lang == "vi" else "Major range (a₁)", _fmt(aniso.get("a_maj"), 4)],
            ["Range phương phụ (a₂)" if lang == "vi" else "Minor range (a₂)", _fmt(aniso.get("a_min"), 4)],
            ["Tỉ số dị hướng (a₁ / a₂)" if lang == "vi" else "Anisotropy ratio (a₁ / a₂)", _fmt(aniso.get("ratio"), 3)],
            ["Áp dụng cho Kriging/SGS" if lang == "vi" else "Applied to Kriging/SGS",
             ("Có" if aniso.get("applied", True) else "Không") if lang == "vi" else ("Yes" if aniso.get("applied", True) else "No")],
        ]
        _add_table(doc, T["tbl_info"], a_rows, widths=[9.0, 7.8])
        _add_figure(doc, _plot_aniso(aniso, lang),
                    fc.next_caption("Variogram 2D dị hướng theo phương chính và phương phụ." if lang == "vi" else "2D directional variogram along major and minor axes."),
                    width_in=5.9)
        _add_body(
            doc,
            (f"Kết quả dị hướng 2D ghi nhận phương liên tục chính ở góc {float(aniso['azimuth']):.1f}° với tỉ số range a₁/a₂ = {_fmt(aniso.get('ratio'), 3)}. Cần đối chiếu với hướng trầm tích và cấu trúc vỉa thực tế."
             if lang == "vi" else
             f"The 2D directional variogram indicates a major continuity azimuth of {float(aniso['azimuth']):.1f}° with range ratio a₁/a₂ = {_fmt(aniso.get('ratio'), 3)}, which should be cross-checked with depositional geology."),
        )
    else:
        _not_run_callout(doc, lang)

    # -------------------- 6. 3D VARIOGRAM --------------------
    _add_heading(doc, T["sec_6"])
    if not is_1d and v3d is not None:
        ph, pv = v3d.get("p_h"), v3d.get("p_v")
        ah = float(ph[2]) if ph is not None and len(ph) > 2 else np.nan
        av = float(pv[2]) if pv is not None and len(pv) > 2 else np.nan
        r3 = ah / av if np.isfinite(ah) and np.isfinite(av) and av > 0 else np.nan
        v3_rows = [
            ["Mô hình khớp 3D" if lang == "vi" else "3D fitted model", str(v3d.get("model", "N/A"))],
            ["Lag max ngang / đứng" if lang == "vi" else "Max lag horizontal / vertical", f"{_fmt(v3d.get('max_dist_h'), 4)} / {_fmt(v3d.get('max_dist_v'), 4)}"],
            ["Range phương ngang (aₕ)" if lang == "vi" else "Horizontal range (aₕ)", _fmt(ah, 4)],
            ["Range phương đứng (aᵥ)" if lang == "vi" else "Vertical range (aᵥ)", _fmt(av, 4)],
            ["Tỉ số dị hướng ngang/đứng (aₕ/aᵥ)" if lang == "vi" else "Horizontal/vertical ratio (aₕ/aᵥ)", _fmt(r3, 3)],
        ]
        _add_table(doc, T["tbl_info"], v3_rows, widths=[9.0, 7.8])
        _add_figure(doc, _plot_3d_variogram(v3d, lang),
                    fc.next_caption("Variogram 3D tách riêng phương ngang (XY) và phương đứng (Z)." if lang == "vi" else "3D variogram separated into horizontal (XY) and vertical (Z) directions."),
                    width_in=6.2)
    else:
        _not_run_callout(doc, lang)

    # -------------------- 7. MODEL FITTING & CROSS-VALIDATION --------------------
    _add_heading(doc, T["sec_7"])
    if fit_tab is not None and len(fit_tab) > 0:
        rows = []
        for _, rr in fit_tab.iterrows():
            rec_val = str(rr.get("Đề xuất", ""))
            if lang == "en":
                rec_val = "YES" if rec_val.upper() == "CÓ" else ""
            rows.append([
                str(rr.get("Mô hình", "N/A")),
                _fmt(rr.get("Nugget", np.nan), 3),
                _fmt(rr.get("Partial sill", np.nan), 3),
                _fmt(rr.get("Sill", np.nan), 3),
                _fmt(rr.get("Range", np.nan), 4),
                _fmt(rr.get("R²", np.nan), 3),
                _fmt(rr.get("CV RMSE", np.nan), 4),
                _fmt(rr.get("CV ME", np.nan), 3),
                _fmt(rr.get("MSDR", np.nan), 3),
                rec_val,
            ])
        _add_table(doc, T["tbl_cv"], rows, widths=[2.4, 1.5, 1.7, 1.4, 1.6, 1.3, 1.8, 1.6, 1.4, 1.4], font_size=7.9)
        _add_figure(
            doc,
            _plot_vario_and_cv(lags, gam, ctx.get("fit_params", {}), best_model, ctx["max_dist"], ctx["z_tr"], ctx.get("fit_cv"), selected_model, lang),
            fc.next_caption("Khớp các mô hình Variogram lý thuyết và đồ thị LOO Cross-Validation." if lang == "vi" else "Fitted theoretical variogram models and LOO Cross-Validation scatter plot."),
            width_in=6.4,
        )
        if best_row is not None:
            skill = float(best_row.get("CV Skill vs Pure Nugget (%)", np.nan))
            ns = float(best_row.get("Nugget/Sill (%)", np.nan))
            if best_model == "Pure Nugget":
                _add_callout(doc, "Kết quả chọn mô hình" if lang == "vi" else "Model Selection Verdict", T["no_evidence"], "warning")
            else:
                msg = (
                    f"Mô hình đề xuất là {best_model} (CV RMSE = {_fmt(best_row.get('CV RMSE'))}, cải thiện {_fmt_pct(skill)} so với Pure Nugget; CV ME = {_fmt(best_row.get('CV ME'))}; MSDR = {_fmt(best_row.get('MSDR'))}; Nugget/Sill = {_fmt_pct(ns)})."
                    if lang == "vi" else
                    f"Recommended model is {best_model} (CV RMSE = {_fmt(best_row.get('CV RMSE'))}, {_fmt_pct(skill)} improvement over Pure Nugget; CV ME = {_fmt(best_row.get('CV ME'))}; MSDR = {_fmt(best_row.get('MSDR'))}; Nugget/Sill = {_fmt_pct(ns)})."
                )
                _add_callout(doc, "Kết quả chọn mô hình" if lang == "vi" else "Model Selection Verdict", msg, "success")
    else:
        _not_run_callout(doc, lang)

    # -------------------- 8. ORDINARY KRIGING --------------------
    _add_heading(doc, T["sec_8"])
    if is_1d:
        if krig1d is not None:
            fig, ax = plt.subplots(figsize=(7.6, 4.2))
            depth = np.asarray(krig1d["depth"], dtype=float)
            est = np.asarray(krig1d["estimate"], dtype=float)
            ax.plot(est, depth, color="#1F5A85", lw=2, label="Ordinary Kriging 1D")
            if "low" in krig1d and "high" in krig1d:
                ax.fill_betweenx(depth, krig1d["low"], krig1d["high"], color="#4C78A8", alpha=0.18, label="95% CI")
            ax.scatter(ctx["z_raw"], np.asarray(ctx["xy"])[:, 0], c="#C44E52", s=16, label="Observed" if lang == "en" else "Mẫu thực", zorder=3)
            ax.invert_yaxis()
            ax.set_xlabel(vcol)
            ax.set_ylabel("Depth" if lang == "en" else "Độ sâu")
            ax.set_title("1D Ordinary Kriging Profile" if lang == "en" else "Hồ sơ nội suy Ordinary Kriging 1D", fontweight="bold")
            ax.grid(alpha=0.22)
            ax.legend(fontsize=8.2)
            fig.tight_layout()
            _add_figure(doc, fig, fc.next_caption("Hồ sơ nội suy Ordinary Kriging 1D theo độ sâu." if lang == "vi" else "1D Ordinary Kriging profile along depth."), width_in=6.0)
        else:
            _not_run_callout(doc, lang)
    elif krig is not None:
        e_vals = _safe_array(krig["E"])
        v_vals = _safe_array(np.sqrt(np.maximum(krig["V"], 0.0)))
        ok_rows = [
            ["Mô hình sử dụng" if lang == "vi" else "Variogram model", str(krig.get("model", selected_model))],
            ["Kích thước lưới (NX × NY)" if lang == "vi" else "Grid dimensions (NX × NY)", f"{len(krig['gx'])} × {len(krig['gy'])}"],
            ["Giá trị ước lượng (Min / Mean / Max)" if lang == "vi" else "Estimate (Min / Mean / Max)",
             f"{_fmt(np.min(e_vals), 4)} / {_fmt(np.mean(e_vals), 4)} / {_fmt(np.max(e_vals), 4)}" if len(e_vals) else "N/A"],
            ["Độ lệch chuẩn Kriging (Mean / Max)" if lang == "vi" else "Kriging Std (Mean / Max)",
             f"{_fmt(np.mean(v_vals), 4)} / {_fmt(np.max(v_vals), 4)}" if len(v_vals) else "N/A"],
        ]
        _add_table(doc, T["tbl_info"], ok_rows, widths=[9.0, 7.8])
        _add_figure(doc, _plot_kriging_maps(krig["gx"], krig["gy"], krig["E"], krig["V"], ctx["xy"], vcol, lang),
                    fc.next_caption("Bản đồ ước lượng Ordinary Kriging (kèm đường đồng mức) và độ lệch chuẩn." if lang == "vi" else "Ordinary Kriging estimate map (with contours) and estimation standard deviation."),
                    width_in=6.4)
        _add_body(
            doc,
            ("Bản đồ Ordinary Kriging thể hiện trường ước lượng trơn nhất (BLUE) tại các nút lưới, với độ lệch chuẩn nhỏ nhất tại vị trí giếng thực và tăng dần khi ra xa vùng lấy mẫu."
             if lang == "vi" else
             "The Ordinary Kriging map provides the Best Linear Unbiased Estimate (BLUE) across the grid, with minimum standard deviation at real well locations and higher uncertainty in sparsely sampled zones."),
        )
    else:
        _not_run_callout(doc, lang)

    # -------------------- 9. KED & CO-KRIGING --------------------
    _add_heading(doc, T["sec_9"])
    if not is_1d and sec_k is not None:
        e_sec = _safe_array(sec_k["E"])
        sec_rows = [
            ["Phương pháp tích hợp" if lang == "vi" else "Integration method", str(sec_k.get("method", "N/A"))],
            ["Biến phụ / Địa chấn" if lang == "vi" else "Secondary attribute", str(sec_k.get("scol", "N/A"))],
            ["Hệ số tương quan Pearson (r)" if lang == "vi" else "Pearson correlation (r)", f"{float(sec_k.get('rho', np.nan)):.3f}"],
            ["Kích thước lưới (NX × NY)" if lang == "vi" else "Grid dimensions (NX × NY)", f"{len(sec_k['gx'])} × {len(sec_k['gy'])}"],
            ["Ước lượng (Min / Mean / Max)" if lang == "vi" else "Estimate (Min / Mean / Max)",
             f"{_fmt(np.min(e_sec), 4)} / {_fmt(np.mean(e_sec), 4)} / {_fmt(np.max(e_sec), 4)}" if len(e_sec) else "N/A"],
        ]
        _add_table(doc, T["tbl_info"], sec_rows, widths=[9.0, 7.8])
        _add_figure(doc, _plot_kriging_maps(sec_k["gx"], sec_k["gy"], sec_k["E"], sec_k["V"], ctx["xy"], vcol, lang, title_left=str(sec_k.get("method", "KED / Co-Kriging"))),
                    fc.next_caption("Bản đồ nội suy tích hợp biến phụ (KED / Co-Kriging) và độ lệch chuẩn." if lang == "vi" else "Secondary-integrated estimation (KED / Co-Kriging) and estimation standard deviation."),
                    width_in=6.4)
    else:
        _not_run_callout(doc, lang)

    # -------------------- 10. SGS & STOIIP P10/P50/P90 --------------------
    _add_heading(doc, T["sec_10"])
    if not is_1d and sgs is not None:
        sgs_rows = [
            ["Kích thước lưới mô phỏng" if lang == "vi" else "Simulation grid", f"{len(sgs['gx'])} × {len(sgs['gy'])}"],
            ["Số realization (N)" if lang == "vi" else "Number of realizations (N)", f"{int(sgs.get('n_real', 0))}"],
        ]
        vp = ctx.get("vol_params")
        if isinstance(vp, dict):
            sgs_rows.extend([
                ["Diện tích miền (m²)" if lang == "vi" else "Domain area (m²)", f"{vp.get('area', np.nan):,.1f}"],
                ["Chiều dày h (m) / NTG / Sw / Bo" if lang == "vi" else "Thickness h (m) / NTG / Sw / Bo",
                 f"{vp.get('thickness')} / {vp.get('ntg')} / {vp.get('sw')} / {vp.get('bo')}"],
            ])
        _add_table(doc, T["tbl_info"], sgs_rows, widths=[9.0, 7.8])
        if vol is not None:
            volume_rows = [
                ["P90 (Tin cậy cao)" if lang == "vi" else "P90 (Low / Conservative)", f"{vol['P90_m3']:,.0f}", f"{vol['P90_mmstb']:.3f}",
                 "90% xác suất trữ lượng thực ≥ giá trị này" if lang == "vi" else "90% probability actual volume ≥ this value"],
                ["P50 (Trung vị)" if lang == "vi" else "P50 (Median)", f"{vol['P50_m3']:,.0f}", f"{vol['P50_mmstb']:.3f}",
                 "50% xác suất trữ lượng thực ≥ giá trị này" if lang == "vi" else "50% probability actual volume ≥ this value"],
                ["P10 (Lạc quan)" if lang == "vi" else "P10 (High / Optimistic)", f"{vol['P10_m3']:,.0f}", f"{vol['P10_mmstb']:.3f}",
                 "10% xác suất trữ lượng thực ≥ giá trị này" if lang == "vi" else "10% probability actual volume ≥ this value"],
                ["Kỳ vọng (Mean)" if lang == "vi" else "Arithmetic Mean", f"{vol['Mean_m3']:,.0f}", f"{vol['Mean_mmstb']:.3f}",
                 f"P10/P90 = {vol['P10_mmstb']/max(vol['P90_mmstb'], 1e-9):.2f}"],
            ]
            _add_table(doc, T["tbl_volume"], volume_rows, widths=[3.6, 3.1, 3.1, 7.0], font_size=8.4)
        _add_figure(doc, _plot_sgs(sgs, vol, vcol, lang),
                    fc.next_caption("Bản đồ thống kê mô phỏng SGS (E-type, P90, Realization #1) và phân bố STOIIP." if lang == "vi" else "SGS summary maps (E-type, P90, Realization #1) and STOIIP probability distribution."),
                    width_in=6.4)
    else:
        _not_run_callout(doc, lang)

    # -------------------- 11. 3D ORDINARY KRIGING SIMULATION --------------------
    _add_heading(doc, T["sec_11"])
    if not is_1d and krig3d is not None:
        e3 = _safe_array(krig3d["E"])
        v3 = _safe_array(np.sqrt(np.maximum(krig3d["V"], 0.0)))
        k3_rows = [
            ["Mô hình Variogram 3D" if lang == "vi" else "3D Variogram model", str(krig3d.get("model", "N/A"))],
            ["Kích thước lưới 3D (NX × NY × NZ)" if lang == "vi" else "3D Grid size (NX × NY × NZ)",
             f"{len(krig3d['gx'])} × {len(krig3d['gy'])} × {len(krig3d['gz'])} = {len(krig3d['gx'])*len(krig3d['gy'])*len(krig3d['gz']):,} nút"],
            ["Số mẫu lân cận 3D" if lang == "vi" else "3D search neighbors", str(krig3d.get("neighbors", "N/A"))],
            ["Range ngang aₕ / Range đứng aᵥ" if lang == "vi" else "Horizontal range aₕ / Vertical range aᵥ",
             f"{_fmt(krig3d.get('a_h'), 4)} / {_fmt(krig3d.get('a_v'), 4)}"],
            ["Dị hướng ngang (Azimuth / Ratio)" if lang == "vi" else "Horizontal anisotropy (Azimuth / Ratio)",
             f"{float(krig3d.get('azimuth', 0.0)):.1f}° / {_fmt(krig3d.get('h_ratio', 1.0), 3)}"],
            ["Tỉ số co giãn đứng (aₕ / aᵥ)" if lang == "vi" else "Vertical scaling ratio (aₕ / aᵥ)", _fmt(krig3d.get("v_ratio", 1.0), 3)],
            ["Thống kê thể tích (Min / Mean / Median / Max)" if lang == "vi" else "Volume stats (Min / Mean / Median / Max)",
             f"{_fmt(np.min(e3), 4)} / {_fmt(np.mean(e3), 4)} / {_fmt(np.median(e3), 4)} / {_fmt(np.max(e3), 4)}" if len(e3) else "N/A"],
            ["Độ lệch chuẩn Kriging 3D (Mean / Max)" if lang == "vi" else "3D Kriging Std (Mean / Max)",
             f"{_fmt(np.mean(v3), 4)} / {_fmt(np.max(v3), 4)}" if len(v3) else "N/A"],
        ]
        _add_table(doc, T["tbl_info"], k3_rows, widths=[9.0, 7.8])

        cv3d = krig3d.get("cv3d")
        if isinstance(cv3d, dict) and "metrics" in cv3d:
            m3 = cv3d["metrics"]
            cv3_rows = [
                ["CV ME (Sai số trung bình)" if lang == "vi" else "CV ME (Mean Error)", _fmt(m3.get("CV ME"), 4)],
                ["CV RMSE", _fmt(m3.get("CV RMSE"), 4)],
                ["CV MAE", _fmt(m3.get("CV MAE"), 4)],
                ["MSDR (Chuẩn hóa phương sai)" if lang == "vi" else "MSDR (Variance calibration)", _fmt(m3.get("MSDR"), 4)],
                ["CV R²", _fmt(m3.get("CV R²"), 4)],
                ["CV Skill so với Pure Nugget (%)" if lang == "vi" else "CV Skill vs Pure Nugget (%)", _fmt_pct(m3.get("CV Skill vs Pure Nugget (%)"), 2)],
            ]
            _add_table(doc, ["Chỉ tiêu kiểm định Kriging 3D (LOO-CV)" if lang == "vi" else "3D Kriging LOO-CV Metric", "Giá trị" if lang == "vi" else "Value"],
                       cv3_rows, widths=[9.8, 7.0])
            _add_figure(doc, _plot_cv3d(cv3d, lang),
                        fc.next_caption("Kiểm định LOO Cross-Validation cho thuật toán Ordinary Kriging 3D trên dữ liệu thực." if lang == "vi" else "Leave-One-Out Cross-Validation for 3D Ordinary Kriging on real samples."),
                        width_in=4.8)
    else:
        _not_run_callout(doc, lang)

    # -------------------- 12. 3D VOLUME & Z-LEVEL SLICES --------------------
    _add_heading(doc, T["sec_12"])
    if not is_1d and krig3d is not None:
        _add_figure(
            doc, _plot_kriging3d_volume(krig3d, xyz, vcol, z_name, lang),
            fc.next_caption(f"Hình thể tích 3D bán trong suốt và Isosurface nhiều lớp ({vcol}, thang màu {krig3d.get('colorscale', 'Viridis')})."
                            if lang == "vi" else
                            f"3D semi-transparent volume and multi-layer isosurface shells ({vcol}, {krig3d.get('colorscale', 'Viridis')} colorscale)."),
            width_in=6.4,
            note=("Hình 3D ẩn các chấm mẫu để hiển thị rõ bề mặt/thể tích; mọi giá trị đều nội suy hoàn toàn từ dữ liệu thực, không thêm giếng giả." if lang == "vi" else "Sample markers are omitted on the 3D view for visual clarity; all values are interpolated strictly from real samples with no synthetic wells."),
        )
        _add_figure(
            doc, _plot_kriging3d_slices_with_contours(krig3d, xyz, vcol, z_name, lang),
            fc.next_caption(f"Các lát cắt ngang XY theo trục {z_name} kèm đường đồng mức và độ lệch chuẩn Kriging 3D."
                            if lang == "vi" else
                            f"Horizontal XY slices along {z_name} with labeled contours and 3D Kriging standard deviation."),
            width_in=6.4,
            note=("Điểm vàng đánh dấu mẫu thực nằm sát mặt phẳng lát cắt Z; điểm xám là hình chiếu các mẫu thực khác trên mặt bằng XY."
                  if lang == "vi" else
                  "Gold markers highlight real samples near the Z slice plane; gray markers show XY projections of other real samples."),
        )
    else:
        _not_run_callout(doc, lang)

    # -------------------- 13. INTERPRETATION, CONCLUSIONS & LIMITATIONS --------------------
    _add_heading(doc, T["sec_13"])
    conclusions = []
    if best_row is not None:
        if best_model == "Pure Nugget":
            conclusions.append(T["no_evidence"])
        else:
            conclusions.append(
                f"Cấu trúc không gian: Mô hình đề xuất là {best_model} (CV RMSE = {_fmt(best_row.get('CV RMSE'))}, MSDR = {_fmt(best_row.get('MSDR'))})."
                if lang == "vi" else
                f"Spatial structure: Recommended model is {best_model} (CV RMSE = {_fmt(best_row.get('CV RMSE'))}, MSDR = {_fmt(best_row.get('MSDR'))})."
            )
    if decl is not None:
        diff_m = (float(decl["declust_mean"]) - float(decl["naive_mean"])) / (abs(float(decl["naive_mean"])) or 1.0) * 100
        conclusions.append(
            f"Declustering: Hiệu chỉnh cụm giếng tại ô tối ưu L = {_fmt(decl['opt_size'], 4)} làm trung bình thay đổi {diff_m:+.2f}%."
            if lang == "vi" else
            f"Declustering: Cell declustering at optimal L = {_fmt(decl['opt_size'], 4)} shifted the global mean by {diff_m:+.2f}%."
        )
    if aniso is not None:
        conclusions.append(
            f"Dị hướng 2D: Phương liên tục chính {float(aniso['azimuth']):.1f}°, tỉ số dị hướng {_fmt(aniso.get('ratio'), 3)}."
            if lang == "vi" else
            f"2D Anisotropy: Major continuity azimuth {float(aniso['azimuth']):.1f}° with anisotropy ratio {_fmt(aniso.get('ratio'), 3)}."
        )
    if krig3d is not None:
        cv3_txt = ""
        if isinstance(krig3d.get("cv3d"), dict) and "metrics" in krig3d["cv3d"]:
            m3 = krig3d["cv3d"]["metrics"]
            cv3_txt = (f" Kiểm định LOO-CV 3D đạt CV RMSE = {_fmt(m3.get('CV RMSE'))}, MSDR = {_fmt(m3.get('MSDR'))}, CV R² = {_fmt(m3.get('CV R²'))}."
                       if lang == "vi" else
                       f" 3D LOO-CV achieved CV RMSE = {_fmt(m3.get('CV RMSE'))}, MSDR = {_fmt(m3.get('MSDR'))}, CV R² = {_fmt(m3.get('CV R²'))}.")
        conclusions.append(
            f"Mô phỏng Kriging 3D: Đã dựng khối thể tích {len(krig3d['gx'])}×{len(krig3d['gy'])}×{len(krig3d['gz'])} nút theo mô hình {krig3d.get('model')} với tỉ số ngang/đứng aₕ/aᵥ = {_fmt(krig3d.get('v_ratio'), 3)}.{cv3_txt}"
            if lang == "vi" else
            f"3D Kriging: Built a {len(krig3d['gx'])}×{len(krig3d['gy'])}×{len(krig3d['gz'])} volume using {krig3d.get('model')} with horizontal/vertical ratio aₕ/aᵥ = {_fmt(krig3d.get('v_ratio'), 3)}.{cv3_txt}"
        )
    if vol is not None:
        conclusions.append(
            f"Trữ lượng STOIIP (SGS): P90 = {vol['P90_mmstb']:.3f} MMSTB, P50 = {vol['P50_mmstb']:.3f} MMSTB, P10 = {vol['P10_mmstb']:.3f} MMSTB."
            if lang == "vi" else
            f"Volumetrics (SGS STOIIP): P90 = {vol['P90_mmstb']:.3f} MMSTB, P50 = {vol['P50_mmstb']:.3f} MMSTB, P10 = {vol['P10_mmstb']:.3f} MMSTB."
        )
    for item in conclusions:
        p = doc.add_paragraph(style="List Bullet")
        p.paragraph_format.space_after = Pt(4)
        _set_run_font(p.add_run(item), 10.4)

    _add_heading(doc, "Giới hạn phương pháp và khuyến nghị" if lang == "vi" else "Methodological Limitations and Recommendations", level=2)
    limits = (
        [
            "Kết quả nội suy 2D/3D phản ánh phân bố thuộc tính trong miền bao của dữ liệu mẫu thực; các vùng ngoại suy xa giếng có độ lệch chuẩn lớn cần đánh giá thận trọng.",
            "LOO Cross-Validation là công cụ chẩn đoán nội bộ; nên kết hợp thêm kiểm định theo giếng giữ lại (leave-one-well-out) khi có nhiều giếng.",
            "Mô hình thể tích 3D theo dị hướng hình học chưa bao gồm ràng buộc đứt gãy, mặt nóc/đáy địa tầng hay phân miền tướng đá; cần tích hợp mô hình địa chất cấu trúc khi thiết kế khai thác.",
        ]
        if lang == "vi"
        else [
            "2D/3D interpolation reflects property distribution within the convex hull of real samples; extrapolated zones with elevated Kriging standard deviation require caution.",
            "LOO Cross-Validation is an internal diagnostic; leave-one-well-out validation is recommended when additional wells are available.",
            "The geometric-anisotropy 3D volume does not incorporate structural faults, stratigraphic horizons, or facies domains; structural geological modeling should be integrated before field development decisions.",
        ]
    )
    for lim in limits:
        p = doc.add_paragraph(style="List Number")
        p.paragraph_format.space_after = Pt(3.5)
        _set_run_font(p.add_run(lim), 10.2)

    _add_heading(doc, T["sec_refs"], level=2)
    refs = [
        "Journel, A. G., & Huijbregts, C. J. (1978). Mining Geostatistics. Academic Press.",
        "Goovaerts, P. (1997). Geostatistics for Natural Resources Evaluation. Oxford University Press.",
        "Deutsch, C. V., & Journel, A. G. (1998). GSLIB: Geostatistical Software Library and User's Guide (2nd ed.). Oxford University Press.",
        "SPE/WPC/AAPG/SPEE/SEG/SPWLA. (2018). Petroleum Resources Management System (PRMS).",
    ]
    for ref in refs:
        p = doc.add_paragraph(ref)
        p.paragraph_format.left_indent = Cm(0.5)
        p.paragraph_format.first_line_indent = Cm(-0.5)
        p.paragraph_format.space_after = Pt(3.5)
        _set_run_font(p.runs[0], 9.4, color=SLATE)

    doc.core_properties.title = T["title"].title()
    doc.core_properties.subject = f"{vcol} | {mode} | PyGeoStat Pro"
    doc.core_properties.author = "PyGeoStat Pro"
    out = io.BytesIO()
    doc.save(out)
    out.seek(0)
    return out.getvalue()


def _slug(text: str, max_len: int = 42) -> str:
    text = unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_").lower()
    return (text[:max_len].strip("_") or "study")


def build_report_filename(ctx: dict, lang: str = "vi", now: datetime | None = None) -> str:
    """Return a clean, reproducible, ASCII-safe file name for report downloads."""
    if lang not in ("vi", "en"):
        raise ValueError("lang must be 'vi' or 'en'")
    now = now or _report_now()
    project = _slug(ctx.get("project_name", "reservoir_study"), 30)
    prop = _slug(ctx.get("vcol", "property"), 24)
    mode = _slug(_mode(ctx), 8).upper()
    stamp = now.strftime("%Y%m%d")
    if lang == "vi":
        stem = f"PyGeoStat_BaoCao_DiaThongKe_{project}_{prop}_{mode}_VI_{stamp}"
    else:
        stem = f"PyGeoStat_Geostatistical_Report_{project}_{prop}_{mode}_EN_{stamp}"
    return stem[:180] + ".docx"

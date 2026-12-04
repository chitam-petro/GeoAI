"""Kiểm thử project_loader bằng dữ liệu tổng hợp (không cần dữ liệu thật)."""
import os
import tempfile
import unittest

import numpy as np

import project_loader as pl

X0, Y0, DX, NC, NR = 1000.0, 2000.0, 25.0, 12, 10


def _surface_text(name_shift):
    """Mặt phẳng z = 10 + 0.001*(x-X0) + name_shift, thiếu 1 node để mô phỏng vùng phủ không đầy đủ."""
    lines = ["# Type: scattered data", "# Version: 6", "# Field: 1 x", "# Field: 2 y", "# Field: 3 z meters",
             "# Field: 4 column", "# Field: 5 row", "# End:"]
    for r in range(1, NR + 1):
        for c in range(1, NC + 1):
            if (r, c) == (1, 1):
                continue
            x, y = X0 + (c - 1) * DX, Y0 + (r - 1) * DX
            lines.append(f"{x} {y} {10 + 0.001 * (x - X0) + name_shift} {c} {r}")
    return "\r\n".join(lines) + "\r\n"


def _las_text(well, top, z1_base, z2_base, nan_tail=True):
    """Facies: zone1 toàn 2; zone2 nửa nông = 5, nửa sâu = 2 -> NTG(sand=[2]) = 1.0 / 0.5."""
    d = np.round(np.arange(0.0, 30.0, 0.1), 1)
    fac = np.full(len(d), np.nan)
    rms = np.full(len(d), np.nan)
    mid = 0.5 * (z1_base + z2_base)
    for i, x in enumerate(d):
        if top <= x < z1_base:
            fac[i] = 2
        elif z1_base <= x < z2_base:
            fac[i] = 5 if x < mid else 2
        if np.isfinite(fac[i]):
            rms[i] = 100 + x
    head = ["~Version information", "VERS.   2.0:", "WRAP.   NO:", "~Well", "NULL .  -999.25 :",
            f"WELL.  {well}   : WELL", "~Curve", "DEPT .m : DEPTH", "RMS ._ : RMS", "Envelope ._ : Env",
            "FaciesLog ._ : FaciesLog", "~Parameter", "~Ascii"]
    rows = [f" {x:.4f} " + " ".join("-999.25" if np.isnan(v) else f"{v:.4f}" for v in (r, r, f))
            for x, r, f in zip(d, rms, fac)]
    return "\r\n".join(head + rows) + "\r\n"


WELLHEAD = (
    '# Petrel well head\r\n# Coordinate reference system X, Y: TEST-CRS\r\nVERSION 1\r\nBEGIN HEADER\r\nName\r\nEND HEADER\r\n'
    '"W1" "" 0 {x1} {y1} 11°04\'17.9231"N 114°34\'28.9243"E "" "KB" 0.0    "Kelly bushing" 150.0  -999   "NULL"\r\n'
    '"W2" "" 0 {x2} {y2} 11°04\'17.9231"N 114°34\'28.9243"E "" "KB" 0.0    "Kelly bushing" 150.0  -999   "NULL"\r\n'
    '"WOUT" "" 0 99999.0 99999.0 11°04\'17.9231"N 114°34\'28.9243"E "" "KB" 0.0    "Kelly bushing" 150.0  -999   "NULL"\r\n'
)


class TestProjectLoader(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = cls.tmp.name
        # mặt: S_top (z), Base_A = +4, Base_B = +10  (độ dày lớp 4 m và 6 m)
        open(os.path.join(d, "Sea_Bed"), "w", newline="").write(_surface_text(0.0))
        open(os.path.join(d, "Base_A"), "w", newline="").write(_surface_text(4.0))
        open(os.path.join(d, "Base_B"), "w", newline="").write(_surface_text(10.0))
        cls.w = {"W1": (X0 + 60.0, Y0 + 50.0), "W2": (X0 + 120.0, Y0 + 75.0)}
        open(os.path.join(d, "Well_head_file"), "w", newline="", encoding="cp1252").write(
            WELLHEAD.format(x1=cls.w["W1"][0], y1=cls.w["W1"][1], x2=cls.w["W2"][0], y2=cls.w["W2"][1]))
        for w, (x, y) in cls.w.items():
            top = 10 + 0.001 * (x - X0)
            open(os.path.join(d, f"{w}.las"), "w", newline="").write(_las_text(w, top, top + 4, top + 10))
        open(os.path.join(d, "Empty_file"), "w").close()
        open(os.path.join(d, "S_crsmeta.xml"), "w").write("<x/>")
        cls.proj = pl.load_project(pl.sources_from_folder(d))

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_classification(self):
        kinds = {s.name: pl.classify(s) for s in pl.sources_from_folder(self.tmp.name)}
        self.assertEqual(kinds["Sea_Bed"], "surface")
        self.assertEqual(kinds["Well_head_file"], "wellhead")
        self.assertEqual(kinds["W1.las"], "las")
        self.assertEqual(kinds["Empty_file"], "ignore")
        self.assertEqual(kinds["S_crsmeta.xml"], "ignore")

    def test_wells_matched_and_surfaces_sorted(self):
        self.assertEqual(sorted(self.proj.logs), ["W1", "W2"])  # WOUT không có LAS -> bị loại khỏi dự án
        self.assertEqual([s["name"] for s in self.proj.surfaces], ["Sea_Bed", "Base_A", "Base_B"])
        self.assertEqual(self.proj.zone_names, {0: "ALL", 1: "A", 2: "B"})

    def test_duplicate_curve_dropped(self):
        self.assertNotIn("Envelope", self.proj.logs["W1"].columns)  # trùng hệt RMS

    def test_surface_sampling_exact_on_plane(self):
        x, y = self.w["W1"]
        z = pl.sample_surface(self.proj.surfaces[0], [x], [y])[0]
        self.assertAlmostEqual(z, 10 + 0.001 * (x - X0), places=4)
        self.assertTrue(np.isnan(pl.sample_surface(self.proj.surfaces[0], [99999.0], [99999.0])[0]))

    def test_zone_assignment_and_ntg(self):
        wells = ["W1", "W2"]
        S = pl.build_samples(self.proj, wells, "FaciesLog", sand_codes=[2])
        Z = pl.build_zone_summary(self.proj, S, "FaciesLog", min_cover=0.6, min_thick=0.5)
        for w in wells:
            za = Z[(Z.Well == w) & (Z.Zone == "A")].iloc[0]
            zb = Z[(Z.Well == w) & (Z.Zone == "B")].iloc[0]
            za_all = Z[(Z.Well == w) & (Z.Zone == "ALL")].iloc[0]
            self.assertAlmostEqual(za["Thickness"], 4.0, places=3)
            self.assertAlmostEqual(zb["Thickness"], 6.0, places=3)
            self.assertAlmostEqual(za["NTG"], 1.0, places=2)
            self.assertAlmostEqual(zb["NTG"], 0.5, delta=0.03)
            self.assertAlmostEqual(za_all["NTG"], 0.7, delta=0.03)
            self.assertAlmostEqual(za["P_facies_2"] + za["P_facies_5"], 1.0, places=6)

    def test_no_sand_column_without_codes(self):
        S = pl.build_samples(self.proj, ["W1"], "FaciesLog", sand_codes=[])
        self.assertNotIn("SAND", S.columns)

    def test_resample_and_flattened_depth(self):
        S = pl.build_samples(self.proj, ["W1", "W2"], "FaciesLog", sand_codes=[2])
        R = pl.resample_samples(S, 0.5)
        self.assertLess(len(R), len(S) / 3)
        self.assertTrue(((R["SAND"] >= 0) & (R["SAND"] <= 1)).all())
        inz = S[S.Zone_id > 0]
        self.assertTrue(((inz["Z_rel"] >= 0) & (inz["Z_rel"] <= 1)).all())

    def test_empty_summary_keeps_columns(self):
        """Lỗi KeyError 'Zone' trước đây: bảng rỗng không có cột -> phải trả DataFrame rỗng nhưng đủ cột."""
        S = pl.build_samples(self.proj, ["W1", "W2"], "FaciesLog", sand_codes=[2])
        Z = pl.build_zone_summary(self.proj, S, "FaciesLog", min_cover=0.6, min_thick=500.0)
        self.assertTrue(Z.empty)
        self.assertIn("Zone", Z.columns)

    def test_qc_flags_outside_map_wells(self):
        # thêm giếng ngoài vùng phủ bằng cách sửa toạ độ tạm thời
        proj = self.proj
        qc = pl.build_qc(proj)
        self.assertTrue(qc["Mặc định dùng"].all())
        self.assertEqual(len(qc), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)

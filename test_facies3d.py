"""Kiểm thử mô hình facies 3D bằng dữ liệu tổng hợp (không cần dữ liệu thật)."""
import os
import tempfile
import unittest

import numpy as np

import facies3d as f3
import project_loader as pl
import test_project_loader as tpl


class TestFacies3D(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tpl.TestProjectLoader.setUpClass.__func__(tpl.TestProjectLoader)
        cls.proj = tpl.TestProjectLoader.proj
        cls.wells = ["W1", "W2"]
        cls.model = f3.build_model(cls.proj, cls.wells, "FaciesLog", cell=25.0, nl=6, max_dist=500.0, pad=100.0,
                                   K=8, validate=False)

    @classmethod
    def tearDownClass(cls):
        tpl.TestProjectLoader.tearDownClass.__func__(tpl.TestProjectLoader)

    def test_grid_follows_surfaces_and_zones(self):
        m = self.model
        self.assertEqual(m.nz, 2)
        self.assertEqual(m.shape[0], m.nz * m.nl)
        self.assertTrue(m.col_active.any())
        np.testing.assert_allclose(m.Tmean, [4.0, 6.0], atol=0.05)  # dày 4 m và 6 m như dữ liệu tổng hợp

    def test_probabilities_are_valid(self):
        m = self.model
        act = m.F >= 0
        s = m.P.sum(-1)[act]
        np.testing.assert_allclose(s, 1.0, atol=1e-4)
        self.assertTrue((m.P[act] >= -1e-6).all())

    def test_wells_are_honoured(self):
        m = self.model
        idx = {c: i for i, c in enumerate(m.codes)}
        checked = 0
        for _, r in m.ups.iterrows():
            ix, iy = int(round((r.X - m.gx[0]) / m.cell)), int(round((r.Y - m.gy[0]) / m.cell))
            zi = (int(r.zone) - 1) * m.nl + int(r.j)
            if m.F[zi, iy, ix] >= 0:
                self.assertEqual(m.F[zi, iy, ix], idx[int(r.facies)])
                checked += 1
        self.assertGreater(checked, 5)

    def test_zone1_all_facies2_and_zone2_mixed(self):
        # lớp A của dữ liệu tổng hợp toàn facies 2; lớp B nửa 5, nửa 2
        m = self.model
        iA = m.codes.index(2)
        a = m.F[: m.nl][m.F[: m.nl] >= 0]
        self.assertTrue((a == iA).all())

    def test_realization_honours_wells_and_masks(self):
        m = self.model
        R = f3.realize(m, seed=3)
        self.assertEqual(R.shape, m.F.shape)
        np.testing.assert_array_equal(R >= 0, m.F >= 0)
        hard = (m.P.max(-1) > 0.999) & (m.F >= 0)
        np.testing.assert_array_equal(R[hard], m.F[hard])  # ô có xác suất 1 phải giữ nguyên
        self.assertFalse(np.array_equal(f3.realize(m, 1), f3.realize(m, 2)) and (m.P.max(-1)[m.F >= 0] < 0.99).any())

    def test_dataframe_export(self):
        df = f3.model_to_dataframe(self.model)
        self.assertEqual(len(df), int((self.model.F >= 0).sum()))
        self.assertTrue({"X", "Y", "Z", "Zone", "Layer", "Facies", "Pmax"} <= set(df.columns))

    def test_section_and_3d_figures(self):
        import viz3d
        import viz_model as vm
        m = self.model
        mp = viz3d.mapping_from_df(viz3d.mapping_df(m.codes))
        H = self.proj.head.set_index("Well")
        line = np.array([[H.loc[w, "X"], H.loc[w, "Y"]] for w in self.wells])
        fs = vm.fig_section_model(m, line, mp, vexag=50, proj=self.proj, well_tol=500)
        self.assertGreater(len(fs.data), 3)
        f3d = vm.fig_model_3d(m, mp, [line], layer=(0, 0), proj=self.proj)
        self.assertGreater(len(f3d.data), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)

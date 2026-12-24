import os
import unittest
from unittest.mock import patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PyQt5.QtCore import QPointF, Qt
from PyQt5.QtTest import QTest
from PyQt5.QtWidgets import QApplication

from step2_manual_correction_qt import CorrectionWindow


class ManualEditModesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        image = np.zeros((240, 240), dtype=np.uint8)
        cells = []
        for x in (20, 200):
            mask = np.zeros_like(image)
            mask[15:26, x - 5:x + 6] = 1
            cells.append({"mask": mask, "cx": x, "cy": 20})
        self.window = CorrectionWindow(
            [image], {0: {"chosen": cells, "all": []}}, "test.tif", "", ""
        )

    def tearDown(self):
        self.window.deleteLater()
        self.app.processEvents()

    def test_delete_stays_active_for_misses_and_multiple_cells(self):
        self.window._btn_del.click()
        self.window._canvas.sig_cell_clicked.emit(110, 200)
        self.assertEqual(self.window._canvas.mode, "delete")
        for x in (20, 200):
            self.window._canvas.sig_cell_clicked.emit(x, 20)
            self.assertEqual(self.window._canvas.mode, "delete")
        self.assertEqual(len(self.window._chosen), 0)
        self.window._btn_click.click()
        self.assertEqual(self.window._canvas.mode, "click_add")

    def test_smooth_stays_active_for_repeated_clicks_and_switches(self):
        self.window._btn_smooth.click()
        self.window._canvas.sig_cell_clicked.emit(110, 200)
        self.assertEqual(self.window._canvas.mode, "smooth")
        with patch("step2_manual_correction_qt.smooth_mask_by_contour",
                   side_effect=lambda mask, frame, forbidden_mask: mask.copy()) as smooth:
            for x in (20, 200, 200):
                self.window._canvas.sig_cell_clicked.emit(x, 20)
                self.assertEqual(self.window._canvas.mode, "smooth")
            self.assertEqual(smooth.call_count, 3)
        self.window._btn_del.click()
        self.assertEqual(self.window._canvas.mode, "delete")

    def test_other_buttons_leave_edit_mode(self):
        for edit_button in (self.window._btn_del, self.window._btn_smooth):
            edit_button.click()
            self.window._btn_det.click()
            self.assertEqual(self.window._canvas.mode, "view")

    def test_smoothing_failure_keeps_mode_active(self):
        self.window._btn_smooth.click()
        with patch("step2_manual_correction_qt.smooth_mask_by_contour",
                   return_value=np.zeros((240, 240), dtype=np.uint8)):
            self.window._canvas.sig_cell_clicked.emit(20, 20)
        self.assertEqual(self.window._canvas.mode, "smooth")

    def test_canvas_clicks_delete_multiple_cells(self):
        self.window.show()
        self.app.processEvents()
        self.window._canvas.fit_to_window()
        self.window._btn_del.click()
        for x in (20, 200):
            position = self.window._canvas.mapFromScene(QPointF(x, 20))
            QTest.mouseClick(self.window._canvas.viewport(), Qt.LeftButton, pos=position)
        self.assertEqual(len(self.window._chosen), 0)
        self.assertEqual(self.window._canvas.mode, "delete")


if __name__ == "__main__":
    unittest.main()

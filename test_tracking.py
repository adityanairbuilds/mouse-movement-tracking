import unittest

import cv2
import numpy as np
import pandas as pd

from track import locate
from analyze import movement


class TrackingTests(unittest.TestCase):
    def test_known_center(self):
        background = np.full((480, 640), 200, dtype=np.uint8)
        image = background.copy()
        cv2.ellipse(image, (160, 220), (24, 39), 30, 0, 360, 25, -1)
        for method in ['threshold', 'background']:
            x, y = locate(image, background, method)
            self.assertLess(np.hypot(x - 160, y - 220), 2)
            self.assertIsNone(locate(background, background, method))

    def test_saved_evaluation(self):
        scores = pd.read_csv('results/evaluation.csv')
        summary = pd.read_csv('results/accuracy.csv')
        for _, row in summary.iterrows():
            group = scores[scores.method == row.method]
            self.assertEqual(len(group), 29)
            error = np.hypot(group.x - group.reference_x, group.y - group.reference_y)
            np.testing.assert_allclose(error, group.error_px, equal_nan=True)
            self.assertAlmostEqual(error.mean(), row.mean_error_px)
            self.assertEqual(error.notna().sum(), row.detected)

    def test_movement(self):
        track = pd.read_csv('results/tracks.csv')
        self.assertEqual(len(track), 2330)
        self.assertTrue(track.seconds.is_monotonic_increasing)
        saved = pd.read_csv('results/movement.csv')
        for _, row in saved.iterrows():
            _, _, result = movement(track, row.method)
            self.assertAlmostEqual(result['distance_px'], row.distance_px)
            self.assertAlmostEqual(result['low_movement_pct'], row.low_movement_pct)


if __name__ == '__main__':
    unittest.main()

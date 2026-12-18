import json
import unittest
from pathlib import Path

from src.review import review_target


class ReviewTests(unittest.TestCase):
    def test_no_plate_requires_review(self):
        self.assertEqual(review_target("out", 1, "input.jpg", 0),
                         Path("out/no-detections/000001-input.png"))

    def test_frame_names_do_not_collide(self):
        self.assertNotEqual(review_target("out", 1, "car.mov", 2),
                            review_target("out", 2, "car.mov", 2))

    def test_curve(self):
        data = json.loads((Path(__file__).parents[1] / "results/thresholds.json").read_text())
        curve = data["curve"]
        self.assertEqual([p for p, _, _ in curve], list(range(5, 101)))
        self.assertEqual(len(data["examples"]), 4)
        self.assertEqual(curve[5], [10, 327, 93])
        self.assertEqual(curve[37], [42, 325, 26])
        for (_, hits, extra), (_, h2, e2) in zip(curve, curve[1:]):
            self.assertTrue(0 <= h2 <= hits <= data["n"])
            self.assertTrue(0 <= h2+e2 <= hits+extra)

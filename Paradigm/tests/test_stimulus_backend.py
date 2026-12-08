"""视觉刺激后端的确定性回归检查。"""

import math
import sys
import unittest
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from stimulus_backend import FlickerBlockBackend, NewtonRingBackend


class StimulusBackendTests(unittest.TestCase):
    def setUp(self):
        self.target = {"id": 0, "frequency": 8.57, "phase": 0.0}

    def test_block_backend_matches_original_frame_calculation(self):
        backend = FlickerBlockBackend()
        backend.setup([self.target], 60.0)
        backend.start(0, self.target["frequency"], 0.0, 4.0)
        for elapsed in (0.0, 0.01, 0.125, 0.5, 1.234, 3.99):
            expected = int(255 * (1 + math.sin(
                2 * math.pi * self.target["frequency"] * elapsed
            )) * 0.5)
            self.assertEqual(backend.next_frame(0, 0, elapsed, (180, 90)), expected)

    def test_square_block_backend_matches_original_half_period_logic(self):
        backend = FlickerBlockBackend(square_wave=True)
        backend.setup([self.target], 60.0)
        frequency = self.target["frequency"]
        backend.start(0, frequency, 0.0, 4.0)
        for elapsed in (0.0, 0.02, 0.058, 0.059, 0.25, 0.5, 1.234):
            half_period = 0.5 / frequency
            cycles = int(elapsed / half_period)
            expected = 255 if cycles % 2 == 0 else 0
            self.assertEqual(backend.next_frame(0, 0, elapsed, (180, 90)), expected)

    def test_newton_ring_frame_properties(self):
        backend = NewtonRingBackend()
        backend.setup([self.target], 60.0)
        backend.start(0, self.target["frequency"], 0.0, 4.0)
        frame = backend.next_frame(0, 4, 4 / 60.0, (180, 90))
        self.assertEqual(frame.dtype, np.uint8)
        self.assertLess(abs(float(frame.mean()) / 255.0 - 0.5), 1 / 255)
        self.assertGreater(float(frame.std()), 0.0)
        np.testing.assert_array_equal(frame, frame[::-1, ::-1])

    def test_non_integer_cycle_count_uses_frame_number(self):
        backend = NewtonRingBackend()
        frequency = 60.0 / 7.0
        backend.setup([{"id": 0, "frequency": frequency, "phase": 0.0}], 60.0)
        backend.start(0, frequency, 0.0, 7.0)
        first = backend.next_frame(0, 0, 0.0, (96, 96))
        one_period = backend.next_frame(0, 420, 7.0, (96, 96))
        np.testing.assert_array_equal(first, one_period)


if __name__ == "__main__":
    unittest.main()

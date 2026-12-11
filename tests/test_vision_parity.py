"""Checks that the C detector (native/vision.c) matches the NumPy detector.

Run from the repo root after building the library:

    python -m unittest discover -s tests -v

Every frame in the test set goes through both find_box_numpy and the C
find_box, then both find_white_slider versions (with and without a known
track and a previous slider position). Any difference fails the test and
prints the seed needed to reproduce it.
"""

import os
import sys
import types
import unittest
import zlib

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from frames import synthetic_frame, random_frame  # noqa: E402


def _import_bot():
    """Import slider_bot without a display, a mouse, or a keyboard.

    slider_bot creates pynput controllers at import time, which needs a real
    desktop session. The detectors don't use them, so stub those modules.
    """
    for name in ("mss", "pynput", "pynput.mouse", "pynput.keyboard"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["pynput.mouse"].Controller = lambda: None
    sys.modules["pynput.mouse"].Button = types.SimpleNamespace(left=None)
    sys.modules["pynput.keyboard"].Controller = lambda: None
    sys.modules["pynput"].keyboard = sys.modules["pynput.keyboard"]
    import slider_bot
    return slider_bot


bot = _import_bot()


def _plain(value):
    """Turn NumPy ints inside tuples into Python ints for comparison."""
    if value is None:
        return None
    if isinstance(value, tuple):
        return tuple(_plain(v) for v in value)
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


@unittest.skipIf(bot.NATIVE_DETECTOR is None,
                 f"C detector not loaded: {bot.NATIVE_STATUS}")
class VisionParityTest(unittest.TestCase):
    FRAMES = int(os.environ.get("PARITY_FRAMES", "3000"))

    def check_frame(self, frame, label):
        native = bot.NATIVE_DETECTOR
        self.assertTrue(native.supports(frame), label)

        expected_box = _plain(bot.find_box_numpy(frame))
        actual_box = _plain(native.find_box(frame))
        self.assertEqual(actual_box, expected_box, f"find_box, {label}")

        track_x = expected_box[2]
        rng = np.random.default_rng(zlib.crc32(label.encode()))
        previous_centers = [None, float(rng.uniform(0, frame.shape[0])),
                            float(rng.integers(0, frame.shape[0])) + 0.5]
        for track in (track_x, None):
            for prev in previous_centers:
                expected = _plain(bot.find_white_slider_numpy(frame, track, prev))
                actual = _plain(native.find_white_slider(frame, track, prev))
                self.assertEqual(
                    actual, expected,
                    f"find_white_slider, {label}, track={track}, prev={prev}")
        return expected_box[0] is not None

    def test_game_like_frames(self):
        found = 0
        for seed in range(self.FRAMES):
            frame = synthetic_frame(seed)
            found += self.check_frame(frame, f"synthetic seed={seed}")
        # Make sure the set actually exercises the detection paths.
        self.assertGreater(found, self.FRAMES // 4)
        self.assertLess(found, self.FRAMES)

    def test_random_noise_frames(self):
        for seed in range(self.FRAMES // 10):
            self.check_frame(random_frame(seed), f"random seed={seed}")

    def test_bgra_view_without_copy(self):
        # The bot passes frame[:, :, :3] of the BGRA screenshot. The C code
        # must read that view in place and agree with NumPy on it.
        for seed in range(200):
            bgr = synthetic_frame(seed)
            bgra = np.empty(bgr.shape[:2] + (4,), dtype=np.uint8)
            bgra[:, :, :3] = bgr
            bgra[:, :, 3] = 255
            view = bgra[:, :, :3]
            self.assertFalse(view.flags["C_CONTIGUOUS"])
            self.check_frame(view, f"bgra view seed={seed}")

    def test_edge_sizes(self):
        for h, w in [(1, 1), (1, 300), (300, 1), (16, 16), (70, 3)]:
            for value in (0, 255):
                frame = np.full((h, w, 3), value, dtype=np.uint8)
                self.check_frame(frame, f"solid {value} {h}x{w}")

    def test_dispatch_falls_back_for_unsupported_frames(self):
        frame = synthetic_frame(1).astype(np.int16)
        self.assertFalse(bot.NATIVE_DETECTOR.supports(frame))
        self.assertEqual(_plain(bot.find_box(frame)),
                         _plain(bot.find_box_numpy(frame)))


if __name__ == "__main__":
    unittest.main()

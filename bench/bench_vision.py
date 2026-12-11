"""Times the per-frame detection step with the NumPy and C detectors.

    python bench/bench_vision.py

Each frame is a BGRA buffer viewed as BGR, like the screenshot slider_bot
gets from mss, and goes through find_box then find_white_slider exactly as
in the control loop. Screen capture itself is not included.
"""

import os
import statistics
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "tests"), os.path.join(HERE, "..")]

from frames import synthetic_frame  # noqa: E402
from test_vision_parity import bot  # noqa: E402

SIZES = [(150, 80), (400, 200), (600, 400)]
FRAMES = 200
ROUNDS = 5


def bgra_views(h, w):
    views = []
    for seed in range(FRAMES):
        bgr = synthetic_frame(seed, h=h, w=w)
        bgra = np.full((h, w, 4), 255, dtype=np.uint8)
        bgra[:, :, :3] = bgr
        views.append(bgra[:, :, :3])
    return views


def per_frame_us(views, find_box, find_slider):
    rounds = []
    for _ in range(ROUNDS):
        prev = None
        start = time.perf_counter()
        for frame in views:
            box, _, track_x = find_box(frame)
            slider = find_slider(frame, track_x, prev)
            prev = (slider[0] + slider[1]) / 2.0 if slider else None
        rounds.append((time.perf_counter() - start) / len(views) * 1e6)
    return statistics.median(rounds)


def main():
    native = bot.NATIVE_DETECTOR
    if native is None:
        raise SystemExit(f"C detector not loaded: {bot.NATIVE_STATUS}")
    print(f"{'region (h x w)':>16} {'NumPy':>11} {'C':>10} {'speedup':>8}")
    for h, w in SIZES:
        views = bgra_views(h, w)
        py = per_frame_us(views, bot.find_box_numpy, bot.find_white_slider_numpy)
        c = per_frame_us(views, native.find_box, native.find_white_slider)
        print(f"{h:>8} x {w:<5} {py:>8.0f} us {c:>7.1f} us {py / c:>7.1f}x")


if __name__ == "__main__":
    main()

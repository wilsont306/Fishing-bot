"""Synthetic capture frames for testing and benchmarking the detectors.

These imitate what the bot sees in its capture region: a dark background,
the thin white track outline, a yellow or green target box, the solid white
slider block, plus the things that fool detectors (white and green UI
elsewhere, one-row color flashes, and pixels sitting right on the color
thresholds). Every frame is reproducible from its seed.
"""

import numpy as np

YELLOW = (0, 255, 255)
GREEN = (0, 255, 0)
WHITE = (255, 255, 255)

# Values on both sides of every threshold in slider_bot's color ranges.
EDGE_VALUES = np.array([0, 59, 60, 61, 199, 200, 201, 234, 235, 236, 254, 255],
                       dtype=np.uint8)


def _jitter(rng, color, amount):
    c = np.array(color, dtype=np.int16) + rng.integers(-amount, amount + 1, 3)
    return np.clip(c, 0, 255).astype(np.uint8)


def synthetic_frame(seed, h=None, w=None):
    rng = np.random.default_rng(seed)
    h = h or int(rng.integers(60, 520))
    w = w or int(rng.integers(24, 420))
    frame = rng.integers(0, 140, size=(h, w, 3), dtype=np.uint8)

    track_x = int(rng.integers(0, max(1, w - 20)))
    track_w = int(rng.integers(6, min(120, max(7, w - track_x))))

    # Thin white outline down both sides of the track.
    if rng.random() < 0.85:
        thickness = int(rng.integers(1, 4))
        top = int(rng.integers(0, max(1, h // 4)))
        bottom = int(rng.integers(3 * h // 4, h))
        for x0 in (track_x, track_x + track_w - thickness):
            frame[top:bottom, max(0, x0):max(0, x0) + thickness] = _jitter(rng, WHITE, 10)

    # Target box: a hollow rectangle in yellow or green, sometimes both
    # (the frame where it changes color), sometimes too short or too tall.
    if rng.random() < 0.8:
        colors = [YELLOW] if rng.random() < 0.5 else [GREEN]
        if rng.random() < 0.15:
            colors = [YELLOW, GREEN]
        for color in colors:
            bh = int(rng.integers(8, 80))
            by = int(rng.integers(0, max(1, h - bh)))
            bx = track_x + int(rng.integers(-3, 4))
            bw = track_w + int(rng.integers(-3, 4))
            bx, bw = max(0, bx), max(3, bw)
            border = int(rng.integers(1, 4))
            c = _jitter(rng, color, 30)
            frame[by:by + border, bx:bx + bw] = c
            frame[by + bh - border:by + bh, bx:bx + bw] = c
            if rng.random() < 0.7:  # some renders only show the top and bottom
                frame[by:by + bh, bx:bx + border] = c
                frame[by:by + bh, bx + bw - border:bx + bw] = c

    # Solid white slider block.
    if rng.random() < 0.85:
        sh = int(rng.integers(2, 70))
        sy = int(rng.integers(0, max(1, h - sh)))
        inset = int(rng.integers(0, 4))
        frame[sy:sy + sh, track_x + inset:track_x + track_w - inset] = _jitter(rng, WHITE, 15)

    # Distractors outside the track.
    for _ in range(int(rng.integers(0, 4)) if rng.random() < 0.5 else 0):
        kind = rng.choice(["white", "green", "yellow", "flash"])
        dh = int(rng.integers(1, 120))
        dw = int(rng.integers(1, 200))
        dy = int(rng.integers(0, h))
        dx = int(rng.integers(0, w))
        if kind == "flash":
            frame[dy:dy + 1, dx:dx + dw] = YELLOW if rng.random() < 0.5 else GREEN
        else:
            color = {"white": WHITE, "green": GREEN, "yellow": YELLOW}[kind]
            frame[dy:dy + dh, dx:dx + dw] = _jitter(rng, color, 25)

    # Pixels sitting exactly on the color thresholds.
    # Most frames get a light sprinkle; a few get heavy noise.
    density = 20 if rng.random() < 0.1 else 2000
    n = int(rng.integers(0, h * w // density + 1)) if rng.random() < 0.6 else 0
    ys = rng.integers(0, h, n)
    xs = rng.integers(0, w, n)
    frame[ys, xs] = rng.choice(EDGE_VALUES, size=(n, 3))
    return frame


def random_frame(seed):
    """Pure noise drawn from the threshold values, so many pixels match."""
    rng = np.random.default_rng(10_000_000 + seed)
    h = int(rng.integers(1, 200))
    w = int(rng.integers(1, 200))
    return rng.choice(EDGE_VALUES, size=(h, w, 3))

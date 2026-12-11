"""ctypes bindings for native/vision.c, the C port of the frame detectors.

slider_bot.py uses these when the compiled library is present and falls back
to its NumPy versions when it is not, so the bot still runs without a C
compiler. Build the library with native/build.bat (Windows) or
`make -C native` (Linux/macOS).

Set SLIDER_NO_NATIVE=1 to force the NumPy path.
"""

import ctypes
import os
import sys

import numpy as np

ABI_VERSION = 1

_HERE = os.path.dirname(os.path.abspath(__file__))
_NATIVE_DIR = os.path.join(_HERE, "native")


class _Range(ctypes.Structure):
    _fields_ = [("lo", ctypes.c_uint8 * 3), ("hi", ctypes.c_uint8 * 3)]


def _make_range(lower, upper):
    lower = np.asarray(lower)
    upper = np.asarray(upper)
    if lower.shape != (3,) or upper.shape != (3,):
        raise ValueError("color ranges must have 3 channels")
    if lower.min() < 0 or upper.max() > 255:
        raise ValueError("color ranges must be within 0..255")
    if (lower > upper).any():
        raise ValueError("each lower bound must be <= its upper bound")
    r = _Range()
    for i in range(3):
        r.lo[i] = int(lower[i])
        r.hi[i] = int(upper[i])
    return r


def _library_names():
    if sys.platform.startswith("win"):
        return ["vision.dll"]
    if sys.platform == "darwin":
        return ["libvision.dylib"]
    return ["libvision.so"]


def _load_library():
    if os.environ.get("SLIDER_NO_NATIVE"):
        return None, "disabled by SLIDER_NO_NATIVE"
    last_error = "not built, run native/build.bat (see native/README.md)"
    for name in _library_names():
        path = os.path.join(_NATIVE_DIR, name)
        if not os.path.exists(path):
            continue
        try:
            lib = ctypes.CDLL(path)
        except OSError as e:
            last_error = f"failed to load {name}: {e}"
            continue
        lib.vis_abi_version.restype = ctypes.c_int
        lib.vis_abi_version.argtypes = []
        version = lib.vis_abi_version()
        if version != ABI_VERSION:
            last_error = (f"{name} is version {version}, expected "
                          f"{ABI_VERSION}; rebuild it")
            continue
        return lib, f"loaded {name}"
    return None, last_error


def _configure(lib):
    u8p = ctypes.POINTER(ctypes.c_uint8)
    i32p = ctypes.POINTER(ctypes.c_int32)
    rangep = ctypes.POINTER(_Range)
    lib.vis_find_box.restype = ctypes.c_int
    lib.vis_find_box.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_ssize_t, ctypes.c_ssize_t,
        rangep, rangep, u8p, i32p,
    ]
    lib.vis_find_white_slider.restype = ctypes.c_int
    lib.vis_find_white_slider.argtypes = [
        ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
        ctypes.c_ssize_t, ctypes.c_ssize_t,
        rangep,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_int, ctypes.c_double, ctypes.c_double,
        i32p, i32p,
    ]


class NativeDetector:
    """Same inputs and outputs as find_box / find_white_slider in slider_bot."""

    def __init__(self, lib, yellow, green, white, max_frame_jump_px):
        self._lib = lib
        self._yellow = _make_range(*yellow)
        self._green = _make_range(*green)
        self._white = _make_range(*white)
        self._max_jump = float(max_frame_jump_px)
        self._box_out = (ctypes.c_int32 * 5)()
        self._slider_out = (ctypes.c_int32 * 2)()
        self._col_scratch = np.zeros(0, dtype=np.uint8)
        self._row_scratch = np.zeros(0, dtype=np.int32)

    @staticmethod
    def supports(frame):
        """True when the C code can read this array in place."""
        return (isinstance(frame, np.ndarray)
                and frame.dtype == np.uint8
                and frame.ndim == 3
                and frame.shape[2] >= 3
                and frame.strides[2] == 1
                and frame.strides[0] > 0
                and frame.strides[1] > 0)

    def _geometry(self, frame):
        h, w = frame.shape[:2]
        return frame.ctypes.data, h, w, frame.strides[0], frame.strides[1]

    def find_box(self, frame):
        ptr, h, w, row_stride, px_stride = self._geometry(frame)
        if self._col_scratch.size < w:
            self._col_scratch = np.zeros(w, dtype=np.uint8)
        out = self._box_out
        found = self._lib.vis_find_box(
            ptr, h, w, row_stride, px_stride,
            ctypes.byref(self._yellow), ctypes.byref(self._green),
            self._col_scratch.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            out)
        if found < 0:
            raise ValueError("invalid color range passed to vis_find_box")
        if not found:
            return None, None, None
        box = (out[0], out[1])
        state = "yellow" if out[2] == 1 else "green"
        track_x = (out[3], out[4]) if out[3] >= 0 else None
        return box, state, track_x

    def find_white_slider(self, frame, track_x, previous_center=None):
        ptr, h, w, row_stride, px_stride = self._geometry(frame)
        if self._row_scratch.size < h:
            self._row_scratch = np.zeros(h, dtype=np.int32)
        has_track = track_x is not None
        if has_track:
            track_left, track_right = int(track_x[0]), int(track_x[1])
        else:
            track_left, track_right = 0, 0
        has_prev = previous_center is not None
        out = self._slider_out
        found = self._lib.vis_find_white_slider(
            ptr, h, w, row_stride, px_stride,
            ctypes.byref(self._white),
            int(has_track), track_left, track_right,
            int(has_prev), float(previous_center) if has_prev else 0.0,
            self._max_jump,
            self._row_scratch.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            out)
        if found < 0:
            raise ValueError("invalid color range passed to vis_find_white_slider")
        if not found:
            return None
        return out[0], out[1]


def load_detector(yellow, green, white, max_frame_jump_px):
    """Return (NativeDetector or None, human-readable status)."""
    lib, status = _load_library()
    if lib is None:
        return None, status
    _configure(lib)
    return NativeDetector(lib, yellow, green, white, max_frame_jump_px), status

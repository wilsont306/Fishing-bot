# C detector

`vision.c` is a C port of the two detectors that run on every frame,
`find_box` and `find_white_slider`. It reads the BGRA screenshot in place
(no copy to BGR), uses branch-free pixel tests the compiler can vectorize,
and returns exactly the same results as the NumPy versions in
`slider_bot.py`.

The bot uses it automatically when the compiled library is in this folder,
and falls back to NumPy when it isn't. The startup banner says which one
is running. Set `SLIDER_NO_NATIVE=1` to force NumPy.

## Build

Windows (MSYS2/MinGW `gcc`, or MSVC from a "x64 Native Tools" prompt):

```powershell
native\build.bat
```

Linux or macOS:

```sh
make -C native
```

## Test

```sh
python -m unittest discover -s tests -v
```

`tests/test_vision_parity.py` runs both detectors on thousands of
reproducible synthetic frames (target boxes of every size, both colors at
once, white UI and green scenery distractors, pixels right on the color
thresholds, the BGRA view the bot actually passes) and fails on any
difference. CI runs it on Linux and Windows.

## Benchmark

```sh
python bench/bench_vision.py
```

Time per frame for `find_box` + `find_white_slider` on synthetic frames,
measured in the Linux build container (gcc -O3, no -march=native). Screen
capture time is not included. Expect different absolute numbers on your
machine.

| Region (h x w) | NumPy    | C      | Speedup |
| -------------- | -------- | ------ | ------- |
| 150 x 80       | 765 us   | 34 us  | 22x     |
| 400 x 200      | 4,498 us | 131 us | 34x     |
| 600 x 400      | 12,967 us| 354 us | 37x     |

## Changing the detectors

The NumPy functions (`find_box_numpy`, `find_white_slider_numpy`) are the
reference. If you change one, change `vision.c` to match, bump
`VIS_ABI_VERSION` (and `ABI_VERSION` in `vision_native.py`) if the function
signatures change, and rerun the parity test.

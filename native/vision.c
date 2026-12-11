/*
 * vision.c - C port of the per-frame color detection in slider_bot.py.
 *
 * Each frame the bot looks for the yellow or green target box and the solid
 * white slider block inside the captured region. In NumPy that work builds a
 * full boolean mask per color (several temporary arrays per call) and then
 * walks the masked rows in Python. This file does the same work in a few
 * passes over the pixels with no allocations, and returns the same answers.
 *
 * The reference implementation is find_box_numpy / find_white_slider_numpy
 * in slider_bot.py. tests/test_vision_parity.py checks that both versions
 * agree on every frame of a randomized test set, so any change here must
 * keep that test passing.
 *
 * Frames are read in place from the screenshot buffer. The caller passes the
 * byte distance between rows (row_stride) and between pixels (px_stride),
 * so a BGRA buffer from mss works without copying it to BGR first.
 * Channels are in B, G, R order.
 */

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#if defined(_WIN32)
#define VIS_EXPORT __declspec(dllexport)
#else
#define VIS_EXPORT __attribute__((visibility("default")))
#endif

/* Inclusive BGR color range, matching the *_LOWER / *_UPPER arrays.
 * Each lo must be <= its hi. */
typedef struct {
    uint8_t lo[3];
    uint8_t hi[3];
} VisRange;

/* Bump this when the exported functions change, so the Python side can
 * refuse a stale library instead of calling it with the wrong arguments. */
#define VIS_ABI_VERSION 1

/* find_box limits, copied from slider_bot.py. */
#define BOX_MIN_HEIGHT 15
#define BOX_MAX_HEIGHT 70
#define TRACK_COL_GAP 3
#define TRACK_MIN_WIDTH 3
#define TRACK_MAX_WIDTH 220

/* find_white_slider limits, copied from slider_bot.py. */
#define SLIDER_MIN_MARGIN 48
#define SLIDER_MIN_PIXELS 3
#define SLIDER_FILL_FRAC 0.25
#define SLIDER_MIN_HEIGHT 5
#define SLIDER_MAX_HEIGHT 55

#if defined(_MSC_VER)
#define VIS_INLINE static __forceinline
#else
#define VIS_INLINE static inline __attribute__((always_inline))
#endif

/* Branch-free range test. Subtracting lo with uint8 wraparound turns
 * "lo <= v <= hi" into one unsigned compare against hi - lo, and using & in
 * place of && keeps the loops free of branches so the compiler can
 * vectorize them. Needs lo <= hi, which ranges_valid() checks. */
VIS_INLINE int in_range(const uint8_t *px, const VisRange *r)
{
    return ((uint8_t)(px[0] - r->lo[0]) <= (uint8_t)(r->hi[0] - r->lo[0])) &
           ((uint8_t)(px[1] - r->lo[1]) <= (uint8_t)(r->hi[1] - r->lo[1])) &
           ((uint8_t)(px[2] - r->lo[2]) <= (uint8_t)(r->hi[2] - r->lo[2]));
}

static int ranges_valid(const VisRange *r)
{
    return r->lo[0] <= r->hi[0] && r->lo[1] <= r->hi[1] &&
           r->lo[2] <= r->hi[2];
}

/* The row loops below are written once and stamped out for 4-byte pixels
 * (BGRA from mss, the bot's case), 3-byte pixels (plain BGR), and any other
 * stride. A constant stride lets the compiler vectorize the loop. */
#define STRIDE_DISPATCH(stride, call)                 \
    switch (stride) {                                 \
    case 4: { const ptrdiff_t ps = 4; call; } break;  \
    case 3: { const ptrdiff_t ps = 3; call; } break;  \
    default: { const ptrdiff_t ps = (stride); call; } \
    }

/* Does this row contain any pixel in range a, and any in range b? */
VIS_INLINE void row_any2(const uint8_t *px, int n, ptrdiff_t ps,
                         const VisRange *a, const VisRange *b,
                         int *has_a, int *has_b)
{
    int any_a = 0, any_b = 0;
    for (int x = 0; x < n; x++) {
        any_a |= in_range(px + x * ps, a);
        any_b |= in_range(px + x * ps, b);
    }
    *has_a = any_a;
    *has_b = any_b;
}

/* Mark the columns of this row that are in range. */
VIS_INLINE void row_mark_cols(const uint8_t *px, int n, ptrdiff_t ps,
                              const VisRange *r, uint8_t *cols)
{
    for (int x = 0; x < n; x++) {
        cols[x] |= (uint8_t)in_range(px + x * ps, r);
    }
}

/* How many pixels of this row are in range? */
VIS_INLINE int32_t row_count(const uint8_t *px, int n, ptrdiff_t ps,
                             const VisRange *r)
{
    int32_t count = 0;
    for (int x = 0; x < n; x++) {
        count += in_range(px + x * ps, r);
    }
    return count;
}

VIS_EXPORT int vis_abi_version(void)
{
    return VIS_ABI_VERSION;
}

/*
 * Port of find_box().
 *
 * col_scratch must hold at least w bytes.
 * On success writes out[0..4] = top, bottom, state, track_left, track_right
 * and returns 1. state is 1 for yellow, 2 for green. track_left and
 * track_right are -1 when no horizontal track was found.
 * Returns 0 when there is no valid box, -1 for an invalid color range.
 */
VIS_EXPORT int vis_find_box(const uint8_t *base, int h, int w,
                            ptrdiff_t row_stride, ptrdiff_t px_stride,
                            const VisRange *yellow, const VisRange *green,
                            uint8_t *col_scratch, int32_t out[5])
{
    int y_top = -1, y_bottom = -1;
    int g_top = -1, g_bottom = -1;

    /* Pass 1: which rows contain any yellow pixel, and which any green. */
    if (h <= 0 || w <= 0) return 0;
    if (!ranges_valid(yellow) || !ranges_valid(green)) return -1;

    for (int y = 0; y < h; y++) {
        const uint8_t *row = base + (ptrdiff_t)y * row_stride;
        int has_y, has_g;
        STRIDE_DISPATCH(px_stride,
                        row_any2(row, w, ps, yellow, green, &has_y, &has_g));
        if (has_y) {
            if (y_top < 0) y_top = y;
            y_bottom = y;
        }
        if (has_g) {
            if (g_top < 0) g_top = y;
            g_bottom = y;
        }
    }

    const VisRange *chosen;
    int top, bottom, state;
    if (y_top >= 0 && g_top >= 0) {
        /* Both present: keep the taller one, green wins ties. */
        if (g_bottom - g_top >= y_bottom - y_top) {
            chosen = green; top = g_top; bottom = g_bottom; state = 2;
        } else {
            chosen = yellow; top = y_top; bottom = y_bottom; state = 1;
        }
    } else if (g_top >= 0) {
        chosen = green; top = g_top; bottom = g_bottom; state = 2;
    } else if (y_top >= 0) {
        chosen = yellow; top = y_top; bottom = y_bottom; state = 1;
    } else {
        return 0;
    }

    /* Reject single-row flashes and merged same-color UI regions. */
    int height = bottom - top + 1;
    if (height < BOX_MIN_HEIGHT || height > BOX_MAX_HEIGHT) return 0;

    /* Pass 2: which columns contain the chosen color between top and bottom. */
    memset(col_scratch, 0, (size_t)w);
    for (int y = top; y <= bottom; y++) {
        const uint8_t *row = base + (ptrdiff_t)y * row_stride;
        STRIDE_DISPATCH(px_stride,
                        row_mark_cols(row, w, ps, chosen, col_scratch));
    }

    /* Group the columns into runs, allowing small gaps, and keep the widest
     * run of realistic width. The first widest run wins ties, like max(). */
    int best_left = -1, best_right = -1, best_span = -1;
    int run_left = -1, run_right = -1;
    for (int x = 0; x <= w; x++) {
        int active = x < w && col_scratch[x];
        if (active && run_left >= 0 && x <= run_right + TRACK_COL_GAP) {
            run_right = x;
            continue;
        }
        if (run_left >= 0 && (active || x == w)) {
            int width = run_right - run_left + 1;
            int span = run_right - run_left;
            if (width >= TRACK_MIN_WIDTH && width <= TRACK_MAX_WIDTH &&
                span > best_span) {
                best_span = span;
                best_left = run_left;
                best_right = run_right;
            }
            run_left = -1;
        }
        if (active) {
            run_left = run_right = x;
        }
    }

    out[0] = top;
    out[1] = bottom;
    out[2] = state;
    out[3] = best_left;
    out[4] = best_right;
    return 1;
}

/*
 * Port of find_white_slider().
 *
 * row_scratch must hold at least h int32 values.
 * On success writes out[0..1] = top, bottom and returns 1.
 * Returns 0 when no realistic slider block was found, -1 for an invalid
 * color range.
 */
VIS_EXPORT int vis_find_white_slider(const uint8_t *base, int h, int w,
                                     ptrdiff_t row_stride, ptrdiff_t px_stride,
                                     const VisRange *white,
                                     int has_track, int track_left,
                                     int track_right,
                                     int has_prev, double prev_center,
                                     double max_jump,
                                     int32_t *row_scratch, int32_t out[2])
{
    if (h <= 0 || w <= 0) return 0;
    if (!ranges_valid(white)) return -1;

    /* Only search a band around the target's track when we know where it is. */
    int left = 0, right = w - 1;
    if (has_track) {
        int margin = (track_right - track_left + 1) * 2;
        if (margin < SLIDER_MIN_MARGIN) margin = SLIDER_MIN_MARGIN;
        left = track_left - margin;
        right = track_right + margin;
        if (left < 0) left = 0;
        if (right > w - 1) right = w - 1;
    }
    if (left > right) return 0;

    /* Count white pixels per row. The thin track outline gives 1 to 3 per
     * row, the solid slider block gives many. */
    int32_t max_count = 0;
    const int n = right - left + 1;
    for (int y = 0; y < h; y++) {
        const uint8_t *row = base + (ptrdiff_t)y * row_stride +
                             (ptrdiff_t)left * px_stride;
        int32_t count;
        STRIDE_DISPATCH(px_stride, count = row_count(row, n, ps, white));
        row_scratch[y] = count;
        if (count > max_count) max_count = count;
    }
    if (max_count == 0) return 0;

    double thresh = max_count * SLIDER_FILL_FRAC;
    if (thresh < SLIDER_MIN_PIXELS) thresh = SLIDER_MIN_PIXELS;

    /* Walk runs of consecutive filled rows and pick the winner as we go.
     * With a previous position: the nearest run within max_jump.
     * Without one: the run with the most white pixels.
     * Ties keep the first run, like Python's min() and max(). */
    int best_top = -1, best_bottom = -1;
    double best_dist = 0.0;
    double best_score = -1.0;
    int run_top = -1;
    int64_t run_sum = 0;
    for (int y = 0; y <= h; y++) {
        int filled = y < h && row_scratch[y] >= thresh;
        if (filled) {
            if (run_top < 0) {
                run_top = y;
                run_sum = 0;
            }
            run_sum += row_scratch[y];
            continue;
        }
        if (run_top < 0) continue;

        int run_bottom = y - 1;
        int height = run_bottom - run_top + 1;
        if (height >= SLIDER_MIN_HEIGHT && height <= SLIDER_MAX_HEIGHT) {
            if (has_prev) {
                double mid = (run_top + run_bottom) / 2.0;
                double dist = mid > prev_center ? mid - prev_center
                                                : prev_center - mid;
                if (dist <= max_jump && (best_top < 0 || dist < best_dist)) {
                    best_dist = dist;
                    best_top = run_top;
                    best_bottom = run_bottom;
                }
            } else if ((double)run_sum > best_score) {
                best_score = (double)run_sum;
                best_top = run_top;
                best_bottom = run_bottom;
            }
        }
        run_top = -1;
    }

    if (best_top < 0) return 0;
    out[0] = best_top;
    out[1] = best_bottom;
    return 1;
}

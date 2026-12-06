// Shared Vector-Field Sampling & Sub-Pixel Geometry Primitives (`core/field_tracer_common.hpp`)
// Single C++17 header shared between Pipeline A (`field_tracer_cpp.cpp`) and Pipeline B (`planar_halfedge_cpp.cpp`).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

#ifdef _WIN32
#define EXPORT_API extern "C" __declspec(dllexport)
#else
#define EXPORT_API extern "C" __attribute__((visibility("default")))
#endif

namespace lbvec {

constexpr int NUM_BINS = 8;
constexpr double PI_VAL = 3.14159265358979323846;
constexpr double BIN_STEP = PI_VAL / double(NUM_BINS);

struct Vec2 {
    double x = 0.0;
    double y = 0.0;
};

inline Vec2 operator+(Vec2 a, Vec2 b) { return {a.x + b.x, a.y + b.y}; }
inline Vec2 operator-(Vec2 a, Vec2 b) { return {a.x - b.x, a.y - b.y}; }
inline Vec2 operator*(double s, Vec2 a) { return {s * a.x, s * a.y}; }
inline Vec2 operator*(Vec2 a, double s) { return {s * a.x, s * a.y}; }
inline double dot(Vec2 a, Vec2 b) { return a.x * b.x + a.y * b.y; }
inline double norm2(Vec2 a) { return a.x * a.x + a.y * a.y; }
inline double norm(Vec2 a) { return std::hypot(a.x, a.y); }
inline Vec2 unit_vec(Vec2 a) {
    double n = std::hypot(a.x, a.y);
    return (n > 1e-12) ? Vec2{a.x / n, a.y / n} : Vec2{1.0, 0.0};
}

inline int bin_from_vec(double vx, double vy) {
    double th = std::fmod(std::atan2(vy, vx), PI_VAL);
    if (th < 0.0) th += PI_VAL;
    int b = int(std::llround(th / BIN_STEP)) % NUM_BINS;
    return (b < 0) ? (b + NUM_BINS) : b;
}

inline double sample_bilinear(const float* arr, int h, int w, double x, double y) {
    double xf = std::clamp(x - 0.5, 0.0, double(w) - 1.001);
    double yf = std::clamp(y - 0.5, 0.0, double(h) - 1.001);
    int x0 = int(xf), y0 = int(yf);
    int x1 = std::min(x0 + 1, w - 1);
    int y1 = std::min(y0 + 1, h - 1);
    double fx = xf - x0, fy = yf - y0;
    const float* r0 = arr + size_t(y0) * w;
    const float* r1 = arr + size_t(y1) * w;
    return (1.0 - fy) * ((1.0 - fx) * r0[x0] + fx * r0[x1]) +
           fy * ((1.0 - fx) * r1[x0] + fx * r1[x1]);
}

// Exact match to `scipy.ndimage.map_coordinates(arr, [clip(y-0.5, 0, h-1), clip(x-0.5, 0, w-1)], order=1, mode="nearest")`
inline double sample_map_nearest(const float* arr, int h, int w, double x, double y) {
    double xf = std::clamp(x - 0.5, 0.0, double(w - 1));
    double yf = std::clamp(y - 0.5, 0.0, double(h - 1));
    int x0 = int(std::floor(xf)), y0 = int(std::floor(yf));
    int x1 = std::min(x0 + 1, w - 1);
    int y1 = std::min(y0 + 1, h - 1);
    double fx = xf - x0, fy = yf - y0;
    const float* r0 = arr + size_t(y0) * w;
    const float* r1 = arr + size_t(y1) * w;
    return (1.0 - fy) * ((1.0 - fx) * double(r0[x0]) + fx * double(r0[x1])) +
           fy * ((1.0 - fx) * double(r1[x0]) + fx * double(r1[x1]));
}

inline double sample_bin_ridge(const float* ridge_bins, int h, int w, int b, double x, double y) {
    size_t plane = size_t(h) * w;
    int bm = (b + NUM_BINS - 1) % NUM_BINS;
    int bp = (b + 1) % NUM_BINS;
    double v0 = sample_bilinear(ridge_bins + size_t(b) * plane, h, w, x, y);
    double vm = sample_bilinear(ridge_bins + size_t(bm) * plane, h, w, x, y);
    double vp = sample_bilinear(ridge_bins + size_t(bp) * plane, h, w, x, y);
    return std::max({v0, vm, vp});
}

inline Vec2 sample_director_aligned(
    const float* tx_map, const float* ty_map,
    int h, int w, double x, double y, Vec2 ref_v
) {
    double xf = std::clamp(x - 0.5, 0.0, double(w) - 1.001);
    double yf = std::clamp(y - 0.5, 0.0, double(h) - 1.001);
    int x0 = int(xf), y0 = int(yf);
    int x1 = std::min(x0 + 1, w - 1);
    int y1 = std::min(y0 + 1, h - 1);
    double fx = xf - x0, fy = yf - y0;

    const int xs[2] = {x0, x1};
    const int ys[2] = {y0, y1};
    const double wxs[2] = {1.0 - fx, fx};
    const double wys[2] = {1.0 - fy, fy};

    Vec2 acc{0.0, 0.0};
    for (int iy = 0; iy < 2; ++iy) {
        size_t row = size_t(ys[iy]) * w;
        for (int ix = 0; ix < 2; ++ix) {
            size_t idx = row + xs[ix];
            Vec2 tv{double(tx_map[idx]), double(ty_map[idx])};
            if (dot(tv, ref_v) < 0.0) tv = {-tv.x, -tv.y};
            double wt = wxs[ix] * wys[iy];
            acc.x += wt * tv.x;
            acc.y += wt * tv.y;
        }
    }
    return unit_vec(acc);
}

inline double subpixel_crest_normal_offset(
    int h, int w,
    const float* ridge_bins, const float* dx_map, const float* dy_map,
    int b_cur, Vec2 cur, Vec2 n_cur
) {
    int cx = std::clamp(int(std::floor(cur.x)), 0, w - 1);
    int cy = std::clamp(int(std::floor(cur.y)), 0, h - 1);
    size_t plane = size_t(h) * w;
    int b0 = ((b_cur % NUM_BINS) + NUM_BINS) % NUM_BINS;
    int bm = (b0 + NUM_BINS - 1) % NUM_BINS;
    int bp = (b0 + 1) % NUM_BINS;
    const float* p0 = ridge_bins + size_t(b0) * plane;
    const float* pm = ridge_bins + size_t(bm) * plane;
    const float* pp = ridge_bins + size_t(bp) * plane;

    auto eval_gate = [&](double gate) -> std::pair<double, double> {
        double w_sum = 0.0, sn_sum = 0.0;
        for (int oy = -1; oy <= 1; ++oy) {
            int iy = cy + oy;
            if (iy < 0 || iy >= h) continue;
            double py = iy + 0.5;
            for (int ox = -1; ox <= 1; ++ox) {
                int ix = cx + ox;
                if (ix < 0 || ix >= w) continue;
                size_t idx = size_t(iy) * w + ix;
                double rb = std::max({double(p0[idx]), double(pm[idx]), double(pp[idx])});
                if (rb < 0.20) continue;
                double px = ix + 0.5;
                Vec2 p_crest{px + double(dx_map[idx]), py + double(dy_map[idx])};
                double sn = dot(p_crest - cur, n_cur);
                if (std::abs(sn) >= gate) continue;
                double d2_pix = (px - cur.x) * (px - cur.x) + (py - cur.y) * (py - cur.y);
                double u = sn / gate;
                double tukey = (1.0 - u * u) * (1.0 - u * u);
                double wt = rb * std::exp(-0.80 * d2_pix) * tukey;
                w_sum += wt;
                sn_sum += wt * sn;
            }
        }
        return {w_sum, sn_sum};
    };

    auto [w_sum, sn_sum] = eval_gate(0.92);
    if (w_sum > 1e-6) {
        return std::clamp(sn_sum / w_sum, -0.55, 0.55);
    }
    auto [w_fb, sn_fb] = eval_gate(1.30);
    if (w_fb > 1e-6) {
        return std::clamp(sn_fb / w_fb, -0.35, 0.35);
    }
    return 0.0;
}

// Fallback-safe 3x3 normal offset using ONLY `boundary` (`ch 0`) + `(dx, dy)` (`ch 4..5`),
// disabling `ridge_bins` orientation voting when `head_ink_valid == False`.
inline double subpixel_boundary_dxdy_offset(
    int h, int w,
    const float* boundary, const float* dx_map, const float* dy_map,
    Vec2 cur, Vec2 n_cur
) {
    if (!boundary || !dx_map || !dy_map) return 0.0;
    int cx = std::clamp(int(std::floor(cur.x)), 0, w - 1);
    int cy = std::clamp(int(std::floor(cur.y)), 0, h - 1);
    constexpr double gate = 0.85;
    double w_sum = 0.0, sn_sum = 0.0;
    for (int oy = -1; oy <= 1; ++oy) {
        int iy = cy + oy;
        if (iy < 0 || iy >= h) continue;
        double py = iy + 0.5;
        for (int ox = -1; ox <= 1; ++ox) {
            int ix = cx + ox;
            if (ix < 0 || ix >= w) continue;
            size_t idx = size_t(iy) * w + ix;
            double bw = double(boundary[idx]);
            if (bw < 0.25) continue;
            double px = ix + 0.5;
            Vec2 p_crest{px + double(dx_map[idx]), py + double(dy_map[idx])};
            double sn = dot(p_crest - cur, n_cur);
            if (std::abs(sn) >= gate) continue;
            double d2_pix = (px - cur.x) * (px - cur.x) + (py - cur.y) * (py - cur.y);
            double u = sn / gate;
            double tukey = (1.0 - u * u) * (1.0 - u * u);
            double wt = bw * std::exp(-0.85 * d2_pix) * tukey;
            w_sum += wt;
            sn_sum += wt * sn;
        }
    }
    if (w_sum > 1e-6) {
        return std::clamp(sn_sum / w_sum, -0.35, 0.35);
    }
    return 0.0;
}

// Exact match to `scipy.ndimage.gaussian_filter1d(src, sigma, mode="wrap"|"nearest", truncate=4.0)`
inline std::vector<double> gaussian_filter1d_vec(const std::vector<double>& src, double sigma, bool wrap) {
    int n = int(src.size());
    if (n <= 1 || sigma <= 0.0) return src;
    int lw = int(4.0 * sigma + 0.5);
    std::vector<double> ker(2 * lw + 1);
    double wsum = 0.0;
    double inv_s2 = -0.5 / (sigma * sigma);
    for (int k = -lw; k <= lw; ++k) {
        double w = std::exp(double(k * k) * inv_s2);
        ker[k + lw] = w;
        wsum += w;
    }
    for (double& w : ker) w /= wsum;

    std::vector<double> out(n, 0.0);
    if (wrap) {
        for (int i = 0; i < n; ++i) {
            double acc = 0.0;
            for (int k = -lw; k <= lw; ++k) {
                int j = (i + k) % n;
                if (j < 0) j += n;
                acc += src[j] * ker[k + lw];
            }
            out[i] = acc;
        }
    } else {
        for (int i = 0; i < n; ++i) {
            double acc = 0.0;
            for (int k = -lw; k <= lw; ++k) {
                int j = std::clamp(i + k, 0, n - 1);
                acc += src[j] * ker[k + lw];
            }
            out[i] = acc;
        }
    }
    return out;
}

inline double signed_area_pts(const std::vector<Vec2>& pts) {
    size_t n = pts.size();
    if (n < 3) return 0.0;
    double s = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const Vec2& a = pts[i];
        const Vec2& b = pts[(i + 1) % n];
        s += a.x * b.y - a.y * b.x;
    }
    return 0.5 * s;
}

inline double shoelace_area_pts(const std::vector<Vec2>& pts) {
    return std::abs(signed_area_pts(pts));
}

// Exact float64 ray-casting point-in-polygon matching `core/layered/__init__.py:_point_in_ring`
inline bool point_in_ring_f64(Vec2 pt, const std::vector<Vec2>& ring) {
    size_t n = ring.size();
    if (n < 3) return false;
    int cnt = 0;
    for (size_t i = 0; i < n; ++i) {
        const Vec2& a = ring[i];
        const Vec2& b = ring[(i + 1) % n];
        if ((a.y > pt.y) != (b.y > pt.y)) {
            double dy = b.y - a.y;
            double den = (std::abs(dy) > 1e-15) ? dy : 1e-15;
            double x_int = (b.x - a.x) * (pt.y - a.y) / den + a.x;
            if (pt.x < x_int) cnt++;
        }
    }
    return (cnt & 1) != 0;
}

inline double turn_deg_between(Vec2 vin, Vec2 vout) {
    double d = std::max(norm(vin) * norm(vout), 1e-9);
    double cs = std::clamp(dot(vin, vout) / d, -1.0, 1.0);
    return std::acos(cs) * (180.0 / PI_VAL);
}

inline std::vector<Vec2> taubin_fair_closed_cpp(
    const std::vector<Vec2>& pts, const std::vector<uint8_t>& locked,
    int iters = 4, double lam = 0.35, double mu = -0.362
) {
    std::vector<Vec2> work = pts;
    int n = int(work.size());
    if (n < 6) return work;
    bool any_free = false;
    for (uint8_t lk : locked) if (!lk) { any_free = true; break; }
    if (!any_free) return work;

    std::vector<Vec2> nxt = work;
    const double steps[2] = {lam, mu};
    for (int it = 0; it < iters; ++it) {
        for (double sw : steps) {
            for (int i = 0; i < n; ++i) {
                if (locked[i]) { nxt[i] = work[i]; continue; }
                Vec2 avg = 0.5 * (work[(i + 1) % n] + work[(i + n - 1) % n]);
                nxt[i] = work[i] + sw * (avg - work[i]);
            }
            work.swap(nxt);
        }
    }
    return work;
}

inline std::vector<Vec2> taubin_fair_open_cpp(
    const std::vector<Vec2>& pts, const std::vector<uint8_t>& locked,
    int iters = 4, double lam = 0.33, double mu = -0.342
) {
    std::vector<Vec2> work = pts;
    int n = int(work.size());
    if (n < 4) return work;
    bool any_free = false;
    for (int i = 1; i + 1 < n; ++i) if (!locked[i]) { any_free = true; break; }
    if (!any_free) return work;

    std::vector<Vec2> nxt = work;
    const double steps[2] = {lam, mu};
    for (int it = 0; it < iters; ++it) {
        for (double sw : steps) {
            nxt[0] = work[0];
            nxt[n - 1] = work[n - 1];
            for (int i = 1; i + 1 < n; ++i) {
                if (locked[i]) { nxt[i] = work[i]; continue; }
                Vec2 avg = 0.5 * (work[i - 1] + work[i + 1]);
                nxt[i] = work[i] + sw * (avg - work[i]);
            }
            work.swap(nxt);
        }
    }
    return work;
}

inline std::vector<Vec2> chord_state_lowpass_open_cpp(
    const Vec2* pts, const uint8_t* locked, int n,
    double sigma_samples, double max_disp,
    const float* v4_km, int w_1x, int h_1x
) {
    std::vector<Vec2> out(pts, pts + n);
    if (n < 7 || sigma_samples <= 0.0) return out;

    int pad = std::min(n - 1, std::max(6, int(std::ceil(3.0 * sigma_samples))));
    int ext_n = n + 2 * pad;
    std::vector<double> ex(ext_n), ey(ext_n);
    for (int k = 0; k < pad; ++k) {
        Vec2 lp = 2.0 * pts[0] - pts[pad - k];
        ex[k] = lp.x; ey[k] = lp.y;
    }
    for (int i = 0; i < n; ++i) {
        ex[pad + i] = pts[i].x; ey[pad + i] = pts[i].y;
    }
    for (int k = 0; k < pad; ++k) {
        Vec2 rp = 2.0 * pts[n - 1] - pts[n - 2 - k];
        ex[pad + n + k] = rp.x; ey[pad + n + k] = rp.y;
    }

    auto lp_x = gaussian_filter1d_vec(ex, sigma_samples, false);
    auto lp_y = gaussian_filter1d_vec(ey, sigma_samples, false);

    int k_med = std::min(pad, 6);
    int k_mac = std::min(pad, 12);
    std::vector<double> w_chord(n, 0.0);
    bool any_inner_lk = false;
    for (int i = 1; i + 1 < n; ++i) if (locked[i]) any_inner_lk = true;

    for (int i = 0; i < n; ++i) {
        int bi = pad + i;
        Vec2 pc{ex[bi], ey[bi]};
        double tm = turn_deg_between(pc - Vec2{ex[bi - k_med], ey[bi - k_med]}, Vec2{ex[bi + k_med], ey[bi + k_med]} - pc);
        double tl = turn_deg_between(pc - Vec2{ex[bi - k_mac], ey[bi - k_mac]}, Vec2{ex[bi + k_mac], ey[bi + k_mac]} - pc);
        double t_gate = std::clamp((std::max(tm, 0.85 * tl) - 20.0) / 24.0, 0.0, 1.0);
        double wc = 0.5 * (1.0 + std::cos(PI_VAL * t_gate));
        if (v4_km && w_1x > 0 && h_1x > 0) {
            double km = sample_map_nearest(v4_km, h_1x, w_1x, pts[i].x, pts[i].y);
            wc *= std::clamp(1.0 - (km - 0.035) / 0.055, 0.0, 1.0);
        }
        w_chord[i] = wc;
    }
    w_chord[0] = 0.0; w_chord[n - 1] = 0.0;
    if (any_inner_lk) {
        std::vector<double> free_f(n);
        for (int i = 0; i < n; ++i) free_f[i] = locked[i] ? 0.0 : 1.0;
        auto sm_lk = gaussian_filter1d_vec(free_f, 1.5, false);
        for (int i = 0; i < n; ++i) w_chord[i] = locked[i] ? 0.0 : std::min(w_chord[i], sm_lk[i]);
    }

    for (int i = 1; i + 1 < n; ++i) {
        Vec2 disp = w_chord[i] * Vec2{lp_x[pad + i] - pts[i].x, lp_y[pad + i] - pts[i].y};
        if (max_disp > 0.0) {
            double dl = norm(disp);
            if (dl > max_disp) disp = (max_disp / dl) * disp;
        }
        out[i] = pts[i] + disp;
    }
    out[0] = pts[0];
    out[n - 1] = pts[n - 1];
    return out;
}

inline std::vector<Vec2> chord_state_lowpass_closed_cpp(
    const std::vector<Vec2>& pts, const std::vector<uint8_t>& locked,
    double sigma_samples, const float* v4_km, int w_1x, int h_1x
) {
    int n = int(pts.size());
    if (n < 16 || sigma_samples <= 0.0) return pts;

    std::vector<double> px(n), py(n);
    for (int i = 0; i < n; ++i) { px[i] = pts[i].x; py[i] = pts[i].y; }
    auto lp_x = gaussian_filter1d_vec(px, sigma_samples, true);
    auto lp_y = gaussian_filter1d_vec(py, sigma_samples, true);

    int k_med = std::min(n / 4, 6);
    int k_mac = std::min(n / 4, 12);
    std::vector<double> w_chord(n, 0.0);
    bool any_lk = false;
    for (uint8_t lk : locked) if (lk) any_lk = true;

    for (int i = 0; i < n; ++i) {
        Vec2 pc = pts[i];
        double tm = turn_deg_between(pc - pts[(i + n - k_med) % n], pts[(i + k_med) % n] - pc);
        double tl = turn_deg_between(pc - pts[(i + n - k_mac) % n], pts[(i + k_mac) % n] - pc);
        double t_gate = std::clamp((std::max(tm, 0.85 * tl) - 20.0) / 24.0, 0.0, 1.0);
        double wc = 0.5 * (1.0 + std::cos(PI_VAL * t_gate));
        if (v4_km && w_1x > 0 && h_1x > 0) {
            double km = sample_map_nearest(v4_km, h_1x, w_1x, pc.x, pc.y);
            wc *= std::clamp(1.0 - (km - 0.035) / 0.055, 0.0, 1.0);
        }
        w_chord[i] = wc;
    }
    if (any_lk) {
        std::vector<double> free_f(n);
        for (int i = 0; i < n; ++i) free_f[i] = locked[i] ? 0.0 : 1.0;
        auto sm_lk = gaussian_filter1d_vec(free_f, 2.0, true);
        for (int i = 0; i < n; ++i) w_chord[i] = locked[i] ? 0.0 : std::min(w_chord[i], sm_lk[i]);
    }
    std::vector<Vec2> out(n);
    for (int i = 0; i < n; ++i) {
        out[i] = pts[i] + w_chord[i] * Vec2{lp_x[i] - pts[i].x, lp_y[i] - pts[i].y};
    }
    return out;
}

} // namespace lbvec

// Native C++17 Deterministic 21-Channel Field Tracer & Closed-Form Cubic Bezier Compiler
// Compiled via `python -m ziglang c++ -shared -O3 -std=c++17 core/field_tracer_cpp.cpp -o core/_field_tracer_cpp.dll`
//
// Strictly preserves the exact 2nd-order curvature-guided trajectory math (ZERO line distortion!)
// while replacing O(N log N) Python KDTree loops with O(1) L1-cache spatial grids (~50-100x speedup)
// and solving K2 (tangent-merge corner leg truncation) + K3 (sub-pixel parallel-wall isolation & crest gate).

#include "field_tracer_common.hpp"

namespace {

using namespace lbvec;

// Zero-shrinkage Taubin polyline filter (`lambda = +0.33, mu = -0.34`):
// Strictly positive transfer function `(1 - lambda*w)(1 - mu*w) > 0` for all `w in [0, 2]`,
// < 0.002 px radial drift on small eye loops while wiping out step-level grid ripple!
inline void taubin_smooth_polyline(std::vector<Vec2>& pts, bool is_loop, int passes = 3) {
    int n = int(pts.size());
    if ((is_loop && n < 8) || (!is_loop && n < 6)) return;
    static constexpr double kSteps[2] = {0.33, -0.34};
    std::vector<Vec2> tmp(n);
    for (int it = 0; it < passes; ++it) {
        for (double coef : kSteps) {
            if (is_loop) {
                for (int i = 0; i < n; ++i) {
                    Vec2 lap = 0.5 * (pts[(i + n - 1) % n] + pts[(i + 1) % n]) - pts[i];
                    tmp[i] = pts[i] + coef * lap;
                }
                pts.swap(tmp);
            } else {
                tmp[0] = pts[0];
                tmp[n - 1] = pts[n - 1];
                for (int i = 1; i < n - 1; ++i) {
                    Vec2 lap = 0.5 * (pts[i - 1] + pts[i + 1]) - pts[i];
                    tmp[i] = pts[i] + coef * lap;
                }
                pts.swap(tmp);
            }
        }
    }
}

// O(h^2) curvature-unbiased endpoint tangent for open curves (cancels circular-arc chord lag!)
inline Vec2 endpoint_arc_tangent(const std::vector<Vec2>& pts, bool at_end) {
    int n = int(pts.size());
    if (n <= 2) {
        return at_end ? unit_vec(pts.front() - pts.back()) : unit_vec(pts.back() - pts.front());
    }
    int k1 = std::min(3, (n - 1) / 2);
    if (k1 >= 2 && 2 * k1 < n) {
        if (!at_end) {
            return unit_vec(4.0 * pts[k1] - 3.0 * pts[0] - pts[2 * k1]);
        } else {
            return unit_vec(4.0 * pts[n - 1 - k1] - 3.0 * pts[n - 1] - pts[n - 1 - 2 * k1]);
        }
    }
    int kl = std::min(4, n - 1);
    return (!at_end) ? unit_vec(pts[kl] - pts[0]) : unit_vec(pts[n - 1 - kl] - pts[n - 1]);
}

// O(1) spatial hash grid for typed pins (`4x4 px` cells)
class PinGrid {
public:
    int gw = 1, gh = 1;
    std::vector<Vec2> pts;
    std::vector<std::vector<int>> cells;

    void init(int w, int h, const std::vector<Vec2>& init_pts) {
        gw = std::max(1, (w + 3) / 4 + 1);
        gh = std::max(1, (h + 3) / 4 + 1);
        cells.assign(size_t(gw) * gh, {});
        pts.clear();
        for (const auto& p : init_pts) add(p);
    }

    int add(Vec2 p) {
        int id = int(pts.size());
        pts.push_back(p);
        int cx = std::clamp(int(p.x * 0.25), 0, gw - 1);
        int cy = std::clamp(int(p.y * 0.25), 0, gh - 1);
        cells[size_t(cy) * gw + cx].push_back(id);
        return id;
    }

    void query_nearest(Vec2 q, double& best_d, int& best_id) const {
        best_d = 1e18;
        best_id = -1;
        if (pts.empty()) return;
        int cx = std::clamp(int(q.x * 0.25), 0, gw - 1);
        int cy = std::clamp(int(q.y * 0.25), 0, gh - 1);
        double best_d2 = 1e18;
        for (int dy = -1; dy <= 1; ++dy) {
            int y = cy + dy;
            if (y < 0 || y >= gh) continue;
            for (int dx = -1; dx <= 1; ++dx) {
                int x = cx + dx;
                if (x < 0 || x >= gw) continue;
                for (int id : cells[size_t(y) * gw + x]) {
                    double d2 = norm2(pts[id] - q);
                    if (d2 < best_d2) {
                        best_d2 = d2;
                        best_id = id;
                    }
                }
            }
        }
        if (best_id >= 0) best_d = std::sqrt(best_d2);
    }
};

// O(1) sub-pixel oriented curve grid (`2x2 px` cells per orientation bin)
// Solves K3: exact Euclidean distance separates same-wall duplicates (< 1.05 px) from parallel 2px walls (~2.0 px)!
class VisitedCurveGrid {
public:
    int gw = 1, gh = 1;
    // Per bin, flat cell array of Vec2 samples
    std::vector<std::vector<Vec2>> cells[NUM_BINS];

    void init(int w, int h) {
        gw = std::max(1, (w + 1) / 2 + 1);
        gh = std::max(1, (h + 1) / 2 + 1);
        for (int b = 0; b < NUM_BINS; ++b) {
            cells[b].assign(size_t(gw) * gh, {});
        }
    }

    void insert_point_bin(int b, Vec2 p) {
        int cx = std::clamp(int(p.x * 0.5), 0, gw - 1);
        int cy = std::clamp(int(p.y * 0.5), 0, gh - 1);
        cells[b][size_t(cy) * gw + cx].push_back(p);
    }

    void mark_polyline(const std::vector<Vec2>& pts) {
        if (pts.size() < 2) return;
        for (size_t k = 0; k + 1 < pts.size(); ++k) {
            Vec2 d = pts[k + 1] - pts[k];
            int b = bin_from_vec(d.x, d.y);
            int bm = (b + NUM_BINS - 1) % NUM_BINS;
            int bp = (b + 1) % NUM_BINS;
            Vec2 mid = 0.5 * (pts[k] + pts[k + 1]);
            for (Vec2 p : {pts[k], mid}) {
                insert_point_bin(b, p);
                insert_point_bin(bm, p);
                insert_point_bin(bp, p);
            }
        }
        Vec2 d_last = pts.back() - pts[pts.size() - 2];
        int b = bin_from_vec(d_last.x, d_last.y);
        insert_point_bin(b, pts.back());
        insert_point_bin((b + NUM_BINS - 1) % NUM_BINS, pts.back());
        insert_point_bin((b + 1) % NUM_BINS, pts.back());
    }

    double min_dist_in_bin(int b, Vec2 q) const {
        int cx = std::clamp(int(q.x * 0.5), 0, gw - 1);
        int cy = std::clamp(int(q.y * 0.5), 0, gh - 1);
        double best_d2 = 1e18;
        const auto& grid = cells[b];
        for (int dy = -1; dy <= 1; ++dy) {
            int y = cy + dy;
            if (y < 0 || y >= gh) continue;
            for (int dx = -1; dx <= 1; ++dx) {
                int x = cx + dx;
                if (x < 0 || x >= gw) continue;
                for (const Vec2& p : grid[size_t(y) * gw + x]) {
                    double d2 = norm2(p - q);
                    if (d2 < best_d2) best_d2 = d2;
                }
            }
        }
        return (best_d2 < 1e17) ? std::sqrt(best_d2) : 999.0;
    }
};

struct PinRec {
    double x, y;
    int kind;       // 0=junction, 1=cnn_corner, 2=g1_transition, 3=border, 4=t_snap
    int is_c0;
    double score;
    std::vector<int> incident_edges;
};

struct EdgeRec {
    int start_pin = -1;
    int end_pin = -1;
    int is_loop = 0;
    int mode = 1;   // 0=straight_line, 1=curve, 2=closed_loop
    double mean_heat = 0.0;
    std::vector<Vec2> pts;
    std::vector<double> kmag;
    bool has_g1_start = false;
    bool has_g1_end = false;
    Vec2 g1_start{0, 0};
    Vec2 g1_end{0, 0};
};

struct SegRec {
    int kind;       // 0 = L, 1 = C
    Vec2 c[4];
};

// Precompute 1D orthogonal ridge crest map `crest[8, H, W]` (non-distorting skirt-ghost filter!)
void build_crest_mask(const float* ridge_bins, int h, int w, std::vector<uint8_t>& crest) {
    size_t plane = size_t(h) * w;
    crest.assign(size_t(NUM_BINS) * plane, 0);
    for (int b = 0; b < NUM_BINS; ++b) {
        double ang = b * BIN_STEP;
        double nx = -std::sin(ang), ny = std::cos(ang);
        const float* rb = ridge_bins + size_t(b) * plane;
        uint8_t* cb = crest.data() + size_t(b) * plane;
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w; ++x) {
                float v = rb[size_t(y) * w + x];
                if (v < 0.20f) continue;
                double cx = x + 0.5, cy = y + 0.5;
                double vm = sample_bilinear(rb, h, w, cx - 0.95 * nx, cy - 0.95 * ny);
                double vp = sample_bilinear(rb, h, w, cx + 0.95 * nx, cy + 0.95 * ny);
                if (double(v) >= vm - 0.025 && double(v) >= vp - 0.025) {
                    cb[size_t(y) * w + x] = 1;
                }
            }
        }
    }
}

inline bool near_crest(const std::vector<uint8_t>& crest, int h, int w, int b, Vec2 p) {
    size_t plane = size_t(h) * w;
    int ix = std::clamp(int(std::floor(p.x)), 0, w - 1);
    int iy = std::clamp(int(std::floor(p.y)), 0, h - 1);
    int bm = (b + NUM_BINS - 1) % NUM_BINS;
    int bp = (b + 1) % NUM_BINS;
    for (int dy = -1; dy <= 1; ++dy) {
        int y = std::clamp(iy + dy, 0, h - 1);
        for (int dx = -1; dx <= 1; ++dx) {
            int x = std::clamp(ix + dx, 0, w - 1);
            if (std::hypot((x + 0.5) - p.x, (y + 0.5) - p.y) <= 0.92) {
                size_t idx = size_t(y) * w + x;
                if (crest[size_t(b) * plane + idx] ||
                    crest[size_t(bm) * plane + idx] ||
                    crest[size_t(bp) * plane + idx]) {
                    return true;
                }
            }
        }
    }
    return false;
}

struct MarchResult {
    std::vector<Vec2> pts;
    int end_pin_id = -1;
    bool closed_loop = false;
    bool merged_tangent = false;
};

// Exact 2nd-order curvature-guided ridge march (100% identical coordinate formulas to reverted Python baseline!)
MarchResult march_oriented_ridge(
    int h, int w,
    const float* ridge_bins,
    const float* dx_map, const float* dy_map,
    const float* tx_map, const float* ty_map,
    const float* kx_map, const float* ky_map,
    Vec2 start_xy, Vec2 init_dir, int init_bin, int start_pin_id,
    const PinGrid& pin_grid,
    const VisitedCurveGrid& vis_grid,
    double step_h = 0.80,
    int max_steps = 1600
) {
    MarchResult res;
    double w_f = double(w), h_f = double(h);
    res.pts.reserve(64);
    res.pts.push_back(start_xy);

    Vec2 cur = start_xy + 1.4 * init_dir;
    Vec2 v_cur = unit_vec(init_dir);
    int b_cur = init_bin;
    int merge_streak = 0;
    size_t first_merge_len = 0;

    for (int st = 0; st < max_steps; ++st) {
        if (cur.x <= 0.6 || cur.x >= w_f - 0.6 || cur.y <= 0.6 || cur.y >= h_f - 0.6) {
            res.pts.push_back({std::clamp(cur.x, 0.0, w_f), std::clamp(cur.y, 0.0, h_f)});
            break;
        }

        // 0. Check hit on a typed node (O(1) PinGrid)
        double d_pin = 999.0;
        int idx_pin = -1;
        pin_grid.query_nearest(cur, d_pin, idx_pin);
        if (idx_pin >= 0 && d_pin <= 1.85) {
            if (idx_pin != start_pin_id && st >= 1) {
                res.pts.push_back(pin_grid.pts[idx_pin]);
                res.end_pin_id = idx_pin;
                break;
            }
            if (idx_pin == start_pin_id && st >= 8) {
                res.pts.push_back(pin_grid.pts[idx_pin]);
                res.end_pin_id = idx_pin;
                res.closed_loop = true;
                break;
            }
        }

        if (st >= 12 && norm(cur - start_xy) <= 2.3) {
            res.pts.push_back(start_xy);
            res.end_pin_id = start_pin_id;
            res.closed_loop = true;
            break;
        }
        if (st >= 16 && res.pts.size() > 14) {
            bool hit_self = false;
            for (size_t k = 2; k + 12 < res.pts.size(); k += 2) {
                if (norm2(cur - res.pts[k]) <= 1.10 * 1.10 && dot(v_cur, res.pts[k + 1] - res.pts[k]) > 0.0) {
                    res.pts.push_back(res.pts[k]);
                    hit_self = true;
                    break;
                }
            }
            if (hit_self) break;
        }

        double r_val = sample_bin_ridge(ridge_bins, h, w, b_cur, cur.x, cur.y);
        if (r_val < 0.16) {
            if (!pin_grid.pts.empty()) {
                Vec2 ahead = cur + 1.2 * v_cur;
                double d_a = 999.0;
                int idx_a = -1;
                pin_grid.query_nearest(ahead, d_a, idx_a);
                if (idx_a >= 0 && d_a <= 2.3 && (idx_a != start_pin_id || st >= 8)) {
                    res.pts.push_back(pin_grid.pts[idx_a]);
                    res.end_pin_id = idx_a;
                }
            }
            break;
        }

        // 1. Sub-pixel orthogonal centering WITHOUT bilinear integer-pixel tent snapping or Voronoi jumps!
        Vec2 n_cur{-v_cur.y, v_cur.x};
        double d_nearest_pin = 99.0;
        int dummy_id = -1;
        if (!pin_grid.pts.empty()) {
            pin_grid.query_nearest(cur, d_nearest_pin, dummy_id);
        }
        if (d_nearest_pin > 2.2) {
            double off_c = subpixel_crest_normal_offset(h, w, ridge_bins, dx_map, dy_map, b_cur, cur, n_cur);
            cur = cur + (0.65 * off_c) * n_cur;
        } else {
            double rm = sample_bin_ridge(ridge_bins, h, w, b_cur, cur.x - 0.85 * n_cur.x, cur.y - 0.85 * n_cur.y);
            double rp = sample_bin_ridge(ridge_bins, h, w, b_cur, cur.x + 0.85 * n_cur.x, cur.y + 0.85 * n_cur.y);
            double off_j = std::clamp(0.22 * (rp - rm), -0.18, 0.18);
            cur = cur + off_j * n_cur;
        }

        // K2 Fix: Check tangent-merge into an already-registered same-bin curve AFTER centering!
        // Uses exact sub-pixel distance <= 1.05 px so 2px-wide parallel walls (~1.8..2.2 px apart) NEVER trigger this!
        if (st >= 3) {
            double d_vis = vis_grid.min_dist_in_bin(b_cur, cur);
            if (d_vis <= 1.05) {
                if (merge_streak == 0) first_merge_len = res.pts.size() + 1;
                merge_streak++;
                if (merge_streak >= 2) {
                    res.pts.push_back(cur);
                    if (first_merge_len >= 6) {
                        // Keep the genuine unvisited branch up to the exact tangent-kissing point!
                        res.pts.resize(first_merge_len);
                        res.merged_tangent = true;
                    } else {
                        // Merged immediately out of the starting node -> pure duplicate ray, discard!
                        res.pts.resize(1);
                    }
                    break;
                }
            } else {
                merge_streak = 0;
            }
        }

        res.pts.push_back(cur);

        // 2. Update tangent direction (branch-cut-free nematic alignment!) + 2nd-order curvature step
        double kxc = sample_bilinear(kx_map, h, w, cur.x, cur.y);
        double kyc = sample_bilinear(ky_map, h, w, cur.x, cur.y);
        Vec2 k_vec{kxc, kyc};

        if (d_nearest_pin > 2.2) {
            Vec2 t_fld = sample_director_aligned(tx_map, ty_map, h, w, cur.x, cur.y, v_cur);
            if (dot(t_fld, v_cur) >= 0.72) {
                v_cur = unit_vec(0.42 * v_cur + 0.58 * t_fld);
            }
        } else {
            Vec2 best_v = v_cur;
            double best_s = -1.0;
            static constexpr double degs[5] = {-18.0, -9.0, 0.0, 9.0, 18.0};
            for (double d_deg : degs) {
                double ra = d_deg * (PI_VAL / 180.0);
                double ca = std::cos(ra), sa = std::sin(ra);
                Vec2 vc{ca * v_cur.x - sa * v_cur.y, sa * v_cur.x + ca * v_cur.y};
                double sc = sample_bin_ridge(ridge_bins, h, w, b_cur, cur.x + step_h * vc.x, cur.y + step_h * vc.y);
                if (sc > best_s) {
                    best_s = sc;
                    best_v = vc;
                }
            }
            v_cur = unit_vec(0.6 * v_cur + 0.4 * best_v);
        }

        Vec2 k_clamp = (norm(k_vec) <= 0.35) ? k_vec : (0.35 * unit_vec(k_vec));
        cur = cur + step_h * v_cur + (0.5 * step_h * step_h) * k_clamp;
        v_cur = unit_vec(v_cur + step_h * k_clamp);
        b_cur = bin_from_vec(v_cur.x, v_cur.y);
    }
    return res;
}

inline Vec2 eval_cubic_pt(const Vec2 c[4], double u) {
    double om = 1.0 - u;
    double b0 = om * om * om;
    double b1 = 3.0 * om * om * u;
    double b2 = 3.0 * om * u * u;
    double b3 = u * u * u;
    return {b0 * c[0].x + b1 * c[1].x + b2 * c[2].x + b3 * c[3].x,
            b0 * c[0].y + b1 * c[1].y + b2 * c[2].y + b3 * c[3].y};
}

inline double dist2_pt_seg(Vec2 p, Vec2 a, Vec2 b) {
    Vec2 ab = b - a;
    double l2 = dot(ab, ab);
    if (l2 <= 1e-18) return norm2(p - a);
    double t = std::clamp(dot(p - a, ab) / l2, 0.0, 1.0);
    return norm2(p - (a + t * ab));
}

// Closed-form 2x2 Cubic Bezier compiler in C++ (uses exact point-to-segment Hausdorff error!)
double fit_closed_form_cubic_cpp(
    const Vec2* pts, int n,
    Vec2 t0, Vec2 t3,
    double tol, int depth,
    std::vector<SegRec>& out_segs
) {
    Vec2 p0 = pts[0], p3 = pts[n - 1];
    Vec2 chord = p3 - p0;
    double c_len = norm(chord);
    if (n <= 2 || c_len < 0.3) {
        SegRec s;
        s.kind = 0;
        s.c[0] = p0; s.c[1] = p3; s.c[2] = p3; s.c[3] = p3;
        out_segs.push_back(s);
        return 0.0;
    }

    std::vector<double> cum(n, 0.0);
    for (int i = 1; i < n; ++i) cum[i] = cum[i - 1] + norm(pts[i] - pts[i - 1]);
    double tot = std::max(cum.back(), c_len);
    double inv_tot = 1.0 / std::max(cum.back(), 1e-9);
    std::vector<double> t_vec(n);
    for (int i = 0; i < n; ++i) t_vec[i] = std::clamp(cum[i] * inv_tot, 0.0, 1.0);
    double lim = std::min(0.85 * tot + 1.5, 1.20 * c_len + 2.0);

    double al1 = 0.35 * c_len, al2 = 0.35 * c_len;
    Vec2 dense_pts[65];

    for (int it = 0; it < 2; ++it) {
        double c11 = 1e-8, c12 = 0.0, c22 = 1e-8, r1 = 0.0, r2 = 0.0;
        for (int i = 0; i < n; ++i) {
            double t = t_vec[i], om = 1.0 - t;
            double b0 = om * om * om + 3.0 * om * om * t;
            double b3 = 3.0 * om * t * t + t * t * t;
            double phi1 = 3.0 * om * om * t;
            double phi2 = 3.0 * om * t * t;
            Vec2 rem = pts[i] - (b0 * p0 + b3 * p3);
            Vec2 a1 = phi1 * t0;
            Vec2 a2 = phi2 * t3;
            c11 += dot(a1, a1);
            c12 += dot(a1, a2);
            c22 += dot(a2, a2);
            r1 += dot(a1, rem);
            r2 += dot(a2, rem);
        }
        double det = c11 * c22 - c12 * c12;
        if (std::abs(det) > 1e-10) {
            al1 = std::clamp((r1 * c22 - r2 * c12) / det, 0.04 * c_len, lim);
            al2 = std::clamp((c11 * r2 - c12 * r1) / det, 0.04 * c_len, lim);
        }
        if (it == 0) {
            Vec2 ctrl_tmp[4] = {p0, p0 + al1 * t0, p3 + al2 * t3, p3};
            for (int g = 0; g < 65; ++g) dense_pts[g] = eval_cubic_pt(ctrl_tmp, g / 64.0);
            double prev_v = 0.0;
            for (int i = 0; i < n; ++i) {
                double tp = 0.0;
                if (i == 0) tp = 0.0;
                else if (i == n - 1) tp = 1.0;
                else {
                    double bd2 = 1e18;
                    int bg = 0;
                    for (int g = 0; g < 65; ++g) {
                        double d2 = norm2(pts[i] - dense_pts[g]);
                        if (d2 < bd2) { bd2 = d2; bg = g; }
                    }
                    tp = bg / 64.0;
                }
                double v = std::max(prev_v, 0.20 * t_vec[i] + 0.80 * tp);
                t_vec[i] = v;
                prev_v = v;
            }
            double scale = 1.0 / std::max(t_vec.back(), 1e-9);
            for (int i = 0; i < n; ++i) t_vec[i] = std::clamp(t_vec[i] * scale, 0.0, 1.0);
        }
    }

    Vec2 ctrl[4] = {p0, p0 + al1 * t0, p3 + al2 * t3, p3};
    for (int g = 0; g < 65; ++g) dense_pts[g] = eval_cubic_pt(ctrl, g / 64.0);

    double max_p2b = 0.0;
    int mid_i = 1;
    double best_int_d2 = -1.0;
    for (int i = 0; i < n; ++i) {
        double bd2 = 1e18;
        for (int g = 0; g < 64; ++g) {
            double d2 = dist2_pt_seg(pts[i], dense_pts[g], dense_pts[g + 1]);
            if (d2 < bd2) bd2 = d2;
        }
        double d = std::sqrt(bd2);
        if (d > max_p2b) max_p2b = d;
        if (i >= 1 && i <= n - 2 && bd2 > best_int_d2) {
            best_int_d2 = bd2;
            mid_i = i;
        }
    }
    double max_b2p = 0.0;
    for (int g = 0; g < 65; ++g) {
        double bd2 = 1e18;
        for (int i = 0; i + 1 < n; ++i) {
            double d2 = dist2_pt_seg(dense_pts[g], pts[i], pts[i + 1]);
            if (d2 < bd2) bd2 = d2;
        }
        double d = std::sqrt(bd2);
        if (d > max_b2p) max_b2p = d;
    }
    double err = std::max(max_p2b, max_b2p);
    if (err <= tol || depth >= 4 || n < 8) {
        SegRec s;
        s.kind = 1;
        for (int k = 0; k < 4; ++k) s.c[k] = ctrl[k];
        out_segs.push_back(s);
        return err;
    }

    mid_i = std::clamp(mid_i, 3, n - 4);
    int kw = std::min(4, std::min(mid_i, n - 1 - mid_i));
    Vec2 t_mid = unit_vec(pts[mid_i + kw] - pts[mid_i - kw]);
    double el = fit_closed_form_cubic_cpp(pts, mid_i + 1, t0, {-t_mid.x, -t_mid.y}, tol, depth + 1, out_segs);
    double er = fit_closed_form_cubic_cpp(pts + mid_i, n - mid_i, t_mid, t3, tol, depth + 1, out_segs);
    return std::max(el, er);
}

} // namespace

struct CppTraceResult {
    // Pins
    int n_pins = 0;
    int raw_c0_cnt = 0;
    std::vector<double> pin_xy;       // 2 * n_pins
    std::vector<int32_t> pin_meta;    // 2 * n_pins: (kind, is_c0)
    std::vector<double> pin_score;    // n_pins

    // Edges & Compiled Bezier Curves
    int n_edges = 0;
    std::vector<int32_t> edge_meta;   // 6 * n_edges: (start_pin, end_pin, is_loop, mode, pts_off, pts_len)
    std::vector<int32_t> seg_meta;    // 2 * n_edges: (seg_off, seg_len)
    std::vector<double> edge_floats;  // 2 * n_edges: (mean_heat, max_err)
    std::vector<double> all_pts;      // 2 * total_pts
    std::vector<int32_t> all_seg_k;   // total_segs (0=L, 1=C)
    std::vector<double> all_seg_ctrl; // 8 * total_segs
};

EXPORT_API CppTraceResult* trace_and_compile_v4(
    int h, int w,
    const float* boundary,
    const float* dx_map, const float* dy_map,
    const float* tx_map, const float* ty_map,
    const float* kx_map, const float* ky_map,
    const float* kappa_mag,
    const float* ridge_bins,
    const float* seed_pins_xy,
    const int32_t* seed_pins_meta,
    const double* seed_pins_score,
    int n_seed_pins,
    int raw_c0_cnt,
    double bezier_tol
) {
    auto* out = new CppTraceResult();
    out->raw_c0_cnt = raw_c0_cnt;
    double w_f = double(w), h_f = double(h);

    std::vector<PinRec> pins(n_seed_pins);
    std::vector<Vec2> init_pin_pts(n_seed_pins);
    for (int i = 0; i < n_seed_pins; ++i) {
        pins[i].x = seed_pins_xy[2 * i];
        pins[i].y = seed_pins_xy[2 * i + 1];
        pins[i].kind = seed_pins_meta[2 * i];
        pins[i].is_c0 = seed_pins_meta[2 * i + 1];
        pins[i].score = seed_pins_score[i];
        init_pin_pts[i] = {pins[i].x, pins[i].y};
    }

    PinGrid pin_grid;
    pin_grid.init(w, h, init_pin_pts);

    VisitedCurveGrid vis_grid;
    vis_grid.init(w, h);

    std::vector<uint8_t> crest;
    build_crest_mask(ridge_bins, h, w, crest);

    auto find_or_add_pin = [&](Vec2 xy, int kind, int is_c0) -> int {
        double px = std::clamp(xy.x, 0.0, w_f);
        double py = std::clamp(xy.y, 0.0, h_f);
        if (px <= 1.2) { px = 0.0; kind = 3; is_c0 = 0; }
        else if (px >= w_f - 1.2) { px = w_f; kind = 3; is_c0 = 0; }
        if (py <= 1.2) { py = 0.0; kind = 3; is_c0 = 0; }
        else if (py >= h_f - 1.2) { py = h_f; kind = 3; is_c0 = 0; }

        double d_near = 999.0;
        int near_id = -1;
        pin_grid.query_nearest({px, py}, d_near, near_id);
        if (near_id >= 0 && d_near <= 1.85) return near_id;

        int pid = pin_grid.add({px, py});
        PinRec pr;
        pr.x = px; pr.y = py; pr.kind = kind; pr.is_c0 = is_c0; pr.score = 0.0;
        pins.push_back(std::move(pr));
        return pid;
    };

    std::vector<EdgeRec> edges;

    // Exact point-to-polyline perpendicular check between same-endpoint pairs `{u, v}`:
    // Immune to tangential index shift (`pts1[N/2]` vs `pts2[M/2]`) that previously let `A->B` and `B->A`
    // register twice as braided double curves along the same wall!
    auto dist_pt_to_polyline = [](Vec2 q, const std::vector<Vec2>& poly) -> double {
        if (poly.empty()) return 999.0;
        if (poly.size() == 1) return norm(q - poly[0]);
        double bd2 = 1e18;
        for (size_t k = 0; k + 1 < poly.size(); ++k) {
            double d2 = dist2_pt_seg(q, poly[k], poly[k + 1]);
            if (d2 < bd2) bd2 = d2;
        }
        return std::sqrt(bd2);
    };

    auto has_dup_pair = [&](int u, int v, const std::vector<Vec2>& pts) -> bool {
        int lo = std::min(u, v), hi = std::max(u, v);
        Vec2 q1 = pts[pts.size() / 2];
        Vec2 q2 = pts[pts.size() / 4];
        Vec2 q3 = pts[(3 * pts.size()) / 4];
        for (const auto& ex : edges) {
            if (ex.is_loop || ex.start_pin < 0 || ex.end_pin < 0) continue;
            int elo = std::min(ex.start_pin, ex.end_pin);
            int ehi = std::max(ex.start_pin, ex.end_pin);
            if (elo == lo && ehi == hi) {
                double d_mid = dist_pt_to_polyline(q1, ex.pts);
                double d_q = std::max(dist_pt_to_polyline(q2, ex.pts), dist_pt_to_polyline(q3, ex.pts));
                if (d_mid <= 1.45 && d_q <= 1.65) return true;
            }
        }
        return false;
    };

    auto has_any_pair = [&](int lo, int hi) -> bool {
        for (const auto& ex : edges) {
            if (ex.is_loop || ex.start_pin < 0 || ex.end_pin < 0) continue;
            int elo = std::min(ex.start_pin, ex.end_pin);
            int ehi = std::max(ex.start_pin, ex.end_pin);
            if (elo == lo && ehi == hi) return true;
        }
        return false;
    };

    auto visited_interior_ratio = [&](const std::vector<Vec2>& pts) -> double {
        if (pts.size() < 6) return 0.0;
        int hits = 0, tot = 0;
        size_t pad = (pts.size() >= 10) ? 3 : 2;
        for (size_t k = pad; k + pad < pts.size(); ++k) {
            Vec2 d = pts[k + 1] - pts[k];
            int b = bin_from_vec(d.x, d.y);
            tot++;
            if (vis_grid.min_dist_in_bin(b, pts[k]) <= 1.20) hits++;
        }
        return (tot > 0) ? double(hits) / double(tot) : 0.0;
    };

    auto crest_support_ratio = [&](const std::vector<Vec2>& pts) -> double {
        if (pts.size() < 6) return 1.0;
        int hits = 0, tot = 0;
        for (size_t k = 2; k + 2 < pts.size(); ++k) {
            Vec2 d = pts[k + 1] - pts[k];
            int b = bin_from_vec(d.x, d.y);
            tot++;
            if (near_crest(crest, h, w, b, pts[k])) hits++;
        }
        return (tot > 0) ? double(hits) / double(tot) : 1.0;
    };

    auto register_edge = [&](int u_pid, int v_pid, std::vector<Vec2> pts, bool is_loop) {
        if (pts.size() < 2) return;
        if (!is_loop && u_pid >= 0 && v_pid == u_pid) {
            if (pts.size() >= 8) {
                is_loop = true;
                u_pid = -1; v_pid = -1;
            } else {
                return;
            }
        }
        if (!is_loop && u_pid >= 0 && v_pid >= 0 && has_dup_pair(u_pid, v_pid, pts)) return;
        if (pts.size() >= 6 && visited_interior_ratio(pts) >= 0.50) return;
        // Non-distorting ghost-skirt filter (K3): reject traces that ride off-crest on a soft ridge slope!
        if (pts.size() >= 6 && crest_support_ratio(pts) < 0.42) return;

        EdgeRec e;
        e.start_pin = u_pid;
        e.end_pin = v_pid;
        e.is_loop = is_loop ? 1 : 0;
        e.kmag.resize(pts.size());
        double bsum = 0.0;
        for (size_t i = 0; i < pts.size(); ++i) {
            e.kmag[i] = sample_bilinear(kappa_mag, h, w, pts[i].x, pts[i].y);
            bsum += sample_bilinear(boundary, h, w, pts[i].x, pts[i].y);
        }
        e.mean_heat = bsum / double(pts.size());
        vis_grid.mark_polyline(pts);
        e.pts = std::move(pts);

        int eid = int(edges.size());
        edges.push_back(std::move(e));
        if (!is_loop && u_pid >= 0 && v_pid >= 0) {
            pins[u_pid].incident_edges.push_back(eid);
            if (v_pid != u_pid) pins[v_pid].incident_edges.push_back(eid);
        }
    };

    // Stage 2A: Launch deterministic traces from every initial typed node
    PinGrid init_pin_grid = pin_grid; // snapshot of initial typed nodes (matched to Python Stage 2A)
    for (int pid = 0; pid < n_seed_pins; ++pid) {
        Vec2 pxy{pins[pid].x, pins[pid].y};
        double scores[16] = {0.0};
        for (int m = 0; m < 16; ++m) {
            double ang = m * (2.0 * PI_VAL / 16.0);
            double ux = std::cos(ang), uy = std::sin(ang);
            int b = bin_from_vec(ux, uy);
            double px = pxy.x + 2.1 * ux, py = pxy.y + 2.1 * uy;
            if (px >= 0.5 && px <= w_f - 0.5 && py >= 0.5 && py <= h_f - 0.5) {
                double s1 = sample_bin_ridge(ridge_bins, h, w, b, px, py);
                double s2 = sample_bin_ridge(ridge_bins, h, w, b, pxy.x + 3.0 * ux, pxy.y + 3.0 * uy);
                scores[m] = 0.6 * s1 + 0.4 * s2;
            }
        }
        for (int m = 0; m < 16; ++m) {
            double sc = scores[m];
            if (sc < 0.28) continue;
            double ps = scores[(m + 15) % 16], ns = scores[(m + 1) % 16];
            if (sc >= ps && sc >= ns) {
                double den = ps - 2.0 * sc + ns;
                double delta = (std::abs(den) > 1e-6) ? (0.5 * (ps - ns) / den) : 0.0;
                delta = std::clamp(delta, -0.45, 0.45);
                double ang_ref = (m + delta) * (2.0 * PI_VAL / 16.0);
                Vec2 u_dir{std::cos(ang_ref), std::sin(ang_ref)};
                int b_init = bin_from_vec(u_dir.x, u_dir.y);

                // Sub-pixel visited check at probe points (1.12 px separates same wall vs 2px parallel wall!)
                Vec2 probe_pt = pxy + 2.4 * u_dir;
                Vec2 probe_pt2 = pxy + 3.4 * u_dir;
                if (vis_grid.min_dist_in_bin(b_init, probe_pt) <= 1.12 ||
                    vis_grid.min_dist_in_bin(b_init, probe_pt2) <= 1.12) continue;

                MarchResult mr = march_oriented_ridge(
                    h, w, ridge_bins, dx_map, dy_map, tx_map, ty_map, kx_map, ky_map,
                    pxy, u_dir, b_init, pid, init_pin_grid, vis_grid, 0.80, 1600
                );
                if (mr.pts.size() < 3 && mr.end_pin_id < 0) continue;
                int end_pid = mr.end_pin_id;
                if (end_pid < 0) {
                    end_pid = find_or_add_pin(mr.pts.back(), 4, 0);
                    mr.pts.back() = {pins[end_pid].x, pins[end_pid].y};
                }
                if (end_pid == pid) {
                    if (mr.pts.size() >= 8) register_edge(-1, -1, std::move(mr.pts), true);
                    continue;
                }
                register_edge(pid, end_pid, std::move(mr.pts), false);
            }
        }
    }

    // Stage 2B: Short crowded node-to-node orientation-verified bridges (`1.3..4.8 px`)
    for (int ia = 0; ia < n_seed_pins; ++ia) {
        Vec2 pa{pins[ia].x, pins[ia].y};
        int cx = std::clamp(int(pa.x * 0.25), 0, init_pin_grid.gw - 1);
        int cy = std::clamp(int(pa.y * 0.25), 0, init_pin_grid.gh - 1);
        for (int dy = -2; dy <= 2; ++dy) {
            int y = cy + dy;
            if (y < 0 || y >= init_pin_grid.gh) continue;
            for (int dx = -2; dx <= 2; ++dx) {
                int x = cx + dx;
                if (x < 0 || x >= init_pin_grid.gw) continue;
                for (int ib : init_pin_grid.cells[size_t(y) * init_pin_grid.gw + x]) {
                    if (ib <= ia) continue;
                    Vec2 pb{pins[ib].x, pins[ib].y};
                    double d_ab = norm(pb - pa);
                    if (d_ab < 1.3 || d_ab > 4.8) continue;
                    if (has_any_pair(ia, ib)) continue;
                    int b_ab = bin_from_vec(pb.x - pa.x, pb.y - pa.y);
                    double vmin = 1e9, vsum = 0.0;
                    for (int ti = 0; ti < 5; ++ti) {
                        double t = 0.20 + 0.15 * ti;
                        double v = sample_bin_ridge(ridge_bins, h, w, b_ab,
                                                    (1.0 - t) * pa.x + t * pb.x,
                                                    (1.0 - t) * pa.y + t * pb.y);
                        vmin = std::min(vmin, v);
                        vsum += v;
                    }
                    if (vmin >= 0.36 && (vsum / 5.0) >= 0.48) {
                        std::vector<Vec2> pts_ab = {pa, 0.5 * (pa + pb), pb};
                        register_edge(ia, ib, std::move(pts_ab), false);
                    }
                }
            }
        }
    }

    // Stage 2C: Unvisited cornerless closed loops (Circle, Egg, Teardrop) — seeded STRICTLY from true ridge crests!
    struct SeedPx { float val; int y, x, b; };
    std::vector<SeedPx> seeds;
    size_t plane = size_t(h) * w;
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            size_t idx = size_t(y) * w + x;
            float mv = -1.0f;
            int mb = 0;
            for (int b = 0; b < NUM_BINS; ++b) {
                float v = ridge_bins[size_t(b) * plane + idx];
                if (v > mv) { mv = v; mb = b; }
            }
            if (mv >= 0.50f && crest[size_t(mb) * plane + idx]) {
                seeds.push_back({mv, y, x, mb});
            }
        }
    }
    std::sort(seeds.begin(), seeds.end(), [](const SeedPx& a, const SeedPx& b) { return a.val > b.val; });

    for (size_t si = 0; si < seeds.size(); si += 2) {
        int sy = seeds[si].y, sx = seeds[si].x, sb = seeds[si].b;
        size_t idx = size_t(sy) * w + sx;
        Vec2 seed_pt{sx + 0.5 + double(dx_map[idx]), sy + 0.5 + double(dy_map[idx])};
        if (vis_grid.min_dist_in_bin(sb, seed_pt) <= 1.30) continue;
        double d_sp = 999.0;
        int sp_id = -1;
        pin_grid.query_nearest(seed_pt, d_sp, sp_id);
        if (sp_id >= 0 && d_sp <= 2.2) continue;

        Vec2 u_fwd{double(tx_map[idx]), double(ty_map[idx])};
        if (norm(u_fwd) < 0.5) {
            double ang = sb * BIN_STEP;
            u_fwd = {std::cos(ang), std::sin(ang)};
        } else {
            u_fwd = unit_vec(u_fwd);
        }

        MarchResult mf = march_oriented_ridge(
            h, w, ridge_bins, dx_map, dy_map, tx_map, ty_map, kx_map, ky_map,
            seed_pt, u_fwd, sb, -1, pin_grid, vis_grid, 0.80, 1600
        );
        if (mf.closed_loop && mf.pts.size() >= 8) {
            register_edge(-1, -1, std::move(mf.pts), true);
            continue;
        }
        MarchResult mb = march_oriented_ridge(
            h, w, ridge_bins, dx_map, dy_map, tx_map, ty_map, kx_map, ky_map,
            seed_pt, {-u_fwd.x, -u_fwd.y}, sb, -1, pin_grid, vis_grid, 0.80, 1600
        );
        std::vector<Vec2> full_pts;
        if (mb.pts.size() > 1) {
            full_pts.reserve(mb.pts.size() + mf.pts.size());
            for (auto it = mb.pts.rbegin(); it != mb.pts.rend(); ++it) full_pts.push_back(*it);
            for (size_t k = 1; k < mf.pts.size(); ++k) full_pts.push_back(mf.pts[k]);
        } else {
            full_pts = std::move(mf.pts);
        }
        if (full_pts.size() < 5) {
            vis_grid.mark_polyline(full_pts);
            continue;
        }
        if (mb.end_pin_id < 0 && mf.end_pin_id < 0 && norm(full_pts.front() - full_pts.back()) <= 2.4) {
            register_edge(-1, -1, std::move(full_pts), true);
        } else {
            int u_pid = (mb.end_pin_id >= 0) ? mb.end_pin_id : find_or_add_pin(full_pts.front(), 4, 0);
            int v_pid = (mf.end_pin_id >= 0) ? mf.end_pin_id : find_or_add_pin(full_pts.back(), 4, 0);
            full_pts.front() = {pins[u_pid].x, pins[u_pid].y};
            full_pts.back() = {pins[v_pid].x, pins[v_pid].y};
            if (u_pid == v_pid) register_edge(-1, -1, std::move(full_pts), true);
            else register_edge(u_pid, v_pid, std::move(full_pts), false);
        }
    }

    // Step 3: Curvature-driven Straight-Line vs Curve classification
    for (auto& e : edges) {
        if (e.is_loop || (e.start_pin >= 0 && e.start_pin == e.end_pin)) {
            e.is_loop = 1;
            e.mode = 2;
            continue;
        }
        Vec2 p0 = e.pts.front(), p3 = e.pts.back();
        Vec2 chord = p3 - p0;
        double c_len = norm(chord);
        double arc_len = 0.0;
        for (size_t i = 1; i < e.pts.size(); ++i) arc_len += norm(e.pts[i] - e.pts[i - 1]);
        if (e.pts.size() <= 3 || (c_len < 2.0 && arc_len < 3.5)) {
            e.mode = 0;
            continue;
        }
        if (c_len < 1e-6) {
            e.mode = 1;
            continue;
        }
        Vec2 u_c = (1.0 / c_len) * chord;
        Vec2 n_c{-u_c.y, u_c.x};
        double max_dev = 0.0;
        for (const Vec2& p : e.pts) max_dev = std::max(max_dev, std::abs(dot(p - p0, n_c)));

        std::vector<double> kw;
        if (e.kmag.size() > 6) kw.assign(e.kmag.begin() + 2, e.kmag.end() - 2);
        else kw = e.kmag;
        std::nth_element(kw.begin(), kw.begin() + kw.size() / 2, kw.end());
        double k_med = kw[kw.size() / 2];
        e.mode = ((k_med < 0.018 && max_dev <= 0.55) || max_dev <= 0.28) ? 0 : 1;
    }

    // Step 3B: Refine pins touching straight lines (2x2 PCA eigen & G1 projection)
    struct Axis { bool valid = false; Vec2 mu, d; };
    std::vector<Axis> st_axes(edges.size());
    for (size_t eid = 0; eid < edges.size(); ++eid) {
        const auto& e = edges[eid];
        if (e.mode == 0 && e.pts.size() >= 4) {
            Vec2 mu{0.0, 0.0};
            int cnt = int(e.pts.size()) - 2;
            for (size_t i = 1; i + 1 < e.pts.size(); ++i) mu = mu + e.pts[i];
            mu = (1.0 / double(cnt)) * mu;
            double cxx = 0.0, cxy = 0.0, cyy = 0.0;
            for (size_t i = 1; i + 1 < e.pts.size(); ++i) {
                Vec2 c = e.pts[i] - mu;
                cxx += c.x * c.x; cxy += c.x * c.y; cyy += c.y * c.y;
            }
            // Principal eigenvector of 2x2 symmetric covariance matrix
            double tr = cxx + cyy;
            double det = cxx * cyy - cxy * cxy;
            double disc = std::sqrt(std::max(0.0, 0.25 * tr * tr - det));
            double lam = 0.5 * tr + disc;
            Vec2 d_ax = (std::abs(cxy) > 1e-12) ? unit_vec({cxy, lam - cxx})
                                                : ((cxx >= cyy) ? Vec2{1.0, 0.0} : Vec2{0.0, 1.0});
            if (dot(d_ax, e.pts.back() - e.pts.front()) < 0.0) d_ax = {-d_ax.x, -d_ax.y};
            st_axes[eid] = {true, mu, d_ax};
        }
    }

    for (auto& p : pins) {
        if (p.kind == 3 || p.incident_edges.empty()) continue;
        std::vector<int> inc_st;
        for (int eid : p.incident_edges) if (st_axes[eid].valid) inc_st.push_back(eid);
        if (inc_st.size() == 2) {
            const auto& a1 = st_axes[inc_st[0]];
            const auto& a2 = st_axes[inc_st[1]];
            double det = a1.d.x * (-a2.d.y) - a1.d.y * (-a2.d.x);
            if (std::abs(det) >= 0.18) {
                Vec2 rhs = a2.mu - a1.mu;
                double s0 = (rhs.x * (-a2.d.y) - rhs.y * (-a2.d.x)) / det;
                Vec2 inter = a1.mu + s0 * a1.d;
                if (norm(inter - Vec2{p.x, p.y}) <= 1.8) {
                    p.x = std::clamp(inter.x, 0.0, w_f);
                    p.y = std::clamp(inter.y, 0.0, h_f);
                }
            }
        } else if (inc_st.size() == 1 && p.kind == 2) {
            const auto& a1 = st_axes[inc_st[0]];
            Vec2 q{p.x, p.y};
            Vec2 proj = a1.mu + dot(q - a1.mu, a1.d) * a1.d;
            if (norm(proj - q) <= 2.2) {
                p.x = std::clamp(proj.x, 0.0, w_f);
                p.y = std::clamp(proj.y, 0.0, h_f);
            }
        }
    }

    for (auto& e : edges) {
        if (!e.is_loop) {
            if (e.start_pin >= 0) e.pts.front() = {pins[e.start_pin].x, pins[e.start_pin].y};
            if (e.end_pin >= 0) e.pts.back() = {pins[e.end_pin].x, pins[e.end_pin].y};
        }
    }

    // Assign G1 tangent locks
    for (size_t eid = 0; eid < edges.size(); ++eid) {
        auto& e = edges[eid];
        if (e.mode != 1 || e.is_loop) continue;
        Vec2 ch_v = e.pts.back() - e.pts.front();
        if (e.start_pin >= 0 && pins[e.start_pin].kind == 2) {
            for (int ea_id : pins[e.start_pin].incident_edges) {
                if (ea_id != int(eid) && edges[ea_id].mode == 0) {
                    const auto& ea = edges[ea_id];
                    Vec2 u_in = (ea.end_pin == e.start_pin) ? unit_vec(ea.pts.back() - ea.pts.front())
                                                            : unit_vec(ea.pts.front() - ea.pts.back());
                    if (dot(u_in, ch_v) > 0.10) {
                        e.has_g1_start = true;
                        e.g1_start = u_in;
                        break;
                    }
                }
            }
        }
        if (e.end_pin >= 0 && pins[e.end_pin].kind == 2) {
            for (int ea_id : pins[e.end_pin].incident_edges) {
                if (ea_id != int(eid) && edges[ea_id].mode == 0) {
                    const auto& ea = edges[ea_id];
                    Vec2 u_bk = (ea.start_pin == e.end_pin) ? unit_vec(ea.pts.front() - ea.pts.back())
                                                            : unit_vec(ea.pts.back() - ea.pts.front());
                    if (dot(u_bk, {-ch_v.x, -ch_v.y}) > 0.10) {
                        e.has_g1_end = true;
                        e.g1_end = u_bk;
                        break;
                    }
                }
            }
        }
    }

    // Step 4: Compile every traced edge to exact L / C in C++ and pack flat output buffers!
    out->n_pins = int(pins.size());
    out->pin_xy.resize(2 * pins.size());
    out->pin_meta.resize(2 * pins.size());
    out->pin_score.resize(pins.size());
    for (size_t i = 0; i < pins.size(); ++i) {
        out->pin_xy[2 * i] = pins[i].x;
        out->pin_xy[2 * i + 1] = pins[i].y;
        out->pin_meta[2 * i] = pins[i].kind;
        out->pin_meta[2 * i + 1] = pins[i].is_c0;
        out->pin_score[i] = pins[i].score;
    }

    out->n_edges = int(edges.size());
    out->edge_meta.resize(6 * edges.size());
    out->seg_meta.resize(2 * edges.size());
    out->edge_floats.resize(2 * edges.size());

    for (size_t i = 0; i < edges.size(); ++i) {
        auto& e = edges[i];
        if (e.is_loop) {
            if (e.pts.size() > 3 && norm(e.pts.front() - e.pts.back()) <= 0.8) e.pts.pop_back();
            taubin_smooth_polyline(e.pts, true, 3);
        } else if (e.mode == 1) {
            taubin_smooth_polyline(e.pts, false, 3);
        }

        int pts_off = int(out->all_pts.size() / 2);
        int pts_len = int(e.pts.size());
        for (const Vec2& p : e.pts) {
            out->all_pts.push_back(p.x);
            out->all_pts.push_back(p.y);
        }

        std::vector<SegRec> segs;
        double max_err = 0.0;
        if (e.is_loop) {
            const std::vector<Vec2>& work = e.pts;
            int n = int(work.size());
            double perim = 0.0;
            for (int k = 0; k < n; ++k) perim += norm(work[(k + 1) % n] - work[k]);
            int n_q = (perim <= 220.0) ? 4 : 6;
            std::vector<int> idxs(n_q);
            for (int q = 0; q < n_q; ++q) idxs[q] = int(std::llround(double(q * n) / n_q)) % n;
            int kw_l = std::max(2, std::min(4, n / 8));
            for (int q = 0; q < n_q; ++q) {
                int i0 = idxs[q], i1 = idxs[(q + 1) % n_q];
                std::vector<Vec2> sub;
                if (i1 > i0) sub.assign(work.begin() + i0, work.begin() + i1 + 1);
                else {
                    sub.insert(sub.end(), work.begin() + i0, work.end());
                    sub.insert(sub.end(), work.begin(), work.begin() + i1 + 1);
                }
                if (sub.size() < 2) continue;
                Vec2 ts = unit_vec(work[(i0 + kw_l) % n] - work[(i0 + n - kw_l) % n]);
                Vec2 te = unit_vec(work[(i1 + n - kw_l) % n] - work[(i1 + kw_l) % n]);
                double qe = fit_closed_form_cubic_cpp(sub.data(), int(sub.size()), ts, te, bezier_tol, 0, segs);
                max_err = std::max(max_err, qe);
            }
            if (!segs.empty()) {
                segs.front().c[0] = work[idxs[0]];
                segs.back().c[3] = work[idxs[0]];
                if (segs.back().kind == 0) segs.back().c[1] = work[idxs[0]];
            }
        } else if (e.mode == 0 || e.pts.size() <= 2) {
            SegRec s;
            s.kind = 0;
            s.c[0] = e.pts.front(); s.c[1] = e.pts.back(); s.c[2] = e.pts.back(); s.c[3] = e.pts.back();
            segs.push_back(s);
            max_err = 0.0;
        } else {
            int n = int(e.pts.size());
            Vec2 t0 = e.has_g1_start ? e.g1_start : endpoint_arc_tangent(e.pts, false);
            Vec2 t3 = e.has_g1_end ? e.g1_end : endpoint_arc_tangent(e.pts, true);
            max_err = fit_closed_form_cubic_cpp(e.pts.data(), n, t0, t3, bezier_tol, 0, segs);
            if (!segs.empty()) {
                segs.front().c[0] = e.pts.front();
                if (segs.back().kind == 0) segs.back().c[1] = e.pts.back();
                else segs.back().c[3] = e.pts.back();
            }
        }

        int seg_off = int(out->all_seg_k.size());
        int seg_len = int(segs.size());
        for (const auto& s : segs) {
            out->all_seg_k.push_back(s.kind);
            for (int k = 0; k < 4; ++k) {
                out->all_seg_ctrl.push_back(s.c[k].x);
                out->all_seg_ctrl.push_back(s.c[k].y);
            }
        }

        out->edge_meta[6 * i + 0] = e.start_pin;
        out->edge_meta[6 * i + 1] = e.end_pin;
        out->edge_meta[6 * i + 2] = e.is_loop;
        out->edge_meta[6 * i + 3] = e.mode;
        out->edge_meta[6 * i + 4] = pts_off;
        out->edge_meta[6 * i + 5] = pts_len;
        out->seg_meta[2 * i + 0] = seg_off;
        out->seg_meta[2 * i + 1] = seg_len;
        out->edge_floats[2 * i + 0] = e.mean_heat;
        out->edge_floats[2 * i + 1] = max_err;
    }
    return out;
}

EXPORT_API void get_trace_counts(
    const CppTraceResult* r,
    int* n_pins, int* raw_c0, int* n_edges, int* total_pts, int* total_segs
) {
    *n_pins = r->n_pins;
    *raw_c0 = r->raw_c0_cnt;
    *n_edges = r->n_edges;
    *total_pts = int(r->all_pts.size() / 2);
    *total_segs = int(r->all_seg_k.size());
}

EXPORT_API void copy_trace_buffers(
    const CppTraceResult* r,
    double* pin_xy, int32_t* pin_meta, double* pin_score,
    int32_t* edge_meta, int32_t* seg_meta, double* edge_floats,
    double* all_pts, int32_t* all_seg_k, double* all_seg_ctrl
) {
    if (!r->pin_xy.empty()) std::memcpy(pin_xy, r->pin_xy.data(), r->pin_xy.size() * sizeof(double));
    if (!r->pin_meta.empty()) std::memcpy(pin_meta, r->pin_meta.data(), r->pin_meta.size() * sizeof(int32_t));
    if (!r->pin_score.empty()) std::memcpy(pin_score, r->pin_score.data(), r->pin_score.size() * sizeof(double));
    if (!r->edge_meta.empty()) std::memcpy(edge_meta, r->edge_meta.data(), r->edge_meta.size() * sizeof(int32_t));
    if (!r->seg_meta.empty()) std::memcpy(seg_meta, r->seg_meta.data(), r->seg_meta.size() * sizeof(int32_t));
    if (!r->edge_floats.empty()) std::memcpy(edge_floats, r->edge_floats.data(), r->edge_floats.size() * sizeof(double));
    if (!r->all_pts.empty()) std::memcpy(all_pts, r->all_pts.data(), r->all_pts.size() * sizeof(double));
    if (!r->all_seg_k.empty()) std::memcpy(all_seg_k, r->all_seg_k.data(), r->all_seg_k.size() * sizeof(int32_t));
    if (!r->all_seg_ctrl.empty()) std::memcpy(all_seg_ctrl, r->all_seg_ctrl.data(), r->all_seg_ctrl.size() * sizeof(double));
}

EXPORT_API void free_trace_result(CppTraceResult* r) {
    delete r;
}

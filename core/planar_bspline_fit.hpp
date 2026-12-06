// Penalized C2 Cubic B-Spline, Böhm Knot Insertion, Schneider Cubic & Circle/Ellipse Fit (`core/planar_bspline_fit.hpp`)
#pragma once

#include "field_tracer_common.hpp"

namespace lbvec {

struct PSeg {
    int kind = 1; // 0 = "L" (c[0] -> c[1]), 1 = "C" (c[0..3])
    Vec2 c[4];
};

inline std::vector<double> chord_lengths_pts(const std::vector<Vec2>& pts) {
    size_t n = pts.size();
    std::vector<double> s(n, 0.0);
    for (size_t i = 1; i < n; ++i) {
        s[i] = s[i - 1] + norm(pts[i] - pts[i - 1]);
    }
    return s;
}

// Exact match to `np.interp(st, s_ext, ext_xy)` for monotonically non-decreasing `s_ext`
inline Vec2 interp_xy_at(double st, const std::vector<double>& s_ext, const std::vector<Vec2>& ext) {
    if (ext.empty()) return {0.0, 0.0};
    if (st <= s_ext.front()) return ext.front();
    if (st >= s_ext.back()) return ext.back();
    auto it = std::upper_bound(s_ext.begin(), s_ext.end(), st);
    size_t j = size_t(std::max<ptrdiff_t>(0, (it - s_ext.begin()) - 1));
    if (j + 1 >= ext.size()) return ext.back();
    double ds = s_ext[j + 1] - s_ext[j];
    if (ds <= 1e-18) return ext[j];
    double t = (st - s_ext[j]) / ds;
    return (1.0 - t) * ext[j] + t * ext[j + 1];
}

inline double median_copy(std::vector<double> v) {
    if (v.empty()) return 0.0;
    size_t n = v.size();
    size_t mid = n / 2;
    std::nth_element(v.begin(), v.begin() + mid, v.end());
    double hi = v[mid];
    if (n & 1) return hi;
    double lo = *std::max_element(v.begin(), v.begin() + mid);
    return 0.5 * (lo + hi);
}

inline double percentile_linear(std::vector<double> v, double q_pct) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double pos = std::clamp(q_pct * 0.01, 0.0, 1.0) * double(v.size() - 1);
    size_t lo = size_t(std::floor(pos));
    size_t hi = std::min(lo + 1, v.size() - 1);
    double f = pos - double(lo);
    return v[lo] + f * (v[hi] - v[lo]);
}

// Solve `N x N` linear system `A * X = B` (`K` RHS columns) via Gaussian elimination with partial pivoting
inline bool solve_ge_multi(int n, int k_rhs, std::vector<double>& a, std::vector<double>& b) {
    for (int col = 0; col < n; ++col) {
        int piv = col;
        double best = std::abs(a[size_t(col) * n + col]);
        for (int r = col + 1; r < n; ++r) {
            double v = std::abs(a[size_t(r) * n + col]);
            if (v > best) { best = v; piv = r; }
        }
        if (best <= 1e-15) return false;
        if (piv != col) {
            for (int c = col; c < n; ++c) std::swap(a[size_t(col) * n + c], a[size_t(piv) * n + c]);
            for (int c = 0; c < k_rhs; ++c) std::swap(b[size_t(col) * k_rhs + c], b[size_t(piv) * k_rhs + c]);
        }
        double inv_d = 1.0 / a[size_t(col) * n + col];
        for (int r = col + 1; r < n; ++r) {
            double fac = a[size_t(r) * n + col] * inv_d;
            if (fac == 0.0) continue;
            for (int c = col + 1; c < n; ++c) a[size_t(r) * n + c] -= fac * a[size_t(col) * n + c];
            for (int c = 0; c < k_rhs; ++c) b[size_t(r) * k_rhs + c] -= fac * b[size_t(col) * k_rhs + c];
        }
    }
    for (int r = n - 1; r >= 0; --r) {
        double inv_d = 1.0 / a[size_t(r) * n + r];
        for (int c = 0; c < k_rhs; ++c) {
            double s = b[size_t(r) * k_rhs + c];
            for (int j = r + 1; j < n; ++j) s -= a[size_t(r) * n + j] * b[size_t(j) * k_rhs + c];
            b[size_t(r) * k_rhs + c] = s * inv_d;
        }
    }
    return true;
}

inline bool is_collinear_seg(const Vec2* pts, int n, double line_tol = 0.16) {
    if (n <= 2) return true;
    Vec2 chord = pts[n - 1] - pts[0];
    double len = norm(chord);
    if (len < 1e-6) {
        double mx = 0.0;
        for (int i = 0; i < n; ++i) mx = std::max(mx, norm(pts[i] - pts[0]));
        return mx <= line_tol;
    }
    Vec2 u_c = (1.0 / len) * chord;
    Vec2 n_c{-u_c.y, u_c.x};
    double mx_perp = 0.0;
    double prev_proj = 0.0;
    for (int i = 0; i < n; ++i) {
        Vec2 rel = pts[i] - pts[0];
        mx_perp = std::max(mx_perp, std::abs(dot(rel, n_c)));
        double pr = dot(rel, u_c);
        if (i > 0 && (pr - prev_proj) < -line_tol) return false;
        prev_proj = pr;
    }
    return mx_perp <= line_tol;
}

inline Vec2 eval_cubic_1(const Vec2 c[4], double u) {
    double mt = 1.0 - u;
    return (mt * mt * mt) * c[0] + (3.0 * mt * mt * u) * c[1] +
           (3.0 * mt * u * u) * c[2] + (u * u * u) * c[3];
}

inline Vec2 eval_cubic_d1_1(const Vec2 c[4], double u) {
    double mt = 1.0 - u;
    return (3.0 * mt * mt) * (c[1] - c[0]) + (6.0 * mt * u) * (c[2] - c[1]) +
           (3.0 * u * u) * (c[3] - c[2]);
}

inline Vec2 eval_cubic_d2_1(const Vec2 c[4], double u) {
    double mt = 1.0 - u;
    return (6.0 * mt) * (c[2] - 2.0 * c[1] + c[0]) + (6.0 * u) * (c[3] - 2.0 * c[2] + c[1]);
}

// Exact match to `core/bezier.py:fit_cubic` (Schneider Newton-reparameterized cubic fit)
inline void fit_cubic_schneider(
    const Vec2* pts, int n, Vec2 t1, Vec2 t2, double tol, int depth,
    std::vector<PSeg>& out
) {
    if (n <= 2 || depth > 12) {
        double step = norm(pts[n - 1] - pts[0]) / 3.0;
        PSeg s; s.kind = 1;
        s.c[0] = pts[0]; s.c[1] = pts[0] + step * t1; s.c[2] = pts[n - 1] + step * t2; s.c[3] = pts[n - 1];
        out.push_back(s);
        return;
    }
    std::vector<double> u(n, 0.0);
    for (int i = 1; i < n; ++i) u[i] = u[i - 1] + norm(pts[i] - pts[i - 1]);
    double tot = u.back();
    if (tot > 0.0) { for (double& v : u) v /= tot; }
    else { for (int i = 0; i < n; ++i) u[i] = double(i) / double(n - 1); }

    auto fit_one = [&](Vec2 c_out[4]) {
        double c00 = 0.0, c01 = 0.0, c11 = 0.0, x0 = 0.0, x1 = 0.0;
        for (int i = 0; i < n; ++i) {
            double ui = u[i], mt = 1.0 - ui;
            Vec2 a1 = (3.0 * mt * mt * ui) * t1;
            Vec2 a2 = (3.0 * mt * ui * ui) * t2;
            c00 += dot(a1, a1); c01 += dot(a1, a2); c11 += dot(a2, a2);
            double b0 = mt * mt * mt + 3.0 * mt * mt * ui;
            double b1 = 3.0 * mt * ui * ui + ui * ui * ui;
            Vec2 rhs = pts[i] - (b0 * pts[0] + b1 * pts[n - 1]);
            x0 += dot(a1, rhs); x1 += dot(a2, rhs);
        }
        double det = c00 * c11 - c01 * c01;
        double chord = norm(pts[n - 1] - pts[0]);
        double al1 = chord / 3.0, al2 = chord / 3.0;
        if (std::abs(det) > 1e-12) {
            al1 = (x0 * c11 - x1 * c01) / det;
            al2 = (c00 * x1 - c01 * x0) / det;
        }
        if (al1 < 1e-6 * chord || al2 < 1e-6 * chord || al1 > 3.0 * chord || al2 > 3.0 * chord) {
            al1 = al2 = chord / 3.0;
        }
        c_out[0] = pts[0]; c_out[1] = pts[0] + al1 * t1;
        c_out[2] = pts[n - 1] + al2 * t2; c_out[3] = pts[n - 1];
    };

    auto max_err_fn = [&](const Vec2 ctrl[4], int& split_idx) -> double {
        double mx = -1.0;
        split_idx = 0;
        for (int i = 0; i < n; ++i) {
            double d = norm(eval_cubic_1(ctrl, u[i]) - pts[i]);
            if (d > mx) { mx = d; split_idx = i; }
        }
        return mx;
    };

    Vec2 ctrl[4];
    fit_one(ctrl);
    int split = 1;
    double err = max_err_fn(ctrl, split);
    if (err <= tol) {
        PSeg s; s.kind = 1; for (int k = 0; k < 4; ++k) s.c[k] = ctrl[k];
        out.push_back(s);
        return;
    }
    if (err <= tol * 4.5) {
        for (int it = 0; it < 5; ++it) {
            for (int i = 0; i < n; ++i) {
                Vec2 q = eval_cubic_1(ctrl, u[i]) - pts[i];
                Vec2 d1 = eval_cubic_d1_1(ctrl, u[i]);
                Vec2 d2 = eval_cubic_d2_1(ctrl, u[i]);
                double den = dot(d1, d1) + dot(q, d2);
                if (std::abs(den) > 1e-12) u[i] = std::clamp(u[i] - dot(q, d1) / den, 0.0, 1.0);
            }
            fit_one(ctrl);
            err = max_err_fn(ctrl, split);
            if (err <= tol) {
                PSeg s; s.kind = 1; for (int k = 0; k < 4; ++k) s.c[k] = ctrl[k];
                out.push_back(s);
                return;
            }
        }
    }
    split = std::clamp(split, 1, n - 2);
    int lo = std::max(0, split - 2), hi = std::min(n - 1, split + 2);
    Vec2 tc = unit_vec(pts[lo] - pts[hi]);
    fit_cubic_schneider(pts, split + 1, t1, tc, tol, depth + 1, out);
    fit_cubic_schneider(pts + split, n - split, {-tc.x, -tc.y}, t2, tol, depth + 1, out);
}

// Exact Cox-de Boor clamped cubic basis matrix `(m, n_basis)` where `n_basis = knots.size() - 4`
inline std::vector<double> bspline_cubic_basis_mat(const std::vector<double>& u, const std::vector<double>& knots) {
    int m = int(u.size());
    int k_len = int(knots.size());
    int n_basis = k_len - 4;
    std::vector<double> b(size_t(m) * (k_len - 1), 0.0);
    for (int i = 0; i < k_len - 1; ++i) {
        if (knots[i + 1] > knots[i]) {
            for (int r = 0; r < m; ++r) {
                if (u[r] >= knots[i] && u[r] < knots[i + 1]) b[size_t(r) * (k_len - 1) + i] = 1.0;
            }
        }
    }
    double k_end = knots.back();
    for (int r = 0; r < m; ++r) {
        if (u[r] >= k_end) b[size_t(r) * (k_len - 1) + (n_basis - 1)] = 1.0;
    }

    int cur_cols = k_len - 1;
    for (int deg = 1; deg <= 3; ++deg) {
        int next_cols = k_len - 1 - deg;
        std::vector<double> b_next(size_t(m) * next_cols, 0.0);
        for (int i = 0; i < next_cols; ++i) {
            double d1 = knots[i + deg] - knots[i];
            if (d1 > 1e-12) {
                double inv1 = 1.0 / d1;
                for (int r = 0; r < m; ++r) {
                    b_next[size_t(r) * next_cols + i] += ((u[r] - knots[i]) * inv1) * b[size_t(r) * cur_cols + i];
                }
            }
            double d2 = knots[i + deg + 1] - knots[i + 1];
            if (d2 > 1e-12) {
                double inv2 = 1.0 / d2;
                for (int r = 0; r < m; ++r) {
                    b_next[size_t(r) * next_cols + i] += ((knots[i + deg + 1] - u[r]) * inv2) * b[size_t(r) * cur_cols + (i + 1)];
                }
            }
        }
        b.swap(b_next);
        cur_cols = next_cols;
    }
    // `cur_cols == n_basis` when `deg == 3`
    return b;
}

inline void bohm_insert_knot_cubic(std::vector<double>& knots, std::vector<Vec2>& ctrl, double u_val) {
    constexpr int p = 3;
    int k = int(std::upper_bound(knots.begin(), knots.end(), u_val) - knots.begin()) - 1;
    int s = 0;
    for (double kv : knots) {
        if (std::abs(kv - u_val) <= 1e-12) s++;
    }
    std::vector<Vec2> q_pts;
    for (int i = k - p + 1; i < k - s + 1; ++i) {
        double alpha = (u_val - knots[i]) / std::max(knots[i + p] - knots[i], 1e-15);
        q_pts.push_back((1.0 - alpha) * ctrl[i - 1] + alpha * ctrl[i]);
    }
    std::vector<Vec2> new_ctrl;
    new_ctrl.reserve(ctrl.size() + 1);
    new_ctrl.insert(new_ctrl.end(), ctrl.begin(), ctrl.begin() + (k - p + 1));
    new_ctrl.insert(new_ctrl.end(), q_pts.begin(), q_pts.end());
    new_ctrl.insert(new_ctrl.end(), ctrl.begin() + (k - s), ctrl.end());
    ctrl.swap(new_ctrl);
    knots.insert(knots.begin() + k + 1, u_val);
}

inline bool fit_clamped_bspline_cubics(
    const Vec2* pts, int m, double tol,
    const Vec2* t1_ov, const Vec2* t2_ov,
    double min_span_px, double reg_lam,
    std::vector<PSeg>& out_segs
) {
    if (m < 7) return false;
    std::vector<double> s(m, 0.0);
    for (int i = 1; i < m; ++i) s[i] = s[i - 1] + norm(pts[i] - pts[i - 1]);
    double arc = s.back();
    if (arc < 5.5) return false;

    std::vector<double> u(m, 0.0);
    for (int i = 0; i < m; ++i) u[i] = s[i] / arc;
    for (int i = 1; i < m; ++i) {
        if (u[i] <= u[i - 1]) u[i] = std::min(1.0, u[i - 1] + 1e-7);
    }
    u[0] = 0.0; u[m - 1] = 1.0;

    int max_spans = std::max(1, std::min(180, int(arc / min_span_px)));
    int k_init = std::max(1, std::min(max_spans, int(std::ceil(arc / 22.0))));
    if ((t1_ov || t2_ov) && std::abs(pts[0].x - pts[m - 1].x) <= 1e-2 && std::abs(pts[0].y - pts[m - 1].y) <= 1e-2) {
        k_init = std::max(4, std::min(max_spans, k_init));
    }

    std::vector<double> int_knots;
    if (k_init > 1) {
        for (int j = 1; j < k_init; ++j) int_knots.push_back(double(j) / double(k_init));
    }
    double min_du = min_span_px / arc;
    Vec2 p0 = pts[0], p_end = pts[m - 1];

    std::vector<double> best_knots, best_int_knots;
    std::vector<Vec2> best_ctrl;
    double best_max_err = 1e9;

    for (int iter = 0; iter < 6; ++iter) {
        std::vector<double> knots = {0.0, 0.0, 0.0, 0.0};
        knots.insert(knots.end(), int_knots.begin(), int_knots.end());
        knots.insert(knots.end(), {1.0, 1.0, 1.0, 1.0});
        int n_c = int(knots.size()) - 4;
        if (n_c > m + 2) break;

        std::vector<double> b_mat = bspline_cubic_basis_mat(u, knots);
        int n_d2 = n_c - 2;
        std::vector<double> d2(size_t(n_d2) * n_c, 0.0);
        for (int j = 0; j < n_d2; ++j) {
            d2[size_t(j) * n_c + j] = 1.0;
            d2[size_t(j) * n_c + j + 1] = -2.0;
            d2[size_t(j) * n_c + j + 2] = 1.0;
        }
        double w_reg = reg_lam * std::min(2.5, std::max(0.15, double(m) / double(std::max(n_c * 4, 8))));

        std::vector<Vec2> ctrl(n_c);
        if (!t1_ov && !t2_ov) {
            int n_in = n_c - 2;
            std::vector<double> ata(size_t(n_in) * n_in, 0.0);
            std::vector<double> atb(size_t(n_in) * 2, 0.0);
            for (int r = 0; r < m; ++r) {
                const double* br = b_mat.data() + size_t(r) * n_c;
                Vec2 rf = pts[r] - (br[0] * p0 + br[n_c - 1] * p_end);
                for (int i = 0; i < n_in; ++i) {
                    double bi = br[i + 1];
                    if (bi == 0.0) continue;
                    atb[2 * i + 0] += bi * rf.x;
                    atb[2 * i + 1] += bi * rf.y;
                    for (int j = 0; j < n_in; ++j) ata[size_t(i) * n_in + j] += bi * br[j + 1];
                }
            }
            for (int r = 0; r < n_d2; ++r) {
                const double* dr = d2.data() + size_t(r) * n_c;
                Vec2 rr = (-w_reg) * (dr[0] * p0 + dr[n_c - 1] * p_end);
                for (int i = 0; i < n_in; ++i) {
                    double di = dr[i + 1];
                    if (di == 0.0) continue;
                    atb[2 * i + 0] += di * rr.x;
                    atb[2 * i + 1] += di * rr.y;
                    for (int j = 0; j < n_in; ++j) ata[size_t(i) * n_in + j] += w_reg * di * dr[j + 1];
                }
            }
            for (int i = 0; i < n_in; ++i) ata[size_t(i) * n_in + i] += 1e-7;
            if (!solve_ge_multi(n_in, 2, ata, atb)) break;
            ctrl[0] = p0;
            for (int i = 0; i < n_in; ++i) ctrl[i + 1] = {atb[2 * i + 0], atb[2 * i + 1]};
            ctrl[n_c - 1] = p_end;
        } else {
            Vec2 t1_u = t1_ov ? unit_vec(*t1_ov) : unit_vec(pts[std::min(3, m - 1)] - p0);
            Vec2 t2_u = t2_ov ? unit_vec(*t2_ov) : unit_vec(pts[std::max(0, m - 4)] - p_end);
            int n_mid = std::max(0, n_c - 4);
            int n_var = 2 + 2 * n_mid;
            double sqrt_reg = std::sqrt(w_reg);
            int n_rows = 2 * m + 2 * n_d2;
            std::vector<double> a_sys(size_t(n_rows) * n_var, 0.0);
            std::vector<double> y_sys(n_rows, 0.0);

            for (int r = 0; r < m; ++r) {
                const double* br = b_mat.data() + size_t(r) * n_c;
                Vec2 base_xy = (br[0] + br[1]) * p0 + (br[n_c - 2] + br[n_c - 1]) * p_end;
                y_sys[r] = pts[r].x - base_xy.x;
                y_sys[m + r] = pts[r].y - base_xy.y;
                a_sys[size_t(r) * n_var + 0] = br[1] * t1_u.x;
                a_sys[size_t(m + r) * n_var + 0] = br[1] * t1_u.y;
                a_sys[size_t(r) * n_var + 1] = br[n_c - 2] * t2_u.x;
                a_sys[size_t(m + r) * n_var + 1] = br[n_c - 2] * t2_u.y;
                for (int j = 0; j < n_mid; ++j) {
                    a_sys[size_t(r) * n_var + (2 + j)] = br[2 + j];
                    a_sys[size_t(m + r) * n_var + (2 + n_mid + j)] = br[2 + j];
                }
            }
            int r0 = 2 * m, r1 = r0 + n_d2;
            for (int r = 0; r < n_d2; ++r) {
                const double* dr = d2.data() + size_t(r) * n_c;
                Vec2 reg_b = (dr[0] + dr[1]) * p0 + (dr[n_c - 2] + dr[n_c - 1]) * p_end;
                y_sys[r0 + r] = -sqrt_reg * reg_b.x;
                y_sys[r1 + r] = -sqrt_reg * reg_b.y;
                a_sys[size_t(r0 + r) * n_var + 0] = sqrt_reg * dr[1] * t1_u.x;
                a_sys[size_t(r1 + r) * n_var + 0] = sqrt_reg * dr[1] * t1_u.y;
                a_sys[size_t(r0 + r) * n_var + 1] = sqrt_reg * dr[n_c - 2] * t2_u.x;
                a_sys[size_t(r1 + r) * n_var + 1] = sqrt_reg * dr[n_c - 2] * t2_u.y;
                for (int j = 0; j < n_mid; ++j) {
                    a_sys[size_t(r0 + r) * n_var + (2 + j)] = sqrt_reg * dr[2 + j];
                    a_sys[size_t(r1 + r) * n_var + (2 + n_mid + j)] = sqrt_reg * dr[2 + j];
                }
            }

            std::vector<double> ata(size_t(n_var) * n_var, 0.0);
            std::vector<double> aty(n_var, 0.0);
            for (int r = 0; r < n_rows; ++r) {
                const double* ar = a_sys.data() + size_t(r) * n_var;
                double yr = y_sys[r];
                for (int i = 0; i < n_var; ++i) {
                    if (ar[i] == 0.0) continue;
                    aty[i] += ar[i] * yr;
                    for (int j = 0; j < n_var; ++j) ata[size_t(i) * n_var + j] += ar[i] * ar[j];
                }
            }
            for (int i = 0; i < n_var; ++i) ata[size_t(i) * n_var + i] += 1e-7;
            if (!solve_ge_multi(n_var, 1, ata, aty)) break;

            double min_a1 = 0.08 * (knots[4] - knots[0]) * arc;
            double min_a2 = 0.08 * (knots[knots.size() - 1] - knots[knots.size() - 5]) * arc;
            double a1 = std::max(aty[0], min_a1);
            double a2 = std::max(aty[1], min_a2);
            Vec2 c1 = p0 + a1 * t1_u;
            Vec2 cm2 = p_end + a2 * t2_u;
            ctrl[0] = p0; ctrl[1] = c1; ctrl[n_c - 2] = cm2; ctrl[n_c - 1] = p_end;

            if (n_mid > 0) {
                if (aty[0] < min_a1 || aty[1] < min_a2) {
                    std::vector<double> m_ata(size_t(n_mid) * n_mid, 0.0);
                    std::vector<double> m_atb(size_t(n_mid) * 2, 0.0);
                    for (int r = 0; r < m; ++r) {
                        const double* br = b_mat.data() + size_t(r) * n_c;
                        Vec2 rfm = pts[r] - (br[0] * p0 + br[1] * c1 + br[n_c - 2] * cm2 + br[n_c - 1] * p_end);
                        for (int i = 0; i < n_mid; ++i) {
                            double bi = br[2 + i];
                            if (bi == 0.0) continue;
                            m_atb[2 * i + 0] += bi * rfm.x;
                            m_atb[2 * i + 1] += bi * rfm.y;
                            for (int j = 0; j < n_mid; ++j) m_ata[size_t(i) * n_mid + j] += bi * br[2 + j];
                        }
                    }
                    for (int r = 0; r < n_d2; ++r) {
                        const double* dr = d2.data() + size_t(r) * n_c;
                        Vec2 rrm = (-w_reg) * (dr[0] * p0 + dr[1] * c1 + dr[n_c - 2] * cm2 + dr[n_c - 1] * p_end);
                        for (int i = 0; i < n_mid; ++i) {
                            double di = dr[2 + i];
                            if (di == 0.0) continue;
                            m_atb[2 * i + 0] += di * rrm.x;
                            m_atb[2 * i + 1] += di * rrm.y;
                            for (int j = 0; j < n_mid; ++j) m_ata[size_t(i) * n_mid + j] += w_reg * di * dr[2 + j];
                        }
                    }
                    for (int i = 0; i < n_mid; ++i) m_ata[size_t(i) * n_mid + i] += 1e-7;
                    if (!solve_ge_multi(n_mid, 2, m_ata, m_atb)) break;
                    for (int i = 0; i < n_mid; ++i) ctrl[2 + i] = {m_atb[2 * i + 0], m_atb[2 * i + 1]};
                } else {
                    for (int i = 0; i < n_mid; ++i) ctrl[2 + i] = {aty[2 + i], aty[2 + n_mid + i]};
                }
            }
        }

        std::vector<double> err(m, 0.0);
        double cur_max_err = 0.0;
        for (int r = 0; r < m; ++r) {
            const double* br = b_mat.data() + size_t(r) * n_c;
            Vec2 ev{0.0, 0.0};
            for (int j = 0; j < n_c; ++j) {
                if (br[j] != 0.0) ev = ev + br[j] * ctrl[j];
            }
            err[r] = norm(ev - pts[r]);
            if (err[r] > cur_max_err) cur_max_err = err[r];
        }
        if (cur_max_err < best_max_err) {
            best_max_err = cur_max_err;
            best_knots = knots;
            best_ctrl = ctrl;
            best_int_knots = int_knots;
        }
        if (cur_max_err <= tol || int(int_knots.size()) + 1 >= max_spans) break;

        std::vector<double> breaks = {0.0};
        breaks.insert(breaks.end(), int_knots.begin(), int_knots.end());
        breaks.push_back(1.0);
        std::vector<double> new_mids;
        for (size_t si = 0; si + 1 < breaks.size(); ++si) {
            if (breaks[si + 1] - breaks[si] < 2.0 * min_du) continue;
            double sp_mx = -1.0;
            for (int r = 0; r < m; ++r) {
                if (u[r] >= breaks[si] && u[r] <= breaks[si + 1]) sp_mx = std::max(sp_mx, err[r]);
            }
            if (sp_mx > tol) new_mids.push_back(0.5 * (breaks[si] + breaks[si + 1]));
        }
        if (new_mids.empty()) break;
        if (int(int_knots.size() + new_mids.size()) + 1 > max_spans) {
            int rem = max_spans - (int(int_knots.size()) + 1);
            if (rem <= 0) break;
            new_mids.resize(rem);
        }
        int_knots.insert(int_knots.end(), new_mids.begin(), new_mids.end());
        std::sort(int_knots.begin(), int_knots.end());
    }

    if (best_knots.empty() || best_ctrl.empty() || best_max_err > std::max(tol * 1.25, 0.42)) return false;

    std::vector<double> k_work = best_knots;
    std::vector<Vec2> c_work = best_ctrl;
    for (double u_int : best_int_knots) {
        bohm_insert_knot_cubic(k_work, c_work, u_int);
        bohm_insert_knot_cubic(k_work, c_work, u_int);
    }
    int n_segs = int(best_int_knots.size()) + 1;
    out_segs.clear();
    out_segs.reserve(n_segs);
    for (int j = 0; j < n_segs; ++j) {
        PSeg seg; seg.kind = 1;
        for (int k = 0; k < 4; ++k) seg.c[k] = c_work[3 * j + k];
        out_segs.push_back(seg);
    }
    out_segs.front().c[0] = p0;
    out_segs.back().c[3] = p_end;
    return true;
}

inline void fit_g1_smooth_span_cpp(
    const Vec2* pts, int n, double tol, double line_tol,
    const Vec2* t1_ov, const Vec2* t2_ov, double min_bspline_span_px,
    std::vector<PSeg>& out_segs
) {
    out_segs.clear();
    if (n < 2) return;
    if (!t1_ov && !t2_ov && line_tol >= 0.0 && is_collinear_seg(pts, n, line_tol)) {
        PSeg s; s.kind = 0;
        s.c[0] = pts[0]; s.c[1] = pts[n - 1]; s.c[2] = pts[n - 1]; s.c[3] = pts[n - 1];
        out_segs.push_back(s);
        return;
    }
    if (fit_clamped_bspline_cubics(pts, n, tol, t1_ov, t2_ov, min_bspline_span_px, 0.045, out_segs)) {
        return;
    }
    auto smooth_end_tan = [](const std::vector<Vec2>& seq) -> Vec2 {
        if (seq.size() <= 2) return unit_vec(seq.back() - seq.front());
        auto s = chord_lengths_pts(seq);
        double look = std::min(3.6, 0.45 * s.back());
        int i1 = int(std::lower_bound(s.begin(), s.end(), look) - s.begin());
        i1 = std::clamp(i1, 1, int(seq.size()) - 1);
        int i0 = std::max(1, i1 / 2);
        return unit_vec(0.60 * unit_vec(seq[i1] - seq[0]) + 0.40 * unit_vec(seq[i0] - seq[0]));
    };
    std::vector<Vec2> fwd(pts, pts + n);
    std::vector<Vec2> rev(fwd.rbegin(), fwd.rend());
    Vec2 t1 = t1_ov ? *t1_ov : smooth_end_tan(fwd);
    Vec2 t2 = t2_ov ? *t2_ov : smooth_end_tan(rev);
    fit_cubic_schneider(pts, n, t1, t2, tol, 0, out_segs);
}

// Exact 3-column Householder QR Kasa circle fit + PCA ellipse fit (`core/bezier.py:fit_closed_circle_or_ellipse`)
inline bool fit_circle_kasa_qr(const std::vector<Vec2>& pts, double& cx, double& cy, double& r_out) {
    int m = int(pts.size());
    if (m < 5) return false;
    std::vector<double> a(size_t(m) * 3);
    std::vector<double> b(m);
    for (int i = 0; i < m; ++i) {
        a[3 * i + 0] = 2.0 * pts[i].x;
        a[3 * i + 1] = 2.0 * pts[i].y;
        a[3 * i + 2] = 1.0;
        b[i] = pts[i].x * pts[i].x + pts[i].y * pts[i].y;
    }
    for (int k = 0; k < 3; ++k) {
        double nrm2 = 0.0;
        for (int i = k; i < m; ++i) nrm2 += a[3 * i + k] * a[3 * i + k];
        double nrm = std::sqrt(nrm2);
        if (nrm <= 1e-12) return false;
        double akk = a[3 * k + k];
        double alpha = (akk >= 0.0) ? -nrm : nrm;
        double v0 = akk - alpha;
        double v_nrm2 = v0 * v0 + (nrm2 - akk * akk);
        if (v_nrm2 <= 1e-24) continue;
        a[3 * k + k] = v0;
        double beta = 2.0 / v_nrm2;
        for (int c = k + 1; c < 3; ++c) {
            double dot_v = 0.0;
            for (int i = k; i < m; ++i) dot_v += a[3 * i + k] * a[3 * i + c];
            double sc = beta * dot_v;
            for (int i = k; i < m; ++i) a[3 * i + c] -= sc * a[3 * i + k];
        }
        double dot_b = 0.0;
        for (int i = k; i < m; ++i) dot_b += a[3 * i + k] * b[i];
        double sc_b = beta * dot_b;
        for (int i = k; i < m; ++i) b[i] -= sc_b * a[3 * i + k];
        a[3 * k + k] = alpha;
    }
    double sol[3] = {0.0, 0.0, 0.0};
    for (int k = 2; k >= 0; --k) {
        double rk = a[3 * k + k];
        if (std::abs(rk) <= 1e-12) return false;
        double s = b[k];
        for (int j = k + 1; j < 3; ++j) s -= a[3 * k + j] * sol[j];
        sol[k] = s / rk;
    }
    cx = sol[0]; cy = sol[1];
    double r2 = sol[2] + cx * cx + cy * cy;
    if (!std::isfinite(r2) || r2 <= 1e-6) return false;
    r_out = std::sqrt(r2);
    return true;
}

inline void circle_to_four_cubics_cpp(
    double cx, double cy, double rx, double ry, double rot_rad, bool ccw,
    std::vector<PSeg>& out
) {
    double k = 4.0 * (std::sqrt(2.0) - 1.0) / 3.0;
    Vec2 quads[4][4] = {
        {{rx, 0.0}, {rx, k * ry}, {k * rx, ry}, {0.0, ry}},
        {{0.0, ry}, {-k * rx, ry}, {-rx, k * ry}, {-rx, 0.0}},
        {{-rx, 0.0}, {-rx, -k * ry}, {-k * rx, -ry}, {0.0, -ry}},
        {{0.0, -ry}, {k * rx, -ry}, {rx, -k * ry}, {rx, 0.0}},
    };
    double cs = std::cos(rot_rad), sn = std::sin(rot_rad);
    out.clear();
    out.reserve(4);
    for (int qi = 0; qi < 4; ++qi) {
        int src_q = ccw ? qi : (3 - qi);
        PSeg s; s.kind = 1;
        for (int ci = 0; ci < 4; ++ci) {
            Vec2 p = quads[src_q][ccw ? ci : (3 - ci)];
            s.c[ci] = {cx + cs * p.x - sn * p.y, cy + sn * p.x + cs * p.y};
        }
        out.push_back(s);
    }
}

inline bool fit_closed_circle_or_ellipse_cpp(const std::vector<Vec2>& pts_in, double tol, std::vector<PSeg>& out) {
    std::vector<Vec2> work = pts_in;
    if (work.size() > 4 && std::abs(work.front().x - work.back().x) <= 1e-3 && std::abs(work.front().y - work.back().y) <= 1e-3) {
        work.pop_back();
    }
    int n = int(work.size());
    if (n < 12) return false;
    double area2 = 2.0 * signed_area_pts(work);
    bool ccw = area2 > 0.0;

    double cx = 0.0, cy = 0.0, r = 0.0;
    if (fit_circle_kasa_qr(work, cx, cy, r) && r >= 1.5 && r <= 3000.0) {
        std::vector<double> abs_dev(n);
        double mx_dev = 0.0;
        for (int i = 0; i < n; ++i) {
            abs_dev[i] = std::abs(std::hypot(work[i].x - cx, work[i].y - cy) - r);
            mx_dev = std::max(mx_dev, abs_dev[i]);
        }
        double p85 = percentile_linear(abs_dev, 85.0);
        if (p85 <= tol && mx_dev <= std::max(tol, 1.35)) {
            double thr = std::max(p85, 0.25) + 1e-4;
            std::vector<Vec2> inliers;
            for (int i = 0; i < n; ++i) if (abs_dev[i] <= thr) inliers.push_back(work[i]);
            if (int(inliers.size()) >= 12) {
                double rcx, rcy, rr;
                if (fit_circle_kasa_qr(inliers, rcx, rcy, rr)) { cx = rcx; cy = rcy; r = rr; }
            }
            int qmask = 0;
            for (int i = 0; i < n; ++i) {
                double dx = work[i].x - cx, dy = work[i].y - cy;
                int q = ((std::atan2(dy, dx) >= 0.0) ? 2 : 0) + ((dx >= 0.0) ? 1 : 0);
                qmask |= (1 << q);
            }
            if (qmask == 0xF && std::abs(area2) >= 0.82 * 2.0 * PI_VAL * r * r) {
                circle_to_four_cubics_cpp(cx, cy, r, r, 0.0, ccw, out);
                return true;
            }
        }
    }

    std::vector<Vec2> loop = work;
    loop.push_back(work[0]);
    auto s = chord_lengths_pts(loop);
    if (s.back() < 8.0) return false;
    std::vector<Vec2> uni(128);
    Vec2 mean{0.0, 0.0};
    for (int i = 0; i < 128; ++i) {
        uni[i] = interp_xy_at((s.back() * double(i)) / 128.0, s, loop);
        mean = mean + uni[i];
    }
    mean = (1.0 / 128.0) * mean;
    double cxx = 0.0, cxy = 0.0, cyy = 0.0;
    for (int i = 0; i < 128; ++i) {
        Vec2 d = uni[i] - mean;
        cxx += d.x * d.x; cxy += d.x * d.y; cyy += d.y * d.y;
    }
    cxx /= 128.0; cxy /= 128.0; cyy /= 128.0;
    double tr = 0.5 * (cxx + cyy);
    double hd = std::hypot(0.5 * (cxx - cyy), cxy);
    double ev1 = tr + hd, ev0 = std::max(0.0, tr - hd);
    Vec2 u_maj = (std::abs(cxy) > 1e-14) ? unit_vec({cxy, ev1 - cxx})
                                         : ((cxx >= cyy) ? Vec2{1.0, 0.0} : Vec2{0.0, 1.0});
    if (u_maj.x < -1e-9 || (std::abs(u_maj.x) <= 1e-9 && u_maj.y < 0.0)) u_maj = {-u_maj.x, -u_maj.y};
    Vec2 u_min{-u_maj.y, u_maj.x};
    double rx = std::sqrt(std::max(ev1 * 2.0, 1e-6));
    double ry = std::sqrt(std::max(ev0 * 2.0, 1e-6));
    if (ry < 1.5 || rx > 3000.0 || rx / ry > 8.0) return false;

    std::vector<double> rad_err(n);
    double mx_re = 0.0;
    double scale = std::sqrt(rx * ry);
    for (int i = 0; i < n; ++i) {
        Vec2 rel = work[i] - mean;
        double pv = dot(rel, u_maj) / rx;
        double qv = dot(rel, u_min) / ry;
        rad_err[i] = std::abs(std::hypot(pv, qv) - 1.0) * scale;
        mx_re = std::max(mx_re, rad_err[i]);
    }
    if (percentile_linear(rad_err, 85.0) <= tol && mx_re <= std::max(tol, 1.35) &&
        std::abs(area2) >= 0.82 * 2.0 * PI_VAL * rx * ry) {
        circle_to_four_cubics_cpp(mean.x, mean.y, rx, ry, std::atan2(u_maj.y, u_maj.x), ccw, out);
        return true;
    }
    return false;
}

inline std::vector<Vec2> sample_bezier_segs(const std::vector<PSeg>& segs, double step, bool closed) {
    if (segs.empty()) return {};
    std::vector<Vec2> out;
    out.push_back(segs[0].c[0]);
    double st = std::max(step, 0.05);
    for (const auto& seg : segs) {
        if (seg.kind == 0) {
            double dist = norm(seg.c[1] - seg.c[0]);
            int n = std::max(1, int(std::ceil(dist / st)));
            for (int k = 1; k <= n; ++k) {
                double t = double(k) / double(n);
                out.push_back((1.0 - t) * seg.c[0] + t * seg.c[1]);
            }
        } else {
            double arc = 0.0;
            Vec2 prev = seg.c[0];
            for (int k = 1; k <= 16; ++k) {
                Vec2 cur = eval_cubic_1(seg.c, double(k) / 16.0);
                arc += norm(cur - prev);
                prev = cur;
            }
            int n = std::max(2, int(std::ceil(arc / st)));
            for (int k = 1; k <= n; ++k) {
                out.push_back(eval_cubic_1(seg.c, double(k) / double(n)));
            }
        }
    }
    if (closed && out.size() >= 2 && norm(out.front() - out.back()) > 1e-5) {
        out.push_back(out.front());
    }
    return out;
}

} // namespace lbvec

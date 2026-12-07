// C++17 C0/G1 Breakpoint Detection, Sub-Pixel Crest Projection & Span Compiler (`core/planar_curve_core.hpp`)
#pragma once

#include <cstdlib>
#include "planar_bspline_fit.hpp"

namespace lbvec {

struct V4FieldPtrs {
    int h = 0;
    int w = 0;
    bool head_ink_valid = true;
    const float* boundary = nullptr;
    const float* fg_cov = nullptr;
    const float* corner = nullptr;
    const float* dx = nullptr;
    const float* dy = nullptr;
    const float* tx = nullptr;
    const float* ty = nullptr;
    const float* ridge_bins = nullptr; // [8, h, w]
    const float* kappa_mag = nullptr;
    const float* g1 = nullptr;
    const float* junction = nullptr;
    const float* ink_cov = nullptr;
    const float* ink_half_w = nullptr;
};

inline std::vector<int> detect_true_c0_corners_ring_cpp(
    const std::vector<Vec2>& pts, const float* v4_corner, int w_1x, int h_1x
) {
    int n = int(pts.size());
    if (n < 10 || !v4_corner) return {};
    std::vector<Vec2> ext;
    ext.reserve(3 * n);
    ext.insert(ext.end(), pts.begin(), pts.end());
    ext.insert(ext.end(), pts.begin(), pts.end());
    ext.insert(ext.end(), pts.begin(), pts.end());
    auto s_ext = chord_lengths_pts(ext);
    double perim = s_ext[2 * n] - s_ext[n];
    if (perim < 7.0) return {};

    constexpr double a_s = 1.35, a_m = 3.10;
    std::vector<double> scores(n, 0.0);
    bool any_cand = false;
    for (int i = 0; i < n; ++i) {
        double s0 = s_ext[n + i];
        Vec2 p0 = pts[i];
        Vec2 pl_s = interp_xy_at(s0 - a_s, s_ext, ext), pr_s = interp_xy_at(s0 + a_s, s_ext, ext);
        Vec2 pl_m = interp_xy_at(s0 - a_m, s_ext, ext), pr_m = interp_xy_at(s0 + a_m, s_ext, ext);
        Vec2 pl_h = interp_xy_at(s0 - 0.5 * a_m, s_ext, ext), pr_h = interp_xy_at(s0 + 0.5 * a_m, s_ext, ext);

        double turn_s = turn_deg_between(p0 - pl_s, pr_s - p0);
        double turn_m = turn_deg_between(p0 - pl_m, pr_m - p0);
        double arm_dev = std::max(norm(pl_h - 0.5 * (p0 + pl_m)), norm(pr_h - 0.5 * (p0 + pr_m)));
        double cnn_c = sample_map_nearest(v4_corner, h_1x, w_1x, p0.x, p0.y);

        bool on_border = (p0.x <= 0.65 || p0.x >= w_1x - 0.65 || p0.y <= 0.65 || p0.y >= h_1x - 0.65);
        bool sharp_g = (turn_s >= 56.0 && turn_m >= 52.0 && arm_dev <= 0.36);
        bool cnn_b = (turn_s >= 36.0 && turn_m >= 34.0 && cnn_c >= 0.30 && arm_dev <= 0.50);
        bool brd_t = (on_border && turn_s >= 42.0 && arm_dev <= 0.35);
        if (sharp_g || cnn_b || brd_t) {
            scores[i] = turn_s + 25.0 * cnn_c;
            any_cand = true;
        }
    }
    if (!any_cand) return {};

    int min_sep = std::max(3, int(std::llround(2.8 / std::max(perim / double(n), 0.25))));
    std::vector<int> ord(n);
    for (int i = 0; i < n; ++i) ord[i] = i;
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return scores[a] > scores[b]; });

    std::vector<int> chosen;
    for (int idx : ord) {
        if (scores[idx] <= 0.0) break;
        bool ok = true;
        for (int c : chosen) {
            int d1 = (idx - c + n) % n, d2 = (c - idx + n) % n;
            if (std::min(d1, d2) < min_sep) { ok = false; break; }
        }
        if (ok) chosen.push_back(idx);
    }
    std::sort(chosen.begin(), chosen.end());
    return chosen;
}

inline std::vector<int> detect_true_c0_corners_open_cpp(
    const std::vector<Vec2>& pts, const float* v4_corner, int w_1x, int h_1x
) {
    int n = int(pts.size());
    if (n < 9 || !v4_corner) return {};
    auto s = chord_lengths_pts(pts);
    double arc = s.back();
    if (arc < 4.5) return {};

    constexpr double a_s = 1.35, a_m = 3.10;
    std::vector<double> scores(n, 0.0);
    bool any_cand = false;
    for (int i = 0; i < n; ++i) {
        double si = s[i];
        if (si < 1.8 || (arc - si) < 1.8) continue;
        Vec2 p0 = pts[i];
        Vec2 pl_s = interp_xy_at(std::clamp(si - a_s, 0.0, arc), s, pts);
        Vec2 pr_s = interp_xy_at(std::clamp(si + a_s, 0.0, arc), s, pts);
        Vec2 pl_m = interp_xy_at(std::clamp(si - a_m, 0.0, arc), s, pts);
        Vec2 pr_m = interp_xy_at(std::clamp(si + a_m, 0.0, arc), s, pts);
        Vec2 pl_h = interp_xy_at(std::clamp(si - 0.5 * a_m, 0.0, arc), s, pts);
        Vec2 pr_h = interp_xy_at(std::clamp(si + 0.5 * a_m, 0.0, arc), s, pts);

        double turn_s = turn_deg_between(p0 - pl_s, pr_s - p0);
        double turn_m = turn_deg_between(p0 - pl_m, pr_m - p0);
        double arm_dev = std::max(norm(pl_h - 0.5 * (p0 + pl_m)), norm(pr_h - 0.5 * (p0 + pr_m)));

        Vec2 pl_on = interp_xy_at(std::clamp(si - 0.75, 0.0, arc), s, pts);
        Vec2 pr_on = interp_xy_at(std::clamp(si + 0.75, 0.0, arc), s, pts);
        Vec2 pl_of = interp_xy_at(std::clamp(si - 3.50, 0.0, arc), s, pts);
        Vec2 pr_of = interp_xy_at(std::clamp(si + 3.50, 0.0, arc), s, pts);
        Vec2 pl_om = interp_xy_at(std::clamp(si - 2.125, 0.0, arc), s, pts);
        Vec2 pr_om = interp_xy_at(std::clamp(si + 2.125, 0.0, arc), s, pts);
        double turn_outer = turn_deg_between(pl_on - pl_of, pr_of - pr_on);
        double arm_dev_outer = std::max(norm(pl_om - 0.5 * (pl_on + pl_of)), norm(pr_om - 0.5 * (pr_on + pr_of)));

        double cnn_c = sample_map_nearest(v4_corner, h_1x, w_1x, p0.x, p0.y);
        bool sharp_g = (turn_s >= 52.0 && turn_m >= 48.0 && arm_dev <= 0.38) ||
                       (turn_s >= 38.0 && turn_m >= 54.0 && turn_outer >= 52.0 && arm_dev_outer <= 0.36 && arc >= 6.5);
        bool cnn_b = (turn_s >= 36.0 && turn_m >= 34.0 && cnn_c >= 0.30 && arm_dev <= 0.50);
        if (sharp_g || cnn_b) {
            scores[i] = 0.65 * turn_s + 0.35 * turn_m + 25.0 * cnn_c;
            any_cand = true;
        }
    }
    if (!any_cand) return {};

    int min_sep = std::max(3, int(std::llround(2.8 / std::max(arc / double(std::max(n - 1, 1)), 0.25))));
    std::vector<int> ord(n);
    for (int i = 0; i < n; ++i) ord[i] = i;
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return scores[a] > scores[b]; });

    std::vector<int> chosen;
    for (int idx : ord) {
        if (scores[idx] <= 0.0) break;
        if (idx <= 0 || idx >= n - 1) continue;
        bool ok = true;
        for (int c : chosen) if (std::abs(idx - c) < min_sep) { ok = false; break; }
        if (ok) chosen.push_back(idx);
    }
    std::sort(chosen.begin(), chosen.end());
    return chosen;
}

inline std::vector<int> detect_g1_transitions_cpp(
    const std::vector<Vec2>& pts, const float* v4_g1, const float* v4_km,
    int w_1x, int h_1x, const std::vector<int>& c0_indices, bool is_closed
) {
    int n = int(pts.size());
    constexpr int k_arm = 14;
    if (n < 28 || !v4_g1 || !v4_km) return {};
    if (!is_closed && n < 2 * k_arm + 6) return {};

    std::vector<double> g1_val(n), km_val(n);
    for (int i = 0; i < n; ++i) {
        g1_val[i] = sample_map_nearest(v4_g1, h_1x, w_1x, pts[i].x, pts[i].y);
        km_val[i] = sample_map_nearest(v4_km, h_1x, w_1x, pts[i].x, pts[i].y);
    }

    std::vector<Vec2> ext;
    std::vector<double> km_ext;
    int base = 0;
    if (is_closed) {
        ext.reserve(3 * n); km_ext.reserve(3 * n);
        for (int r = 0; r < 3; ++r) {
            ext.insert(ext.end(), pts.begin(), pts.end());
            km_ext.insert(km_ext.end(), km_val.begin(), km_val.end());
        }
        base = n;
    } else {
        ext = pts;
        km_ext = km_val;
    }

    int lo_i = is_closed ? 0 : k_arm;
    int hi_i = is_closed ? n : (n - k_arm);
    std::vector<double> scores(n, 0.0);
    bool any_sc = false;
    double buf[k_arm];

    for (int i = lo_i; i < hi_i; ++i) {
        int bi = base + i;
        Vec2 ch_l = ext[bi] - ext[bi - k_arm];
        Vec2 ch_r = ext[bi + k_arm] - ext[bi];
        double ll = norm(ch_l), lr = norm(ch_r);
        if (ll < 5.0 || lr < 5.0) continue;
        Vec2 nl{-ch_l.y / ll, ch_l.x / ll};
        Vec2 nr{-ch_r.y / lr, ch_r.x / lr};

        double dev_l = 0.0, dev_r = 0.0, defl_r_from_l = 0.0, defl_l_from_r = 0.0;
        for (int k = 0; k <= k_arm; ++k) {
            dev_l = std::max(dev_l, std::abs(dot(ext[bi - k_arm + k] - ext[bi - k_arm], nl)));
            dev_r = std::max(dev_r, std::abs(dot(ext[bi + k] - ext[bi], nr)));
            defl_r_from_l = std::max(defl_r_from_l, std::abs(dot(ext[bi + k] - ext[bi], nl)));
            defl_l_from_r = std::max(defl_l_from_r, std::abs(dot(ext[bi - k_arm + k] - ext[bi], nr)));
        }
        for (int k = 0; k < k_arm; ++k) buf[k] = km_ext[bi - k_arm + k];
        std::sort(buf, buf + k_arm);
        double km_l = 0.5 * (buf[k_arm / 2 - 1] + buf[k_arm / 2]);

        for (int k = 0; k < k_arm; ++k) buf[k] = km_ext[bi + 1 + k];
        std::sort(buf, buf + k_arm);
        double km_r = 0.5 * (buf[k_arm / 2 - 1] + buf[k_arm / 2]);

        bool l_straight = (dev_l <= 0.24 && km_l <= 0.024);
        bool r_straight = (dev_r <= 0.24 && km_r <= 0.024);
        bool r_arc = (defl_r_from_l >= 0.72 && (dev_r >= 0.16 || km_r >= 0.028));
        bool l_arc = (defl_l_from_r >= 0.72 && (dev_l >= 0.16 || km_l >= 0.028));
        if (!((l_straight && r_arc) || (r_straight && l_arc))) continue;

        Vec2 v_in = ext[bi] - ext[bi - 3];
        Vec2 v_out = ext[bi + 3] - ext[bi];
        double n_io = norm(v_in) * norm(v_out);
        if (n_io <= 1e-8) continue;
        double turn_loc = std::acos(std::clamp(dot(v_in, v_out) / n_io, -1.0, 1.0)) * (180.0 / PI_VAL);
        if (turn_loc > 24.0) continue;

        double g_sc = g1_val[i];
        double defl_asym = l_straight ? defl_r_from_l : defl_l_from_r;
        if (g_sc >= 0.18 || (g_sc >= 0.06 && defl_asym >= 0.90 && std::min(dev_l, dev_r) <= 0.18)) {
            scores[i] = defl_asym + 3.0 * g_sc;
            any_sc = true;
        }
    }
    if (!any_sc) return {};

    constexpr int min_sep = 10;
    std::vector<int> ord(n);
    for (int i = 0; i < n; ++i) ord[i] = i;
    std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) { return scores[a] > scores[b]; });

    std::vector<int> chosen;
    for (int idx : ord) {
        if (scores[idx] <= 0.0) break;
        bool ok = true;
        if (is_closed) {
            for (int c : c0_indices) if (std::min((idx - c + n) % n, (c - idx + n) % n) < min_sep) { ok = false; break; }
            if (ok) for (int g : chosen) if (std::min((idx - g + n) % n, (g - idx + n) % n) < min_sep) { ok = false; break; }
        } else {
            for (int c : c0_indices) if (std::abs(idx - c) < min_sep) { ok = false; break; }
            if (ok) for (int g : chosen) if (std::abs(idx - g) < min_sep) { ok = false; break; }
        }
        if (ok) chosen.push_back(idx);
    }
    std::sort(chosen.begin(), chosen.end());
    return chosen;
}

inline bool is_curvature_straight_span_cpp(
    const Vec2* pts, int n, const float* v4_km, int w_1x, int h_1x,
    double min_chord = 5.0, double max_dev_strict = 0.18, double max_dev_cnn = 0.28
) {
    if (n < 2) return false;
    Vec2 chord = pts[n - 1] - pts[0];
    double c_len = norm(chord);
    if (c_len < min_chord) return false;
    Vec2 n_c{-chord.y / c_len, chord.x / c_len};
    double max_dev = 0.0;
    for (int i = 0; i < n; ++i) max_dev = std::max(max_dev, std::abs(dot(pts[i] - pts[0], n_c)));
    if (max_dev <= max_dev_strict) return true;
    if (!v4_km || max_dev > max_dev_cnn) return false;
    int s0 = (n > 6) ? 2 : 0;
    int s1 = (n > 6) ? (n - 2) : n;
    std::vector<double> km;
    km.reserve(s1 - s0);
    for (int i = s0; i < s1; ++i) km.push_back(sample_map_nearest(v4_km, h_1x, w_1x, pts[i].x, pts[i].y));
    return median_copy(std::move(km)) < 0.018;
}

inline std::pair<std::vector<Vec2>, bool> project_samples_onto_v4_crest_cpp(
    const std::vector<Vec2>& pts,
    const std::vector<uint8_t>& locked,
    const V4FieldPtrs* v4,
    int w_1x, int h_1x,
    bool is_closed, bool is_ink_layer, bool is_outer_ring,
    bool touches_bg, double rf_luma, double lf_luma
) {
    int n = int(pts.size());
    if (!v4 || n < 7) return {pts, false};
    if (v4->head_ink_valid && !v4->ridge_bins) return {pts, false};
    if (!v4->head_ink_valid && !v4->boundary) return {pts, false};

    std::vector<Vec2> normals(n, {0.0, 0.0});
    std::vector<double> raw_off(n, 0.0);
    int active = 0;

    bool forbid_pos = (lf_luma >= 230.0 && rf_luma <= 224.0);
    bool forbid_neg = (rf_luma >= 230.0 && lf_luma <= 224.0);
    bool white_on_dark_bg = touches_bg && (std::min(rf_luma, lf_luma) <= 55.0) && (std::max(rf_luma, lf_luma) >= 238.0);
    int h = v4->h, w = v4->w;

    for (int i = 0; i < n; ++i) {
        if (locked[i]) continue;
        Vec2 p_cur = pts[i];
        double x0 = p_cur.x, y0 = p_cur.y;
        if (x0 <= 0.35 || x0 >= w_1x - 0.35 || y0 <= 0.35 || y0 >= h_1x - 0.35) continue;

        double ic_val = 0.0;
        double bnd_val = 0.0;
        if (v4->head_ink_valid) {
            ic_val = sample_bilinear(v4->ink_cov, h, w, x0, y0);
            if (is_ink_layer) {
                if (sample_bilinear(v4->ink_half_w, h, w, x0, y0) < 1.80) continue;
            } else {
                if (touches_bg && std::min(rf_luma, lf_luma) > 55.0 && ic_val >= 0.20) continue;
                if (!touches_bg && ic_val >= 0.34 && sample_bilinear(v4->ink_half_w, h, w, x0, y0) < 1.65) continue;
            }
        } else {
            bnd_val = sample_bilinear(v4->boundary, h, w, x0, y0);
            if (bnd_val < (is_ink_layer ? 0.48 : 0.38)) continue;
        }

        Vec2 v_geom = is_closed
            ? unit_vec(pts[(i + 2) % n] - pts[(i + n - 2) % n])
            : unit_vec(pts[std::min(n - 1, i + 2)] - pts[std::max(0, i - 2)]);

        Vec2 t_dir = sample_director_aligned(v4->tx, v4->ty, h, w, x0, y0, v_geom);
        Vec2 v_tan = (dot(t_dir, v_geom) >= 0.78) ? unit_vec(0.45 * v_geom + 0.55 * t_dir) : v_geom;
        Vec2 n_cur{-v_tan.y, v_tan.x};

        double off_c = 0.0;
        if (v4->head_ink_valid) {
            int b_cur = bin_from_vec(v_tan.x, v_tan.y);
            double rb_min = is_ink_layer ? 0.38 : 0.28;
            if (sample_bin_ridge(v4->ridge_bins, h, w, b_cur, x0, y0) < rb_min) continue;
            off_c = subpixel_crest_normal_offset(h, w, v4->ridge_bins, v4->dx, v4->dy, b_cur, p_cur, n_cur);
        } else {
            off_c = subpixel_boundary_dxdy_offset(h, w, v4->boundary, v4->dx, v4->dy, p_cur, n_cur);
        }

        if (white_on_dark_bg && v4->fg_cov) {
            double fg_0 = sample_bilinear(v4->fg_cov, h, w, x0, y0);
            double fg_p = sample_bilinear(v4->fg_cov, h, w, x0 + 0.65 * n_cur.x, y0 + 0.65 * n_cur.y);
            double fg_m = sample_bilinear(v4->fg_cov, h, w, x0 - 0.65 * n_cur.x, y0 - 0.65 * n_cur.y);
            double dfg_dn = (fg_p - fg_m) / 1.30;
            if (std::abs(dfg_dn) >= 0.18) {
                double off_fg = std::clamp((0.50 - fg_0) / dfg_dn, -0.35, 0.35);
                off_c = 0.45 * off_c + 0.55 * off_fg;
            }
        }
        if (std::abs(off_c) < 1e-4) continue;

        double gain = v4->head_ink_valid ? (is_ink_layer ? 0.50 : 0.72) : (is_ink_layer ? 0.35 : 0.45);
        double max_lim = v4->head_ink_valid ? (is_ink_layer ? 0.20 : 0.35) : (is_ink_layer ? 0.18 : 0.25);
        double step_n = std::clamp(gain * off_c, -max_lim, max_lim);

        if (is_ink_layer && is_outer_ring) {
            double nx_p = x0 + step_n * n_cur.x, ny_p = y0 + step_n * n_cur.y;
            if (v4->head_ink_valid) {
                if (sample_bilinear(v4->ink_cov, h, w, nx_p, ny_p) > ic_val + 0.008) continue;
            } else {
                if (sample_bilinear(v4->boundary, h, w, nx_p, ny_p) < bnd_val - 0.04) continue;
            }
        } else if (!is_ink_layer) {
            if ((forbid_pos && step_n > 0.0) || (forbid_neg && step_n < 0.0)) {
                if (white_on_dark_bg && v4->fg_cov) {
                    double in_sign = (step_n > 0.0) ? -1.0 : 1.0;
                    double fg_in = sample_bilinear(v4->fg_cov, h, w, x0 + in_sign * 2.8 * n_cur.x, y0 + in_sign * 2.8 * n_cur.y);
                    double nx_p = x0 + step_n * n_cur.x, ny_p = y0 + step_n * n_cur.y;
                    if (fg_in < 0.88 || sample_bilinear(v4->fg_cov, h, w, nx_p, ny_p) < 0.515) continue;
                } else {
                    continue;
                }
            }
            if (touches_bg && !(std::min(rf_luma, lf_luma) >= 238.0 && std::max(rf_luma, lf_luma) >= 238.0) &&
                (rf_luma >= 238.0 || lf_luma >= 238.0) && std::min(rf_luma, lf_luma) > 55.0) {
                if ((rf_luma >= 238.0 && lf_luma <= 218.0 && step_n < 0.0) ||
                    (lf_luma >= 238.0 && rf_luma <= 218.0 && step_n > 0.0)) {
                    continue;
                }
            }
        }

        normals[i] = n_cur;
        raw_off[i] = step_n;
        active++;
    }
    if (active < 3) return {pts, false};

    auto sm_off = gaussian_filter1d_vec(raw_off, 1.25, is_closed);
    bool any_lk = false;
    for (uint8_t lk : locked) if (lk) any_lk = true;
    if (any_lk) {
        std::vector<double> free_f(n);
        for (int i = 0; i < n; ++i) free_f[i] = locked[i] ? 0.0 : 1.0;
        auto taper = gaussian_filter1d_vec(free_f, 1.8, is_closed);
        for (int i = 0; i < n; ++i) sm_off[i] = locked[i] ? 0.0 : (sm_off[i] * taper[i]);
    }
    if (!is_closed) { sm_off.front() = 0.0; sm_off.back() = 0.0; }

    double max_shift = 0.0;
    for (double v : sm_off) max_shift = std::max(max_shift, std::abs(v));
    if (max_shift < 0.018) return {pts, false};

    std::vector<Vec2> out(n);
    for (int i = 0; i < n; ++i) {
        if (locked[i]) { out[i] = pts[i]; continue; }
        out[i] = {
            std::clamp(pts[i].x + sm_off[i] * normals[i].x, 0.0, double(w_1x)),
            std::clamp(pts[i].y + sm_off[i] * normals[i].y, 0.0, double(h_1x)),
        };
    }
    return {std::move(out), true};
}

struct BrkPt { int idx; int kind; }; // kind: 0 = c0, 1 = g1

inline std::vector<PSeg> compile_breakpoint_spans_cpp(
    const std::vector<Vec2>& pts_loop,
    const std::vector<uint8_t>& locked,
    const std::vector<BrkPt>& brks,
    const V4FieldPtrs* v4,
    int w_1x, int h_1x,
    bool is_closed, double tol, double chord_lp_sigma, double max_lp_disp,
    double min_bspline_span_px,
    const float* hm_1x,
    const std::vector<Vec2>& raw_ref_pts
) {
    int n_spans = int(brks.size()) - 1;
    if (n_spans <= 0) return {};
    const float* km_map = v4 ? v4->kappa_mag : nullptr;

    std::vector<uint8_t> is_straight(n_spans, 0);
    std::vector<Vec2> span_dirs(n_spans, {0.0, 0.0});
    for (int si = 0; si < n_spans; ++si) {
        int a = brks[si].idx, b = brks[si + 1].idx;
        int len_s = b - a + 1;
        if (len_s < 2) continue;
        double c_len = norm(pts_loop[b] - pts_loop[a]);
        if (c_len >= 4.5 && (is_collinear_seg(raw_ref_pts.data() + a, len_s, 0.22) ||
                             is_curvature_straight_span_cpp(pts_loop.data() + a, len_s, km_map, w_1x, h_1x, 5.0))) {
            is_straight[si] = 1;
            span_dirs[si] = unit_vec(pts_loop[b] - pts_loop[a]);
        }
    }

    std::vector<PSeg> segs_all;
    for (int si = 0; si < n_spans; ++si) {
        int a = brks[si].idx, b = brks[si + 1].idx;
        int kind_a = brks[si].kind, kind_b = brks[si + 1].kind;
        int len_s = b - a + 1;
        if (len_s < 2) continue;

        if (is_straight[si]) {
            PSeg s; s.kind = 0;
            s.c[0] = pts_loop[a]; s.c[1] = pts_loop[b]; s.c[2] = pts_loop[b]; s.c[3] = pts_loop[b];
            segs_all.push_back(s);
            continue;
        }

        bool has_t1 = false, has_t2 = false;
        Vec2 t1_v{0.0, 0.0}, t2_v{0.0, 0.0};
        Vec2 ch_v = pts_loop[b] - pts_loop[a];
        double c_len = norm(ch_v);
        int prev_si = is_closed ? ((si - 1 + n_spans) % n_spans) : (si - 1);
        int next_si = is_closed ? ((si + 1) % n_spans) : (si + 1);
        if (kind_a == 1 && prev_si >= 0 && prev_si < n_spans && is_straight[prev_si] && c_len > 1.0) {
            if (dot(span_dirs[prev_si], (1.0 / c_len) * ch_v) > 0.15) {
                has_t1 = true; t1_v = span_dirs[prev_si];
            }
        }
        if (kind_b == 1 && next_si >= 0 && next_si < n_spans && is_straight[next_si] && c_len > 1.0) {
            if (dot(span_dirs[next_si], (1.0 / c_len) * ch_v) > 0.15) {
                has_t2 = true; t2_v = {-span_dirs[next_si].x, -span_dirs[next_si].y};
            }
        }

        auto span_lp = chord_state_lowpass_open_cpp(
            pts_loop.data() + a, locked.data() + a, len_s,
            chord_lp_sigma, max_lp_disp, km_map, w_1x, h_1x
        );
        double lt = (c_len >= 4.0 && !has_t1 && !has_t2) ? 0.16 : -1.0;
        std::vector<PSeg> span_segs;
        fit_g1_smooth_span_cpp(
            span_lp.data(), int(span_lp.size()), tol, lt,
            has_t1 ? &t1_v : nullptr, has_t2 ? &t2_v : nullptr,
            min_bspline_span_px, span_segs
        );

        if (hm_1x && !span_segs.empty() && len_s >= 5) {
            std::vector<double> raw_h(len_s);
            double min_rh = 1e9;
            for (int k = 0; k < len_s; ++k) {
                double hv = sample_map_nearest(hm_1x, h_1x, w_1x, raw_ref_pts[a + k].x, raw_ref_pts[a + k].y);
                raw_h[k] = hv;
                min_rh = std::min(min_rh, hv);
            }
            if (percentile_linear(raw_h, 15.0) >= 0.42) {
                auto fp = sample_bezier_segs(span_segs, 0.40, false);
                double min_fh = 1e9;
                for (const Vec2& p : fp) min_fh = std::min(min_fh, sample_map_nearest(hm_1x, h_1x, w_1x, p.x, p.y));
                if (min_fh < std::min(0.36, min_rh - 0.08)) {
                    std::vector<Vec2> r_sp(raw_ref_pts.begin() + a, raw_ref_pts.begin() + b + 1);
                    std::vector<uint8_t> r_lk(locked.begin() + a, locked.begin() + b + 1);
                    auto tight_sp = taubin_fair_open_cpp(r_sp, r_lk, 1, 0.20, -0.205);
                    fit_g1_smooth_span_cpp(tight_sp.data(), int(tight_sp.size()), 0.10, 0.08, nullptr, nullptr, 1.2, span_segs);
                }
            }
        }
        segs_all.insert(segs_all.end(), span_segs.begin(), span_segs.end());
    }
    return segs_all;
}

inline bool compile_ring_smooth_g1_cpp(
    const std::vector<Vec2>& raw_pts_in,
    const float* v4_corner,
    int w_1x, int h_1x,
    double tol, int fair_iters, double chord_lp_sigma,
    const V4FieldPtrs* v4,
    bool is_ink_layer, bool is_outer_ring, bool touches_bg,
    double rf_luma, double lf_luma,
    std::vector<PSeg>& out_segs, bool& out_snapped
) {
    out_segs.clear();
    out_snapped = false;
    std::vector<Vec2> pts = raw_pts_in;
    if (pts.size() > 2 && std::abs(pts.front().x - pts.back().x) <= 1e-3 && std::abs(pts.front().y - pts.back().y) <= 1e-3) {
        pts.pop_back();
    }
    if (pts.size() < 4) return false;

    std::vector<Vec2> loop_in = pts;
    loop_in.push_back(pts[0]);
    auto s = chord_lengths_pts(loop_in);
    double perim = s.back();
    if (perim < 1.8) return false;

    int n_u = std::max(8, int(std::llround(perim / 0.50)));
    std::vector<Vec2> uni(n_u);
    for (int i = 0; i < n_u; ++i) {
        Vec2 p = interp_xy_at((perim * double(i)) / double(n_u), s, loop_in);
        uni[i] = {std::clamp(p.x, 0.0, double(w_1x)), std::clamp(p.y, 0.0, double(h_1x))};
    }

    auto corners = detect_true_c0_corners_ring_cpp(uni, v4_corner, w_1x, h_1x);
    std::vector<int> g1_pts;
    if (v4 && perim >= 24.0) {
        g1_pts = detect_g1_transitions_cpp(uni, v4->g1, v4->kappa_mag, w_1x, h_1x, corners, true);
        if (corners.empty() && g1_pts.size() < 2) g1_pts.clear();
    }

    // Filter out consecutive corner/G1 oscillations separated by <= 10.0 px on contours >= 24 px:
    // single corner is untouched; >= 2 corners require > 10.0 px span between them to stay locked.
    if (perim >= 24.0) {
        std::vector<int> all_brks;
        all_brks.reserve(corners.size() + g1_pts.size());
        all_brks.insert(all_brks.end(), corners.begin(), corners.end());
        all_brks.insert(all_brks.end(), g1_pts.begin(), g1_pts.end());
        std::sort(all_brks.begin(), all_brks.end());
        all_brks.erase(std::unique(all_brks.begin(), all_brks.end()), all_brks.end());
        int m_b = int(all_brks.size());
        if (m_b >= 2) {
            std::vector<uint8_t> drop_brk(n_u, 0);
            for (int k = 0; k < m_b; ++k) {
                int ia = all_brks[k];
                int ib = all_brks[(k + 1) % m_b];
                double span_px = double((ib - ia + n_u) % n_u) * (perim / double(n_u));
                if (span_px <= 10.0) {
                    // Preserve high-confidence CNN T-junction/end-cap corners (v4_corner >= 0.55)
                    double ca = v4_corner ? double(sample_bilinear(v4_corner, w_1x, h_1x, uni[ia].x - 0.5, uni[ia].y - 0.5)) : 0.0;
                    double cb = v4_corner ? double(sample_bilinear(v4_corner, w_1x, h_1x, uni[ib].x - 0.5, uni[ib].y - 0.5)) : 0.0;
                    if (ca < 0.55) drop_brk[ia] = 1;
                    if (cb < 0.55) drop_brk[ib] = 1;
                }
                // Detect <= 10px parallel hairpin foldback: v_in and v_out point in same direction (dot > 0.35),
                // while middle span ia->ib folds backward (dot(v_in, v_mid) < -0.35) with parallel spacing <= 10px.
                int ip = all_brks[(k - 1 + m_b) % m_b];
                int inxt = all_brks[(k + 2) % m_b];
                double sp_in = double((ia - ip + n_u) % n_u) * (perim / double(n_u));
                double sp_out = double((inxt - ib + n_u) % n_u) * (perim / double(n_u));
                if (sp_in >= 4.0 && sp_out >= 4.0 && span_px <= 28.0) {
                    int ka = std::min(12, std::max(3, (ia - ip + n_u) % n_u));
                    int kb = std::min(12, std::max(3, (inxt - ib + n_u) % n_u));
                    Vec2 v_in = unit_vec(uni[ia] - uni[(ia - ka + n_u) % n_u]);
                    Vec2 v_out = unit_vec(uni[(ib + kb) % n_u] - uni[ib]);
                    Vec2 d_mid = uni[ib] - uni[ia];
                    double l_mid = norm(d_mid);
                    if (l_mid > 1e-4 && dot(v_in, v_out) > 0.35 && dot(v_in, unit_vec(d_mid)) < -0.35) {
                        double perp_dist = std::abs(d_mid.x * (-v_in.y) + d_mid.y * v_in.x);
                        if (perp_dist <= 10.0) {
                            drop_brk[ia] = 1;
                            drop_brk[ib] = 1;
                            int seg_n = (ib - ia + n_u) % n_u;
                            Vec2 p_s = uni[ia], p_e = uni[ib];
                            for (int s_i = 1; s_i < seg_n; ++s_i) {
                                double t = double(s_i) / double(std::max(seg_n, 1));
                                uni[(ia + s_i) % n_u] = {p_s.x + t * (p_e.x - p_s.x), p_s.y + t * (p_e.y - p_s.y)};
                            }
                        }
                    }
                }
            }
            corners.erase(std::remove_if(corners.begin(), corners.end(), [&](int c) { return drop_brk[c] != 0; }), corners.end());
            g1_pts.erase(std::remove_if(g1_pts.begin(), g1_pts.end(), [&](int g) { return drop_brk[g] != 0; }), g1_pts.end());
        }
    }

    std::vector<uint8_t> locked(n_u, 0);
    for (int c : corners) locked[c] = 1;
    for (int g : g1_pts) locked[g] = 1;
    for (int i = 0; i < n_u; ++i) {
        if (uni[i].x <= 0.15 || uni[i].x >= w_1x - 0.15 || uni[i].y <= 0.15 || uni[i].y >= h_1x - 0.15) locked[i] = 1;
    }

    auto [uni_proj, snapped] = project_samples_onto_v4_crest_cpp(
        uni, locked, v4, w_1x, h_1x, true, is_ink_layer, is_outer_ring, touches_bg, rf_luma, lf_luma
    );
    out_snapped = snapped;

    // Corner-independent parallel hairpin foldback collapse on uniform 0.5px contour (handles rounded 180-deg zigzags <= 10px)
    if (perim >= 24.0 && n_u >= 48) {
        for (int pass = 0; pass < 2; ++pass) {
            for (int i = 0; i < n_u; i += 2) {
                if (locked[i]) continue;
                Vec2 p_i = uni_proj[i];
                Vec2 v_in = unit_vec(p_i - uni_proj[(i - 8 + n_u) % n_u]);
                int best_j = -1;
                for (int d_len = 4; d_len <= std::min(36, n_u / 4); d_len += 2) {
                    int j = (i + d_len) % n_u;
                    if (locked[j]) break;
                    Vec2 p_j = uni_proj[j];
                    Vec2 d_mid = p_j - p_i;
                    double l_mid = norm(d_mid);
                    if (l_mid < 0.8) continue;
                    if (dot(v_in, unit_vec(d_mid)) >= -0.40) continue;
                    Vec2 v_out = unit_vec(uni_proj[(j + 8) % n_u] - p_j);
                    if (dot(v_in, v_out) <= 0.55) continue;
                    double perp_dist = std::abs(d_mid.x * (-v_in.y) + d_mid.y * v_in.x);
                    if (perp_dist <= 10.0) {
                        best_j = j;
                    }
                }
                if (best_j >= 0) {
                    int seg_n = (best_j - i + n_u) % n_u;
                    Vec2 p_s = uni_proj[i], p_e = uni_proj[best_j];
                    for (int s_i = 1; s_i < seg_n; ++s_i) {
                        double t = double(s_i) / double(std::max(seg_n, 1));
                        uni_proj[(i + s_i) % n_u] = {p_s.x + t * (p_e.x - p_s.x), p_s.y + t * (p_e.y - p_s.y)};
                    }
                    i += seg_n;
                }
            }
        }
    }

    auto faired = taubin_fair_closed_cpp(uni_proj, locked, fair_iters);
    const float* km_map = v4 ? v4->kappa_mag : nullptr;
    if (is_ink_layer && n_u >= 48) {
        // 4th-order arc-sagitta bump & hook smoother on uniform 0.5px contour (never touches locked corners)
        int k1 = std::min(8, n_u / 6);
        int k2 = std::min(16, n_u / 3);
        for (int pass = 0; pass < 2; ++pass) {
            std::vector<Vec2> next_f = faired;
            for (int i = 0; i < n_u; ++i) {
                if (locked[i]) continue;
                bool near_lock = false;
                for (int d = -k1; d <= k1; ++d) {
                    if (locked[(i + d + n_u) % n_u]) { near_lock = true; break; }
                }
                if (near_lock) continue;
                Vec2 a1 = faired[(i - k1 + n_u) % n_u], b1 = faired[(i + k1) % n_u];
                Vec2 a2 = faired[(i - k2 + n_u) % n_u], b2 = faired[(i + k2) % n_u];
                Vec2 vl = a1 - a2, vr = b2 - b1;
                double cs = dot(vl, vr) / std::max(norm(vl) * norm(vr), 1e-6);
                if (cs < 0.70) continue;
                Vec2 m1 = {0.5 * (a1.x + b1.x), 0.5 * (a1.y + b1.y)};
                Vec2 m2 = {0.5 * (a2.x + b2.x), 0.5 * (a2.y + b2.y)};
                Vec2 m_exp = {(4.0 * m1.x - m2.x) / 3.0, (4.0 * m1.y - m2.y) / 3.0};
                double dev = norm(faired[i] - m_exp);
                if (dev >= 0.30 && dev <= 4.5) {
                    next_f[i] = {0.15 * faired[i].x + 0.85 * m_exp.x, 0.15 * faired[i].y + 0.85 * m_exp.y};
                }
            }
            faired = std::move(next_f);
        }
        faired = taubin_fair_closed_cpp(faired, locked, 4);
    } else if (corners.empty() && g1_pts.empty()) {
        faired = chord_state_lowpass_closed_cpp(faired, locked, chord_lp_sigma, km_map, w_1x, h_1x);
    }

    if (corners.empty() && g1_pts.empty()) {
        if (fit_closed_circle_or_ellipse_cpp(faired, std::max(tol, 0.32), out_segs)) {
            return !out_segs.empty();
        }
        int n = int(faired.size());
        int k_arm = std::max(2, std::min(6, n / 6));
        int seam_idx = 0;
        double best_cos = -2.0;
        for (int i = 0; i < n; ++i) {
            Vec2 vp = faired[i] - faired[(i + n - k_arm) % n];
            Vec2 vn = faired[(i + k_arm) % n] - faired[i];
            double cs = std::clamp(dot(vp, vn) / std::max(norm(vp) * norm(vn), 1e-9), -1.0, 1.0);
            if (cs > best_cos) { best_cos = cs; seam_idx = i; }
        }
        std::vector<Vec2> rolled(n);
        for (int i = 0; i < n; ++i) rolled[i] = faired[(i + seam_idx) % n];
        int k_t = std::max(1, std::min(4, n / 8));
        Vec2 seam_tan = unit_vec(rolled[k_t] - rolled[n - k_t]);
        Vec2 neg_seam{-seam_tan.x, -seam_tan.y};
        if (n <= 24) {
            int mid = n / 2;
            Vec2 mid_tan = unit_vec(rolled[std::min(n - 1, mid + k_t)] - rolled[std::max(0, mid - k_t)]);
            Vec2 neg_mid{-mid_tan.x, -mid_tan.y};
            std::vector<PSeg> s1, s2;
            fit_g1_smooth_span_cpp(rolled.data(), mid + 1, tol, 0.14, &seam_tan, &neg_mid, 1.35, s1);
            std::vector<Vec2> h2(rolled.begin() + mid, rolled.end());
            h2.push_back(rolled[0]);
            fit_g1_smooth_span_cpp(h2.data(), int(h2.size()), tol, 0.14, &mid_tan, &neg_seam, 1.35, s2);
            out_segs = std::move(s1);
            out_segs.insert(out_segs.end(), s2.begin(), s2.end());
            return !out_segs.empty();
        }
        rolled.push_back(rolled[0]);
        fit_g1_smooth_span_cpp(rolled.data(), int(rolled.size()), tol, 0.14, &seam_tan, &neg_seam, 1.35, out_segs);
        return !out_segs.empty();
    }

    std::vector<BrkPt> all_brks;
    for (int c : corners) all_brks.push_back({c, 0});
    for (int g : g1_pts) all_brks.push_back({g, 1});
    std::sort(all_brks.begin(), all_brks.end(), [](const BrkPt& a, const BrkPt& b) { return a.idx < b.idx; });

    int first_idx = all_brks[0].idx, first_kind = all_brks[0].kind;
    int n = int(faired.size());
    std::vector<Vec2> loop_f(n + 1), loop_raw(n + 1);
    std::vector<uint8_t> loop_lk(n + 1);
    for (int i = 0; i < n; ++i) {
        int si = (i + first_idx) % n;
        loop_f[i] = faired[si];
        loop_raw[i] = uni_proj[si];
        loop_lk[i] = locked[si];
    }
    loop_f[n] = loop_f[0]; loop_raw[n] = loop_raw[0]; loop_lk[n] = loop_lk[0];

    std::vector<BrkPt> rel_brks;
    for (const auto& bp : all_brks) rel_brks.push_back({bp.idx - first_idx, bp.kind});
    rel_brks.push_back({n, first_kind});

    out_segs = compile_breakpoint_spans_cpp(
        loop_f, loop_lk, rel_brks, v4, w_1x, h_1x,
        true, tol, chord_lp_sigma, -1.0, 1.35, nullptr, loop_raw
    );
    if (out_segs.empty()) return false;
    out_segs.front().c[0] = loop_f[0];
    if (out_segs.back().kind == 0) out_segs.back().c[1] = loop_f[0];
    else out_segs.back().c[3] = loop_f[0];
    return true;
}

// Pure trajectory-direction double-corner & <=10px parallel-offset oscillation smoother (open chain).
// Rules:
//   - Single corner is NEVER touched.
//   - >= 2 geometric bends (turn >= 26 deg, independent of CNN flags) with middle span <= 10.0 px -> unlock & Hermite-smooth.
//   - >= 2 bends with middle span <= 28.0 px where before/after smooth tangents align (dot >= 0.45) and
//     parallel perpendicular offset <= 10.0 px -> unlock & Hermite-smooth.
inline void smooth_trajectory_oscillations_open_cpp(
    std::vector<Vec2>& pts,
    std::vector<uint8_t>& locked,
    std::vector<int>& corners,
    std::vector<int>& g1_pts,
    double step_px = 0.50
) {
    double osc_span = 10.0;
    if (const char* env_osc = std::getenv("LBVEC_OSC_SPAN_PX")) {
        char* endp = nullptr;
        double v = std::strtod(env_osc, &endp);
        if (endp != env_osc && std::isfinite(v)) osc_span = std::clamp(v, 0.0, 30.0);
    }
    if (osc_span <= 0.05) return;
    double osc_burst_cap = std::max(osc_span * 2.4, osc_span + 4.0);
    double osc_par_cap = std::max(osc_span * 2.8, osc_span + 6.0);

    int n = int(pts.size());
    if (n < 16) return;
    double arc = double(n - 1) * step_px;
    if (arc < 12.0) return;

    // 1. Detect geometric bend peaks purely from polyline trajectory direction (arm ~ 2.5 px = 5 samples)
    int arm = 5;
    std::vector<double> turn_deg(n, 0.0);
    std::vector<double> turn_sign(n, 0.0);
    for (int i = arm; i < n - arm; ++i) {
        Vec2 va = unit_vec(pts[i] - pts[i - arm]);
        Vec2 vb = unit_vec(pts[i + arm] - pts[i]);
        double cs = std::clamp(dot(va, vb), -1.0, 1.0);
        turn_deg[i] = std::acos(cs) * (180.0 / 3.14159265358979323846);
        double cr = va.x * vb.y - va.y * vb.x;
        turn_sign[i] = (cr > 1e-6) ? 1.0 : ((cr < -1e-6) ? -1.0 : 0.0);
    }

    // Collect local peak bends (>= 26 deg) + existing corners/g1_pts
    std::vector<int> bends;
    for (int i = arm; i < n - arm; ++i) {
        if (turn_deg[i] < 26.0) continue;
        bool is_pk = true;
        for (int d = -3; d <= 3; ++d) {
            if (d != 0 && i + d >= arm && i + d < n - arm && turn_deg[i + d] > turn_deg[i]) {
                is_pk = false;
                break;
            }
        }
        if (is_pk) bends.push_back(i);
    }
    for (int c : corners) if (c >= arm && c < n - arm) bends.push_back(c);
    for (int g : g1_pts) if (g >= arm && g < n - arm) bends.push_back(g);
    std::sort(bends.begin(), bends.end());
    // Deduplicate bends within 2 samples (1.0 px)
    std::vector<int> ubends;
    for (int b : bends) {
        if (ubends.empty() || b - ubends.back() > 2) ubends.push_back(b);
    }
    int m = int(ubends.size());
    if (m < 2) return;  // Single corner -> untouched!

    // Helper: cubic Hermite interpolation replacing pts[s_idx .. e_idx] using smooth entry/exit tangents
    auto hermite_smooth_span = [&](int s_idx, int e_idx, Vec2 t0, Vec2 t1) {
        s_idx = std::max(1, s_idx);
        e_idx = std::min(n - 2, e_idx);
        if (e_idx <= s_idx + 1) return;
        Vec2 p0 = pts[s_idx], p1 = pts[e_idx];
        double chord = norm(p1 - p0);
        double h_len = std::max(0.5, chord * 0.35);
        Vec2 m0 = h_len * t0;
        Vec2 m1 = h_len * t1;
        int span = e_idx - s_idx;
        for (int k = 1; k < span; ++k) {
            double u = double(k) / double(span);
            double u2 = u * u, u3 = u2 * u;
            double h00 = 2.0 * u3 - 3.0 * u2 + 1.0;
            double h10 = u3 - 2.0 * u2 + u;
            double h01 = -2.0 * u3 + 3.0 * u2;
            double h11 = u3 - u2;
            pts[s_idx + k] = {
                h00 * p0.x + h10 * m0.x + h01 * p1.x + h11 * m1.x,
                h00 * p0.y + h10 * m0.y + h01 * p1.y + h11 * m1.y
            };
            locked[s_idx + k] = 0;
        }
    };

    std::vector<uint8_t> drop_idx(n, 0);
    int k = 0;
    while (k + 1 < m) {
        int ia = ubends[k];
        int ib = ubends[k + 1];
        double span_px = double(ib - ia) * step_px;

        // Check if consecutive bends form a <=10px oscillation burst (require alternating-sign zigzag
        // so monotonic tightly-curved convex arcs like small heart lobes are NEVER chord-cut!)
        int end_k = k + 1;
        bool has_flip = (turn_sign[ia] * turn_sign[ib] < 0.0);
        if (span_px <= osc_span) {
            while (end_k + 1 < m && double(ubends[end_k + 1] - ubends[end_k]) * step_px <= osc_span
                   && double(ubends[end_k + 1] - ia) * step_px <= osc_burst_cap) {
                if (turn_sign[ubends[end_k]] * turn_sign[ubends[end_k + 1]] < 0.0) has_flip = true;
                end_k++;
            }
            ib = ubends[end_k];
            double burst_px = double(ib - ia) * step_px;
            // Strictly require alternating-sign zigzag AND forward alignment (`dot(v_in, v_out) >= 0.35`)
            // so two same-sign corners on a small block (e.g. rounded rectangle / U-turn) are NEVER chord-cut!
            if (has_flip) {
                int s_idx = std::max(1, ia - 4);
                int e_idx = std::min(n - 2, ib + 4);
                int ka = std::min(10, s_idx);
                int kb = std::min(10, (n - 1) - e_idx);
                Vec2 v_in = unit_vec(pts[s_idx] - pts[std::max(0, s_idx - std::max(2, ka))]);
                Vec2 v_out = unit_vec(pts[std::min(n - 1, e_idx + std::max(2, kb))] - pts[e_idx]);
                Vec2 ch_dir = unit_vec(pts[e_idx] - pts[s_idx]);
                double max_p = 0.0;
                for (int idx = s_idx; idx <= e_idx; ++idx) {
                    Vec2 d = pts[idx] - pts[s_idx];
                    double pd = std::abs(d.x * (-ch_dir.y) + d.y * ch_dir.x);
                    if (pd > max_p) max_p = pd;
                }
                if (dot(v_in, v_out) >= 0.35 && max_p <= 2.2) {
                    for (int idx = s_idx; idx <= e_idx; ++idx) drop_idx[idx] = 1;
                    hermite_smooth_span(s_idx, e_idx, v_in, v_out);
                    k = end_k + 1;
                    continue;
                }
            }
            if (burst_px <= osc_span) {
                // Close double-bend with deep bulge (> 2.2px) or same-sign U-turn: NEVER chord-cut;
                // follow the original path with non-inflating Taubin fairing into a smooth circular-arc corner.
                int s_idx = std::max(1, ia - 3);
                int e_idx = std::min(n - 2, ib + 3);
                if (e_idx - s_idx >= 4) {
                    for (int idx = ia; idx <= ib; ++idx) drop_idx[idx] = 1;
                    std::vector<Vec2> tmp(e_idx - s_idx + 1);
                    for (int it = 0; it < 3; ++it) {
                        for (double w_t : {0.30, -0.30}) {
                            for (int idx = s_idx; idx <= e_idx; ++idx) tmp[idx - s_idx] = pts[idx];
                            for (int idx = s_idx + 1; idx < e_idx; ++idx) {
                                if (locked[idx] && !drop_idx[idx]) continue;
                                Vec2 avg = (tmp[idx - 1 - s_idx] + tmp[idx + 1 - s_idx]) * 0.5;
                                pts[idx] = tmp[idx - s_idx] + (avg - tmp[idx - s_idx]) * w_t;
                            }
                        }
                    }
                    k = end_k + 1;
                    continue;
                }
            }
        }

        // Check parallel-offset rule for double-corner span with alternating turns & smooth before/after trajectory
        if (span_px <= osc_par_cap && (turn_sign[ia] * turn_sign[ib] < 0.0)) {
            int s_idx = std::max(1, ia - 3);
            int e_idx = std::min(n - 2, ib + 3);
            double lead_in_px = double(s_idx) * step_px;
            double lead_out_px = double((n - 1) - e_idx) * step_px;
            if (lead_in_px >= 3.0 && lead_out_px >= 3.0) {
                int ka = std::min(12, std::max(4, s_idx));
                int kb = std::min(12, std::max(4, (n - 1) - e_idx));
                Vec2 v_in = unit_vec(pts[s_idx] - pts[s_idx - ka]);
                Vec2 v_out = unit_vec(pts[e_idx + kb] - pts[e_idx]);
                if (dot(v_in, v_out) >= 0.45) {
                    // Check max perpendicular offset of middle span relative to smooth lead-in/lead-out direction
                    Vec2 v_avg = unit_vec(v_in + v_out);
                    Vec2 p_ref = pts[s_idx];
                    double max_perp = 0.0;
                    for (int idx = ia; idx <= ib; ++idx) {
                        Vec2 d = pts[idx] - p_ref;
                        double pd = std::abs(d.x * (-v_avg.y) + d.y * v_avg.x);
                        if (pd > max_perp) max_perp = pd;
                    }
                    if (max_perp <= 2.2) {
                        for (int idx = s_idx; idx <= e_idx; ++idx) drop_idx[idx] = 1;
                        hermite_smooth_span(s_idx, e_idx, v_in, v_out);
                        k += 2;
                        continue;
                    }
                }
            }
        }
        k += 1;
    }

    corners.erase(std::remove_if(corners.begin(), corners.end(), [&](int c) { return drop_idx[c] != 0; }), corners.end());
    g1_pts.erase(std::remove_if(g1_pts.begin(), g1_pts.end(), [&](int g) { return drop_idx[g] != 0; }), g1_pts.end());
    for (int i = 1; i < n - 1; ++i) {
        if (drop_idx[i]) locked[i] = 0;
    }
}

inline void fit_shared_open_chain_cpp(
    const std::vector<Vec2>& pts_1x,
    const float* v4_corner,
    int w_1x, int h_1x, double tol,
    const float* hm_1x,
    const V4FieldPtrs* v4,
    bool touches_bg, double rf_luma, double lf_luma,
    std::vector<PSeg>& out_segs, bool& out_snapped
) {
    out_segs.clear();
    out_snapped = false;
    if (pts_1x.size() < 2) return;
    Vec2 p_start = pts_1x.front(), p_end = pts_1x.back();

    constexpr double eps = 1e-4;
    bool on_left = true, on_right = true, on_top = true, on_bot = true;
    for (const Vec2& p : pts_1x) {
        if (p.x > eps) on_left = false;
        if (p.x < w_1x - eps) on_right = false;
        if (p.y > eps) on_top = false;
        if (p.y < h_1x - eps) on_bot = false;
    }
    bool same_ends_tight = (std::abs(p_start.x - p_end.x) <= 1e-5 && std::abs(p_start.y - p_end.y) <= 1e-5);
    if ((on_left || on_right || on_top || on_bot) && !same_ends_tight) {
        PSeg s; s.kind = 0;
        s.c[0] = p_start; s.c[1] = p_end; s.c[2] = p_end; s.c[3] = p_end;
        out_segs.push_back(s);
        return;
    }

    auto s = chord_lengths_pts(pts_1x);
    double arc = s.back();
    bool is_teardrop = (std::abs(p_start.x - p_end.x) <= 1e-4 && std::abs(p_start.y - p_end.y) <= 1e-4);
    if (!is_teardrop && arc <= 1.35) {
        PSeg seg; seg.kind = 1;
        seg.c[0] = p_start;
        seg.c[1] = (1.0 / 3.0) * (2.0 * p_start + p_end);
        seg.c[2] = (1.0 / 3.0) * (p_start + 2.0 * p_end);
        seg.c[3] = p_end;
        out_segs.push_back(seg);
        return;
    }

    int n_u = std::max(5, int(std::llround(arc / 0.50)) + 1);
    std::vector<Vec2> uni(n_u);
    for (int i = 0; i < n_u; ++i) {
        Vec2 p = interp_xy_at((arc * double(i)) / double(n_u - 1), s, pts_1x);
        uni[i] = {std::clamp(p.x, 0.0, double(w_1x)), std::clamp(p.y, 0.0, double(h_1x))};
    }
    uni.front() = p_start; uni.back() = p_end;

    std::vector<uint8_t> pre_lk(n_u, 0);
    for (int i = 0; i < n_u; ++i) {
        if (uni[i].x <= 0.05 || uni[i].x >= w_1x - 0.05 || uni[i].y <= 0.05 || uni[i].y >= h_1x - 0.05) pre_lk[i] = 1;
    }
    pre_lk.front() = 1; pre_lk.back() = 1;

    auto uni_pre = taubin_fair_open_cpp(uni, pre_lk, 1, 0.24, -0.246);
    auto corners = detect_true_c0_corners_open_cpp(uni_pre, v4_corner, w_1x, h_1x);
    std::vector<int> g1_pts;
    if (v4 && arc >= 16.0) {
        g1_pts = detect_g1_transitions_cpp(uni_pre, v4->g1, v4->kappa_mag, w_1x, h_1x, corners, false);
    }

    std::vector<uint8_t> locked = pre_lk;
    for (int c : corners) locked[c] = 1;
    for (int g : g1_pts) locked[g] = 1;

    auto [uni_proj, snapped] = project_samples_onto_v4_crest_cpp(
        uni, locked, v4, w_1x, h_1x, false, false, true, touches_bg, rf_luma, lf_luma
    );
    out_snapped = snapped;
    smooth_trajectory_oscillations_open_cpp(uni_proj, locked, corners, g1_pts, arc / double(std::max(n_u - 1, 1)));
    auto faired = taubin_fair_open_cpp(uni_proj, locked, 4);
    faired.front() = p_start; faired.back() = p_end;

    double tol_c = std::min(tol, 0.22);
    const float* km_map = v4 ? v4->kappa_mag : nullptr;
    if (is_teardrop && corners.empty() && g1_pts.empty()) {
        faired = chord_state_lowpass_open_cpp(faired.data(), locked.data(), int(faired.size()), 2.6, 0.14, km_map, w_1x, h_1x);
        int nf = int(faired.size());
        int mid = nf / 2;
        int k_t = std::max(1, std::min(3, nf / 8));
        Vec2 mid_tan = unit_vec(faired[std::min(nf - 1, mid + k_t)] - faired[std::max(0, mid - k_t)]);
        Vec2 neg_mid{-mid_tan.x, -mid_tan.y};
        std::vector<PSeg> s1, s2;
        fit_g1_smooth_span_cpp(faired.data(), mid + 1, tol_c, -1.0, nullptr, &neg_mid, 1.6, s1);
        fit_g1_smooth_span_cpp(faired.data() + mid, nf - mid, tol_c, -1.0, &mid_tan, nullptr, 1.6, s2);
        out_segs = std::move(s1);
        out_segs.insert(out_segs.end(), s2.begin(), s2.end());
    } else {
        std::vector<BrkPt> brks = {{0, 0}};
        for (int c : corners) brks.push_back({c, 0});
        for (int g : g1_pts) brks.push_back({g, 1});
        std::sort(brks.begin() + 1, brks.end(), [](const BrkPt& a, const BrkPt& b) { return a.idx < b.idx; });
        brks.push_back({int(faired.size()) - 1, 0});
        out_segs = compile_breakpoint_spans_cpp(
            faired, locked, brks, v4, w_1x, h_1x,
            false, tol_c, 2.6, 0.14, 1.6, hm_1x, uni_proj
        );
    }

    if (!out_segs.empty()) {
        out_segs.front().c[0] = p_start;
        if (out_segs.back().kind == 0) out_segs.back().c[1] = p_end;
        else out_segs.back().c[3] = p_end;
    }
}

} // namespace lbvec

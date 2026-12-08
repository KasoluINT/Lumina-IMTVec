// Portable C++17 native accelerator for Lumina-IMTVec · Subpixel-Vec (v3.0.0).
// Built with `-target x86_64-windows-gnu -mcpu=x86_64 -O3 -std=c++17` (baseline x86-64, zero AVX/SIGILL).
//
// Accelerates:
//   1. Red-black checkerboard Potts MRF spatial regularization (`potts_mrf_refine_2x_c`)
//   2. Boundary-blocked anisotropic gradient diffusion (`diffuse_level_c`)
//   3. Exact planar half-edge graph extraction, smooth-first corner detection, bilinear 50%
//      subpixel iso-contour pull, and coupled smooth T-junction relaxation (`extract_planar_graph_c`)
//   4. Hierarchical multi-primitive shared-chain fitting (`L`, `A`, `Q`, `C`) with exact
//      analytical reversal and compact SVG path formatting (`fit_all_shared_chains_c`)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#ifdef _WIN32
#define LUMINA_EXPORT extern "C" __declspec(dllexport)
#else
#define LUMINA_EXPORT extern "C" __attribute__((visibility("default")))
#endif

namespace {

inline double clamp_d(double v, double lo, double hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline float clamp_f(float v, float lo, float hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline int clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

inline float bilinear_sample(const float* img, int h2, int w2, double xq, double yq) {
    double fx = clamp_d(xq - 0.5, 0.0, static_cast<double>(w2) - 1.001);
    double fy = clamp_d(yq - 0.5, 0.0, static_cast<double>(h2) - 1.001);
    int x0 = static_cast<int>(std::floor(fx));
    int y0 = static_cast<int>(std::floor(fy));
    double dx = fx - x0;
    double dy = fy - y0;
    int x1 = x0 + 1;
    int y1 = y0 + 1;
    double v00 = img[y0 * w2 + x0];
    double v01 = img[y0 * w2 + x1];
    double v10 = img[y1 * w2 + x0];
    double v11 = img[y1 * w2 + x1];
    return static_cast<float>(
        (1.0 - dx) * (1.0 - dy) * v00 +
        dx * (1.0 - dy) * v01 +
        (1.0 - dx) * dy * v10 +
        dx * dy * v11
    );
}

struct Vec2 {
    double x;
    double y;
};

void taubin_pass_2x(
    std::vector<Vec2>& cur,
    const std::vector<Vec2>& orig,
    bool is_closed,
    const std::vector<uint8_t>& pinned,
    int n_taubin,
    double max_disp_2x
) {
    const int n = static_cast<int>(cur.size());
    if (n <= 2) return;
    bool any_free = false;
    for (int i = 0; i < n; ++i) {
        if (!pinned[i]) { any_free = true; break; }
    }
    if (!any_free) return;

    const double steps[2] = {0.50, -0.47};
    const double max_d2 = max_disp_2x * max_disp_2x;
    std::vector<Vec2> tmp(n);

    if (is_closed) {
        const int m = n - 1;
        for (int it = 0; it < n_taubin; ++it) {
            for (int s = 0; s < 2; ++s) {
                const double w_step = steps[s];
                for (int i = 0; i < m; ++i) {
                    if (pinned[i]) {
                        tmp[i] = cur[i];
                        continue;
                    }
                    const Vec2& p_prev = cur[(i == 0) ? (m - 1) : (i - 1)];
                    const Vec2& p_next = cur[(i + 1 == m) ? 0 : (i + 1)];
                    double ax = 0.5 * (p_prev.x + p_next.x);
                    double ay = 0.5 * (p_prev.y + p_next.y);
                    double nx = cur[i].x + w_step * (ax - cur[i].x);
                    double ny = cur[i].y + w_step * (ay - cur[i].y);
                    double dx = nx - orig[i].x;
                    double dy = ny - orig[i].y;
                    double d2 = dx * dx + dy * dy;
                    if (d2 > max_d2) {
                        double sc = max_disp_2x / std::sqrt(d2);
                        nx = orig[i].x + dx * sc;
                        ny = orig[i].y + dy * sc;
                    }
                    tmp[i] = {nx, ny};
                }
                for (int i = 0; i < m; ++i) cur[i] = tmp[i];
                cur[m] = cur[0];
            }
        }
    } else {
        for (int it = 0; it < n_taubin; ++it) {
            for (int s = 0; s < 2; ++s) {
                const double w_step = steps[s];
                tmp[0] = cur[0];
                tmp[n - 1] = cur[n - 1];
                for (int i = 1; i < n - 1; ++i) {
                    if (pinned[i]) {
                        tmp[i] = cur[i];
                        continue;
                    }
                    double ax = 0.5 * (cur[i - 1].x + cur[i + 1].x);
                    double ay = 0.5 * (cur[i - 1].y + cur[i + 1].y);
                    double nx = cur[i].x + w_step * (ax - cur[i].x);
                    double ny = cur[i].y + w_step * (ay - cur[i].y);
                    double dx = nx - orig[i].x;
                    double dy = ny - orig[i].y;
                    double d2 = dx * dx + dy * dy;
                    if (d2 > max_d2) {
                        double sc = max_disp_2x / std::sqrt(d2);
                        nx = orig[i].x + dx * sc;
                        ny = orig[i].y + dy * sc;
                    }
                    tmp[i] = {nx, ny};
                }
                for (int i = 1; i < n - 1; ++i) cur[i] = tmp[i];
            }
        }
    }
}

void detect_corners_on_smoothed_2x(
    const std::vector<Vec2>& pts,
    bool is_closed,
    const float* cor_2x,
    int w2,
    int h2,
    std::vector<uint8_t>& corners
) {
    const int n = static_cast<int>(pts.size());
    corners.assign(n, 0);
    if (!is_closed && n > 0) {
        corners[0] = 1;
        corners[n - 1] = 1;
    }
    if (n < 9) return;

    for (int i = 0; i < n; ++i) {
        bool ox = (pts[i].x <= 0.05) || (pts[i].x >= static_cast<double>(w2) - 0.05);
        bool oy = (pts[i].y <= 0.05) || (pts[i].y >= static_cast<double>(h2) - 0.05);
        if (ox && oy) corners[i] = 1;
    }

    const int m = is_closed ? (n - 1) : n;
    const int k = 5;
    if (m < 2 * k + 1) {
        if (is_closed) corners[n - 1] = corners[0];
        return;
    }

    struct Cand {
        int pos;
        int idx;
        double score;
    };
    std::vector<Cand> cands;
    int pos_cnt = is_closed ? m : (m - 2 * k);

    for (int p = 0; p < pos_cnt; ++p) {
        int idx = is_closed ? p : (p + k);
        int i_prev = is_closed ? ((idx - k + m) % m) : (idx - k);
        int i_next = is_closed ? ((idx + k) % m) : (idx + k);
        double v1x = pts[idx].x - pts[i_prev].x;
        double v1y = pts[idx].y - pts[i_prev].y;
        double v2x = pts[i_next].x - pts[idx].x;
        double v2y = pts[i_next].y - pts[idx].y;
        double l1 = std::hypot(v1x, v1y);
        double l2 = std::hypot(v2x, v2y);
        double denom = std::max(l1 * l2, 1e-6);
        double cos_ang = (v1x * v2x + v1y * v2y) / denom;
        int ix = clamp_i(static_cast<int>(std::rint(pts[idx].x - 0.5)), 0, w2 - 1);
        int iy = clamp_i(static_cast<int>(std::rint(pts[idx].y - 0.5)), 0, h2 - 1);
        double v4_c = static_cast<double>(cor_2x[iy * w2 + ix]);
        if (cos_ang < 0.52 || (cos_ang < 0.76 && v4_c >= 0.36)) {
            double sc = (1.0 - clamp_d(cos_ang, -1.0, 1.0)) + 0.5 * v4_c;
            cands.push_back({p, idx, sc});
        }
    }

    if (!cands.empty()) {
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            return a.score > b.score;
        });
        std::vector<uint8_t> picked(pos_cnt, 0);
        for (const auto& c : cands) {
            int lo = std::max(0, c.pos - 5);
            int hi = std::min(pos_cnt, c.pos + 6);
            bool blocked = false;
            for (int q = lo; q < hi; ++q) {
                if (picked[q]) { blocked = true; break; }
            }
            if (!blocked) {
                picked[c.pos] = 1;
                corners[c.idx] = 1;
            }
        }
    }

    if (is_closed) corners[n - 1] = corners[0];
}

void subpixel_iso_pull_2x(
    std::vector<Vec2>& out,
    const std::vector<Vec2>& orig,
    bool is_closed,
    const std::vector<uint8_t>& pinned,
    const float* sr_gray_2x,
    int h2,
    int w2,
    double g_right,
    double g_left,
    bool has_both_g,
    double max_disp_2x,
    int n_steps
) {
    const int n = static_cast<int>(out.size());
    if (n <= 2 || !has_both_g) return;
    double diff_g = g_right - g_left;
    if (std::abs(diff_g) < 0.08) return;
    double g_target = 0.5 * (g_right + g_left);
    double sgn = diff_g > 0.0 ? 1.0 : -1.0;
    double min_deriv = 0.18 * std::abs(diff_g);
    double max_d2 = max_disp_2x * max_disp_2x;

    std::vector<Vec2> next_pts(n);
    for (int st = 0; st < n_steps; ++st) {
        next_pts = out;
        int i_start = is_closed ? 0 : 1;
        int i_end = is_closed ? (n - 1) : (n - 1);
        int m = n - 1;
        bool moved_any = false;
        for (int i = i_start; i < i_end; ++i) {
            if (pinned[i]) continue;
            const Vec2& p_prev = is_closed ? out[(i == 0) ? (m - 1) : (i - 1)] : out[i - 1];
            const Vec2& p_next = is_closed ? out[(i + 1 == m) ? 0 : (i + 1)] : out[i + 1];
            double tx = p_next.x - p_prev.x;
            double ty = p_next.y - p_prev.y;
            double tlen = std::hypot(tx, ty);
            if (tlen <= 1e-5) continue;
            double nx = -ty / tlen;
            double ny = tx / tlen;
            double px = out[i].x;
            double py = out[i].y;
            double g_cur = bilinear_sample(sr_gray_2x, h2, w2, px, py);
            double g_p = bilinear_sample(sr_gray_2x, h2, w2, px + 0.5 * nx, py + 0.5 * ny);
            double g_m = bilinear_sample(sr_gray_2x, h2, w2, px - 0.5 * nx, py - 0.5 * ny);
            double deriv = g_p - g_m;
            if (deriv * sgn < min_deriv) continue;
            double step = clamp_d((g_target - g_cur) / deriv, -0.45, 0.45);
            double cx = px + 0.55 * step * nx;
            double cy = py + 0.55 * step * ny;
            double dx = cx - orig[i].x;
            double dy = cy - orig[i].y;
            double d2 = dx * dx + dy * dy;
            if (d2 > max_d2) {
                double sc = max_disp_2x / std::sqrt(d2);
                cx = orig[i].x + dx * sc;
                cy = orig[i].y + dy * sc;
            }
            next_pts[i] = {cx, cy};
            moved_any = true;
        }
        out.swap(next_pts);
        if (is_closed) out[n - 1] = out[0];
        if (!moved_any) break;
    }
}

struct PlanarHandle {
    int n_regions = 0;
    int n_chains = 0;
    // Flat chain geometry
    std::vector<int32_t> chain_pt_offsets;   // size n_chains + 1
    std::vector<double> chain_pts_1x;        // size 2 * total_pts
    std::vector<uint8_t> chain_corners;      // size total_pts
    std::vector<int32_t> chain_reg_right;    // size n_chains
    std::vector<int32_t> chain_reg_left;     // size n_chains
    std::vector<uint8_t> chain_is_closed;    // size n_chains
    std::vector<uint8_t> chain_is_soft_grad; // size n_chains
    // Flat region loops:
    //   reg_loop_offsets[r..r+1] -> loop indices in loop_cid_offsets
    //   loop_cid_offsets[l..l+1] -> signed 1-based chain IDs in loop_cids
    std::vector<int32_t> reg_loop_offsets;   // size n_regions + 1
    std::vector<int32_t> loop_cid_offsets;   // size n_loops + 1
    std::vector<int32_t> loop_cids;          // size total_loop_cids
};

// ---------------- Multi-Primitive Curve Fitting (`L`, `A`, `Q`, `C`) ----------------

struct Prim {
    uint8_t kind;  // 0='L', 1='A', 2='Q', 3='C'
    int large_arc;
    int sweep;
    double v[6];
    // L: v[0]=x1, v[1]=y1
    // A: v[0]=R, v[1]=x1, v[2]=y1
    // Q: v[0]=cx, v[1]=cy, v[2]=x1, v[3]=y1
    // C: v[0]=c1x, v[1]=c1y, v[2]=c2x, v[3]=c2y, v[4]=x1, v[5]=y1
};

inline void append_fmt(std::string& out, double v) {
    char buf[32];
    int len = std::snprintf(buf, sizeof(buf), "%.2f", v);
    if (len <= 0) { out.push_back('0'); return; }
    // Strip trailing zeros after decimal point
    char* dot = nullptr;
    for (int i = 0; i < len; ++i) {
        if (buf[i] == '.') { dot = buf + i; break; }
    }
    if (dot) {
        while (len > 0 && buf[len - 1] == '0') --len;
        if (len > 0 && buf[len - 1] == '.') --len;
    }
    if (len == 2 && buf[0] == '-' && buf[1] == '0') {
        out.push_back('0');
        return;
    }
    out.append(buf, static_cast<size_t>(len));
}

void prims_to_svg_d(const std::vector<Prim>& prims, std::string& out) {
    for (const auto& p : prims) {
        if (p.kind == 0) {
            out.push_back('L');
            append_fmt(out, p.v[0]);
            out.push_back(' ');
            append_fmt(out, p.v[1]);
        } else if (p.kind == 1) {
            out.push_back('A');
            append_fmt(out, p.v[0]);
            out.push_back(' ');
            append_fmt(out, p.v[0]);
            out.append(" 0 ");
            out.push_back(p.large_arc ? '1' : '0');
            out.push_back(' ');
            out.push_back(p.sweep ? '1' : '0');
            out.push_back(' ');
            append_fmt(out, p.v[1]);
            out.push_back(' ');
            append_fmt(out, p.v[2]);
        } else if (p.kind == 2) {
            out.push_back('Q');
            append_fmt(out, p.v[0]);
            out.push_back(' ');
            append_fmt(out, p.v[1]);
            out.push_back(' ');
            append_fmt(out, p.v[2]);
            out.push_back(' ');
            append_fmt(out, p.v[3]);
        } else {
            out.push_back('C');
            append_fmt(out, p.v[0]);
            out.push_back(' ');
            append_fmt(out, p.v[1]);
            out.push_back(' ');
            append_fmt(out, p.v[2]);
            out.push_back(' ');
            append_fmt(out, p.v[3]);
            out.push_back(' ');
            append_fmt(out, p.v[4]);
            out.push_back(' ');
            append_fmt(out, p.v[5]);
        }
    }
}

void reverse_prims(Vec2 start_pt, const std::vector<Prim>& prims, Vec2& rev_start, std::vector<Prim>& rev) {
    rev.clear();
    if (prims.empty()) {
        rev_start = start_pt;
        return;
    }
    const size_t m = prims.size();
    std::vector<Vec2> pts(m + 1);
    pts[0] = start_pt;
    for (size_t i = 0; i < m; ++i) {
        const auto& p = prims[i];
        if (p.kind == 0) pts[i + 1] = {p.v[0], p.v[1]};
        else if (p.kind == 1) pts[i + 1] = {p.v[1], p.v[2]};
        else if (p.kind == 2) pts[i + 1] = {p.v[2], p.v[3]};
        else pts[i + 1] = {p.v[4], p.v[5]};
    }
    rev_start = pts[m];
    rev.reserve(m);
    for (size_t k = m; k-- > 0;) {
        const auto& p = prims[k];
        Vec2 pp = pts[k];
        Prim r{};
        r.kind = p.kind;
        if (p.kind == 0) {
            r.v[0] = pp.x; r.v[1] = pp.y;
        } else if (p.kind == 1) {
            r.large_arc = p.large_arc;
            r.sweep = 1 - p.sweep;
            r.v[0] = p.v[0]; r.v[1] = pp.x; r.v[2] = pp.y;
        } else if (p.kind == 2) {
            r.v[0] = p.v[0]; r.v[1] = p.v[1]; r.v[2] = pp.x; r.v[3] = pp.y;
        } else {
            r.v[0] = p.v[2]; r.v[1] = p.v[3]; r.v[2] = p.v[0]; r.v[3] = p.v[1]; r.v[4] = pp.x; r.v[5] = pp.y;
        }
        rev.push_back(r);
    }
}

bool try_fit_line(const Vec2* pts, int n, double tol, int& worst_idx) {
    if (n <= 2) { worst_idx = 0; return true; }
    Vec2 p0 = pts[0], p1 = pts[n - 1];
    double vx = p1.x - p0.x, vy = p1.y - p0.y;
    double L2 = vx * vx + vy * vy;
    double max_d = -1.0;
    int wi = 1;
    for (int i = 1; i < n - 1; ++i) {
        double wx = pts[i].x - p0.x, wy = pts[i].y - p0.y;
        double d;
        if (L2 <= 1e-12) {
            d = std::hypot(wx, wy);
        } else {
            double t = clamp_d((wx * vx + wy * vy) / L2, 0.0, 1.0);
            double px = p0.x + t * vx;
            double py = p0.y + t * vy;
            d = std::hypot(pts[i].x - px, pts[i].y - py);
        }
        if (d > max_d) { max_d = d; wi = i; }
    }
    worst_idx = wi;
    return max_d <= tol;
}

bool try_fit_arc(const Vec2* pts, int n, double tol, Prim& out_p) {
    if (n < 4) return false;
    Vec2 p0 = pts[0], p1 = pts[n - 1];
    double cx = p1.x - p0.x, cy = p1.y - p0.y;
    double L = std::hypot(cx, cy);
    if (L < 1.2) return false;
    double midx = 0.5 * (p0.x + p1.x), midy = 0.5 * (p0.y + p1.y);
    double ux = -cy / L, uy = cx / L;
    double half_L2 = 0.25 * L * L;

    double denom = 0.0, numer = 0.0;
    for (int i = 1; i < n - 1; ++i) {
        double rx = pts[i].x - midx, ry = pts[i].y - midy;
        double alpha = rx * ux + ry * uy;
        double rho2 = rx * rx + ry * ry;
        denom += alpha * alpha;
        numer += alpha * (rho2 - half_L2);
    }
    denom *= 2.0;
    if (denom <= 1e-8) return false;
    double d_c = numer / denom;
    double R = std::hypot(0.5 * L, d_c);
    if (R < 1.0 || R > 1500.0) return false;

    double ox = midx + d_c * ux, oy = midy + d_c * uy;
    for (int i = 1; i < n - 1; ++i) {
        double re = std::abs(std::hypot(pts[i].x - ox, pts[i].y - oy) - R);
        if (re > tol) return false;
    }

    double prev_a = std::atan2(pts[0].y - oy, pts[0].x - ox);
    double tot_a = 0.0;
    double min_da = 1e9, max_da = -1e9;
    for (int i = 1; i < n; ++i) {
        double cur_a = std::atan2(pts[i].y - oy, pts[i].x - ox);
        double da = cur_a - prev_a;
        da = std::atan2(std::sin(da), std::cos(da));
        tot_a += da;
        if (da < min_da) min_da = da;
        if (da > max_da) max_da = da;
        prev_a = cur_a;
    }
    if (std::abs(tot_a) < 0.08 || std::abs(tot_a) > 2.88) return false;
    if (tot_a > 0.0 && min_da < -0.18) return false;
    if (tot_a < 0.0 && max_da > 0.18) return false;

    out_p.kind = 1;
    out_p.large_arc = 0;
    out_p.sweep = (tot_a > 0.0) ? 1 : 0;
    out_p.v[0] = R;
    out_p.v[1] = p1.x;
    out_p.v[2] = p1.y;
    return true;
}

void compute_chord_t(const Vec2* pts, int n, std::vector<double>& t) {
    t.resize(n);
    t[0] = 0.0;
    double acc = 0.0;
    for (int i = 1; i < n; ++i) {
        acc += std::hypot(pts[i].x - pts[i - 1].x, pts[i].y - pts[i - 1].y);
        t[i] = acc;
    }
    if (acc <= 1e-9) {
        for (int i = 0; i < n; ++i) t[i] = static_cast<double>(i) / std::max(n - 1, 1);
    } else {
        double inv = 1.0 / acc;
        for (int i = 1; i < n; ++i) t[i] *= inv;
    }
}

bool try_fit_quad(const Vec2* pts, int n, double tol, const std::vector<double>& t, Prim& out_p, int& worst_idx) {
    if (n < 3) { worst_idx = 1; return false; }
    Vec2 p0 = pts[0], p1 = pts[n - 1];
    double denom = 0.0, rx = 0.0, ry = 0.0;
    for (int i = 1; i < n - 1; ++i) {
        double ti = t[i], tm = 1.0 - ti;
        double b1 = 2.0 * tm * ti;
        double b0 = tm * tm, b2 = ti * ti;
        denom += b1 * b1;
        rx += b1 * (pts[i].x - b0 * p0.x - b2 * p1.x);
        ry += b1 * (pts[i].y - b0 * p0.y - b2 * p1.y);
    }
    if (denom <= 1e-8) { worst_idx = n / 2; return false; }
    double cx = rx / denom, cy = ry / denom;
    double cl = std::max(std::hypot(p1.x - p0.x, p1.y - p0.y), 1.0);
    if (std::hypot(cx - p0.x, cy - p0.y) > 2.5 * cl + 4.0) { worst_idx = n / 2; return false; }

    double max_e = -1.0;
    int wi = 1;
    for (int i = 1; i < n - 1; ++i) {
        double ti = t[i], tm = 1.0 - ti;
        double b0 = tm * tm, b1 = 2.0 * tm * ti, b2 = ti * ti;
        double ex = b0 * p0.x + b1 * cx + b2 * p1.x;
        double ey = b0 * p0.y + b1 * cy + b2 * p1.y;
        double e = std::hypot(ex - pts[i].x, ey - pts[i].y);
        if (e > max_e) { max_e = e; wi = i; }
    }
    worst_idx = wi;
    if (max_e <= tol) {
        out_p.kind = 2;
        out_p.v[0] = cx; out_p.v[1] = cy; out_p.v[2] = p1.x; out_p.v[3] = p1.y;
        return true;
    }
    return false;
}

bool try_fit_cubic(const Vec2* pts, int n, double tol, const std::vector<double>& t, Prim& out_p, int& worst_idx) {
    if (n < 4) { worst_idx = n / 2; return false; }
    Vec2 p0 = pts[0], p1 = pts[n - 1];
    double a11 = 0.0, a12 = 0.0, a22 = 0.0;
    double r1x = 0.0, r1y = 0.0, r2x = 0.0, r2y = 0.0;
    for (int i = 1; i < n - 1; ++i) {
        double ti = t[i], tm = 1.0 - ti;
        double b0 = tm * tm * tm;
        double b1 = 3.0 * tm * tm * ti;
        double b2 = 3.0 * tm * ti * ti;
        double b3 = ti * ti * ti;
        a11 += b1 * b1;
        a12 += b1 * b2;
        a22 += b2 * b2;
        double dx = pts[i].x - b0 * p0.x - b3 * p1.x;
        double dy = pts[i].y - b0 * p0.y - b3 * p1.y;
        r1x += b1 * dx; r1y += b1 * dy;
        r2x += b2 * dx; r2y += b2 * dy;
    }
    double det = a11 * a22 - a12 * a12;
    if (std::abs(det) <= 1e-8) { worst_idx = n / 2; return false; }
    double inv = 1.0 / det;
    double c1x = (a22 * r1x - a12 * r2x) * inv;
    double c1y = (a22 * r1y - a12 * r2y) * inv;
    double c2x = (-a12 * r1x + a11 * r2x) * inv;
    double c2y = (-a12 * r1y + a11 * r2y) * inv;

    double cl = std::max(std::hypot(p1.x - p0.x, p1.y - p0.y), 1.0);
    double lim = 2.5 * cl + 4.0;
    if (std::hypot(c1x - p0.x, c1y - p0.y) > lim || std::hypot(c2x - p1.x, c2y - p1.y) > lim) {
        worst_idx = n / 2;
        return false;
    }

    double max_e = -1.0;
    int wi = 1;
    for (int i = 1; i < n - 1; ++i) {
        double ti = t[i], tm = 1.0 - ti;
        double b0 = tm * tm * tm;
        double b1 = 3.0 * tm * tm * ti;
        double b2 = 3.0 * tm * ti * ti;
        double b3 = ti * ti * ti;
        double ex = b0 * p0.x + b1 * c1x + b2 * c2x + b3 * p1.x;
        double ey = b0 * p0.y + b1 * c1y + b2 * c2y + b3 * p1.y;
        double e = std::hypot(ex - pts[i].x, ey - pts[i].y);
        if (e > max_e) { max_e = e; wi = i; }
    }
    worst_idx = wi;
    if (max_e <= tol) {
        out_p.kind = 3;
        out_p.v[0] = c1x; out_p.v[1] = c1y;
        out_p.v[2] = c2x; out_p.v[3] = c2y;
        out_p.v[4] = p1.x; out_p.v[5] = p1.y;
        return true;
    }
    return false;
}

void fit_smooth_seg(const Vec2* pts, int n, double tol, int depth, std::vector<Prim>& out) {
    if (n <= 1) return;
    if (n == 2) {
        Prim p{}; p.kind = 0; p.v[0] = pts[1].x; p.v[1] = pts[1].y;
        out.push_back(p);
        return;
    }
    int wi_l = 1;
    if (try_fit_line(pts, n, tol, wi_l)) {
        Prim p{}; p.kind = 0; p.v[0] = pts[n - 1].x; p.v[1] = pts[n - 1].y;
        out.push_back(p);
        return;
    }
    Prim pa{};
    if (try_fit_arc(pts, n, tol, pa)) {
        out.push_back(pa);
        return;
    }
    std::vector<double> t;
    compute_chord_t(pts, n, t);
    Prim pq{};
    int wi_q = n / 2;
    if (try_fit_quad(pts, n, tol, t, pq, wi_q)) {
        out.push_back(pq);
        return;
    }
    Prim pc{};
    int wi_c = n / 2;
    if (try_fit_cubic(pts, n, tol, t, pc, wi_c)) {
        out.push_back(pc);
        return;
    }
    if (depth >= 14 || n <= 3) {
        for (int k = 1; k < n; ++k) {
            Prim p{}; p.kind = 0; p.v[0] = pts[k].x; p.v[1] = pts[k].y;
            out.push_back(p);
        }
        return;
    }
    int split = (n >= 4) ? wi_c : wi_q;
    if (split <= 0 || split >= n - 1) split = n / 2;
    fit_smooth_seg(pts, split + 1, tol, depth + 1, out);
    fit_smooth_seg(pts + split, n - split, tol, depth + 1, out);
}

struct FitHandle {
    int n_chains = 0;
    int64_t cmd_counts[4] = {0, 0, 0, 0}; // L, A, Q, C
    std::vector<double> fwd_starts;       // 2 * n_chains
    std::vector<double> rev_starts;       // 2 * n_chains
    std::vector<int32_t> fwd_str_offsets; // n_chains + 1
    std::vector<int32_t> rev_str_offsets; // n_chains + 1
    std::string fwd_buf;
    std::string rev_buf;
};

}  // namespace

// =========================================================================
// EXPORT 1: Red-Black Checkerboard Potts MRF Spatial Smoother
// =========================================================================
LUMINA_EXPORT void potts_mrf_refine_2x_c(
    int32_t* grid,
    const float* lab_w,   // (h2, w2, 3)
    const float* pal_w,   // (n_pal, 3)
    const float* bnd_2x,  // (h2, w2)
    int h2,
    int w2,
    int n_pal,
    float lam_flat,
    float lam_edge,
    int n_iters
) {
    if (h2 < 3 || w2 < 3 || n_pal <= 1) return;
    for (int it = 0; it < n_iters; ++it) {
        for (int parity = 0; parity < 2; ++parity) {
            for (int y = 1; y < h2 - 1; ++y) {
                int x_start = 1 + ((y + 1 + parity) & 1);
                const int row = y * w2;
                for (int x = x_start; x < w2 - 1; x += 2) {
                    const int idx = row + x;
                    int32_t c0 = grid[idx];
                    int32_t u = grid[idx - w2];
                    int32_t d = grid[idx + w2];
                    int32_t lf = grid[idx - 1];
                    int32_t rt = grid[idx + 1];
                    if (c0 == u && c0 == d && c0 == lf && c0 == rt) continue;

                    float b = bnd_2x[idx];
                    float t_b = clamp_f((b - 0.22f) / 0.23f, 0.0f, 1.0f);
                    float lam = lam_flat * (1.0f - t_b) + lam_edge * t_b;

                    const float p0 = lab_w[idx * 3 + 0];
                    const float p1 = lab_w[idx * 3 + 1];
                    const float p2 = lab_w[idx * 3 + 2];

                    int32_t cands[5] = {c0, u, d, lf, rt};
                    int32_t best_lbl = c0;
                    float best_e = 1e30f;

                    for (int k = 0; k < 5; ++k) {
                        int32_t cand = cands[k];
                        // Skip duplicate candidates
                        bool dup = false;
                        for (int j = 0; j < k; ++j) {
                            if (cands[j] == cand) { dup = true; break; }
                        }
                        if (dup) continue;
                        const float* pw = pal_w + cand * 3;
                        float d0 = p0 - pw[0];
                        float d1 = p1 - pw[1];
                        float d2 = p2 - pw[2];
                        float dis = static_cast<float>((u != cand) + (d != cand) + (lf != cand) + (rt != cand));
                        float e = d0 * d0 + d1 * d1 + d2 * d2 + lam * dis;
                        if (e < best_e) {
                            best_e = e;
                            best_lbl = cand;
                        }
                    }
                    grid[idx] = best_lbl;
                }
            }
        }
    }
}

// =========================================================================
// EXPORT 2: Boundary-Blocked Conductance Diffusion
// =========================================================================
LUMINA_EXPORT void diffuse_level_c(
    float* img,          // (h, w, 3) modified in-place
    const float* bnd,    // (h, w)
    int h,
    int w,
    int n_iters,
    float sigma_b,
    float sigma_c
) {
    if (h < 2 || w < 2) return;
    const float inv_sb2 = 1.0f / (sigma_b * sigma_b);
    const float inv_2sc2 = 1.0f / (2.0f * sigma_c * sigma_c);
    const float dt = 0.22f;

    std::vector<float> gb_h(static_cast<size_t>(h - 1) * w);
    std::vector<float> gb_v(static_cast<size_t>(h) * (w - 1));
    for (int y = 0; y < h - 1; ++y) {
        for (int x = 0; x < w; ++x) {
            float bh = std::max(bnd[y * w + x], bnd[(y + 1) * w + x]);
            gb_h[y * w + x] = std::exp(-(bh * bh) * inv_sb2);
        }
    }
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w - 1; ++x) {
            float bv = std::max(bnd[y * w + x], bnd[y * w + x + 1]);
            gb_v[y * (w - 1) + x] = std::exp(-(bv * bv) * inv_sb2);
        }
    }

    std::vector<float> acc(static_cast<size_t>(h) * w * 3);
    for (int it = 0; it < n_iters; ++it) {
        std::fill(acc.begin(), acc.end(), 0.0f);
        // Vertical differences (y -> y+1)
        for (int y = 0; y < h - 1; ++y) {
            for (int x = 0; x < w; ++x) {
                int i0 = (y * w + x) * 3;
                int i1 = ((y + 1) * w + x) * 3;
                float d0 = img[i1 + 0] - img[i0 + 0];
                float d1 = img[i1 + 1] - img[i0 + 1];
                float d2 = img[i1 + 2] - img[i0 + 2];
                float g = dt * gb_h[y * w + x] * std::exp(-(d0 * d0 + d1 * d1 + d2 * d2) * inv_2sc2);
                acc[i0 + 0] += g * d0; acc[i0 + 1] += g * d1; acc[i0 + 2] += g * d2;
                acc[i1 + 0] -= g * d0; acc[i1 + 1] -= g * d1; acc[i1 + 2] -= g * d2;
            }
        }
        // Horizontal differences (x -> x+1)
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w - 1; ++x) {
                int i0 = (y * w + x) * 3;
                int i1 = (y * w + x + 1) * 3;
                float d0 = img[i1 + 0] - img[i0 + 0];
                float d1 = img[i1 + 1] - img[i0 + 1];
                float d2 = img[i1 + 2] - img[i0 + 2];
                float g = dt * gb_v[y * (w - 1) + x] * std::exp(-(d0 * d0 + d1 * d1 + d2 * d2) * inv_2sc2);
                acc[i0 + 0] += g * d0; acc[i0 + 1] += g * d1; acc[i0 + 2] += g * d2;
                acc[i1 + 0] -= g * d0; acc[i1 + 1] -= g * d1; acc[i1 + 2] -= g * d2;
            }
        }
        const size_t tot = acc.size();
        for (size_t i = 0; i < tot; ++i) img[i] += acc[i];
    }
}

// =========================================================================
// EXPORT 3: Exact Planar Half-Edge Graph + Adaptive Subpixel & T-Junction Relaxation
// =========================================================================
LUMINA_EXPORT void* extract_planar_graph_c(
    const int32_t* reg_2x,     // (h2, w2)
    const float* sr_gray_2x,   // (h2, w2)
    const float* cor_2x,       // (h2, w2)
    const float* bnd_2x,       // (h2, w2)
    const float* reg_gray,     // (n_reg,) or nullptr
    const float* reg_plab,     // (n_reg, 3) or nullptr
    int h2,
    int w2,
    int n_reg,
    int n_taubin
) {
    auto* H = new PlanarHandle();
    H->n_regions = n_reg;
    const int64_t stride = static_cast<int64_t>(w2) + 1;
    const int64_t n_verts = static_cast<int64_t>(h2 + 1) * stride;

    // 1. Collect all directed crack half-edges + compute region areas & undirected vertex degrees
    struct HalfEdge {
        int64_t u;
        int64_t v;
        int32_t rr;
        int32_t rl;
    };
    std::vector<HalfEdge> hes;
    hes.reserve(static_cast<size_t>(w2 + h2) * 8);
    std::vector<int64_t> reg_areas(n_reg, 0);
    std::vector<int32_t> deg(static_cast<size_t>(n_verts), 0);

    for (int y = 0; y < h2; ++y) {
        const int32_t* row = reg_2x + static_cast<size_t>(y) * w2;
        for (int x = 0; x < w2; ++x) {
            reg_areas[row[x]]++;
        }
    }

    // Interior horizontal seams between y and y+1
    for (int y = 0; y < h2 - 1; ++y) {
        const int32_t* r_top = reg_2x + static_cast<size_t>(y) * w2;
        const int32_t* r_bot = reg_2x + static_cast<size_t>(y + 1) * w2;
        int64_t y_c = static_cast<int64_t>(y + 1) * stride;
        for (int x = 0; x < w2; ++x) {
            if (r_top[x] != r_bot[x]) {
                int64_t va = y_c + x;
                int64_t vb = y_c + x + 1;
                hes.push_back({va, vb, r_bot[x], r_top[x]});
                hes.push_back({vb, va, r_top[x], r_bot[x]});
                deg[va]++;
                deg[vb]++;
            }
        }
    }
    // Interior vertical seams between x and x+1
    for (int y = 0; y < h2; ++y) {
        const int32_t* row = reg_2x + static_cast<size_t>(y) * w2;
        int64_t y0 = static_cast<int64_t>(y) * stride;
        int64_t y1 = static_cast<int64_t>(y + 1) * stride;
        for (int x = 0; x < w2 - 1; ++x) {
            if (row[x] != row[x + 1]) {
                int64_t va = y0 + (x + 1);
                int64_t vb = y1 + (x + 1);
                hes.push_back({vb, va, row[x + 1], row[x]});
                hes.push_back({va, vb, row[x], row[x + 1]});
                deg[va]++;
                deg[vb]++;
            }
        }
    }
    // 4 outer borders (each undirected edge counted once in deg!)
    for (int x = 0; x < w2; ++x) {
        int64_t va = x, vb = x + 1;
        hes.push_back({va, vb, reg_2x[x], -1});
        deg[va]++; deg[vb]++;

        int64_t ba = static_cast<int64_t>(h2) * stride + x + 1;
        int64_t bb = static_cast<int64_t>(h2) * stride + x;
        hes.push_back({ba, bb, reg_2x[static_cast<size_t>(h2 - 1) * w2 + x], -1});
        deg[ba]++; deg[bb]++;
    }
    for (int y = 0; y < h2; ++y) {
        int64_t la = static_cast<int64_t>(y + 1) * stride;
        int64_t lb = static_cast<int64_t>(y) * stride;
        hes.push_back({la, lb, reg_2x[static_cast<size_t>(y) * w2], -1});
        deg[la]++; deg[lb]++;

        int64_t ra = static_cast<int64_t>(y) * stride + w2;
        int64_t rb = static_cast<int64_t>(y + 1) * stride + w2;
        hes.push_back({ra, rb, reg_2x[static_cast<size_t>(y) * w2 + (w2 - 1)], -1});
        deg[ra]++; deg[rb]++;
    }

    const int n_he = static_cast<int>(hes.size());
    std::vector<uint8_t> is_junc(static_cast<size_t>(n_verts), 0);
    for (int64_t v = 0; v < n_verts; ++v) {
        if (deg[v] != 2) is_junc[v] = 1;
    }
    is_junc[0] = 1;
    is_junc[w2] = 1;
    is_junc[static_cast<int64_t>(h2) * stride] = 1;
    is_junc[static_cast<int64_t>(h2) * stride + w2] = 1;

    // 2. Build twin lookup & CSR outgoing half-edges sorted by (r_right, u)
    // Interior half-edges were pushed in exact twin pairs (2k, 2k+1) before borders!
    std::vector<int32_t> twin(n_he, -1);
    const int n_border_he = 2 * (w2 + h2);
    const int n_int_he = n_he - n_border_he;
    for (int i = 0; i < n_int_he; i += 2) {
        twin[i] = i + 1;
        twin[i + 1] = i;
    }

    // Group half-edges by region r_right using CSR
    std::vector<int32_t> reg_he_cnt(n_reg, 0);
    for (int i = 0; i < n_he; ++i) reg_he_cnt[hes[i].rr]++;
    std::vector<int32_t> reg_he_off(n_reg + 1, 0);
    for (int r = 0; r < n_reg; ++r) reg_he_off[r + 1] = reg_he_off[r] + reg_he_cnt[r];
    std::vector<int32_t> reg_he_idx(n_he);
    std::vector<int32_t> cursor = reg_he_off;
    for (int i = 0; i < n_he; ++i) {
        reg_he_idx[cursor[hes[i].rr]++] = i;
    }

    auto dir_code = [stride](int64_t u_id, int64_t v_id) -> int {
        int64_t diff = v_id - u_id;
        if (diff == 1) return 0;
        if (diff == stride) return 1;
        if (diff == -1) return 2;
        return 3;
    };

    // 3. Trace clockwise loops per region & split at junctions into deduplicated shared chains
    struct RawChain {
        std::vector<int64_t> vids;
        int32_t r_right;
        int32_t r_left;
        bool is_closed;
    };
    std::vector<RawChain> raw_chains;
    std::vector<int32_t> he_to_signed_cid(n_he, 0);
    std::vector<uint8_t> he_used(n_he, 0);
    std::vector<std::vector<std::vector<int32_t>>> region_loops(n_reg);

    // Reusable per-region outgoing vertex map (u_vid -> up to 2 half-edges!)
    // Since each region on a 4-connected grid has at most 2 outgoing crack edges from any vertex,
    // a tiny hash map per region is blazing fast.
    std::unordered_map<int64_t, std::pair<int32_t, int32_t>> out_map;

    for (int r_id = 0; r_id < n_reg; ++r_id) {
        int s0_r = reg_he_off[r_id];
        int s1_r = reg_he_off[r_id + 1];
        if (s0_r == s1_r) continue;
        out_map.clear();
        out_map.reserve(static_cast<size_t>(s1_r - s0_r) * 2);
        for (int p = s0_r; p < s1_r; ++p) {
            int he_i = reg_he_idx[p];
            int64_t u_i = hes[he_i].u;
            auto it = out_map.find(u_i);
            if (it == out_map.end()) {
                out_map.emplace(u_i, std::make_pair(he_i, -1));
            } else {
                it->second.second = he_i;
            }
        }

        for (int p = s0_r; p < s1_r; ++p) {
            int start_he = reg_he_idx[p];
            if (he_used[start_he]) continue;
            std::vector<int32_t> loop_hes;
            int cur_he = start_he;
            while (!he_used[cur_he]) {
                he_used[cur_he] = 1;
                loop_hes.push_back(cur_he);
                int64_t cur_v = hes[cur_he].v;
                auto it = out_map.find(cur_v);
                if (it == out_map.end()) break;
                int c0 = it->second.first;
                int c1 = it->second.second;
                if (c1 < 0) {
                    cur_he = c0;
                } else {
                    int in_d = dir_code(hes[cur_he].u, cur_v);
                    int best_he = -1;
                    int best_rank = 99;
                    int cands[2] = {c0, c1};
                    for (int k = 0; k < 2; ++k) {
                        int ch = cands[k];
                        if (he_used[ch]) continue;
                        int out_d = dir_code(cur_v, hes[ch].v);
                        int rel = (out_d - in_d) & 3;
                        int rank = (rel == 1) ? 0 : ((rel == 0) ? 1 : ((rel == 3) ? 2 : 3));
                        if (rank < best_rank) {
                            best_rank = rank;
                            best_he = ch;
                        }
                    }
                    if (best_he < 0) break;
                    cur_he = best_he;
                }
            }
            if (loop_hes.empty()) continue;

            std::vector<int> j_pos;
            for (int idx = 0; idx < static_cast<int>(loop_hes.size()); ++idx) {
                if (is_junc[hes[loop_hes[idx]].u]) j_pos.push_back(idx);
            }
            std::vector<int32_t> signed_seq;
            if (j_pos.empty()) {
                int existing = he_to_signed_cid[loop_hes[0]];
                if (existing != 0) {
                    signed_seq.push_back(existing);
                } else {
                    int32_t cid = static_cast<int32_t>(raw_chains.size()) + 1;
                    RawChain rc;
                    rc.vids.reserve(loop_hes.size() + 1);
                    for (int h : loop_hes) rc.vids.push_back(hes[h].u);
                    rc.vids.push_back(hes[loop_hes[0]].u);
                    rc.r_right = r_id;
                    rc.r_left = hes[loop_hes[0]].rl;
                    rc.is_closed = true;
                    raw_chains.push_back(std::move(rc));
                    for (int h : loop_hes) {
                        he_to_signed_cid[h] = cid;
                        int tw = twin[h];
                        if (tw >= 0) he_to_signed_cid[tw] = -cid;
                    }
                    signed_seq.push_back(cid);
                }
            } else {
                const int L = static_cast<int>(loop_hes.size());
                const int s0 = j_pos[0];
                std::vector<int32_t> rot(L);
                for (int i = 0; i < L; ++i) rot[i] = loop_hes[(s0 + i) % L];
                std::vector<int> seg_starts;
                for (int i = 0; i < L; ++i) {
                    if (is_junc[hes[rot[i]].u]) seg_starts.push_back(i);
                }
                seg_starts.push_back(L);
                for (size_t ks = 0; ks + 1 < seg_starts.size(); ++ks) {
                    int a = seg_starts[ks], b = seg_starts[ks + 1];
                    if (b <= a) continue;
                    int existing = he_to_signed_cid[rot[a]];
                    if (existing != 0) {
                        signed_seq.push_back(existing);
                    } else {
                        int32_t cid = static_cast<int32_t>(raw_chains.size()) + 1;
                        RawChain rc;
                        rc.vids.reserve(static_cast<size_t>(b - a + 1));
                        for (int i = a; i < b; ++i) rc.vids.push_back(hes[rot[i]].u);
                        rc.vids.push_back(hes[rot[b - 1]].v);
                        rc.r_right = r_id;
                        rc.r_left = hes[rot[a]].rl;
                        rc.is_closed = false;
                        raw_chains.push_back(std::move(rc));
                        for (int i = a; i < b; ++i) {
                            int h = rot[i];
                            he_to_signed_cid[h] = cid;
                            int tw = twin[h];
                            if (tw >= 0) he_to_signed_cid[tw] = -cid;
                        }
                        signed_seq.push_back(cid);
                    }
                }
            }
            if (!signed_seq.empty()) {
                region_loops[r_id].push_back(std::move(signed_seq));
            }
        }
    }

    // 4. Adaptive relaxation per shared chain
    const int n_chains = static_cast<int>(raw_chains.size());
    const double max_disp = 0.85;
    std::vector<std::vector<Vec2>> chain_orig(n_chains);
    std::vector<std::vector<Vec2>> chain_pts(n_chains);
    std::vector<std::vector<uint8_t>> chain_corners(n_chains);
    std::vector<std::vector<uint8_t>> chain_pinned(n_chains);
    std::vector<uint8_t> chain_soft(n_chains, 0);

    for (int ci = 0; ci < n_chains; ++ci) {
        const auto& rc = raw_chains[ci];
        const int nv = static_cast<int>(rc.vids.size());
        auto& pts_2x = chain_orig[ci];
        pts_2x.resize(nv);
        std::vector<uint8_t> base_pin(nv, 0);

        for (int i = 0; i < nv; ++i) {
            double xv = static_cast<double>(rc.vids[i] % stride);
            double yv = static_cast<double>(rc.vids[i] / stride);
            pts_2x[i] = {xv, yv};
            if (xv <= 0.01 || xv >= static_cast<double>(w2) - 0.01 ||
                yv <= 0.01 || yv >= static_cast<double>(h2) - 0.01) {
                base_pin[i] = 1;
            }
        }
        if (!rc.is_closed && nv > 0) {
            base_pin[0] = 1;
            base_pin[nv - 1] = 1;
        }

        // Check if soft interior gradient iso-contour
        bool is_soft = false;
        if (reg_plab != nullptr && rc.r_right >= 0 && rc.r_left >= 0 && nv >= 16 &&
            std::min(reg_areas[rc.r_right], reg_areas[rc.r_left]) >= 320) {
            const float* pa = reg_plab + rc.r_right * 3;
            const float* pb = reg_plab + rc.r_left * 3;
            double dl = pa[0] - pb[0];
            double da = pa[1] - pb[1];
            double db = pa[2] - pb[2];
            double de_pair = std::sqrt(dl * dl + 4.0 * (da * da + db * db));
            if (de_pair < 0.16) {
                double b_sum = 0.0;
                for (int i = 0; i < nv; ++i) {
                    int ix = clamp_i(static_cast<int>(std::rint(pts_2x[i].x - 0.5)), 0, w2 - 1);
                    int iy = clamp_i(static_cast<int>(std::rint(pts_2x[i].y - 0.5)), 0, h2 - 1);
                    b_sum += bnd_2x[iy * w2 + ix];
                }
                if ((b_sum / nv) < 0.18) is_soft = true;
            }
        }
        chain_soft[ci] = is_soft ? 1 : 0;

        if (is_soft) {
            chain_corners[ci].assign(nv, 0);
            if (!rc.is_closed && nv > 0) {
                chain_corners[ci][0] = 1;
                chain_corners[ci][nv - 1] = 1;
            }
            chain_pinned[ci] = base_pin;
            chain_pts[ci] = pts_2x;
            taubin_pass_2x(chain_pts[ci], pts_2x, rc.is_closed, chain_pinned[ci], 18, 2.2);
        } else {
            std::vector<Vec2> pts_pre = pts_2x;
            taubin_pass_2x(pts_pre, pts_2x, rc.is_closed, base_pin, std::max(6, n_taubin), max_disp);
            detect_corners_on_smoothed_2x(pts_pre, rc.is_closed, cor_2x, w2, h2, chain_corners[ci]);
            chain_pinned[ci].resize(nv);
            bool any_new_cor = false;
            for (int i = 0; i < nv; ++i) {
                chain_pinned[ci][i] = (base_pin[i] || chain_corners[ci][i]) ? 1 : 0;
                if (chain_corners[ci][i] && !base_pin[i]) any_new_cor = true;
            }
            std::vector<Vec2> pts_fair;
            if (any_new_cor) {
                pts_fair = pts_2x;
                taubin_pass_2x(pts_fair, pts_2x, rc.is_closed, chain_pinned[ci], std::max(6, n_taubin), max_disp);
            } else {
                pts_fair = std::move(pts_pre);
            }
            bool has_g = (reg_gray != nullptr && rc.r_right >= 0 && rc.r_left >= 0);
            double gr_v = has_g ? static_cast<double>(reg_gray[rc.r_right]) : 0.0;
            double gl_v = has_g ? static_cast<double>(reg_gray[rc.r_left]) : 0.0;
            subpixel_iso_pull_2x(pts_fair, pts_2x, rc.is_closed, chain_pinned[ci], sr_gray_2x, h2, w2, gr_v, gl_v, has_g, max_disp, 2);
            taubin_pass_2x(pts_fair, pts_2x, rc.is_closed, chain_pinned[ci], 4, max_disp);
            chain_pts[ci] = std::move(pts_fair);
        }
    }

    // 5. Coupled Dominant-Contour Smooth T-Junction Relaxation
    struct Inc {
        int ci;
        int ef; // 0=start, 1=end
        int32_t rr;
        int32_t rl;
    };
    std::unordered_map<int64_t, std::vector<Inc>> junc_inc;
    for (int ci = 0; ci < n_chains; ++ci) {
        const auto& rc = raw_chains[ci];
        if (rc.is_closed || rc.vids.size() < 2) continue;
        int64_t ends[2] = {rc.vids.front(), rc.vids.back()};
        for (int ef = 0; ef < 2; ++ef) {
            int64_t vid = ends[ef];
            int64_t yv = vid / stride;
            int64_t xv = vid % stride;
            if (xv <= 0 || xv >= w2 || yv <= 0 || yv >= h2) continue;
            junc_inc[vid].push_back({ci, ef, rc.r_right, rc.r_left});
        }
    }

    auto reg_de = [reg_plab](int32_t ra, int32_t rb) -> double {
        if (!reg_plab || ra < 0 || rb < 0) return 1.0;
        double dl = reg_plab[ra * 3 + 0] - reg_plab[rb * 3 + 0];
        double da = reg_plab[ra * 3 + 1] - reg_plab[rb * 3 + 1];
        double db = reg_plab[ra * 3 + 2] - reg_plab[rb * 3 + 2];
        return std::sqrt(dl * dl + 4.0 * (da * da + db * db));
    };

    struct SmoothTJ {
        Vec2 orig_xy;
        int ci[3];
        int ef[3];
        int dom_a;
        int dom_b;
    };
    std::vector<SmoothTJ> smooth_tj;
    std::vector<uint8_t> touched(n_chains, 0);

    for (const auto& kv : junc_inc) {
        const auto& inc = kv.second;
        if (inc.size() != 3) continue;
        if (inc[0].ci == inc[1].ci || inc[0].ci == inc[2].ci || inc[1].ci == inc[2].ci) continue;

        Vec2 dirs[3];
        bool ok_d = true;
        for (int k = 0; k < 3; ++k) {
            const auto& pts = chain_pts[inc[k].ci];
            int np = static_cast<int>(pts.size());
            int ks = std::min(3, np - 1);
            Vec2 v = (inc[k].ef == 0)
                ? Vec2{pts[ks].x - pts[0].x, pts[ks].y - pts[0].y}
                : Vec2{pts[np - 1 - ks].x - pts[np - 1].x, pts[np - 1 - ks].y - pts[np - 1].y};
            double vl = std::hypot(v.x, v.y);
            if (vl < 1e-5) { ok_d = false; break; }
            dirs[k] = {v.x / vl, v.y / vl};
        }
        if (!ok_d) continue;

        int best_i = -1, best_j = -1;
        double best_sc = -1.0;
        for (int i = 0; i < 3; ++i) {
            for (int j = i + 1; j < 3; ++j) {
                double dot_ij = dirs[i].x * dirs[j].x + dirs[i].y * dirs[j].y;
                if (dot_ij > -0.57) continue;
                int32_t ri[2] = {inc[i].rr, inc[i].rl};
                int32_t rj[2] = {inc[j].rr, inc[j].rl};
                int common_cnt = 0;
                int32_t reg_a = -1, reg_b = -1, reg_c = -1;
                for (int a = 0; a < 2; ++a) {
                    for (int b = 0; b < 2; ++b) {
                        if (ri[a] == rj[b]) {
                            common_cnt++;
                            reg_a = ri[a];
                            reg_b = ri[1 - a];
                            reg_c = rj[1 - b];
                        }
                    }
                }
                if (common_cnt != 1) continue;
                double c_ab = reg_de(reg_a, reg_b);
                double c_ac = reg_de(reg_a, reg_c);
                double c_bc = reg_de(reg_b, reg_c);
                double c_dom = std::min(c_ab, c_ac);
                if ((c_dom >= 1.25 * c_bc && c_dom >= 0.12) || (dot_ij < -0.82 && c_dom >= 0.85 * c_bc)) {
                    double sc = (-dot_ij) * (c_dom / std::max(c_bc, 0.03));
                    if (sc > best_sc) { best_sc = sc; best_i = i; best_j = j; }
                }
            }
        }
        if (best_i >= 0) {
            SmoothTJ tj{};
            tj.orig_xy = {static_cast<double>(kv.first % stride), static_cast<double>(kv.first / stride)};
            for (int k = 0; k < 3; ++k) {
                tj.ci[k] = inc[k].ci;
                tj.ef[k] = inc[k].ef;
                touched[inc[k].ci] = 1;
            }
            tj.dom_a = best_i;
            tj.dom_b = best_j;
            smooth_tj.push_back(tj);
        }
    }

    if (!smooth_tj.empty()) {
        std::vector<int> touched_list;
        for (int ci = 0; ci < n_chains; ++ci) if (touched[ci]) touched_list.push_back(ci);
        for (int rd = 0; rd < 3; ++rd) {
            for (const auto& tj : smooth_tj) {
                const auto& pts_a = chain_pts[tj.ci[tj.dom_a]];
                const auto& pts_b = chain_pts[tj.ci[tj.dom_b]];
                Vec2 p_cur = (tj.ef[tj.dom_a] == 0) ? pts_a.front() : pts_a.back();
                Vec2 nb_a = (tj.ef[tj.dom_a] == 0) ? pts_a[1] : pts_a[pts_a.size() - 2];
                Vec2 nb_b = (tj.ef[tj.dom_b] == 0) ? pts_b[1] : pts_b[pts_b.size() - 2];
                Vec2 p_mid = {0.5 * (nb_a.x + nb_b.x), 0.5 * (nb_a.y + nb_b.y)};
                Vec2 p_cand = {p_cur.x + 0.65 * (p_mid.x - p_cur.x), p_cur.y + 0.65 * (p_mid.y - p_cur.y)};
                double dx = p_cand.x - tj.orig_xy.x, dy = p_cand.y - tj.orig_xy.y;
                double dlen = std::hypot(dx, dy);
                if (dlen > max_disp) {
                    p_cand.x = tj.orig_xy.x + dx * (max_disp / dlen);
                    p_cand.y = tj.orig_xy.y + dy * (max_disp / dlen);
                }
                for (int k = 0; k < 3; ++k) {
                    if (tj.ef[k] == 0) chain_pts[tj.ci[k]].front() = p_cand;
                    else chain_pts[tj.ci[k]].back() = p_cand;
                }
            }
            for (int ci : touched_list) {
                taubin_pass_2x(chain_pts[ci], chain_orig[ci], false, chain_pinned[ci], 2, max_disp);
            }
        }
    }

    // 6. Pack outputs into flat contiguous vectors inside handle
    H->n_chains = n_chains;
    H->chain_pt_offsets.resize(n_chains + 1);
    H->chain_reg_right.resize(n_chains);
    H->chain_reg_left.resize(n_chains);
    H->chain_is_closed.resize(n_chains);
    H->chain_is_soft_grad = std::move(chain_soft);
    int32_t pt_off = 0;
    for (int ci = 0; ci < n_chains; ++ci) {
        H->chain_pt_offsets[ci] = pt_off;
        pt_off += static_cast<int32_t>(chain_pts[ci].size());
        H->chain_reg_right[ci] = raw_chains[ci].r_right;
        H->chain_reg_left[ci] = raw_chains[ci].r_left;
        H->chain_is_closed[ci] = raw_chains[ci].is_closed ? 1 : 0;
    }
    H->chain_pt_offsets[n_chains] = pt_off;
    H->chain_pts_1x.resize(static_cast<size_t>(pt_off) * 2);
    H->chain_corners.resize(static_cast<size_t>(pt_off));
    int32_t k_pt = 0;
    for (int ci = 0; ci < n_chains; ++ci) {
        const auto& pts = chain_pts[ci];
        const auto& cor = chain_corners[ci];
        for (size_t i = 0; i < pts.size(); ++i) {
            H->chain_pts_1x[static_cast<size_t>(k_pt) * 2 + 0] = pts[i].x * 0.5;
            H->chain_pts_1x[static_cast<size_t>(k_pt) * 2 + 1] = pts[i].y * 0.5;
            H->chain_corners[k_pt] = cor[i];
            k_pt++;
        }
    }

    H->reg_loop_offsets.resize(n_reg + 1);
    int32_t loop_off = 0;
    int32_t cid_off = 0;
    for (int r = 0; r < n_reg; ++r) {
        H->reg_loop_offsets[r] = loop_off;
        for (const auto& lp : region_loops[r]) {
            H->loop_cid_offsets.push_back(cid_off);
            for (int32_t scid : lp) H->loop_cids.push_back(scid);
            cid_off += static_cast<int32_t>(lp.size());
            loop_off++;
        }
    }
    H->reg_loop_offsets[n_reg] = loop_off;
    H->loop_cid_offsets.push_back(cid_off);
    return H;
}

LUMINA_EXPORT void planar_get_counts_c(
    void* handle,
    int32_t* out_n_chains,
    int32_t* out_total_pts,
    int32_t* out_n_loops,
    int32_t* out_total_loop_cids
) {
    auto* H = static_cast<PlanarHandle*>(handle);
    *out_n_chains = H->n_chains;
    *out_total_pts = H->chain_pt_offsets.back();
    *out_n_loops = H->reg_loop_offsets.back();
    *out_total_loop_cids = static_cast<int32_t>(H->loop_cids.size());
}

LUMINA_EXPORT void planar_copy_data_c(
    void* handle,
    int32_t* chain_pt_offsets,
    double* chain_pts_1x,
    uint8_t* chain_corners,
    int32_t* chain_reg_right,
    int32_t* chain_reg_left,
    uint8_t* chain_is_closed,
    uint8_t* chain_is_soft_grad,
    int32_t* reg_loop_offsets,
    int32_t* loop_cid_offsets,
    int32_t* loop_cids
) {
    auto* H = static_cast<PlanarHandle*>(handle);
    std::memcpy(chain_pt_offsets, H->chain_pt_offsets.data(), H->chain_pt_offsets.size() * sizeof(int32_t));
    if (!H->chain_pts_1x.empty())
        std::memcpy(chain_pts_1x, H->chain_pts_1x.data(), H->chain_pts_1x.size() * sizeof(double));
    if (!H->chain_corners.empty())
        std::memcpy(chain_corners, H->chain_corners.data(), H->chain_corners.size() * sizeof(uint8_t));
    if (H->n_chains > 0) {
        std::memcpy(chain_reg_right, H->chain_reg_right.data(), H->n_chains * sizeof(int32_t));
        std::memcpy(chain_reg_left, H->chain_reg_left.data(), H->n_chains * sizeof(int32_t));
        std::memcpy(chain_is_closed, H->chain_is_closed.data(), H->n_chains * sizeof(uint8_t));
        std::memcpy(chain_is_soft_grad, H->chain_is_soft_grad.data(), H->n_chains * sizeof(uint8_t));
    }
    std::memcpy(reg_loop_offsets, H->reg_loop_offsets.data(), H->reg_loop_offsets.size() * sizeof(int32_t));
    std::memcpy(loop_cid_offsets, H->loop_cid_offsets.data(), H->loop_cid_offsets.size() * sizeof(int32_t));
    if (!H->loop_cids.empty())
        std::memcpy(loop_cids, H->loop_cids.data(), H->loop_cids.size() * sizeof(int32_t));
}

LUMINA_EXPORT void planar_free_c(void* handle) {
    delete static_cast<PlanarHandle*>(handle);
}

// =========================================================================
// EXPORT 4: Batch Multi-Primitive Shared-Chain Fitter (`L`, `A`, `Q`, `C`)
// =========================================================================
LUMINA_EXPORT void* fit_all_shared_chains_c(
    int n_chains,
    const int32_t* pt_offsets,
    const double* pts_1x,
    const uint8_t* corners,
    const uint8_t* is_closed,
    const uint8_t* is_soft_grad,
    double tol
) {
    auto* F = new FitHandle();
    F->n_chains = n_chains;
    F->fwd_starts.resize(static_cast<size_t>(n_chains) * 2);
    F->rev_starts.resize(static_cast<size_t>(n_chains) * 2);
    F->fwd_str_offsets.resize(static_cast<size_t>(n_chains) + 1);
    F->rev_str_offsets.resize(static_cast<size_t>(n_chains) + 1);
    F->fwd_buf.reserve(static_cast<size_t>(n_chains) * 48);
    F->rev_buf.reserve(static_cast<size_t>(n_chains) * 48);

    std::vector<Vec2> tmp_pts;
    std::vector<Prim> prims_f, prims_r;

    for (int ci = 0; ci < n_chains; ++ci) {
        F->fwd_str_offsets[ci] = static_cast<int32_t>(F->fwd_buf.size());
        F->rev_str_offsets[ci] = static_cast<int32_t>(F->rev_buf.size());

        int p0 = pt_offsets[ci];
        int p1 = pt_offsets[ci + 1];
        int n = p1 - p0;
        if (n <= 1) {
            Vec2 sp = (n == 1) ? Vec2{pts_1x[p0 * 2], pts_1x[p0 * 2 + 1]} : Vec2{0.0, 0.0};
            F->fwd_starts[ci * 2] = sp.x; F->fwd_starts[ci * 2 + 1] = sp.y;
            F->rev_starts[ci * 2] = sp.x; F->rev_starts[ci * 2 + 1] = sp.y;
            continue;
        }

        double ch_tol = is_soft_grad[ci] ? std::max(tol * 1.65, 0.50) : tol;
        const Vec2* raw = reinterpret_cast<const Vec2*>(pts_1x + static_cast<size_t>(p0) * 2);
        const uint8_t* cor = corners + p0;
        prims_f.clear();
        Vec2 start_f = raw[0];

        if (is_closed[ci]) {
            int m = n - 1;
            std::vector<int> c_idx;
            for (int i = 0; i < m; ++i) if (cor[i]) c_idx.push_back(i);
            if (c_idx.empty()) {
                if (m <= 3) {
                    for (int k = 1; k < n; ++k) {
                        Prim p{}; p.kind = 0; p.v[0] = raw[k].x; p.v[1] = raw[k].y;
                        prims_f.push_back(p);
                    }
                } else {
                    int s1 = std::max(1, m / 3);
                    int s2 = std::max(s1 + 1, (2 * m) / 3);
                    int cuts[4] = {0, s1, s2, m};
                    for (int k = 0; k < 3; ++k) {
                        fit_smooth_seg(raw + cuts[k], cuts[k + 1] - cuts[k] + 1, ch_tol, 0, prims_f);
                    }
                }
            } else {
                int s0 = c_idx[0];
                tmp_pts.resize(m + 1);
                std::vector<int> cuts;
                for (int i = 0; i < m; ++i) {
                    int src = (s0 + i) % m;
                    tmp_pts[i] = raw[src];
                    if (cor[src]) cuts.push_back(i);
                }
                tmp_pts[m] = tmp_pts[0];
                cuts.push_back(m);
                start_f = tmp_pts[0];
                for (size_t k = 0; k + 1 < cuts.size(); ++k) {
                    fit_smooth_seg(tmp_pts.data() + cuts[k], cuts[k + 1] - cuts[k] + 1, ch_tol, 0, prims_f);
                }
            }
        } else {
            std::vector<int> cuts;
            cuts.push_back(0);
            for (int i = 1; i < n - 1; ++i) if (cor[i]) cuts.push_back(i);
            cuts.push_back(n - 1);
            for (size_t k = 0; k + 1 < cuts.size(); ++k) {
                fit_smooth_seg(raw + cuts[k], cuts[k + 1] - cuts[k] + 1, ch_tol, 0, prims_f);
            }
        }

        for (const auto& pr : prims_f) F->cmd_counts[pr.kind]++;
        Vec2 start_r{};
        reverse_prims(start_f, prims_f, start_r, prims_r);

        F->fwd_starts[ci * 2] = start_f.x; F->fwd_starts[ci * 2 + 1] = start_f.y;
        F->rev_starts[ci * 2] = start_r.x; F->rev_starts[ci * 2 + 1] = start_r.y;
        prims_to_svg_d(prims_f, F->fwd_buf);
        prims_to_svg_d(prims_r, F->rev_buf);
    }

    F->fwd_str_offsets[n_chains] = static_cast<int32_t>(F->fwd_buf.size());
    F->rev_str_offsets[n_chains] = static_cast<int32_t>(F->rev_buf.size());
    return F;
}

LUMINA_EXPORT void fit_get_info_c(
    void* handle,
    int64_t* out_cmd_counts_4,
    int32_t* out_fwd_bytes,
    int32_t* out_rev_bytes
) {
    auto* F = static_cast<FitHandle*>(handle);
    for (int i = 0; i < 4; ++i) out_cmd_counts_4[i] = F->cmd_counts[i];
    *out_fwd_bytes = static_cast<int32_t>(F->fwd_buf.size());
    *out_rev_bytes = static_cast<int32_t>(F->rev_buf.size());
}

LUMINA_EXPORT void fit_copy_data_c(
    void* handle,
    double* fwd_starts,
    double* rev_starts,
    int32_t* fwd_str_offsets,
    int32_t* rev_str_offsets,
    char* fwd_buf,
    char* rev_buf
) {
    auto* F = static_cast<FitHandle*>(handle);
    if (F->n_chains > 0) {
        std::memcpy(fwd_starts, F->fwd_starts.data(), F->fwd_starts.size() * sizeof(double));
        std::memcpy(rev_starts, F->rev_starts.data(), F->rev_starts.size() * sizeof(double));
    }
    std::memcpy(fwd_str_offsets, F->fwd_str_offsets.data(), F->fwd_str_offsets.size() * sizeof(int32_t));
    std::memcpy(rev_str_offsets, F->rev_str_offsets.data(), F->rev_str_offsets.size() * sizeof(int32_t));
    if (!F->fwd_buf.empty()) std::memcpy(fwd_buf, F->fwd_buf.data(), F->fwd_buf.size());
    if (!F->rev_buf.empty()) std::memcpy(rev_buf, F->rev_buf.data(), F->rev_buf.size());
}

LUMINA_EXPORT void fit_free_c(void* handle) {
    delete static_cast<FitHandle*>(handle);
}

// Portable C++17 native accelerator for Lumina-IMTVec · Subpixel-Vec (v3.1.0).
// Built with `-target x86_64-windows-gnu -mcpu=x86_64 -O3 -std=c++17` (baseline x86-64, zero AVX/SIGILL).
//
// Accelerates ONLY finalized low-level math/graph/geometry kernels (every single one has a 100%
// readable pure-Python reference counterpart toggled via `LUMINA_DISABLE_CPP=1` / `LIMTVEC_DISABLE_CPP=1`):
//   1. Boundary-blocked anisotropic gradient diffusion (`diffuse_level_c`)
//   2. Plateau-guarded tangential-smoothed bilinear AA unmixing (`unmix_aa_edges_c`)
//   3. Phase F1 V5-wall-blocked atomic face growing (`grow_atomic_faces_c`)
//   4. 4-connected RAG edge & perimeter extraction (`extract_rag_c`)
//   5. First-Class-Line + Bayesian S-CIELAB Mumford-Shah merge (`mumford_shah_scielab_merge_c`)
//   6. Exact planar half-edge graph extraction, smooth-first corner detection, bilinear 50%
//      subpixel iso-contour pull, fine-rim protection, and coupled smooth T-junction relaxation
//      (`extract_planar_graph_c`)
//   7. Hierarchical multi-primitive shared-chain fitting (`L`, `A`, `Q`, `C`) with collinear merge,
//      exact analytical reversal, exact loop shoelace area, and compact SVG path formatting
//      (`fit_all_shared_chains_c`)

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <queue>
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

void dist_to_pinned_2x(
    const std::vector<uint8_t>& pinned,
    bool is_closed,
    std::vector<int>& dist_out
) {
    const int n = static_cast<int>(pinned.size());
    dist_out.assign(n, 0);
    if (n <= 0) return;
    if (is_closed) {
        const int m = n - 1;
        if (m <= 0) return;
        bool any_pin = false;
        for (int i = 0; i < m; ++i) {
            if (pinned[i]) { any_pin = true; break; }
        }
        if (!any_pin) {
            int d_fill = std::max(1, m / 4);
            for (int i = 0; i < m; ++i) dist_out[i] = d_fill;
        } else {
            for (int i = 0; i < m; ++i) dist_out[i] = m;
            for (int pass = 0; pass < 2; ++pass) {
                for (int i = 0; i < m; ++i) {
                    if (pinned[i]) {
                        dist_out[i] = 0;
                    } else {
                        int prev = dist_out[(i == 0) ? (m - 1) : (i - 1)];
                        if (prev + 1 < dist_out[i]) dist_out[i] = prev + 1;
                    }
                }
                for (int i = m - 1; i >= 0; --i) {
                    if (pinned[i]) {
                        dist_out[i] = 0;
                    } else {
                        int nxt = dist_out[(i + 1 == m) ? 0 : (i + 1)];
                        if (nxt + 1 < dist_out[i]) dist_out[i] = nxt + 1;
                    }
                }
            }
        }
        dist_out[m] = dist_out[0];
    } else {
        for (int i = 0; i < n; ++i) dist_out[i] = n;
        for (int i = 0; i < n; ++i) {
            if (pinned[i]) {
                dist_out[i] = 0;
            } else if (i > 0 && dist_out[i - 1] + 1 < dist_out[i]) {
                dist_out[i] = dist_out[i - 1] + 1;
            }
        }
        for (int i = n - 1; i >= 0; --i) {
            if (pinned[i]) {
                dist_out[i] = 0;
            } else if (i + 1 < n && dist_out[i + 1] + 1 < dist_out[i]) {
                dist_out[i] = dist_out[i + 1] + 1;
            }
        }
    }
}

void taubin_multiscale_2x(
    std::vector<Vec2>& cur,
    const std::vector<Vec2>& orig,
    bool is_closed,
    const std::vector<uint8_t>& pinned,
    int n_med,
    int max_step,
    double max_disp_2x
) {
    const int n = static_cast<int>(cur.size());
    const int m = is_closed ? (n - 1) : n;
    if (n_med <= 0 || m < 10) return;
    bool any_free = false;
    for (int i = 0; i < n; ++i) {
        if (!pinned[i]) { any_free = true; break; }
    }
    if (!any_free) return;

    std::vector<int> dist_pin;
    dist_to_pinned_2x(pinned, is_closed, dist_pin);

    const double steps[2] = {0.55, -0.53};
    const double max_d2 = max_disp_2x * max_disp_2x;
    std::vector<Vec2> tmp(n);

    if (is_closed) {
        const int cap_m = std::max(1, m / 4);
        std::vector<int> prev_i(m), next_i(m);
        for (int i = 0; i < m; ++i) {
            int s = std::min(max_step, std::min(dist_pin[i], cap_m));
            prev_i[i] = (i - s + m) % m;
            next_i[i] = (i + s) % m;
        }
        for (int it = 0; it < n_med; ++it) {
            for (int st = 0; st < 2; ++st) {
                const double w_step = steps[st];
                for (int i = 0; i < m; ++i) {
                    if (pinned[i]) {
                        tmp[i] = cur[i];
                        continue;
                    }
                    const Vec2& p_prev = cur[prev_i[i]];
                    const Vec2& p_next = cur[next_i[i]];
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
        std::vector<int> prev_i(n), next_i(n);
        for (int i = 1; i < n - 1; ++i) {
            int s = std::min(max_step, dist_pin[i]);
            prev_i[i] = std::max(0, i - s);
            next_i[i] = std::min(n - 1, i + s);
        }
        for (int it = 0; it < n_med; ++it) {
            for (int st = 0; st < 2; ++st) {
                const double w_step = steps[st];
                tmp[0] = cur[0];
                tmp[n - 1] = cur[n - 1];
                for (int i = 1; i < n - 1; ++i) {
                    if (pinned[i]) {
                        tmp[i] = cur[i];
                        continue;
                    }
                    const Vec2& p_prev = cur[prev_i[i]];
                    const Vec2& p_next = cur[next_i[i]];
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
                for (int i = 1; i < n - 1; ++i) cur[i] = tmp[i];
            }
        }
    }
}

void smooth_small_spikes_2x(
    std::vector<Vec2>& cur,
    const std::vector<Vec2>& orig,
    bool is_closed,
    const std::vector<uint8_t>& pinned,
    const std::vector<uint8_t>& true_corners,
    int n_iters,
    double max_disp_2x
) {
    const int n = static_cast<int>(cur.size());
    const int m = is_closed ? (n - 1) : n;
    if (n_iters <= 0 || m < 7) return;

    std::vector<uint8_t> lock = pinned;
    for (int ci = 0; ci < n; ++ci) {
        if (!true_corners[ci]) continue;
        for (int d = -2; d <= 2; ++d) {
            if (is_closed) {
                if (ci < m) lock[(ci + d + m) % m] = 1;
            } else {
                int j = ci + d;
                if (j >= 0 && j < n) lock[j] = 1;
            }
        }
    }
    if (is_closed) lock[m] = lock[0];

    bool any_free = false;
    for (int i = 0; i < m; ++i) {
        if (!lock[i]) { any_free = true; break; }
    }
    if (!any_free) return;

    const double max_d2 = max_disp_2x * max_disp_2x;
    std::vector<Vec2> tmp(n);

    if (is_closed) {
        for (int it = 0; it < n_iters; ++it) {
            bool moved = false;
            for (int i = 0; i < m; ++i) {
                if (lock[i]) {
                    tmp[i] = cur[i];
                    continue;
                }
                const Vec2& pp2 = cur[(i - 2 + m) % m];
                const Vec2& pn2 = cur[(i + 2) % m];
                double v1x = cur[i].x - pp2.x, v1y = cur[i].y - pp2.y;
                double v2x = pn2.x - cur[i].x, v2y = pn2.y - cur[i].y;
                double cos_loc = (v1x * v2x + v1y * v2y) / std::max(std::hypot(v1x, v1y) * std::hypot(v2x, v2y), 1e-6);
                if (cos_loc >= 0.78) {
                    tmp[i] = cur[i];
                    continue;
                }
                double w = 0.48 * std::min(1.0, (0.78 - cos_loc) / 0.65);
                const Vec2& pp1 = cur[(i == 0) ? (m - 1) : (i - 1)];
                const Vec2& pn1 = cur[(i + 1 == m) ? 0 : (i + 1)];
                double ax = 0.5 * (pp1.x + pn1.x);
                double ay = 0.5 * (pp1.y + pn1.y);
                double nx = cur[i].x + w * (ax - cur[i].x);
                double ny = cur[i].y + w * (ay - cur[i].y);
                double dx = nx - orig[i].x, dy = ny - orig[i].y;
                double d2 = dx * dx + dy * dy;
                if (d2 > max_d2) {
                    double sc = max_disp_2x / std::sqrt(d2);
                    nx = orig[i].x + dx * sc;
                    ny = orig[i].y + dy * sc;
                }
                tmp[i] = {nx, ny};
                moved = true;
            }
            if (!moved) break;
            for (int i = 0; i < m; ++i) cur[i] = tmp[i];
            cur[m] = cur[0];
        }
    } else {
        for (int it = 0; it < n_iters; ++it) {
            bool moved = false;
            tmp[0] = cur[0];
            tmp[n - 1] = cur[n - 1];
            for (int i = 1; i < n - 1; ++i) {
                if (lock[i]) {
                    tmp[i] = cur[i];
                    continue;
                }
                const Vec2& pp2 = cur[std::max(0, i - 2)];
                const Vec2& pn2 = cur[std::min(n - 1, i + 2)];
                double v1x = cur[i].x - pp2.x, v1y = cur[i].y - pp2.y;
                double v2x = pn2.x - cur[i].x, v2y = pn2.y - cur[i].y;
                double cos_loc = (v1x * v2x + v1y * v2y) / std::max(std::hypot(v1x, v1y) * std::hypot(v2x, v2y), 1e-6);
                if (cos_loc >= 0.78) {
                    tmp[i] = cur[i];
                    continue;
                }
                double w = 0.48 * std::min(1.0, (0.78 - cos_loc) / 0.65);
                double ax = 0.5 * (cur[i - 1].x + cur[i + 1].x);
                double ay = 0.5 * (cur[i - 1].y + cur[i + 1].y);
                double nx = cur[i].x + w * (ax - cur[i].x);
                double ny = cur[i].y + w * (ay - cur[i].y);
                double dx = nx - orig[i].x, dy = ny - orig[i].y;
                double d2 = dx * dx + dy * dy;
                if (d2 > max_d2) {
                    double sc = max_disp_2x / std::sqrt(d2);
                    nx = orig[i].x + dx * sc;
                    ny = orig[i].y + dy * sc;
                }
                tmp[i] = {nx, ny};
                moved = true;
            }
            if (!moved) break;
            for (int i = 1; i < n - 1; ++i) cur[i] = tmp[i];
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
    const int k1 = 5;
    const int k2 = 9;
    const int k3 = 13;
    if (m < 2 * k1 + 1) {
        if (is_closed) corners[n - 1] = corners[0];
        return;
    }

    struct Cand {
        int pos;
        int idx;
        double score;
    };
    std::vector<Cand> cands;
    int pos_cnt = is_closed ? m : (m - 2 * k1);
    const bool closed_k2 = (m >= 2 * k2 + 1);
    const bool closed_k3 = (m >= 2 * k3 + 1);

    for (int p = 0; p < pos_cnt; ++p) {
        int idx = is_closed ? p : (p + k1);
        int i_prev = is_closed ? ((idx - k1 + m) % m) : (idx - k1);
        int i_next = is_closed ? ((idx + k1) % m) : (idx + k1);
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
        if (cos_ang < 0.48 || (cos_ang < 0.72 && v4_c >= 0.40)) {
            bool has_k2 = is_closed ? closed_k2 : (idx >= k2 && idx < m - k2);
            bool has_k3 = is_closed ? closed_k3 : (idx >= k3 && idx < m - k3);
            bool keep = false;
            if (!has_k2) {
                keep = (cos_ang < 0.22) || ((v4_c >= 0.46) && (cos_ang < 0.45));
            } else {
                int j_prev = is_closed ? ((idx - k2 + m) % m) : (idx - k2);
                int j_next = is_closed ? ((idx + k2) % m) : (idx + k2);
                double w1x = pts[idx].x - pts[j_prev].x;
                double w1y = pts[idx].y - pts[j_prev].y;
                double w2x = pts[j_next].x - pts[idx].x;
                double w2y = pts[j_next].y - pts[idx].y;
                double cos2 = (w1x * w2x + w1y * w2y) / std::max(std::hypot(w1x, w1y) * std::hypot(w2x, w2y), 1e-6);
                keep = (cos2 < 0.66) || (cos2 < 0.80 && v4_c >= 0.45) || (cos_ang < -0.35 && v4_c >= 0.48);
                bool sharp_k2 = (cos_ang < 0.25) && (cos2 < 0.35);
                if (keep && has_k3 && !sharp_k2) {
                    int u_prev = is_closed ? ((idx - k3 + m) % m) : (idx - k3);
                    int u_next = is_closed ? ((idx + k3) % m) : (idx + k3);
                    double u1x = pts[idx].x - pts[u_prev].x;
                    double u1y = pts[idx].y - pts[u_prev].y;
                    double u2x = pts[u_next].x - pts[idx].x;
                    double u2y = pts[u_next].y - pts[idx].y;
                    double cos3 = (u1x * u2x + u1y * u2y) / std::max(std::hypot(u1x, u1y) * std::hypot(u2x, u2y), 1e-6);
                    keep = (cos3 < 0.78) || (cos3 < 0.88 && v4_c >= 0.42);
                }
            }
            if (keep) {
                double sc = (1.0 - clamp_d(cos_ang, -1.0, 1.0)) + 0.5 * v4_c;
                cands.push_back({p, idx, sc});
            }
        }
    }

    if (!cands.empty()) {
        std::sort(cands.begin(), cands.end(), [&pts](const Cand& a, const Cand& b) {
            double sa = std::round(a.score * 1e11);
            double sb = std::round(b.score * 1e11);
            if (sa != sb) return sa > sb;
            if (pts[a.idx].y != pts[b.idx].y) return pts[a.idx].y < pts[b.idx].y;
            return pts[a.idx].x < pts[b.idx].x;
        });
        std::vector<uint8_t> picked(pos_cnt, 0);
        for (const auto& c : cands) {
            bool blocked = false;
            if (is_closed) {
                for (int d = -5; d <= 5; ++d) {
                    if (picked[(c.pos + d + pos_cnt) % pos_cnt]) { blocked = true; break; }
                }
            } else {
                int lo = std::max(0, c.pos - 5);
                int hi = std::min(pos_cnt, c.pos + 6);
                for (int q = lo; q < hi; ++q) {
                    if (picked[q]) { blocked = true; break; }
                }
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
    const bool local_r = (g_right < 0.0);
    const bool local_l = (g_left < 0.0);
    if (!local_r && !local_l && std::abs(g_right - g_left) < 0.08) return;
    const double max_d2 = max_disp_2x * max_disp_2x;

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
            double gr_v = local_r ? static_cast<double>(bilinear_sample(sr_gray_2x, h2, w2, px + 2.0 * nx, py + 2.0 * ny)) : g_right;
            double gl_v = local_l ? static_cast<double>(bilinear_sample(sr_gray_2x, h2, w2, px - 2.0 * nx, py - 2.0 * ny)) : g_left;
            double diff_g = gr_v - gl_v;
            if (std::abs(diff_g) < 0.08) continue;
            double g_target = 0.5 * (gr_v + gl_v);
            double sgn = diff_g > 0.0 ? 1.0 : -1.0;
            double min_deriv = 0.18 * std::abs(diff_g);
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
    std::vector<uint8_t> chain_is_fine_rim;  // size n_chains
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

bool try_fit_line(const Vec2* pts, int n, double tol, double& max_err_out, int& worst_idx) {
    if (n <= 2) { max_err_out = 0.0; worst_idx = 0; return true; }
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
    max_err_out = max_d;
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
    if (R < 1.0 || R > 800.0) return false;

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
    if (std::abs(tot_a) < 0.18 || std::abs(tot_a) > 2.88) return false;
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

void merge_collinear_lines(Vec2 start_pt, std::vector<Prim>& prims, double col_tol = 0.035) {
    if (prims.size() < 2) return;
    std::vector<Prim> out;
    out.reserve(prims.size());
    Vec2 cur_start = start_pt;
    for (const auto& pr : prims) {
        if (pr.kind == 0 && !out.empty() && out.back().kind == 0) {
            double p0x = cur_start.x, p0y = cur_start.y;
            double p1x = out.back().v[0], p1y = out.back().v[1];
            double p2x = pr.v[0], p2y = pr.v[1];
            double vx = p2x - p0x, vy = p2y - p0y;
            double L2 = vx * vx + vy * vy;
            if (L2 <= 1e-10) {
                out.back().v[0] = p2x;
                out.back().v[1] = p2y;
                continue;
            }
            double wx = p1x - p0x, wy = p1y - p0y;
            double dot = wx * vx + wy * vy;
            if (dot >= 0.0 && dot <= L2) {
                double t = dot / L2;
                double perp = std::hypot(wx - t * vx, wy - t * vy);
                if (perp <= col_tol) {
                    out.back().v[0] = p2x;
                    out.back().v[1] = p2y;
                    continue;
                }
            }
        }
        if (!out.empty()) {
            const auto& last = out.back();
            if (last.kind == 0) cur_start = {last.v[0], last.v[1]};
            else if (last.kind == 1) cur_start = {last.v[1], last.v[2]};
            else if (last.kind == 2) cur_start = {last.v[2], last.v[3]};
            else cur_start = {last.v[4], last.v[5]};
        }
        out.push_back(pr);
    }
    prims.swap(out);
}

double compute_chain_shoelace(Vec2 start_pt, const std::vector<Prim>& prims) {
    // Exact Green's theorem 2*signed_area contribution of `_sample_primitives_xy(start_pt, prims)`.
    double acc = 0.0;
    double cx = start_pt.x, cy = start_pt.y;
    auto seg = [&](double nx, double ny) {
        acc += cx * ny - nx * cy;
        cx = nx;
        cy = ny;
    };
    for (const auto& pr : prims) {
        if (pr.kind == 0) {
            seg(pr.v[0], pr.v[1]);
        } else if (pr.kind == 2) {
            double qx = pr.v[0], qy = pr.v[1], ex = pr.v[2], ey = pr.v[3];
            double mx = 0.25 * cx + 0.5 * qx + 0.25 * ex;
            double my = 0.25 * cy + 0.5 * qy + 0.25 * ey;
            seg(mx, my);
            seg(ex, ey);
        } else if (pr.kind == 3) {
            double x1 = pr.v[0], y1 = pr.v[1], x2 = pr.v[2], y2 = pr.v[3], ex = pr.v[4], ey = pr.v[5];
            double mx = 0.125 * cx + 0.375 * x1 + 0.375 * x2 + 0.125 * ex;
            double my = 0.125 * cy + 0.375 * y1 + 0.375 * y2 + 0.125 * ey;
            seg(mx, my);
            seg(ex, ey);
        } else {
            double r = std::abs(pr.v[0]);
            double ex = pr.v[1], ey = pr.v[2];
            double dx = ex - cx, dy = ey - cy;
            double chord = std::hypot(dx, dy);
            if (chord > 1e-6) {
                double half = 0.5 * chord;
                double r_eff = std::max(r, half);
                double d_c = std::sqrt(std::max(0.0, r_eff * r_eff - half * half));
                double sag = pr.large_arc ? (r_eff + d_c) : (r_eff - d_c);
                double sgn = (pr.sweep == 1) ? 1.0 : -1.0;
                double mx = 0.5 * (cx + ex) + sgn * sag * (dy / chord);
                double my = 0.5 * (cy + ey) + sgn * sag * (-dx / chord);
                seg(mx, my);
            }
            seg(ex, ey);
        }
    }
    return acc;
}

void fit_smooth_seg(const Vec2* pts, int n, double tol, int depth, std::vector<Prim>& out) {
    if (n <= 1) return;
    if (n == 2) {
        Prim p{}; p.kind = 0; p.v[0] = pts[1].x; p.v[1] = pts[1].y;
        out.push_back(p);
        return;
    }
    double chord_len = std::hypot(pts[n - 1].x - pts[0].x, pts[n - 1].y - pts[0].y);
    double line_tol = (depth == 0)
        ? std::min(tol, std::max(0.24, 0.055 * chord_len))
        : std::min(tol, std::max(0.16, 0.040 * chord_len));

    int wi_l = 1;
    double me_l = 0.0;
    if (try_fit_line(pts, n, line_tol, me_l, wi_l)) {
        Prim p{}; p.kind = 0; p.v[0] = pts[n - 1].x; p.v[1] = pts[n - 1].y;
        out.push_back(p);
        return;
    }
    // Signed-curvature straight-line detector for long mechanical edges (V-fin blades, armor seams)
    if (n >= 6 && chord_len >= 10.0) {
        double dx_c = pts[n - 1].x - pts[0].x;
        double dy_c = pts[n - 1].y - pts[0].y;
        double inv_cl = 1.0 / chord_len;
        double max_s = 0.0, sum_s = 0.0, sum_s2 = 0.0;
        int cnt_m = n - 2;
        for (int k = 1; k < n - 1; ++k) {
            double s = ((pts[k].x - pts[0].x) * dy_c - (pts[k].y - pts[0].y) * dx_c) * inv_cl;
            double as = std::abs(s);
            if (as > max_s) max_s = as;
            sum_s += s;
            sum_s2 += s * s;
        }
        double rms_s = std::sqrt(sum_s2 / static_cast<double>(cnt_m));
        double abs_mean_s = std::abs(sum_s / static_cast<double>(cnt_m));
        bool is_osc_straight = (
            rms_s <= std::max(0.36, 1.15 * tol)
            && max_s <= std::min(1.35, 0.022 * chord_len)
            && abs_mean_s <= 0.58 * rms_s
        );
        bool is_flat_straight = (rms_s <= 0.28 && max_s <= std::min(0.75, 0.015 * chord_len));
        if (is_osc_straight || is_flat_straight) {
            Prim p{}; p.kind = 0; p.v[0] = pts[n - 1].x; p.v[1] = pts[n - 1].y;
            out.push_back(p);
            return;
        }
    }
    // Sharp 2-leg piecewise-linear mechanical corner/bevel (`L + L`) check BEFORE higher-order curves
    if (n >= 6 && wi_l >= 2 && wi_l <= n - 3) {
        double v1x = pts[wi_l].x - pts[0].x, v1y = pts[wi_l].y - pts[0].y;
        double v2x = pts[n - 1].x - pts[wi_l].x, v2y = pts[n - 1].y - pts[wi_l].y;
        double l1 = std::hypot(v1x, v1y), l2 = std::hypot(v2x, v2y);
        if (l1 >= 1.5 && l2 >= 1.5) {
            double cos_t = (v1x * v2x + v1y * v2y) / (l1 * l2);
            if (cos_t <= 0.85) {
                double sub_lt = 0.78 * tol;
                double me1 = 0.0, me2 = 0.0;
                int w1 = 0, w2_i = 0;
                if (try_fit_line(pts, wi_l + 1, sub_lt, me1, w1) &&
                    try_fit_line(pts + wi_l, n - wi_l, sub_lt, me2, w2_i)) {
                    Prim p1{}; p1.kind = 0; p1.v[0] = pts[wi_l].x; p1.v[1] = pts[wi_l].y;
                    Prim p2{}; p2.kind = 0; p2.v[0] = pts[n - 1].x; p2.v[1] = pts[n - 1].y;
                    out.push_back(p1);
                    out.push_back(p2);
                    return;
                }
            }
        }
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
    if (n <= 4 && me_l <= tol) {
        Prim p{}; p.kind = 0; p.v[0] = pts[n - 1].x; p.v[1] = pts[n - 1].y;
        out.push_back(p);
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
    std::vector<double> fwd_shoelace;     // n_chains
    std::vector<int32_t> fwd_str_offsets; // n_chains + 1
    std::vector<int32_t> rev_str_offsets; // n_chains + 1
    std::string fwd_buf;
    std::string rev_buf;
};

// ---------------- Mesopic S-CIELAB & 4-Connected RAG Helpers ----------------

constexpr double kLabEps = 216.0 / 24389.0;
constexpr double kLabKap = 24389.0 / 27.0;
constexpr double kPow25_7 = 6103515625.0;
constexpr double kPi = 3.14159265358979323846;
constexpr double kRad2Deg = 180.0 / kPi;
constexpr double kDeg2Rad = kPi / 180.0;

inline double srgb_ch_to_lin(double c8) {
    double c = clamp_d(c8 * (1.0 / 255.0), 0.0, 1.0);
    return (c <= 0.04045) ? (c / 12.92) : std::pow((c + 0.055) / 1.055, 2.4);
}

inline void rgb_to_mesopic_cielab_f32_c(
    double r8, double g8, double b8, double y_flare, double y_mesopic,
    double& out_L, double& out_a, double& out_b
) {
    // Matches `scielab.py:rgb_to_mesopic_cielab` (float32 vectorized path)
    auto to_lin_f32 = [](double c8) -> float {
        float c = clamp_f(static_cast<float>(c8) * (1.0f / 255.0f), 0.0f, 1.0f);
        return (c <= 0.04045f) ? (c / 12.92f) : std::pow((c + 0.055f) / 1.055f, 2.4f);
    };
    float r0 = to_lin_f32(r8);
    float g0 = to_lin_f32(g8);
    float b0 = to_lin_f32(b8);
    float y_raw = std::max(0.2126729f * r0 + 0.7151522f * g0 + 0.0721750f * b0, 0.0f);

    float yf = static_cast<float>(y_flare);
    float one_m = 1.0f - yf;
    float r = r0 * one_m + yf;
    float g = g0 * one_m + yf;
    float b = b0 * one_m + yf;

    float xn = std::max((0.4124564f * r + 0.3575761f * g + 0.1804375f * b) / 0.95047f, 0.0f);
    float yn = std::max((0.2126729f * r + 0.7151522f * g + 0.0721750f * b) / 1.00000f, 0.0f);
    float zn = std::max((0.0193339f * r + 0.1191920f * g + 0.9503041f * b) / 1.08883f, 0.0f);

    constexpr float eps_f = static_cast<float>(216.0 / 24389.0);
    constexpr float kap_f = static_cast<float>(24389.0 / 27.0);
    float fx = (xn > eps_f) ? std::cbrt(xn) : (kap_f * xn + 16.0f) / 116.0f;
    float fy = (yn > eps_f) ? std::cbrt(yn) : (kap_f * yn + 16.0f) / 116.0f;
    float fz = (zn > eps_f) ? std::cbrt(zn) : (kap_f * zn + 16.0f) / 116.0f;

    float ym = static_cast<float>(y_mesopic);
    float s_meso = (ym > 0.0f) ? (y_raw / (y_raw + ym)) : 1.0f;
    out_L = static_cast<double>(116.0f * fy - 16.0f);
    out_a = static_cast<double>((500.0f * (fx - fy)) * s_meso);
    out_b = static_cast<double>((200.0f * (fy - fz)) * s_meso);
}

inline void rgb_to_mesopic_cielab_c(
    double r8, double g8, double b8, double y_flare, double y_mesopic,
    double& out_L, double& out_a, double& out_b
) {
    double r0 = srgb_ch_to_lin(r8);
    double g0 = srgb_ch_to_lin(g8);
    double b0 = srgb_ch_to_lin(b8);
    double y_raw = 0.2126729 * r0 + 0.7151522 * g0 + 0.0721750 * b0;
    if (y_raw < 0.0) y_raw = 0.0;
    double s_meso = (y_mesopic > 0.0) ? (y_raw / (y_raw + y_mesopic)) : 1.0;

    double one_m = 1.0 - y_flare;
    double rl = r0 * one_m + y_flare;
    double gl = g0 * one_m + y_flare;
    double bl = b0 * one_m + y_flare;

    double X = (0.4124564 * rl + 0.3575761 * gl + 0.1804375 * bl) / 0.95047;
    double Y = 0.2126729 * rl + 0.7151522 * gl + 0.0721750 * bl;
    double Z = (0.0193339 * rl + 0.1191920 * gl + 0.9503041 * bl) / 1.08883;
    if (X < 0.0) X = 0.0;
    if (Y < 0.0) Y = 0.0;
    if (Z < 0.0) Z = 0.0;

    double fx = (X > kLabEps) ? std::cbrt(X) : (kLabKap * X + 16.0) / 116.0;
    double fy = (Y > kLabEps) ? std::cbrt(Y) : (kLabKap * Y + 16.0) / 116.0;
    double fz = (Z > kLabEps) ? std::cbrt(Z) : (kLabKap * Z + 16.0) / 116.0;
    out_L = 116.0 * fy - 16.0;
    out_a = 500.0 * (fx - fy) * s_meso;
    out_b = 200.0 * (fy - fz) * s_meso;
}

inline double ciede2000_scsf_sq_c(
    double L1, double a1, double b1,
    double L2, double a2, double b2,
    double eta_L2, double eta_C2
) {
    double C1 = std::hypot(a1, b1);
    double C2 = std::hypot(a2, b2);
    double C_bar = 0.5 * (C1 + C2);
    double C_bar2 = C_bar * C_bar;
    double C_bar7 = C_bar2 * C_bar2 * C_bar2 * C_bar;
    double G = 0.5 * (1.0 - std::sqrt(C_bar7 / (C_bar7 + kPow25_7)));

    double a1p = (1.0 + G) * a1;
    double a2p = (1.0 + G) * a2;
    double C1p = std::hypot(a1p, b1);
    double C2p = std::hypot(a2p, b2);

    auto hue_deg = [](double b, double ap) -> double {
        if (b == 0.0 && ap == 0.0) return 0.0;
        double d = std::atan2(b, ap) * kRad2Deg;
        if (d < 0.0) d += 360.0;
        if (d >= 360.0) d -= 360.0;
        return d;
    };
    double h1p = hue_deg(b1, a1p);
    double h2p = hue_deg(b2, a2p);

    double dLp = L2 - L1;
    double dCp = C2p - C1p;
    double Cprod = C1p * C2p;
    double dhp = 0.0, hbp = 0.0;
    if (Cprod == 0.0) {
        dhp = 0.0;
        hbp = h1p + h2p;
    } else {
        double raw = h2p - h1p;
        if (std::abs(raw) <= 180.0) {
            dhp = raw;
            hbp = 0.5 * (h1p + h2p);
        } else {
            dhp = (raw > 180.0) ? (raw - 360.0) : (raw + 360.0);
            double hsum = h1p + h2p;
            hbp = (hsum < 360.0) ? (0.5 * (hsum + 360.0)) : (0.5 * (hsum - 360.0));
        }
    }
    double dHp = 2.0 * std::sqrt(Cprod) * std::sin(0.5 * dhp * kDeg2Rad);

    double Lbp = 0.5 * (L1 + L2);
    double Cbp = 0.5 * (C1p + C2p);
    double T = 1.0
        - 0.17 * std::cos((hbp - 30.0) * kDeg2Rad)
        + 0.24 * std::cos((2.0 * hbp) * kDeg2Rad)
        + 0.32 * std::cos((3.0 * hbp + 6.0) * kDeg2Rad)
        - 0.20 * std::cos((4.0 * hbp - 63.0) * kDeg2Rad);
    double dt = (hbp - 275.0) * 0.04;
    double dtheta = 30.0 * std::exp(-(dt * dt));
    double Cbp2 = Cbp * Cbp;
    double Cbp7 = Cbp2 * Cbp2 * Cbp2 * Cbp;
    double RC = 2.0 * std::sqrt(Cbp7 / (Cbp7 + kPow25_7));

    double L50 = Lbp - 50.0;
    double SL = 1.0 + (0.015 * L50 * L50) / std::sqrt(20.0 + L50 * L50);
    double SC = 1.0 + 0.045 * Cbp;
    double SH = 1.0 + 0.015 * Cbp * T;
    double RT = -std::sin(2.0 * dtheta * kDeg2Rad) * RC;

    double tL = dLp / SL;
    double tC = dCp / SC;
    double tH = dHp / SH;
    double lum_sq = tL * tL;
    double chr_sq = tC * tC + tH * tH + RT * tC * tH;
    if (chr_sq < 0.0) chr_sq = 0.0;
    return eta_L2 * lum_sq + eta_C2 * chr_sq;
}

struct RagData {
    std::vector<int32_t> ea;
    std::vector<int32_t> eb;
    std::vector<int32_t> cnt;
    std::vector<double> b_sum;
    std::vector<int64_t> perim;
};

struct RagSlot {
    uint64_t key;   // 0 = empty (stored as ((lo+1) << 32) | (hi+1))
    int32_t cnt;
    double b_sum;
};

void extract_rag_internal(
    const int32_t* face_id,
    const float* v4_edge,
    int h2,
    int w2,
    int n_faces,
    RagData& out
) {
    out.ea.clear();
    out.eb.clear();
    out.cnt.clear();
    out.b_sum.clear();
    out.perim.assign(n_faces, 0);
    if (h2 <= 0 || w2 <= 0 || n_faces <= 0) return;

    // Border perimeter
    const int32_t* top_row = face_id;
    const int32_t* bot_row = face_id + static_cast<size_t>(h2 - 1) * w2;
    for (int x = 0; x < w2; ++x) {
        out.perim[top_row[x]]++;
        out.perim[bot_row[x]]++;
    }
    for (int y = 0; y < h2; ++y) {
        out.perim[face_id[static_cast<size_t>(y) * w2]]++;
        out.perim[face_id[static_cast<size_t>(y) * w2 + (w2 - 1)]]++;
    }

    size_t cap = 1024;
    size_t want = static_cast<size_t>(std::max(n_faces, 64)) * 8;
    while (cap < want) cap <<= 1;
    std::vector<RagSlot> table(cap, RagSlot{0, 0, 0.0});
    size_t mask = cap - 1;
    size_t used = 0;

    auto rehash = [&]() {
        size_t ncap = cap << 1;
        size_t nmask = ncap - 1;
        std::vector<RagSlot> ntab(ncap, RagSlot{0, 0, 0.0});
        for (const auto& s : table) {
            if (s.key == 0) continue;
            uint64_t h = (s.key * 11400714819323198485ULL) >> 32;
            size_t pos = static_cast<size_t>(h ^ s.key) & nmask;
            while (ntab[pos].key != 0) pos = (pos + 1) & nmask;
            ntab[pos] = s;
        }
        table.swap(ntab);
        cap = ncap;
        mask = nmask;
    };

    auto add_seam = [&](int32_t a, int32_t b, double bv) {
        out.perim[a]++;
        out.perim[b]++;
        int32_t lo = (a < b) ? a : b;
        int32_t hi = (a < b) ? b : a;
        uint64_t key = (static_cast<uint64_t>(lo + 1) << 32) | static_cast<uint32_t>(hi + 1);
        if (used * 10 >= cap * 6) rehash();
        uint64_t h = (key * 11400714819323198485ULL) >> 32;
        size_t pos = static_cast<size_t>(h ^ key) & mask;
        while (true) {
            if (table[pos].key == key) {
                table[pos].cnt++;
                table[pos].b_sum += bv;
                return;
            }
            if (table[pos].key == 0) {
                table[pos] = {key, 1, bv};
                used++;
                return;
            }
            pos = (pos + 1) & mask;
        }
    };

    // Horizontal seams (y vs y+1)
    for (int y = 0; y < h2 - 1; ++y) {
        const int32_t* r0 = face_id + static_cast<size_t>(y) * w2;
        const int32_t* r1 = face_id + static_cast<size_t>(y + 1) * w2;
        const float* e0 = v4_edge ? (v4_edge + static_cast<size_t>(y) * w2) : nullptr;
        const float* e1 = v4_edge ? (v4_edge + static_cast<size_t>(y + 1) * w2) : nullptr;
        for (int x = 0; x < w2; ++x) {
            int32_t a = r0[x], b = r1[x];
            if (a != b) {
                double bv = e0 ? static_cast<double>(std::max(e0[x], e1[x])) : 0.0;
                add_seam(a, b, bv);
            }
        }
    }
    // Vertical seams (x vs x+1)
    for (int y = 0; y < h2; ++y) {
        const int32_t* row = face_id + static_cast<size_t>(y) * w2;
        const float* er = v4_edge ? (v4_edge + static_cast<size_t>(y) * w2) : nullptr;
        for (int x = 0; x < w2 - 1; ++x) {
            int32_t a = row[x], b = row[x + 1];
            if (a != b) {
                double bv = er ? static_cast<double>(std::max(er[x], er[x + 1])) : 0.0;
                add_seam(a, b, bv);
            }
        }
    }

    for (int r = 0; r < n_faces; ++r) {
        if (out.perim[r] < 4) out.perim[r] = 4;
    }

    if (used == 0) return;
    std::vector<RagSlot> items;
    items.reserve(used);
    for (const auto& s : table) {
        if (s.key != 0) items.push_back(s);
    }
    std::sort(items.begin(), items.end(), [](const RagSlot& x, const RagSlot& y) {
        return x.key < y.key;
    });
    out.ea.resize(used);
    out.eb.resize(used);
    out.cnt.resize(used);
    out.b_sum.resize(used);
    for (size_t i = 0; i < used; ++i) {
        out.ea[i] = static_cast<int32_t>((items[i].key >> 32) - 1);
        out.eb[i] = static_cast<int32_t>((items[i].key & 0xFFFFFFFFULL) - 1);
        out.cnt[i] = items[i].cnt;
        out.b_sum[i] = items[i].b_sum;
    }
}

inline void sample_bilinear_rgb_rep(
    const float* img, int h, int w, float fx, float fy,
    float& r, float& g, float& b
) {
    int x0 = static_cast<int>(std::floor(fx));
    int y0 = static_cast<int>(std::floor(fy));
    float dx = fx - static_cast<float>(x0);
    float dy = fy - static_cast<float>(y0);
    int cx0 = clamp_i(x0, 0, w - 1);
    int cx1 = clamp_i(x0 + 1, 0, w - 1);
    int cy0 = clamp_i(y0, 0, h - 1);
    int cy1 = clamp_i(y0 + 1, 0, h - 1);
    float w00 = (1.0f - dx) * (1.0f - dy);
    float w01 = dx * (1.0f - dy);
    float w10 = (1.0f - dx) * dy;
    float w11 = dx * dy;
    const float* p00 = img + (static_cast<size_t>(cy0) * w + cx0) * 3;
    const float* p01 = img + (static_cast<size_t>(cy0) * w + cx1) * 3;
    const float* p10 = img + (static_cast<size_t>(cy1) * w + cx0) * 3;
    const float* p11 = img + (static_cast<size_t>(cy1) * w + cx1) * 3;
    r = w00 * p00[0] + w01 * p01[0] + w10 * p10[0] + w11 * p11[0];
    g = w00 * p00[1] + w01 * p01[1] + w10 * p10[1] + w11 * p11[1];
    b = w00 * p00[2] + w01 * p01[2] + w10 * p10[2] + w11 * p11[2];
}

inline float sample_bilinear_gray_rep(const float* img, int h, int w, float fx, float fy) {
    int x0 = static_cast<int>(std::floor(fx));
    int y0 = static_cast<int>(std::floor(fy));
    float dx = fx - static_cast<float>(x0);
    float dy = fy - static_cast<float>(y0);
    int cx0 = clamp_i(x0, 0, w - 1);
    int cx1 = clamp_i(x0 + 1, 0, w - 1);
    int cy0 = clamp_i(y0, 0, h - 1);
    int cy1 = clamp_i(y0 + 1, 0, h - 1);
    float v00 = img[static_cast<size_t>(cy0) * w + cx0];
    float v01 = img[static_cast<size_t>(cy0) * w + cx1];
    float v10 = img[static_cast<size_t>(cy1) * w + cx0];
    float v11 = img[static_cast<size_t>(cy1) * w + cx1];
    return (1.0f - dx) * (1.0f - dy) * v00 + dx * (1.0f - dy) * v01 +
           (1.0f - dx) * dy * v10 + dx * dy * v11;
}

int32_t label_quantized_mask_c(
    const float* plab_w,
    const uint8_t* mask,
    int h2,
    int w2,
    double step_q,
    int32_t* out_face,
    int32_t base_id
) {
    const size_t n_pix = static_cast<size_t>(h2) * w2;
    const float inv_s = static_cast<float>(1.0 / std::max(step_q, 1e-4));
    std::vector<int32_t> keys(n_pix, 0);
    bool any_m = false;
    for (size_t i = 0; i < n_pix; ++i) {
        if (!mask[i]) continue;
        any_m = true;
        const float* p = plab_w + i * 3;
        int q0 = clamp_i(static_cast<int>(std::rint(p[0] * inv_s)), 0, 255);
        int q1 = clamp_i(static_cast<int>(std::rint((p[1] + 2.0f) * inv_s)), 0, 511);
        int q2 = clamp_i(static_cast<int>(std::rint((p[2] + 2.0f) * inv_s)), 0, 511);
        keys[i] = ((q0 << 18) | (q1 << 9) | q2) + 1;
    }
    if (!any_m) return 0;

    std::vector<int32_t> queue_buf;
    queue_buf.reserve(4096);
    int32_t n_sub = 0;
    for (int y = 0; y < h2; ++y) {
        for (int x = 0; x < w2; ++x) {
            size_t idx = static_cast<size_t>(y) * w2 + x;
            int32_t k = keys[idx];
            if (k == 0) continue;
            int32_t cid = base_id + n_sub++;
            keys[idx] = 0;
            out_face[idx] = cid;
            queue_buf.clear();
            queue_buf.push_back(static_cast<int32_t>(idx));
            size_t head = 0;
            while (head < queue_buf.size()) {
                int32_t cur = queue_buf[head++];
                int cy = cur / w2;
                int cx = cur - cy * w2;
                if (cy > 0) {
                    size_t ni = static_cast<size_t>(cur - w2);
                    if (keys[ni] == k) { keys[ni] = 0; out_face[ni] = cid; queue_buf.push_back(cur - w2); }
                }
                if (cy + 1 < h2) {
                    size_t ni = static_cast<size_t>(cur + w2);
                    if (keys[ni] == k) { keys[ni] = 0; out_face[ni] = cid; queue_buf.push_back(cur + w2); }
                }
                if (cx > 0) {
                    size_t ni = static_cast<size_t>(cur - 1);
                    if (keys[ni] == k) { keys[ni] = 0; out_face[ni] = cid; queue_buf.push_back(cur - 1); }
                }
                if (cx + 1 < w2) {
                    size_t ni = static_cast<size_t>(cur + 1);
                    if (keys[ni] == k) { keys[ni] = 0; out_face[ni] = cid; queue_buf.push_back(cur + 1); }
                }
            }
        }
    }
    return n_sub;
}

void compute_face_means_c(
    const int32_t* face_id,
    const float* values,
    size_t n_pix,
    int n_faces,
    std::vector<float>& out_means
) {
    std::vector<double> sum(static_cast<size_t>(n_faces) * 3, 0.0);
    std::vector<int64_t> cnt(n_faces, 0);
    for (size_t i = 0; i < n_pix; ++i) {
        int32_t f = face_id[i];
        if (f < 0) continue;
        cnt[f]++;
        const float* v = values + i * 3;
        double* s = sum.data() + static_cast<size_t>(f) * 3;
        s[0] += v[0];
        s[1] += v[1];
        s[2] += v[2];
    }
    out_means.resize(static_cast<size_t>(n_faces) * 3);
    for (int f = 0; f < n_faces; ++f) {
        double inv = 1.0 / static_cast<double>(std::max<int64_t>(cnt[f], 1));
        out_means[static_cast<size_t>(f) * 3 + 0] = static_cast<float>(sum[static_cast<size_t>(f) * 3 + 0] * inv);
        out_means[static_cast<size_t>(f) * 3 + 1] = static_cast<float>(sum[static_cast<size_t>(f) * 3 + 1] * inv);
        out_means[static_cast<size_t>(f) * 3 + 2] = static_cast<float>(sum[static_cast<size_t>(f) * 3 + 2] * inv);
    }
}

inline bool calc_has_skel(int64_t area, int64_t sk) {
    return (sk >= 2 && static_cast<double>(sk) >= 0.10 * static_cast<double>(area)) ||
           (area <= 3 && sk >= 1 && static_cast<double>(sk) >= 0.50 * static_cast<double>(area));
}

inline bool calc_is_line(int64_t area, int64_t bd, bool hs) {
    return hs || (area >= 6 && static_cast<double>(bd) >= 0.45 * static_cast<double>(area));
}

inline double ms_edge_score_c(
    int64_t au_i, int64_t av_i,
    int64_t pu_i, int64_t pv_i,
    double Lu, double au_c, double bu_c,
    double Lv, double av_c, double bv_c,
    bool lu_f, bool lv_f,
    bool sk_u, bool sk_v,
    double w_uv, double b_sum_uv,
    double alpha, double sig_L2, double sig_C2,
    double rfov, double aric, double asm_mult
) {
    constexpr double st_L2 = 0.18 * 0.18;
    constexpr double st_C2 = 0.90 * 0.90;
    constexpr double inv6 = 1.0 / 6.0;

    double au = static_cast<double>(au_i);
    double av = static_cast<double>(av_i);
    double inv_s = 1.0 / (au + av);
    double ru = au / static_cast<double>(pu_i);
    double rv = av / static_cast<double>(pv_i);
    double r_eff = (av * ru + au * rv) * inv_s;
    double r2 = r_eff * r_eff;

    bool both_l = lu_f && lv_f;
    bool raw_threat = (lu_f && !lv_f && au_i <= 2 * av_i) || (lv_f && !lu_f && av_i <= 2 * au_i);

    double eta_L2 = raw_threat ? (r2 / (r2 + st_L2)) : (r2 / (r2 + sig_L2));
    double eta_C2 = raw_threat ? (r2 / (r2 + st_C2)) : (r2 / (r2 + sig_C2));

    double de2 = ciede2000_scsf_sq_c(Lu, au_c, bu_c, Lv, av_c, bv_c, eta_L2, eta_C2);
    bool t_has_sk = (lu_f && !lv_f) ? sk_u : sk_v;
    bool threat = raw_threat && (t_has_sk || de2 >= 36.0);
    double d_1x = (0.5 * au * av * inv_s) / w_uv;
    double sum_1d = d_1x / (d_1x + rfov);

    if (threat) {
        double sum_fac = sum_1d;
        if (t_has_sk) {
            double s_sk = d_1x / (d_1x + 0.45);
            sum_fac = (s_sk > 0.34) ? s_sk : 0.34;
        }
        double b_uv = b_sum_uv / w_uv;
        double b_eff = (b_uv > 0.72) ? b_uv : 0.72;
        double bnd_fac = 1.0 - 0.80 * b_eff;
        if (bnd_fac < 0.18) bnd_fac = 0.18;
        return (sum_fac * de2) / bnd_fac;
    }

    double a1x = 0.25 * (au * av * inv_s);
    double sum_2d = a1x / (a1x + aric);
    double sum_fac = (sum_1d < sum_2d) ? sum_1d : sum_2d;

    if (both_l) {
        return (sum_fac * de2) * asm_mult;
    }

    int64_t min_a = (au_i < av_i) ? au_i : av_i;
    double b_uv = b_sum_uv / w_uv;
    if (min_a >= 4 && b_uv >= 0.62 && de2 >= 144.0 && sum_fac < 0.34) {
        sum_fac = 0.34;
    }
    double bnd_fac = 1.0;
    if (min_a <= 2) {
        bnd_fac = 1.0;
    } else if (min_a < 8) {
        bnd_fac = 1.0 - alpha * (static_cast<double>(min_a - 2) * inv6) * b_uv;
    } else {
        bnd_fac = 1.0 - alpha * b_uv;
    }
    if (bnd_fac < 0.25) bnd_fac = 0.25;
    return (sum_fac * de2) / bnd_fac;
}

}  // namespace

// =========================================================================
// EXPORT 1: Boundary-Blocked Conductance Diffusion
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

    std::vector<float> prev(static_cast<size_t>(h) * w * 3);
    for (int it = 0; it < n_iters; ++it) {
        std::memcpy(prev.data(), img, prev.size() * sizeof(float));
        // Vertical differences (y -> y+1) matching `cur[:-1] += dt*fh; cur[1:] -= dt*fh`
        for (int y = 0; y < h - 1; ++y) {
            for (int x = 0; x < w; ++x) {
                int i0 = (y * w + x) * 3;
                int i1 = ((y + 1) * w + x) * 3;
                float d0 = prev[i1 + 0] - prev[i0 + 0];
                float d1 = prev[i1 + 1] - prev[i0 + 1];
                float d2 = prev[i1 + 2] - prev[i0 + 2];
                float g = gb_h[y * w + x] * std::exp(-(d0 * d0 + d1 * d1 + d2 * d2) * inv_2sc2);
                float f0 = dt * (g * d0), f1 = dt * (g * d1), f2 = dt * (g * d2);
                img[i0 + 0] += f0; img[i0 + 1] += f1; img[i0 + 2] += f2;
                img[i1 + 0] -= f0; img[i1 + 1] -= f1; img[i1 + 2] -= f2;
            }
        }
        // Horizontal differences (x -> x+1) matching `cur[:, :-1] += dt*fv; cur[:, 1:] -= dt*fv`
        for (int y = 0; y < h; ++y) {
            for (int x = 0; x < w - 1; ++x) {
                int i0 = (y * w + x) * 3;
                int i1 = (y * w + x + 1) * 3;
                float d0 = prev[i1 + 0] - prev[i0 + 0];
                float d1 = prev[i1 + 1] - prev[i0 + 1];
                float d2 = prev[i1 + 2] - prev[i0 + 2];
                float g = gb_v[y * (w - 1) + x] * std::exp(-(d0 * d0 + d1 * d1 + d2 * d2) * inv_2sc2);
                float f0 = dt * (g * d0), f1 = dt * (g * d1), f2 = dt * (g * d2);
                img[i0 + 0] += f0; img[i0 + 1] += f1; img[i0 + 2] += f2;
                img[i1 + 0] -= f0; img[i1 + 1] -= f1; img[i1 + 2] -= f2;
            }
        }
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
    int n_taubin,
    double disp_scale,
    int preserve_fine_rims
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

    // 4. Adaptive clearance + multi-scale volume-preserving Taubin + persistent corners per shared chain
    std::vector<double> reg_r(n_reg, 10.0);
    for (int r = 0; r < n_reg; ++r) {
        double p_r = std::max(static_cast<double>(reg_he_cnt[r]), 4.0);
        reg_r[r] = static_cast<double>(reg_areas[r]) / p_r;
    }

    const int n_chains = static_cast<int>(raw_chains.size());
    std::vector<std::vector<Vec2>> chain_orig(n_chains);
    std::vector<std::vector<Vec2>> chain_pts(n_chains);
    std::vector<std::vector<uint8_t>> chain_corners(n_chains);
    std::vector<std::vector<uint8_t>> chain_pinned(n_chains);
    std::vector<uint8_t> chain_soft(n_chains, 0);
    std::vector<uint8_t> chain_fine(n_chains, 0);
    std::vector<double> chain_disp(n_chains, 0.85);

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

        double rr_r = (rc.r_right >= 0) ? reg_r[rc.r_right] : 10.0;
        double rl_r = (rc.r_left >= 0) ? reg_r[rc.r_left] : 10.0;
        double min_r = std::min(rr_r, rl_r);
        bool fine_rim = (
            preserve_fine_rims != 0 && !rc.is_closed && reg_gray != nullptr && min_r < 0.95 &&
            std::min(rc.r_right, rc.r_left) >= 0 && nv >= 16 &&
            std::min(reg_gray[rc.r_right], reg_gray[rc.r_left]) >= 0.0f &&
            std::abs(reg_gray[rc.r_right] - reg_gray[rc.r_left]) > 0.40f
        );
        chain_fine[ci] = fine_rim ? 1 : 0;
        double c_disp = std::min(2.35, std::max(0.55, (0.95 + 0.60 * (min_r - 1.0)) * disp_scale));
        if (disp_scale == 1.0) {
            c_disp = std::min(1.80, std::max(0.85, 0.95 + 0.60 * (min_r - 1.0)));
        }

        // Check if soft interior gradient/shading iso-contour (low dE + no hard edge/corner)
        bool is_soft = false;
        if (reg_plab != nullptr && rc.r_right >= 0 && rc.r_left >= 0 && nv >= 10 &&
            std::min(reg_areas[rc.r_right], reg_areas[rc.r_left]) >= 120) {
            const float* pa = reg_plab + rc.r_right * 3;
            const float* pb = reg_plab + rc.r_left * 3;
            double dl = pa[0] - pb[0];
            double da = pa[1] - pb[1];
            double db = pa[2] - pb[2];
            double de_pair = std::sqrt(dl * dl + 4.0 * (da * da + db * db));
            if (de_pair < 0.16) {
                int i0 = (!rc.is_closed && nv >= 10) ? 3 : 0;
                int i1 = (!rc.is_closed && nv >= 10) ? (nv - 3) : nv;
                double b_sum = 0.0;
                double max_c = 0.0;
                for (int i = i0; i < i1; ++i) {
                    int ix = clamp_i(static_cast<int>(std::rint(pts_2x[i].x - 0.5)), 0, w2 - 1);
                    int iy = clamp_i(static_cast<int>(std::rint(pts_2x[i].y - 0.5)), 0, h2 - 1);
                    b_sum += bnd_2x[iy * w2 + ix];
                    double cv = static_cast<double>(cor_2x[iy * w2 + ix]);
                    if (cv > max_c) max_c = cv;
                }
                double mean_b = b_sum / std::max(1, i1 - i0);
                if (mean_b < 0.26 || (mean_b < 0.42 && max_c < 0.25)) {
                    is_soft = true;
                    // Never treat low-contrast geometric rectangles (sharp 90-deg corners at k1=5 & k2=9) as corner-free soft gradients
                    int m_chk = rc.is_closed ? (nv - 1) : nv;
                    if (m_chk >= 19) {
                        std::vector<Vec2> pts_chk = pts_2x;
                        taubin_pass_2x(pts_chk, pts_2x, rc.is_closed, base_pin, 4, 0.80);
                        int p_lo = rc.is_closed ? 0 : 9;
                        int p_hi = rc.is_closed ? m_chk : (m_chk - 9);
                        for (int idx = p_lo; idx < p_hi; ++idx) {
                            int i1p = rc.is_closed ? ((idx - 5 + m_chk) % m_chk) : (idx - 5);
                            int i1n = rc.is_closed ? ((idx + 5) % m_chk) : (idx + 5);
                            int i2p = rc.is_closed ? ((idx - 9 + m_chk) % m_chk) : (idx - 9);
                            int i2n = rc.is_closed ? ((idx + 9) % m_chk) : (idx + 9);
                            double a1x = pts_chk[idx].x - pts_chk[i1p].x, a1y = pts_chk[idx].y - pts_chk[i1p].y;
                            double a2x = pts_chk[i1n].x - pts_chk[idx].x, a2y = pts_chk[i1n].y - pts_chk[idx].y;
                            double b1x = pts_chk[idx].x - pts_chk[i2p].x, b1y = pts_chk[idx].y - pts_chk[i2p].y;
                            double b2x = pts_chk[i2n].x - pts_chk[idx].x, b2y = pts_chk[i2n].y - pts_chk[idx].y;
                            double cos1 = (a1x * a2x + a1y * a2y) / std::max(std::hypot(a1x, a1y) * std::hypot(a2x, a2y), 1e-6);
                            double cos2 = (b1x * b2x + b1y * b2y) / std::max(std::hypot(b1x, b1y) * std::hypot(b2x, b2y), 1e-6);
                            if (cos1 < 0.35 && cos2 < 0.45) {
                                is_soft = false;
                                break;
                            }
                        }
                    }
                }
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
            c_disp = 2.8;
            taubin_pass_2x(chain_pts[ci], pts_2x, rc.is_closed, chain_pinned[ci], 22, c_disp);
            taubin_multiscale_2x(chain_pts[ci], pts_2x, rc.is_closed, chain_pinned[ci], 10, 3, c_disp);
            std::vector<uint8_t> no_cor(nv, 0);
            smooth_small_spikes_2x(chain_pts[ci], pts_2x, rc.is_closed, chain_pinned[ci], no_cor, 14, 3.4);
        } else {
            int n_pre = (min_r > 1.0) ? std::max(12, n_taubin + 4) : std::max(8, n_taubin);
            int n_med_pre = (min_r >= 1.0 || fine_rim) ? 10 : 0;
            int n_post = (min_r > 1.0) ? 8 : 6;
            int n_med_post = (min_r >= 1.0 || fine_rim) ? 6 : 0;

            std::vector<Vec2> pts_cor = pts_2x;
            taubin_pass_2x(pts_cor, pts_2x, rc.is_closed, base_pin, 4, std::min(0.85, c_disp));
            detect_corners_on_smoothed_2x(pts_cor, rc.is_closed, cor_2x, w2, h2, chain_corners[ci]);
            chain_pinned[ci].resize(nv);
            std::vector<uint8_t> true_int_corners(nv, 0);
            for (int i = 0; i < nv; ++i) {
                chain_pinned[ci][i] = (base_pin[i] || chain_corners[ci][i]) ? 1 : 0;
                if (chain_corners[ci][i] && !base_pin[i]) {
                    true_int_corners[i] = 1;
                }
            }
            std::vector<Vec2> pts_fair = pts_2x;
            taubin_pass_2x(pts_fair, pts_2x, rc.is_closed, chain_pinned[ci], n_pre, c_disp);
            if (n_med_pre > 0) {
                taubin_multiscale_2x(pts_fair, pts_2x, rc.is_closed, chain_pinned[ci], n_med_pre, 3, c_disp);
            }
            bool has_g = (reg_gray != nullptr && rc.r_right >= 0 && rc.r_left >= 0);
            double gr_v = has_g ? static_cast<double>(reg_gray[rc.r_right]) : 0.0;
            double gl_v = has_g ? static_cast<double>(reg_gray[rc.r_left]) : 0.0;
            subpixel_iso_pull_2x(
                pts_fair, pts_2x, rc.is_closed, chain_pinned[ci], sr_gray_2x, h2, w2, gr_v, gl_v, has_g, c_disp,
                fine_rim ? 0 : 2
            );
            taubin_pass_2x(pts_fair, pts_2x, rc.is_closed, chain_pinned[ci], n_post, c_disp);
            if (n_med_post > 0) {
                taubin_multiscale_2x(pts_fair, pts_2x, rc.is_closed, chain_pinned[ci], n_med_post, 3, c_disp);
            }
            if (min_r >= 1.05) {
                smooth_small_spikes_2x(pts_fair, pts_2x, rc.is_closed, chain_pinned[ci], true_int_corners, 12, std::min(3.4, c_disp * 1.85));
            }
            chain_pts[ci] = std::move(pts_fair);
        }
        chain_disp[ci] = c_disp;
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
                if ((c_dom >= 1.25 * c_bc && c_dom >= 0.12) || (dot_ij < -0.74 && c_dom >= 0.85 * c_bc)) {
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
        for (int rd = 0; rd < 6; ++rd) {
            for (const auto& tj : smooth_tj) {
                int cia = tj.ci[tj.dom_a];
                int cib = tj.ci[tj.dom_b];
                const auto& pts_a = chain_pts[cia];
                const auto& pts_b = chain_pts[cib];
                Vec2 p_cur = (tj.ef[tj.dom_a] == 0) ? pts_a.front() : pts_a.back();
                Vec2 nb_a1 = (tj.ef[tj.dom_a] == 0) ? pts_a[1] : pts_a[pts_a.size() - 2];
                Vec2 nb_b1 = (tj.ef[tj.dom_b] == 0) ? pts_b[1] : pts_b[pts_b.size() - 2];
                Vec2 nb_a = nb_a1;
                if (pts_a.size() >= 3) {
                    Vec2 nb_a2 = (tj.ef[tj.dom_a] == 0) ? pts_a[2] : pts_a[pts_a.size() - 3];
                    nb_a = {0.5 * (nb_a1.x + nb_a2.x), 0.5 * (nb_a1.y + nb_a2.y)};
                }
                Vec2 nb_b = nb_b1;
                if (pts_b.size() >= 3) {
                    Vec2 nb_b2 = (tj.ef[tj.dom_b] == 0) ? pts_b[2] : pts_b[pts_b.size() - 3];
                    nb_b = {0.5 * (nb_b1.x + nb_b2.x), 0.5 * (nb_b1.y + nb_b2.y)};
                }
                Vec2 p_mid = {0.5 * (nb_a.x + nb_b.x), 0.5 * (nb_a.y + nb_b.y)};
                Vec2 p_cand = {p_cur.x + 0.65 * (p_mid.x - p_cur.x), p_cur.y + 0.65 * (p_mid.y - p_cur.y)};
                double tj_disp = std::min(1.30, std::min(chain_disp[cia], chain_disp[cib]));
                double dx = p_cand.x - tj.orig_xy.x, dy = p_cand.y - tj.orig_xy.y;
                double dlen = std::hypot(dx, dy);
                if (dlen > tj_disp) {
                    p_cand.x = tj.orig_xy.x + dx * (tj_disp / dlen);
                    p_cand.y = tj.orig_xy.y + dy * (tj_disp / dlen);
                }
                for (int k = 0; k < 3; ++k) {
                    if (tj.ef[k] == 0) chain_pts[tj.ci[k]].front() = p_cand;
                    else chain_pts[tj.ci[k]].back() = p_cand;
                }
            }
            for (int ci : touched_list) {
                taubin_pass_2x(chain_pts[ci], chain_orig[ci], false, chain_pinned[ci], 2, chain_disp[ci]);
            }
        }
    }

    // 5b. Post-T-junction fine-rim 19-tap BORDER_REFLECT Gaussian fairing (sigma=2.5, clamp 0.55)
    {
        double gk[19];
        double gsum = 0.0;
        for (int j = -9; j <= 9; ++j) {
            double v = std::exp(-0.5 * (static_cast<double>(j) / 2.5) * (static_cast<double>(j) / 2.5));
            gk[j + 9] = v;
            gsum += v;
        }
        for (int j = 0; j < 19; ++j) gk[j] /= gsum;
        std::vector<int> dpin;
        std::vector<Vec2> sm;
        for (int ci = 0; ci < n_chains; ++ci) {
            if (!chain_fine[ci]) continue;
            auto& pts = chain_pts[ci];
            const int n = static_cast<int>(pts.size());
            if (n <= 20) continue;
            dist_to_pinned_2x(chain_pinned[ci], false, dpin);
            sm.resize(n);
            for (int i = 0; i < n; ++i) {
                double sx = 0.0, sy = 0.0;
                for (int j = -9; j <= 9; ++j) {
                    int idx = i + j;
                    if (idx < 0) idx = -idx - 1;
                    else if (idx >= n) idx = 2 * n - 1 - idx;
                    double wj = gk[j + 9];
                    sx += wj * pts[idx].x;
                    sy += wj * pts[idx].y;
                }
                sm[i] = {sx, sy};
            }
            for (int i = 0; i < n; ++i) {
                double w = clamp_d(static_cast<double>(dpin[i]) / 6.0, 0.0, 1.0);
                double dx = sm[i].x - pts[i].x;
                double dy = sm[i].y - pts[i].y;
                double dn = std::max(std::hypot(dx, dy), 1e-8);
                double w_eff = std::min(w, 0.55 / dn);
                pts[i].x += dx * w_eff;
                pts[i].y += dy * w_eff;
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
    H->chain_is_fine_rim = std::move(chain_fine);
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
    uint8_t* chain_is_fine_rim,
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
        std::memcpy(chain_is_fine_rim, H->chain_is_fine_rim.data(), H->n_chains * sizeof(uint8_t));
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
    const uint8_t* is_fine_rim,
    double tol
) {
    auto* F = new FitHandle();
    F->n_chains = n_chains;
    F->fwd_starts.resize(static_cast<size_t>(n_chains) * 2);
    F->rev_starts.resize(static_cast<size_t>(n_chains) * 2);
    F->fwd_shoelace.assign(static_cast<size_t>(n_chains), 0.0);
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
            F->fwd_shoelace[ci] = 0.0;
            continue;
        }

        double ch_tol = is_soft_grad[ci] ? std::max(tol * 1.65, 0.50) : tol;
        if (is_fine_rim != nullptr && is_fine_rim[ci]) {
            ch_tol = std::min(ch_tol, 0.10);
        }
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

        merge_collinear_lines(start_f, prims_f, 0.035);
        for (const auto& pr : prims_f) F->cmd_counts[pr.kind]++;
        Vec2 start_r{};
        reverse_prims(start_f, prims_f, start_r, prims_r);

        F->fwd_starts[ci * 2] = start_f.x; F->fwd_starts[ci * 2 + 1] = start_f.y;
        F->rev_starts[ci * 2] = start_r.x; F->rev_starts[ci * 2 + 1] = start_r.y;
        F->fwd_shoelace[ci] = compute_chain_shoelace(start_f, prims_f);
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
    double* fwd_shoelace,
    int32_t* fwd_str_offsets,
    int32_t* rev_str_offsets,
    char* fwd_buf,
    char* rev_buf
) {
    auto* F = static_cast<FitHandle*>(handle);
    if (F->n_chains > 0) {
        std::memcpy(fwd_starts, F->fwd_starts.data(), F->fwd_starts.size() * sizeof(double));
        std::memcpy(rev_starts, F->rev_starts.data(), F->rev_starts.size() * sizeof(double));
        std::memcpy(fwd_shoelace, F->fwd_shoelace.data(), F->fwd_shoelace.size() * sizeof(double));
    }
    std::memcpy(fwd_str_offsets, F->fwd_str_offsets.data(), F->fwd_str_offsets.size() * sizeof(int32_t));
    std::memcpy(rev_str_offsets, F->rev_str_offsets.data(), F->rev_str_offsets.size() * sizeof(int32_t));
    if (!F->fwd_buf.empty()) std::memcpy(fwd_buf, F->fwd_buf.data(), F->fwd_buf.size());
    if (!F->rev_buf.empty()) std::memcpy(rev_buf, F->rev_buf.data(), F->rev_buf.size());
}

LUMINA_EXPORT void fit_free_c(void* handle) {
    delete static_cast<FitHandle*>(handle);
}

// =========================================================================
// EXPORT 5: Plateau-Guarded Tangential-Smoothed Bilinear AA Unmixing
// =========================================================================
LUMINA_EXPORT void unmix_aa_edges_c(
    const uint8_t* sr_u8,        // (h2, w2, 3)
    const float* bnd_2x,         // (h2, w2)
    const float* nx_arr,         // (h2, w2)
    const float* ny_arr,         // (h2, w2)
    const float* glen_arr,       // (h2, w2)
    const float* ink_center_2x,  // (h2, w2) or nullptr
    const uint8_t* skel_2x,      // (h2, w2) or nullptr
    int h2,
    int w2,
    int iters,
    float plateau_ratio,
    uint8_t* out_u8              // (h2, w2, 3)
) {
    const size_t n_pix = static_cast<size_t>(h2) * w2;
    if (n_pix == 0) return;

    std::vector<float> src_raw(n_pix * 3);
    constexpr float inv255 = 1.0f / 255.0f;
    for (size_t i = 0; i < n_pix * 3; ++i) {
        src_raw[i] = static_cast<float>(sr_u8[i]) * inv255;
    }

    // 1. 1-pass color-gated tangential smoothing along V5 contour (`+-1.0 px @ 2x`)
    std::vector<float> src_f(n_pix * 3);
    constexpr float inv_2sc2 = 1.0f / (2.0f * 0.06f * 0.06f);
    for (int y = 0; y < h2; ++y) {
        for (int x = 0; x < w2; ++x) {
            size_t idx = static_cast<size_t>(y) * w2 + x;
            const float* s0 = src_raw.data() + idx * 3;
            float* dst = src_f.data() + idx * 3;
            if (bnd_2x[idx] < 0.16f && glen_arr[idx] < 0.04f) {
                dst[0] = s0[0]; dst[1] = s0[1]; dst[2] = s0[2];
                continue;
            }
            float tx_u = ny_arr[idx];
            float ty_u = -nx_arr[idx];
            float ar = s0[0], ag = s0[1], ab = s0[2];
            float wsum = 1.0f;
            for (int k = 0; k < 2; ++k) {
                float s_t = (k == 0) ? -1.0f : 1.0f;
                float nr, ng, nb;
                sample_bilinear_rgb_rep(src_raw.data(), h2, w2, x + s_t * tx_u, y + s_t * ty_u, nr, ng, nb);
                float dr = nr - s0[0], dg = ng - s0[1], db = nb - s0[2];
                float w_eff = 0.70f * std::exp(-(dr * dr + dg * dg + db * db) * inv_2sc2);
                ar += nr * w_eff;
                ag += ng * w_eff;
                ab += nb * w_eff;
                wsum += w_eff;
            }
            float iw = 1.0f / wsum;
            dst[0] = ar * iw; dst[1] = ag * iw; dst[2] = ab * iw;
        }
    }

    // 2. Outer plateau check ONCE on `src_f` -> collect active crisp-AA pixel indices
    std::vector<size_t> crisp_idx;
    crisp_idx.reserve(n_pix / 8);
    for (int y = 0; y < h2; ++y) {
        for (int x = 0; x < w2; ++x) {
            size_t idx = static_cast<size_t>(y) * w2 + x;
            if (bnd_2x[idx] < 0.18f && glen_arr[idx] < 0.05f) continue;
            float nx = nx_arr[idx], ny = ny_arr[idx];
            float sp_r, sp_g, sp_b, sn_r, sn_g, sn_b;
            sample_bilinear_rgb_rep(src_f.data(), h2, w2, x + 1.5f * nx, y + 1.5f * ny, sp_r, sp_g, sp_b);
            sample_bilinear_rgb_rep(src_f.data(), h2, w2, x - 1.5f * nx, y - 1.5f * ny, sn_r, sn_g, sn_b);
            float v0 = sp_r - sn_r, v1 = sp_g - sn_g, v2 = sp_b - sn_b;
            float v2_0 = v0 * v0 + v1 * v1 + v2 * v2;
            if (v2_0 < 0.005f) continue;
            float sp2_r, sp2_g, sp2_b, sn2_r, sn2_g, sn2_b;
            sample_bilinear_rgb_rep(src_f.data(), h2, w2, x + 3.0f * nx, y + 3.0f * ny, sp2_r, sp2_g, sp2_b);
            float dp_r = sp2_r - sp_r, dp_g = sp2_g - sp_g, dp_b = sp2_b - sp_b;
            if (dp_r * dp_r + dp_g * dp_g + dp_b * dp_b > plateau_ratio * v2_0) continue;
            sample_bilinear_rgb_rep(src_f.data(), h2, w2, x - 3.0f * nx, y - 3.0f * ny, sn2_r, sn2_g, sn2_b);
            float dn_r = sn2_r - sn_r, dn_g = sn2_g - sn_g, dn_b = sn2_b - sn_b;
            if (dn_r * dn_r + dn_g * dn_g + dn_b * dn_b > plateau_ratio * v2_0) continue;
            crisp_idx.push_back(idx);
        }
    }

    // 3. Continuous bilinear 1-px AA unmixing strictly on verified flat-plateau edges
    std::vector<float> img = src_f;
    std::vector<float> next_rgb(crisp_idx.size() * 3);
    std::vector<uint8_t> snapped(crisp_idx.size());
    const int n_it = std::max(1, iters);
    for (int it = 0; it < n_it; ++it) {
        bool any_aa = false;
        for (size_t k = 0; k < crisp_idx.size(); ++k) {
            snapped[k] = 0;
            size_t idx = crisp_idx[k];
            int y = static_cast<int>(idx / w2);
            int x = static_cast<int>(idx - static_cast<size_t>(y) * w2);
            float nx = nx_arr[idx], ny = ny_arr[idx];
            float cp_r, cp_g, cp_b, cn_r, cn_g, cn_b;
            sample_bilinear_rgb_rep(img.data(), h2, w2, x + 1.5f * nx, y + 1.5f * ny, cp_r, cp_g, cp_b);
            sample_bilinear_rgb_rep(img.data(), h2, w2, x - 1.5f * nx, y - 1.5f * ny, cn_r, cn_g, cn_b);
            float vr = cp_r - cn_r, vg = cp_g - cn_g, vb = cp_b - cn_b;
            float v2 = vr * vr + vg * vg + vb * vb;
            if (v2 < 0.005f) continue;
            float inv_v2 = 1.0f / std::max(v2, 1e-6f);
            const float* im = img.data() + idx * 3;
            float alpha = ((im[0] - cn_r) * vr + (im[1] - cn_g) * vg + (im[2] - cn_b) * vb) * inv_v2;
            if (alpha <= 0.05f || alpha >= 0.95f) continue;
            float ac = clamp_f(alpha, 0.0f, 1.0f);
            float pr = cn_r + ac * vr, pg = cn_g + ac * vg, pb = cn_b + ac * vb;
            float dr = im[0] - pr, dg = im[1] - pg, db = im[2] - pb;
            float perp2 = dr * dr + dg * dg + db * db;
            if (perp2 > 0.012f * v2 || perp2 > 0.0036f) continue;
            const float* sf = src_f.data() + idx * 3;
            float alpha_src = ((sf[0] - cn_r) * vr + (sf[1] - cn_g) * vg + (sf[2] - cn_b) * vb) * inv_v2;
            if (alpha_src >= 0.50f) {
                next_rgb[k * 3 + 0] = cp_r; next_rgb[k * 3 + 1] = cp_g; next_rgb[k * 3 + 2] = cp_b;
            } else {
                next_rgb[k * 3 + 0] = cn_r; next_rgb[k * 3 + 1] = cn_g; next_rgb[k * 3 + 2] = cn_b;
            }
            snapped[k] = 1;
            any_aa = true;
        }
        if (!any_aa) break;
        for (size_t k = 0; k < crisp_idx.size(); ++k) {
            if (!snapped[k]) continue;
            size_t idx = crisp_idx[k];
            img[idx * 3 + 0] = next_rgb[k * 3 + 0];
            img[idx * 3 + 1] = next_rgb[k * 3 + 1];
            img[idx * 3 + 2] = next_rgb[k * 3 + 2];
        }
    }

    // 4. First-class CNN skeleton & dark ridge protection
    bool has_skel = false;
    if (skel_2x != nullptr) {
        for (size_t i = 0; i < n_pix; ++i) {
            if (skel_2x[i]) { has_skel = true; break; }
        }
    }
    if (has_skel) {
        for (size_t i = 0; i < n_pix; ++i) {
            if (skel_2x[i]) {
                img[i * 3 + 0] = src_f[i * 3 + 0];
                img[i * 3 + 1] = src_f[i * 3 + 1];
                img[i * 3 + 2] = src_f[i * 3 + 2];
            }
        }
    } else if (ink_center_2x != nullptr) {
        std::vector<float> gray(n_pix);
        for (size_t i = 0; i < n_pix; ++i) {
            gray[i] = 0.2126f * src_f[i * 3 + 0] + 0.7152f * src_f[i * 3 + 1] + 0.0722f * src_f[i * 3 + 2];
        }
        for (int y = 0; y < h2; ++y) {
            for (int x = 0; x < w2; ++x) {
                size_t idx = static_cast<size_t>(y) * w2 + x;
                if (ink_center_2x[idx] < 0.35f) continue;
                float g_clean = 0.2126f * img[idx * 3 + 0] + 0.7152f * img[idx * 3 + 1] + 0.0722f * img[idx * 3 + 2];
                if (g_clean <= gray[idx] + (6.0f / 255.0f)) continue;
                float nx = nx_arr[idx], ny = ny_arr[idx];
                float gp = sample_bilinear_gray_rep(gray.data(), h2, w2, x + 3.0f * nx, y + 3.0f * ny);
                float gn = sample_bilinear_gray_rep(gray.data(), h2, w2, x - 3.0f * nx, y - 3.0f * ny);
                if (gray[idx] < 0.5f * (gp + gn) - (4.0f / 255.0f)) {
                    img[idx * 3 + 0] = src_f[idx * 3 + 0];
                    img[idx * 3 + 1] = src_f[idx * 3 + 1];
                    img[idx * 3 + 2] = src_f[idx * 3 + 2];
                }
            }
        }
    }

    for (size_t i = 0; i < n_pix * 3; ++i) {
        out_u8[i] = static_cast<uint8_t>(clamp_i(static_cast<int>(std::rint(img[i] * 255.0f)), 0, 255));
    }
}

// =========================================================================
// EXPORT 6: Phase F1 V5-Wall-Blocked Atomic Face Growing
// =========================================================================
LUMINA_EXPORT int32_t grow_atomic_faces_c(
    const float* plab_w,          // (h2, w2, 3)
    const float* sr_srgb,         // (h2, w2, 3)
    const float* bnd_2x,          // (h2, w2)
    const float* ic_2x,           // (h2, w2) or nullptr
    const uint8_t* skel_2x,       // (h2, w2) or nullptr
    const uint8_t* stroke_body_2x,// (h2, w2) or nullptr
    int h2,
    int w2,
    double tau_step,
    double tau_diam,
    double tau_ridge_diam,
    double wall_bnd_thr,
    double ridge_ic_protect,
    int32_t* out_face             // (h2, w2) output
) {
    const size_t n_pix = static_cast<size_t>(h2) * w2;
    std::fill(out_face, out_face + n_pix, -1);
    if (n_pix == 0) return 0;

    std::vector<uint8_t> stroke_reserve(n_pix, 0);
    std::vector<uint8_t> non_stroke_guard(n_pix, 0);
    std::vector<uint8_t> mask(n_pix, 0);
    const float wall_thr_f = static_cast<float>(wall_bnd_thr);
    const float ridge_ic_f = static_cast<float>(ridge_ic_protect);

    for (size_t i = 0; i < n_pix; ++i) {
        uint8_t sr = 0;
        if (stroke_body_2x && stroke_body_2x[i]) sr = 1;
        if (skel_2x && skel_2x[i]) sr = 1;
        stroke_reserve[i] = sr;
        float icv = ic_2x ? ic_2x[i] : 0.0f;
        non_stroke_guard[i] = (!sr && icv < ridge_ic_f) ? 1 : 0;
        mask[i] = (bnd_2x[i] < wall_thr_f && !sr) ? 1 : 0;
    }

    // Pass 1: Interior faces
    int32_t n_faces = label_quantized_mask_c(plab_w, mask.data(), h2, w2, std::max(tau_diam * 0.90, 0.020), out_face, 0);

    struct Upd { size_t idx; int32_t fid; };
    std::vector<Upd> updates;
    std::vector<float> means;

    // Pass 1b: Clean-wall hugging (2 passes)
    if (n_faces > 0) {
        const float wall_step2 = static_cast<float>((0.65 * tau_step) * (0.65 * tau_step));
        const float wall_diam2 = static_cast<float>((0.65 * tau_diam) * (0.65 * tau_diam));
        const int dys[4] = {-1, 1, 0, 0};
        const int dxs[4] = {0, 0, -1, 1};
        for (int pass = 0; pass < 2; ++pass) {
            bool any_u = false;
            for (size_t i = 0; i < n_pix; ++i) {
                if (out_face[i] < 0 && non_stroke_guard[i]) { any_u = true; break; }
            }
            if (!any_u) break;
            compute_face_means_c(out_face, plab_w, n_pix, n_faces, means);
            updates.clear();
            for (int y = 0; y < h2; ++y) {
                for (int x = 0; x < w2; ++x) {
                    size_t idx = static_cast<size_t>(y) * w2 + x;
                    if (out_face[idx] >= 0 || !non_stroke_guard[idx]) continue;
                    const float* qp = plab_w + idx * 3;
                    int32_t best_f = -1;
                    float best_d2 = 1e30f;
                    for (int k = 0; k < 4; ++k) {
                        int ny = y + dys[k], nx = x + dxs[k];
                        if (ny < 0 || ny >= h2 || nx < 0 || nx >= w2) continue;
                        size_t ni = static_cast<size_t>(ny) * w2 + nx;
                        int32_t nf = out_face[ni];
                        if (nf < 0) continue;
                        const float* np = plab_w + ni * 3;
                        float ds0 = qp[0] - np[0], ds1 = qp[1] - np[1], ds2 = qp[2] - np[2];
                        if (ds0 * ds0 + ds1 * ds1 + ds2 * ds2 > wall_step2) continue;
                        const float* fp = means.data() + static_cast<size_t>(nf) * 3;
                        float dm0 = qp[0] - fp[0], dm1 = qp[1] - fp[1], dm2 = qp[2] - fp[2];
                        float dm_sq = dm0 * dm0 + dm1 * dm1 + dm2 * dm2;
                        if (dm_sq <= wall_diam2 && dm_sq < best_d2) {
                            best_d2 = dm_sq;
                            best_f = nf;
                        }
                    }
                    if (best_f >= 0) updates.push_back({idx, best_f});
                }
            }
            if (updates.empty()) break;
            for (const auto& u : updates) out_face[u.idx] = u.fid;
        }
    }

    // Pass 2a: Strictly colinear 1-px AA border snap (2 passes)
    if (n_faces > 1) {
        const int dys[4] = {0, 1, 1, 1};
        const int dxs[4] = {1, 0, 1, -1};
        for (int pass = 0; pass < 2; ++pass) {
            bool any_u = false;
            for (size_t i = 0; i < n_pix; ++i) {
                if (out_face[i] < 0 && non_stroke_guard[i]) { any_u = true; break; }
            }
            if (!any_u) break;
            compute_face_means_c(out_face, sr_srgb, n_pix, n_faces, means);
            updates.clear();
            for (int y = 0; y < h2; ++y) {
                for (int x = 0; x < w2; ++x) {
                    size_t idx = static_cast<size_t>(y) * w2 + x;
                    if (out_face[idx] >= 0 || !non_stroke_guard[idx]) continue;
                    const float* u = sr_srgb + idx * 3;
                    int32_t best_f = -1;
                    float best_d2 = 1e30f;
                    for (int k = 0; k < 4; ++k) {
                        int dy = dys[k], dx = dxs[k];
                        int ay = std::abs(dy), ax = std::abs(dx);
                        if (y < ay || y >= h2 - ay || x < ax || x >= w2 - ax) continue;
                        int32_t id1 = out_face[static_cast<size_t>(y - dy) * w2 + (x - dx)];
                        int32_t id2 = out_face[static_cast<size_t>(y + dy) * w2 + (x + dx)];
                        if (id1 < 0 || id2 < 0 || id1 == id2) continue;
                        const float* a = means.data() + static_cast<size_t>(id1) * 3;
                        const float* b = means.data() + static_cast<size_t>(id2) * 3;
                        float v0 = b[0] - a[0], v1 = b[1] - a[1], v2 = b[2] - a[2];
                        float v_sq = v0 * v0 + v1 * v1 + v2 * v2;
                        if (v_sq < 0.008f) continue;
                        float t = ((u[0] - a[0]) * v0 + (u[1] - a[1]) * v1 + (u[2] - a[2]) * v2) / std::max(v_sq, 1e-6f);
                        if (t <= 0.04f || t >= 0.96f) continue;
                        float tc = clamp_f(t, 0.0f, 1.0f);
                        float p0 = u[0] - (a[0] + tc * v0);
                        float p1 = u[1] - (a[1] + tc * v1);
                        float p2 = u[2] - (a[2] + tc * v2);
                        if (p0 * p0 + p1 * p1 + p2 * p2 > 0.014f * v_sq) continue;
                        float da0 = u[0] - a[0], da1 = u[1] - a[1], da2 = u[2] - a[2];
                        float db0 = u[0] - b[0], db1 = u[1] - b[1], db2 = u[2] - b[2];
                        float d1 = da0 * da0 + da1 * da1 + da2 * da2;
                        float d2 = db0 * db0 + db1 * db1 + db2 * db2;
                        int32_t pick = (d1 <= d2) ? id1 : id2;
                        float pd = (d1 <= d2) ? d1 : d2;
                        if (pd < best_d2) {
                            best_d2 = pd;
                            best_f = pick;
                        }
                    }
                    if (best_f >= 0) updates.push_back({idx, best_f});
                }
            }
            if (updates.empty()) break;
            for (const auto& u : updates) out_face[u.idx] = u.fid;
        }
    }

    // Pass 2b: First-Class CNN Stroke Faces + Remaining Non-Stroke Ribbons
    std::vector<uint8_t> m_stroke(n_pix, 0);
    std::vector<uint8_t> m_ribbon(n_pix, 0);
    bool any_s = false, any_r = false;
    for (size_t i = 0; i < n_pix; ++i) {
        if (out_face[i] >= 0) continue;
        float icv = ic_2x ? ic_2x[i] : 0.0f;
        if (stroke_reserve[i] || icv >= 0.22f) {
            m_stroke[i] = 1;
            any_s = true;
        } else {
            m_ribbon[i] = 1;
            any_r = true;
        }
    }
    if (any_s) {
        n_faces += label_quantized_mask_c(plab_w, m_stroke.data(), h2, w2, std::max(tau_ridge_diam * 0.62, 0.065), out_face, n_faces);
    }
    if (any_r) {
        n_faces += label_quantized_mask_c(plab_w, m_ribbon.data(), h2, w2, std::max(tau_diam * 1.40, 0.030), out_face, n_faces);
    }
    return n_faces;
}

// =========================================================================
// EXPORT 7: Fast 4-Connected RAG & Perimeter Extraction
// =========================================================================
LUMINA_EXPORT void* extract_rag_c(
    const int32_t* face_id,
    const float* v4_edge,
    int h2,
    int w2,
    int n_faces
) {
    auto* R = new RagData();
    extract_rag_internal(face_id, v4_edge, h2, w2, n_faces, *R);
    return R;
}

LUMINA_EXPORT int32_t rag_get_count_c(void* handle) {
    return static_cast<int32_t>(static_cast<RagData*>(handle)->ea.size());
}

LUMINA_EXPORT void rag_copy_data_c(
    void* handle,
    int32_t* ea,
    int32_t* eb,
    int32_t* cnt,
    double* b_sum,
    int64_t* perim
) {
    auto* R = static_cast<RagData*>(handle);
    const size_t ne = R->ea.size();
    if (ne > 0) {
        std::memcpy(ea, R->ea.data(), ne * sizeof(int32_t));
        std::memcpy(eb, R->eb.data(), ne * sizeof(int32_t));
        std::memcpy(cnt, R->cnt.data(), ne * sizeof(int32_t));
        std::memcpy(b_sum, R->b_sum.data(), ne * sizeof(double));
    }
    if (!R->perim.empty()) {
        std::memcpy(perim, R->perim.data(), R->perim.size() * sizeof(int64_t));
    }
}

LUMINA_EXPORT void rag_free_c(void* handle) {
    delete static_cast<RagData*>(handle);
}

// =========================================================================
// EXPORT 8: First-Class-Line + Bayesian S-CIELAB Mumford-Shah Merge
// =========================================================================
LUMINA_EXPORT int32_t mumford_shah_scielab_merge_c(
    int32_t* face_id,            // (h2, w2) modified in-place
    const uint8_t* sr_clean,     // (h2, w2, 3)
    const float* v4_edge,        // (h2, w2)
    const uint8_t* skel_u8,      // (h2, w2)
    const uint8_t* body_u8,      // (h2, w2)
    int h2,
    int w2,
    int n_faces,
    double jnd_base,
    double r_fovea,
    double a_ricco,
    double bnd_alpha,
    double along_stroke_mult,
    double sigma_L,
    double sigma_C,
    double y_flare,
    double y_mesopic
) {
    if (n_faces < 2 || jnd_base <= 0.0) return n_faces;
    const size_t n_pix = static_cast<size_t>(h2) * w2;
    const double thr_sq = jnd_base * jnd_base;
    const double sig_L2 = sigma_L * sigma_L;
    const double sig_C2 = sigma_C * sigma_C;

    int cur_n = n_faces;
    RagData rag;

    // 1. Optional Boruvka batch coarsening when cur_n > 35000 (exact match to Python schedule)
    if (cur_n > 35000) {
        const double schedule[4] = {0.25, 0.55, 0.82, 0.96};
        for (int si = 0; si < 4 && cur_n > 35000; ++si) {
            double thr = thr_sq * schedule[si];
            extract_rag_internal(face_id, v4_edge, h2, w2, cur_n, rag);
            if (rag.ea.empty()) break;

            std::vector<int64_t> area(cur_n, 0), skel_c(cur_n, 0), body_c(cur_n, 0);
            std::vector<double> sr(cur_n, 0.0), sg(cur_n, 0.0), sb(cur_n, 0.0);
            for (size_t i = 0; i < n_pix; ++i) {
                int32_t f = face_id[i];
                area[f]++;
                skel_c[f] += skel_u8[i];
                body_c[f] += body_u8[i];
                sr[f] += sr_clean[i * 3 + 0];
                sg[f] += sr_clean[i * 3 + 1];
                sb[f] += sr_clean[i * 3 + 2];
            }
            std::vector<uint8_t> has_sk(cur_n, 0), is_ln(cur_n, 0);
            std::vector<double> labL(cur_n), labA(cur_n), labB(cur_n);
            for (int f = 0; f < cur_n; ++f) {
                bool hs = calc_has_skel(area[f], skel_c[f]);
                has_sk[f] = hs ? 1 : 0;
                is_ln[f] = calc_is_line(area[f], body_c[f], hs) ? 1 : 0;
                double inv = 1.0 / static_cast<double>(std::max<int64_t>(area[f], 1));
                rgb_to_mesopic_cielab_f32_c(sr[f] * inv, sg[f] * inv, sb[f] * inv, y_flare, y_mesopic, labL[f], labA[f], labB[f]);
            }

            struct CandEdge { double sc; int32_t u; int32_t v; };
            std::vector<CandEdge> hits;
            const size_t ne = rag.ea.size();
            for (size_t e = 0; e < ne; ++e) {
                int32_t u = rag.ea[e], v = rag.eb[e];
                double sc = ms_edge_score_c(
                    area[u], area[v], rag.perim[u], rag.perim[v],
                    labL[u], labA[u], labB[u], labL[v], labA[v], labB[v],
                    is_ln[u] != 0, is_ln[v] != 0, has_sk[u] != 0, has_sk[v] != 0,
                    static_cast<double>(rag.cnt[e]), rag.b_sum[e],
                    bnd_alpha, sig_L2, sig_C2, r_fovea, a_ricco, along_stroke_mult
                );
                if (sc < thr) hits.push_back({sc, u, v});
            }
            if (hits.empty()) continue;
            std::stable_sort(hits.begin(), hits.end(), [](const CandEdge& a, const CandEdge& b) {
                return a.sc < b.sc;
            });

            std::vector<int32_t> parent(cur_n);
            for (int i = 0; i < cur_n; ++i) parent[i] = i;
            std::vector<uint8_t> locked(cur_n, 0);
            std::vector<int64_t> abs_bud(cur_n, 0);
            int n_merged = 0;
            for (const auto& ce : hits) {
                int32_t u = ce.u, v = ce.v;
                if (locked[u] || locked[v]) {
                    if (locked[u] && locked[v]) continue;
                    if (locked[u]) std::swap(u, v);
                    if (parent[v] != v) continue;
                    int64_t au = area[u], av = area[v];
                    if (au * 20 > av || abs_bud[v] + au > std::max<int64_t>(1, av / 12)) continue;
                    parent[u] = v;
                    locked[u] = 1;
                    abs_bud[v] += au;
                    n_merged++;
                    continue;
                }
                int64_t au = area[u], av = area[v];
                if (au < av) { std::swap(u, v); std::swap(au, av); }
                parent[v] = u;
                locked[v] = 1;
                if (av * 20 <= au) {
                    abs_bud[u] += av;
                    if (abs_bud[u] >= std::max<int64_t>(1, au / 12)) locked[u] = 1;
                } else {
                    locked[u] = 1;
                }
                n_merged++;
            }
            if (n_merged == 0) continue;

            std::vector<int32_t> root_map(cur_n, -1);
            int32_t next_id = 0;
            for (int i = 0; i < cur_n; ++i) {
                int32_t r = i;
                while (parent[r] != r) r = parent[r];
                parent[i] = r;
            }
            for (int i = 0; i < cur_n; ++i) {
                int32_t r = parent[i];
                if (root_map[r] < 0) root_map[r] = next_id++;
            }
            // Assign in ascending root order matching np.unique
            next_id = 0;
            for (int r = 0; r < cur_n; ++r) {
                if (root_map[r] >= 0) root_map[r] = next_id++;
            }
            std::vector<int32_t> compact(cur_n);
            for (int i = 0; i < cur_n; ++i) compact[i] = root_map[parent[i]];
            for (size_t i = 0; i < n_pix; ++i) face_id[i] = compact[face_id[i]];
            cur_n = next_id;
        }
        if (cur_n < 2) return cur_n;
    }

    // 2. Main Exact Min-Heap Greedy Energy Minimization
    extract_rag_internal(face_id, v4_edge, h2, w2, cur_n, rag);
    if (rag.ea.empty()) return cur_n;

    std::vector<int64_t> area(cur_n, 0), skel_c(cur_n, 0), body_c(cur_n, 0);
    std::vector<int64_t> perim = rag.perim;
    std::vector<double> sum_r(cur_n, 0.0), sum_g(cur_n, 0.0), sum_b(cur_n, 0.0);
    for (size_t i = 0; i < n_pix; ++i) {
        int32_t f = face_id[i];
        area[f]++;
        skel_c[f] += skel_u8[i];
        body_c[f] += body_u8[i];
        sum_r[f] += sr_clean[i * 3 + 0];
        sum_g[f] += sr_clean[i * 3 + 1];
        sum_b[f] += sr_clean[i * 3 + 2];
    }

    std::vector<uint8_t> has_skel(cur_n, 0), is_line(cur_n, 0);
    std::vector<double> lab_L(cur_n), lab_a(cur_n), lab_b(cur_n);
    for (int f = 0; f < cur_n; ++f) {
        bool hs = calc_has_skel(area[f], skel_c[f]);
        has_skel[f] = hs ? 1 : 0;
        is_line[f] = calc_is_line(area[f], body_c[f], hs) ? 1 : 0;
        double inv = 1.0 / static_cast<double>(std::max<int64_t>(area[f], 1));
        rgb_to_mesopic_cielab_f32_c(sum_r[f] * inv, sum_g[f] * inv, sum_b[f] * inv, y_flare, y_mesopic, lab_L[f], lab_a[f], lab_b[f]);
    }

    struct EdgeInfo { double w; double bsum; };
    struct HeapItem {
        double sc;
        int32_t u;
        int32_t v;
        bool operator>(const HeapItem& o) const {
            if (sc != o.sc) return sc > o.sc;
            if (u != o.u) return u > o.u;
            return v > o.v;
        }
    };

    auto edge_score = [&](int32_t u, int32_t v, double w_uv, double b_sum_uv) -> double {
        return ms_edge_score_c(
            area[u], area[v], perim[u], perim[v],
            lab_L[u], lab_a[u], lab_b[u], lab_L[v], lab_a[v], lab_b[v],
            is_line[u] != 0, is_line[v] != 0, has_skel[u] != 0, has_skel[v] != 0,
            w_uv, b_sum_uv,
            bnd_alpha, sig_L2, sig_C2, r_fovea, a_ricco, along_stroke_mult
        );
    };

    std::vector<HeapItem> init_heap;
    const size_t ne = rag.ea.size();
    init_heap.reserve(ne / 2 + 16);
    for (size_t e = 0; e < ne; ++e) {
        int32_t u = rag.ea[e], v = rag.eb[e];
        double sc = edge_score(u, v, static_cast<double>(rag.cnt[e]), rag.b_sum[e]);
        if (sc < thr_sq) init_heap.push_back({sc, u, v});
    }
    if (init_heap.empty()) return cur_n;

    std::vector<int64_t> snap_area = area;
    std::vector<double> snap_L = lab_L, snap_a = lab_a, snap_b = lab_b;
    std::vector<int32_t> parent(cur_n);
    for (int i = 0; i < cur_n; ++i) parent[i] = i;
    std::vector<uint8_t> alive(cur_n, 1);

    std::vector<std::unordered_map<int32_t, EdgeInfo>> adj(cur_n);
    for (size_t e = 0; e < ne; ++e) {
        int32_t u = rag.ea[e], v = rag.eb[e];
        EdgeInfo ei{static_cast<double>(rag.cnt[e]), rag.b_sum[e]};
        adj[u].emplace(v, ei);
        adj[v].emplace(u, ei);
    }

    std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> heap(
        std::greater<HeapItem>(), std::move(init_heap)
    );
    std::vector<int32_t> touched;

    auto drain_heap = [&]() {
        while (!heap.empty()) {
            HeapItem top = heap.top();
            heap.pop();
            if (top.sc >= thr_sq) break;
            int32_t u = top.u, v = top.v;
            if (!alive[u] || !alive[v]) continue;
            auto it_uv = adj[u].find(v);
            if (it_uv == adj[u].end()) continue;

            double sc_now = edge_score(u, v, it_uv->second.w, it_uv->second.bsum);
            if (sc_now >= thr_sq) continue;
            if (sc_now > top.sc * 1.0005) {
                heap.push({sc_now, u, v});
                continue;
            }

            double w_uv = it_uv->second.w;
            if (adj[u].size() < adj[v].size()) {
                std::swap(u, v);
            }

            adj[u].erase(v);
            adj[v].erase(u);

            parent[v] = u;
            alive[v] = 0;
            int64_t new_a = area[u] + area[v];
            area[u] = new_a;
            int64_t new_p = perim[u] + perim[v] - static_cast<int64_t>(2.0 * w_uv);
            perim[u] = (new_p >= 4) ? new_p : 4;

            int64_t new_sk = skel_c[u] + skel_c[v];
            int64_t new_bd = body_c[u] + body_c[v];
            skel_c[u] = new_sk;
            body_c[u] = new_bd;
            bool old_line_u = (is_line[u] != 0);
            bool old_skel_u = (has_skel[u] != 0);
            bool new_skel_u = calc_has_skel(new_a, new_sk);
            bool new_line_u = calc_is_line(new_a, new_bd, new_skel_u);
            has_skel[u] = new_skel_u ? 1 : 0;
            is_line[u] = new_line_u ? 1 : 0;

            sum_r[u] += sum_r[v];
            sum_g[u] += sum_g[v];
            sum_b[u] += sum_b[v];
            double inv_na = 1.0 / static_cast<double>(new_a);
            double lu, au_c, bu_c;
            rgb_to_mesopic_cielab_c(sum_r[u] * inv_na, sum_g[u] * inv_na, sum_b[u] * inv_na, y_flare, y_mesopic, lu, au_c, bu_c);
            lab_L[u] = lu;
            lab_a[u] = au_c;
            lab_b[u] = bu_c;

            auto& adj_u = adj[u];
            touched.clear();
            for (const auto& kv : adj[v]) {
                int32_t nb = kv.first;
                EdgeInfo evn = kv.second;
                adj[nb].erase(v);
                if (nb == u || !alive[nb]) continue;
                auto it_un = adj_u.find(nb);
                if (it_un != adj_u.end()) {
                    it_un->second.w += evn.w;
                    it_un->second.bsum += evn.bsum;
                    auto& rev_e = adj[nb][u];
                    rev_e.w = it_un->second.w;
                    rev_e.bsum = it_un->second.bsum;
                } else {
                    adj_u.emplace(nb, evn);
                    adj[nb].emplace(u, evn);
                }
                touched.push_back(nb);
            }
            adj[v].clear();

            bool drifted = (
                adj_u.size() <= 24 ||
                (new_line_u != old_line_u) ||
                (new_skel_u != old_skel_u) ||
                static_cast<double>(new_a) >= static_cast<double>(snap_area[u]) * 1.35 ||
                (std::abs(lu - snap_L[u]) + std::abs(au_c - snap_a[u]) + std::abs(bu_c - snap_b[u])) >= 0.75
            );
            if (drifted) {
                snap_area[u] = new_a;
                snap_L[u] = lu;
                snap_a[u] = au_c;
                snap_b[u] = bu_c;
                for (const auto& kv : adj_u) {
                    double sc_n = edge_score(u, kv.first, kv.second.w, kv.second.bsum);
                    if (sc_n < thr_sq) heap.push({sc_n, u, kv.first});
                }
            } else {
                for (int32_t nb : touched) {
                    const auto& eun = adj_u[nb];
                    double sc_n = edge_score(u, nb, eun.w, eun.bsum);
                    if (sc_n < thr_sq) heap.push({sc_n, u, nb});
                }
            }
        }
    };

    drain_heap();

    for (int pass = 0; pass < 3; ++pass) {
        std::vector<HeapItem> rem_items;
        for (int32_t u = 0; u < cur_n; ++u) {
            if (!alive[u]) continue;
            for (const auto& kv : adj[u]) {
                int32_t v = kv.first;
                if (u < v && alive[v]) {
                    double sc = edge_score(u, v, kv.second.w, kv.second.bsum);
                    if (sc < thr_sq) rem_items.push_back({sc, u, v});
                }
            }
        }
        if (rem_items.empty()) break;
        heap = std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>>(
            std::greater<HeapItem>(), std::move(rem_items)
        );
        drain_heap();
    }

    // Path compression + ascending root compaction (exact match to np.unique(roots, return_inverse=True))
    std::vector<int32_t> roots(cur_n);
    std::vector<uint8_t> is_root(cur_n, 0);
    for (int32_t i = 0; i < cur_n; ++i) {
        int32_t r = i;
        while (parent[r] != r) r = parent[r];
        int32_t c = i;
        while (parent[c] != r) {
            int32_t nxt = parent[c];
            parent[c] = r;
            c = nxt;
        }
        roots[i] = r;
        is_root[r] = 1;
    }
    std::vector<int32_t> root_to_new(cur_n, -1);
    int32_t new_n = 0;
    for (int32_t r = 0; r < cur_n; ++r) {
        if (is_root[r]) root_to_new[r] = new_n++;
    }
    std::vector<int32_t> compact(cur_n);
    for (int32_t i = 0; i < cur_n; ++i) compact[i] = root_to_new[roots[i]];
    for (size_t i = 0; i < n_pix; ++i) face_id[i] = compact[face_id[i]];
    return new_n;
}

// ============================================================================
// 8. Separable O(N) Geodesic Domain Transform (Gastal-Oliveira RF) + V5 Wall
// ============================================================================
LUMINA_EXPORT void dt_filter_guided_c(
    const float* img,
    const float* guide,
    const float* wall,
    int h,
    int w,
    int c_img,
    int c_guide,
    float sigma_s,
    float sigma_r,
    float alpha_b,
    int n_iters,
    float* out
) {
    if (h <= 0 || w <= 0 || c_img <= 0 || c_guide <= 0) return;
    const size_t n_pix = static_cast<size_t>(h) * static_cast<size_t>(w);
    std::memcpy(out, img, n_pix * static_cast<size_t>(c_img) * sizeof(float));
    if (h < 2 && w < 2) return;

    const float inv_sr = 1.0f / std::max(sigma_r, 1e-6f);
    std::vector<float> dH;
    std::vector<float> dV;
    if (w > 1) {
        dH.resize(static_cast<size_t>(h) * static_cast<size_t>(w - 1));
        for (int y = 0; y < h; ++y) {
            const size_t row_w = static_cast<size_t>(y) * static_cast<size_t>(w);
            const size_t row_h = static_cast<size_t>(y) * static_cast<size_t>(w - 1);
            for (int x = 0; x < w - 1; ++x) {
                const float* g0 = guide + (row_w + x) * static_cast<size_t>(c_guide);
                const float* g1 = g0 + c_guide;
                float s2 = 0.0f;
                for (int k = 0; k < c_guide; ++k) {
                    float d = g1[k] - g0[k];
                    s2 += d * d;
                }
                float b = std::max(wall[row_w + x + 1], wall[row_w + x]) * alpha_b;
                dH[row_h + x] = 1.0f + std::sqrt(s2) * inv_sr + b;
            }
        }
    }
    if (h > 1) {
        dV.resize(static_cast<size_t>(h - 1) * static_cast<size_t>(w));
        for (int y = 0; y < h - 1; ++y) {
            const size_t r0 = static_cast<size_t>(y) * static_cast<size_t>(w);
            const size_t r1 = static_cast<size_t>(y + 1) * static_cast<size_t>(w);
            for (int x = 0; x < w; ++x) {
                const float* g0 = guide + (r0 + x) * static_cast<size_t>(c_guide);
                const float* g1 = guide + (r1 + x) * static_cast<size_t>(c_guide);
                float s2 = 0.0f;
                for (int k = 0; k < c_guide; ++k) {
                    float d = g1[k] - g0[k];
                    s2 += d * d;
                }
                float b = std::max(wall[r1 + x], wall[r0 + x]) * alpha_b;
                dV[r0 + x] = 1.0f + std::sqrt(s2) * inv_sr + b;
            }
        }
    }

    const int nit = std::max(1, n_iters);
    const double denom_it = std::sqrt(std::pow(4.0, nit) - 1.0);
    const double sqrt3 = std::sqrt(3.0);
    const double sqrt2 = std::sqrt(2.0);
    std::vector<float> a_row(static_cast<size_t>(std::max(w, h)));

    for (int it = 0; it < nit; ++it) {
        const double sig_h = static_cast<double>(sigma_s) * sqrt3 * std::pow(2.0, nit - 1 - it) / denom_it;
        const float log_a0 = static_cast<float>(-sqrt2 / std::max(sig_h, 1e-4));

        if (w > 1) {
            for (int y = 0; y < h; ++y) {
                float* row = out + static_cast<size_t>(y) * static_cast<size_t>(w) * static_cast<size_t>(c_img);
                const float* dh_r = dH.data() + static_cast<size_t>(y) * static_cast<size_t>(w - 1);
                for (int x = 0; x < w - 1; ++x) {
                    a_row[x] = std::exp(log_a0 * dh_r[x]);
                }
                for (int x = 1; x < w; ++x) {
                    const float a = a_row[x - 1];
                    float* cur_p = row + static_cast<size_t>(x) * static_cast<size_t>(c_img);
                    const float* prv_p = cur_p - c_img;
                    for (int k = 0; k < c_img; ++k) {
                        cur_p[k] += a * (prv_p[k] - cur_p[k]);
                    }
                }
                for (int x = w - 2; x >= 0; --x) {
                    const float a = a_row[x];
                    float* cur_p = row + static_cast<size_t>(x) * static_cast<size_t>(c_img);
                    const float* nxt_p = cur_p + c_img;
                    for (int k = 0; k < c_img; ++k) {
                        cur_p[k] += a * (nxt_p[k] - cur_p[k]);
                    }
                }
            }
        }
        if (h > 1) {
            const size_t row_stride = static_cast<size_t>(w) * static_cast<size_t>(c_img);
            for (int y = 1; y < h; ++y) {
                const float* dv_r = dV.data() + static_cast<size_t>(y - 1) * static_cast<size_t>(w);
                float* cur_r = out + static_cast<size_t>(y) * row_stride;
                const float* prv_r = cur_r - row_stride;
                for (int x = 0; x < w; ++x) {
                    const float a = std::exp(log_a0 * dv_r[x]);
                    float* cp = cur_r + static_cast<size_t>(x) * static_cast<size_t>(c_img);
                    const float* pp = prv_r + static_cast<size_t>(x) * static_cast<size_t>(c_img);
                    for (int k = 0; k < c_img; ++k) {
                        cp[k] += a * (pp[k] - cp[k]);
                    }
                }
            }
            for (int y = h - 2; y >= 0; --y) {
                const float* dv_r = dV.data() + static_cast<size_t>(y) * static_cast<size_t>(w);
                float* cur_r = out + static_cast<size_t>(y) * row_stride;
                const float* nxt_r = cur_r + row_stride;
                for (int x = 0; x < w; ++x) {
                    const float a = std::exp(log_a0 * dv_r[x]);
                    float* cp = cur_r + static_cast<size_t>(x) * static_cast<size_t>(c_img);
                    const float* np = nxt_r + static_cast<size_t>(x) * static_cast<size_t>(c_img);
                    for (int k = 0; k < c_img; ++k) {
                        cp[k] += a * (np[k] - cp[k]);
                    }
                }
            }
        }
    }
}

// ============================================================================
// 9. V5-Gated 2D Nearest-Clean-Side Shock (100% Spine-Locked, 3rd-Color Safe)
// ============================================================================
LUMINA_EXPORT void v5_2d_clean_shock_c(
    const float* comp,
    const float* bnd_2x,
    const float* lc_2x,
    const uint8_t* skel,
    int h,
    int w,
    float pat,
    int n_iters,
    float* out
) {
    if (h <= 0 || w <= 0) return;
    const size_t n_pix = static_cast<size_t>(h) * static_cast<size_t>(w);
    std::vector<float> cur(comp, comp + n_pix * 3);
    std::vector<float> nxt(n_pix * 3);
    std::vector<uint8_t> is_spine(n_pix, 0);
    std::vector<uint8_t> clean_m(n_pix, 0);
    std::vector<uint8_t> clean_nxt(n_pix, 0);
    std::vector<float> wall_gate(n_pix, 0.0f);

    for (size_t i = 0; i < n_pix; ++i) {
        const uint8_t sp = (skel[i] != 0 || lc_2x[i] >= 0.44f) ? 1 : 0;
        is_spine[i] = sp;
        clean_m[i] = (bnd_2x[i] < 0.16f || sp != 0) ? 1 : 0;
        wall_gate[i] = clamp_f((bnd_2x[i] - 0.17f) / 0.16f, 0.0f, 1.0f);
    }

    static constexpr int kOff[16][2] = {
        {-1, 0}, {1, 0}, {0, -1}, {0, 1},
        {-1, -1}, {-1, 1}, {1, -1}, {1, 1},
        {-2, 0}, {2, 0}, {0, -2}, {0, 2},
        {-2, -2}, {-2, 2}, {2, -2}, {2, 2},
    };
    static constexpr float kOffR2[16] = {
        1.0f, 1.0f, 1.0f, 1.0f,
        2.0f, 2.0f, 2.0f, 2.0f,
        4.0f, 4.0f, 4.0f, 4.0f,
        8.0f, 8.0f, 8.0f, 8.0f,
    };
    const float base_pull = clamp_f(0.58f + 0.37f * pat, 0.50f, 0.95f);
    const int nit = std::max(1, n_iters);

    for (int it = 0; it < nit; ++it) {
        std::memcpy(nxt.data(), cur.data(), n_pix * 3 * sizeof(float));
        std::memcpy(clean_nxt.data(), clean_m.data(), n_pix);

        for (int y = 0; y < h; ++y) {
            const size_t row = static_cast<size_t>(y) * static_cast<size_t>(w);
            for (int x = 0; x < w; ++x) {
                const size_t idx = row + static_cast<size_t>(x);
                const float wg = wall_gate[idx];
                if (wg <= 0.05f || is_spine[idx] != 0) continue;

                const float b_cur = bnd_2x[idx];
                const float c0 = cur[idx * 3 + 0];
                const float c1 = cur[idx * 3 + 1];
                const float c2 = cur[idx * 3 + 2];

                float best_d2 = 1e9f;
                float bc0 = c0, bc1 = c1, bc2 = c2;
                float far_d2 = -1.0f;
                float fc0 = c0, fc1 = c1, fc2 = c2;
                bool has_clean = false;

                for (int oi = 0; oi < 16; ++oi) {
                    const int ny = clamp_i(y + kOff[oi][0], 0, h - 1);
                    const int nx = clamp_i(x + kOff[oi][1], 0, w - 1);
                    const size_t nidx = static_cast<size_t>(ny) * static_cast<size_t>(w) + static_cast<size_t>(nx);
                    if (clean_m[nidx] == 0 && !(bnd_2x[nidx] < b_cur - 0.16f)) continue;

                    const float n0 = cur[nidx * 3 + 0];
                    const float n1 = cur[nidx * 3 + 1];
                    const float n2 = cur[nidx * 3 + 2];
                    const float d0 = n0 - c0, d1 = n1 - c1, d2 = n2 - c2;
                    const float dist2 = d0 * d0 + d1 * d1 + d2 * d2;
                    const float sc = dist2 + 0.0005f * kOffR2[oi];
                    has_clean = true;
                    if (sc < best_d2) {
                        best_d2 = sc;
                        bc0 = n0; bc1 = n1; bc2 = n2;
                    }
                    if (dist2 > far_d2) {
                        far_d2 = dist2;
                        fc0 = n0; fc1 = n1; fc2 = n2;
                    }
                }
                if (!has_clean) continue;

                const float v0 = fc0 - bc0, v1 = fc1 - bc1, v2c = fc2 - bc2;
                const float v2 = v0 * v0 + v1 * v1 + v2c * v2c;
                if (v2 < 0.015f) continue;

                const float inv_v2 = 1.0f / std::max(v2, 1e-6f);
                const float alpha = ((c0 - bc0) * v0 + (c1 - bc1) * v1 + (c2 - bc2) * v2c) * inv_v2;
                if (alpha <= 0.02f || alpha >= 0.70f) continue;

                const float ac = clamp_f(alpha, 0.0f, 1.0f);
                const float p0 = bc0 + ac * v0 - c0;
                const float p1 = bc1 + ac * v1 - c1;
                const float p2 = bc2 + ac * v2c - c2;
                const float perp2 = p0 * p0 + p1 * p1 + p2 * p2;
                if (perp2 > 0.026f * v2 || perp2 > 0.0065f) continue;

                const float eff_pull = base_pull * wg;
                nxt[idx * 3 + 0] = c0 + eff_pull * (bc0 - c0);
                nxt[idx * 3 + 1] = c1 + eff_pull * (bc1 - c1);
                nxt[idx * 3 + 2] = c2 + eff_pull * (bc2 - c2);
                if (best_d2 < 0.06f) clean_nxt[idx] = 1;
            }
        }
        cur.swap(nxt);
        clean_m.swap(clean_nxt);
    }
    std::memcpy(out, cur.data(), n_pix * 3 * sizeof(float));
}



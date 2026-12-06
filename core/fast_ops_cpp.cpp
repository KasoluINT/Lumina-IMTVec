// Fast CPU kernels for Stage-4 vectorization hotspots:
//   1. consolidate_lab_palette_cpp: weighted Oklab palette clustering (~100x faster than Python loop)
//   2. sample_cubic_batch_cpp: vectorized cubic Bezier sampling without np.linspace overhead

#include <cmath>
#include <cstdint>
#include <vector>

#ifdef _WIN32
#define LUMINA_API __declspec(dllexport)
#else
#define LUMINA_API
#endif

extern "C" {

LUMINA_API int consolidate_lab_palette_cpp(
    const float* labs,       // (n_active, 3) float32
    int n_active,
    float chroma_weight,
    float tol,
    int32_t* out_pal_idx,    // (n_active,) int32
    float* out_pal_labs      // (n_active, 3) float32 capacity
) {
    const float tol2 = tol * tol;
    const float cw2 = chroma_weight * chroma_weight;
    int n_pal = 0;

    for (int i = 0; i < n_active; ++i) {
        const float L = labs[i * 3 + 0];
        const float A = labs[i * 3 + 1];
        const float B = labs[i * 3 + 2];
        int found = -1;
        for (int p = 0; p < n_pal; ++p) {
            const float dL = L - out_pal_labs[p * 3 + 0];
            const float dA = A - out_pal_labs[p * 3 + 1];
            const float dB = B - out_pal_labs[p * 3 + 2];
            const float d2 = dL * dL + cw2 * (dA * dA + dB * dB);
            if (d2 <= tol2) {
                found = p;
                break;
            }
        }
        if (found >= 0) {
            out_pal_idx[i] = found;
        } else {
            out_pal_labs[n_pal * 3 + 0] = L;
            out_pal_labs[n_pal * 3 + 1] = A;
            out_pal_labs[n_pal * 3 + 2] = B;
            out_pal_idx[i] = n_pal;
            ++n_pal;
        }
    }
    // Reassign every item to its true nearest palette color (not first-fit)
    for (int i = 0; i < n_active; ++i) {
        const float L = labs[i * 3 + 0];
        const float A = labs[i * 3 + 1];
        const float B = labs[i * 3 + 2];
        int best_p = out_pal_idx[i];
        float best_d2 = 1e30f;
        for (int p = 0; p < n_pal; ++p) {
            const float dL = L - out_pal_labs[p * 3 + 0];
            const float dA = A - out_pal_labs[p * 3 + 1];
            const float dB = B - out_pal_labs[p * 3 + 2];
            const float d2 = dL * dL + cw2 * (dA * dA + dB * dB);
            if (d2 < best_d2) {
                best_d2 = d2;
                best_p = p;
            }
        }
        out_pal_idx[i] = best_p;
    }
    return n_pal;
}

LUMINA_API void sample_cubic_batch_cpp(
    const double* p0,    // (n_seg, 2)
    const double* p1,    // (n_seg, 2)
    const double* p2,    // (n_seg, 2)
    const double* p3,    // (n_seg, 2)
    int n_seg,
    int steps,           // number of sub-intervals per segment; emits `steps` pts per seg (+1 at end)
    double* out_xy       // ((n_seg * steps + 1), 2)
) {
    if (n_seg <= 0 || steps <= 0) return;
    const double inv_steps = 1.0 / static_cast<double>(steps);
    int out_idx = 0;

    for (int s = 0; s < n_seg; ++s) {
        const double x0 = p0[s * 2 + 0], y0 = p0[s * 2 + 1];
        const double x1 = p1[s * 2 + 0], y1 = p1[s * 2 + 1];
        const double x2 = p2[s * 2 + 0], y2 = p2[s * 2 + 1];
        const double x3 = p3[s * 2 + 0], y3 = p3[s * 2 + 1];
        const int end_k = (s == n_seg - 1) ? steps : (steps - 1);
        for (int k = 0; k <= end_k; ++k) {
            const double t = static_cast<double>(k) * inv_steps;
            const double mt = 1.0 - t;
            const double mt2 = mt * mt;
            const double t2 = t * t;
            const double w0 = mt2 * mt;
            const double w1 = 3.0 * mt2 * t;
            const double w2 = 3.0 * mt * t2;
            const double w3 = t2 * t;
            out_xy[out_idx * 2 + 0] = w0 * x0 + w1 * x1 + w2 * x2 + w3 * x3;
            out_xy[out_idx * 2 + 1] = w0 * y0 + w1 * y1 + w2 * y2 + w3 * y3;
            ++out_idx;
        }
    }
}

LUMINA_API int extend_bevel_seams_component_cpp(
    int32_t* sub,           // (sh, sw) in-out pal_grid slice (stride = sub_stride)
    int sub_stride,
    const uint8_t* m_comp,  // (sh, sw) uint8
    int sh, int sw,
    const float* dt_sub_e,  // (dt_h, dt_w)
    int dt_h, int dt_w,
    int dt_off_y, int dt_off_x,
    const uint8_t* ink_sub, // (sh, sw)
    const float* hm_sub,    // (sh, sw) or nullptr
    const uint8_t* skel_sub,// (sk_h, sk_w)
    int sk_h, int sk_w,
    int sk_off_y, int sk_off_x,
    const int32_t* ep_ys,
    const int32_t* ep_xs,
    int n_ep,
    int pu, int pv,
    int crop_top_ext, int crop_bot_ext, int crop_lft_ext, int crop_rgt_ext,
    const uint8_t* raw_ink_sub,   // (sh, sw) actual ink_mask_2x or nullptr
    const uint8_t* ink_skirt_sub, // (sh, sw) 3x3 dilated ink_mask_2x or nullptr
    const float* lab_den_sub,     // (sh, sw, 3) OKLab or nullptr
    const float* lab_uv,          // (6,) [Lu,au,bu, Lv,av,bv] or nullptr
    int32_t* out_bbox             // (4,) [my0, my1, mx0, mx1] in sub coords
) {
    static const int d8y[8] = {-1, -1, -1, 0, 0, 1, 1, 1};
    static const int d8x[8] = {-1, 0, 1, -1, 1, -1, 0, 1};
    static const int d4y[4] = {-1, 1, 0, 0};
    static const int d4x[4] = {0, 0, -1, 1};

    int any_mod = 0;
    int g_my0 = sh, g_my1 = 0, g_mx0 = sw, g_mx1 = 0;

    std::vector<int> vis_stamp(sh * sw, 0);
    int cur_stamp = 0;
    std::vector<int> cone_stamp(sh * sw, 0);
    int cur_cone_stamp = 0;
    std::vector<int> cc_buf;
    std::vector<int> bfs_q;
    bfs_q.reserve(4096);

    for (int ei = 0; ei < n_ep; ++ei) {
        const int ey = ep_ys[ei];
        const int ex = ep_xs[ei];
        if (ey < 0 || ey >= sh || ex < 0 || ex >= sw) continue;

        ++cur_stamp;
        std::vector<std::pair<int, int>> chain;
        chain.reserve(44);
        chain.push_back({ey, ex});
        vis_stamp[ey * sw + ex] = cur_stamp;
        int cy = ey, cx = ex;

        for (int step = 0; step < 42; ++step) {
            int cand_n = 0, ny_best = 0, nx_best = 0;
            for (int k = 0; k < 8; ++k) {
                const int ny = cy + d8y[k], nx = cx + d8x[k];
                const int sny = ny - sk_off_y, snx = nx - sk_off_x;
                if (ny >= 0 && ny < sh && nx >= 0 && nx < sw &&
                    sny >= 0 && sny < sk_h && snx >= 0 && snx < sk_w &&
                    skel_sub[sny * sk_w + snx] && vis_stamp[ny * sw + nx] != cur_stamp) {
                    ny_best = ny; nx_best = nx;
                    ++cand_n;
                    if (cand_n > 1) break;
                }
            }
            if (cand_n != 1) break;
            cy = ny_best; cx = nx_best;
            vis_stamp[cy * sw + cx] = cur_stamp;
            chain.push_back({cy, cx});
        }
        if ((int)chain.size() < 10) continue;

        std::vector<std::pair<double, double>> seg_clean;
        seg_clean.reserve(24);
        int ink_on_seg = 0;
        for (int idx = 4; idx < (int)chain.size(); ++idx) {
            const int py = chain[idx].first, px = chain[idx].second;
            const int dy_i = py - dt_off_y, dx_i = px - dt_off_x;
            if (dy_i >= 0 && dy_i < dt_h && dx_i >= 0 && dx_i < dt_w && dt_sub_e[dy_i * dt_w + dx_i] >= 5.0f) {
                seg_clean.push_back({(double)py, (double)px});
                if (ink_skirt_sub && ink_skirt_sub[py * sw + px]) ++ink_on_seg;
                if ((int)seg_clean.size() >= 24) break;
            }
        }
        if ((int)seg_clean.size() < 6) continue;
        // Guard A: reject seams riding on or immediately adjacent to ink outlines
        if (ink_skirt_sub && ink_on_seg * 5 > (int)seg_clean.size()) continue;

        const int m_cnt = (int)seg_clean.size();
        double mean_y = 0.0, mean_x = 0.0;
        for (auto& p : seg_clean) { mean_y += p.first; mean_x += p.second; }
        mean_y /= m_cnt; mean_x /= m_cnt;

        double cxx = 0.0, cyy = 0.0, cxy = 0.0;
        for (auto& p : seg_clean) {
            const double dy = p.first - mean_y, dx = p.second - mean_x;
            cyy += dy * dy; cxx += dx * dx; cxy += dy * dx;
        }
        cyy /= m_cnt; cxx /= m_cnt; cxy /= m_cnt;
        // 2x2 symmetric eigenvector for largest eigenvalue
        const double tr = cyy + cxx;
        const double diff = cyy - cxx;
        const double disc = std::sqrt(diff * diff + 4.0 * cxy * cxy);
        const double lam1 = 0.5 * (tr + disc);
        double dir_y, dir_x;
        if (std::abs(cxy) > 1e-12) {
            dir_y = lam1 - cxx; dir_x = cxy;
        } else if (cyy >= cxx) {
            dir_y = 1.0; dir_x = 0.0;
        } else {
            dir_y = 0.0; dir_x = 1.0;
        }
        const double dn = std::hypot(dir_y, dir_x);
        if (dn < 1e-12) continue;
        dir_y /= dn; dir_x /= dn;

        const double v0y = seg_clean[0].first - seg_clean.back().first;
        const double v0x = seg_clean[0].second - seg_clean.back().second;
        if (v0y * dir_y + v0x * dir_x < 0.0) { dir_y = -dir_y; dir_x = -dir_x; }
        const double perp_y = -dir_x, perp_x = dir_y;

        double sum_p2 = 0.0;
        for (auto& p : seg_clean) {
            const double dp = (p.first - mean_y) * perp_y + (p.second - mean_x) * perp_x;
            sum_p2 += dp * dp;
        }
        if (std::sqrt(sum_p2 / m_cnt) > 1.65) continue;

        const double anchor_y = seg_clean[m_cnt / 2].first, anchor_x = seg_clean[m_cnt / 2].second;
        const double start_y = seg_clean[0].first, start_x = seg_clean[0].second;
        const double start_proj = (start_y - anchor_y) * dir_y + (start_x - anchor_x) * dir_x - 1.5;

        int seed_y = ey, seed_x = ex;
        if (raw_ink_sub && raw_ink_sub[ey * sw + ex]) {
            for (const auto& cp_pt : chain) {
                if (!raw_ink_sub[cp_pt.first * sw + cp_pt.second]) {
                    seed_y = cp_pt.first;
                    seed_x = cp_pt.second;
                    break;
                }
            }
        }
        const int ky0 = std::max(0, std::max(dt_off_y, std::min({ey - 2, seed_y - 2, (int)std::floor(anchor_y - 62.0)})));
        const int ky1 = std::min(sh, std::min(dt_off_y + dt_h, std::max({ey + 3, seed_y + 3, (int)std::ceil(anchor_y + 63.0)})));
        const int kx0 = std::max(0, std::max(dt_off_x, std::min({ex - 2, seed_x - 2, (int)std::floor(anchor_x - 62.0)})));
        const int kx1 = std::min(sw, std::min(dt_off_x + dt_w, std::max({ex + 3, seed_x + 3, (int)std::ceil(anchor_x + 63.0)})));
        if (!(ky0 <= seed_y && seed_y < ky1 && kx0 <= seed_x && seed_x < kx1)) continue;

        // 8-connected BFS inside cone_cand starting from non-ink seed along chain
        ++cur_cone_stamp;
        bfs_q.clear();
        bfs_q.push_back(seed_y * sw + seed_x);
        cone_stamp[seed_y * sw + seed_x] = cur_cone_stamp;

        std::vector<std::pair<int, int>> pocket_pts;
        pocket_pts.reserve(512);
        double best_proj = -1e18;
        int tip_y = -1, tip_x = -1;
        float tip_dt = 999.0f;

        size_t head = 0;
        while (head < bfs_q.size()) {
            const int flat = bfs_q[head++];
            const int py = flat / sw, px = flat % sw;
            if (m_comp[flat]) {
                pocket_pts.push_back({py, px});
                const double pj = ((double)py - anchor_y) * dir_y + ((double)px - anchor_x) * dir_x;
                if (pj > best_proj) {
                    best_proj = pj;
                    tip_y = py; tip_x = px;
                    tip_dt = dt_sub_e[(py - dt_off_y) * dt_w + (px - dt_off_x)];
                }
            }
            for (int k = 0; k < 8; ++k) {
                const int ny = py + d8y[k], nx = px + d8x[k];
                if (ny < ky0 || ny >= ky1 || nx < kx0 || nx >= kx1) continue;
                const int nflat = ny * sw + nx;
                if (cone_stamp[nflat] == cur_cone_stamp) continue;
                if (!m_comp[nflat]) continue;
                // Guard B1: never exit out the far side of raw_ink_sub into a separate ink-bounded stripe
                if (raw_ink_sub && raw_ink_sub[flat] && !raw_ink_sub[nflat]) continue;
                if (dt_sub_e[(ny - dt_off_y) * dt_w + (nx - dt_off_x)] > 12.0f) continue;
                const double rly = (double)ny - anchor_y, rlx = (double)nx - anchor_x;
                const double pj = rly * dir_y + rlx * dir_x;
                if (pj < start_proj || pj > 56.0) continue;
                const double pp = rly * perp_y + rlx * perp_x;
                if (std::abs(pp) > 14.5) continue;
                cone_stamp[nflat] = cur_cone_stamp;
                bfs_q.push_back(nflat);
            }
        }
        if ((int)pocket_pts.size() < 6 || tip_y < 0) continue;
        if (best_proj < start_proj + 4.0 || !ink_sub[tip_y * sw + tip_x] || tip_dt > 3.2f) continue;
        if (std::hypot((double)(tip_y - ey), (double)(tip_x - ex)) < 1.8) continue;

        const double vty = (double)tip_y - start_y, vtx = (double)tip_x - start_x;
        const double tip_len = std::hypot(vty, vtx);
        if (tip_len < 4.0) continue;
        const double aim_y = vty / tip_len, aim_x = vtx / tip_len;
        if (aim_y * dir_y + aim_x * dir_x < 0.92) continue;

        const int n_chk = std::max(5, (int)std::llround(tip_len));
        int inside_cnt = 0;
        double hm_sum = 0.0;
        int hm_cnt = 0;
        bool seen_raw_ink = false;
        bool crossed_raw_ink = false;
        for (int si = 1; si <= n_chk; ++si) {
            const double tf = (double)si / (double)n_chk;
            const int cys = (int)std::llround(start_y + tf * vty);
            const int cxs = (int)std::llround(start_x + tf * vtx);
            if (cys >= 0 && cys < sh && cxs >= 0 && cxs < sw && m_comp[cys * sw + cxs]) {
                if (raw_ink_sub) {
                    if (raw_ink_sub[cys * sw + cxs]) seen_raw_ink = true;
                    else if (seen_raw_ink) { crossed_raw_ink = true; break; }
                }
                ++inside_cnt;
                if (hm_sub) { hm_sum += hm_sub[cys * sw + cxs]; ++hm_cnt; }
            }
        }
        if (crossed_raw_ink) continue;
        if (inside_cnt < (int)(0.82 * n_chk)) continue;
        if (hm_cnt > 0 && (hm_sum / hm_cnt) < 0.58) continue;

        const double aim_py = -aim_x, aim_px = aim_y;
        int pos_votes = 0, neg_votes = 0;
        for (int idx = 0; idx < m_cnt; idx += 2) {
            const double py_c = seg_clean[idx].first, px_c = seg_clean[idx].second;
            for (int sg = -1; sg <= 1; sg += 2) {
                const int sy_i = (int)std::llround(py_c + sg * 3.0 * aim_py);
                const int sx_i = (int)std::llround(px_c + sg * 3.0 * aim_px);
                if (sy_i >= 0 && sy_i < sh && sx_i >= 0 && sx_i < sw && m_comp[sy_i * sw + sx_i]) {
                    const int lbl = sub[sy_i * sub_stride + sx_i];
                    const int d = (lbl == pu) ? 1 : ((lbl == pv) ? -1 : 0);
                    if (sg > 0) pos_votes += d; else neg_votes += d;
                }
            }
        }
        if (pos_votes == 0 && neg_votes == 0) continue;
        const double polarity = ((pos_votes - neg_votes) >= 0) ? 1.0 : -1.0;

        // Guard C: whole-cone OKLab color-truth veto against lab_den_sub before modifying sub
        if (lab_den_sub && lab_uv) {
            int n_clean_flip = 0, n_worse = 0, n_very_worse = 0, n_skirt_very_worse = 0;
            double sum_delta = 0.0;
            for (auto& pt : pocket_pts) {
                const int py = pt.first, px = pt.second;
                const double dy_p = (double)py - start_y, dx_p = (double)px - start_x;
                const double along_p = dy_p * aim_y + dx_p * aim_x;
                if (along_p < -1.0) continue;
                const int cur_lbl = sub[py * sub_stride + px];
                const double side_p = (dy_p * aim_py + dx_p * aim_px) * polarity;
                const int new_lbl = (side_p >= 0.0) ? pu : pv;
                if (new_lbl == cur_lbl || (cur_lbl != pu && cur_lbl != pv)) continue;
                if (raw_ink_sub && raw_ink_sub[py * sw + px]) continue;

                const float* p_lab = lab_den_sub + (py * sw + px) * 3;
                const float* c_old = (cur_lbl == pu) ? lab_uv : (lab_uv + 3);
                const float* c_new = (new_lbl == pu) ? lab_uv : (lab_uv + 3);
                const float dl0 = p_lab[0] - c_old[0], da0 = p_lab[1] - c_old[1], db0 = p_lab[2] - c_old[2];
                const float dl1 = p_lab[0] - c_new[0], da1 = p_lab[1] - c_new[1], db1 = p_lab[2] - c_new[2];
                const float de_old = std::sqrt(dl0 * dl0 + 4.0f * (da0 * da0 + db0 * db0));
                const float de_new = std::sqrt(dl1 * dl1 + 4.0f * (da1 * da1 + db1 * db1));
                if (!ink_skirt_sub || !ink_skirt_sub[py * sw + px]) {
                    ++n_clean_flip;
                    if (de_new > de_old + 0.015f) ++n_worse;
                    if (de_new > de_old + 0.050f) ++n_very_worse;
                    sum_delta += double(de_new - de_old);
                } else {
                    if (de_new > de_old + 0.075f) ++n_skirt_very_worse;
                }
            }
            if ((n_clean_flip >= 3 && (n_worse * 2 > n_clean_flip || n_very_worse * 3 >= n_clean_flip || sum_delta > 0.010 * n_clean_flip)) ||
                (n_clean_flip < 3 && n_skirt_very_worse >= 3)) {
                continue;
            }
        }

        int updated = 0;
        for (auto& pt : pocket_pts) {
            const int py = pt.first, px = pt.second;
            const double dy_p = (double)py - start_y, dx_p = (double)px - start_x;
            const double along_p = dy_p * aim_y + dx_p * aim_x;
            if (along_p >= -1.0) {
                const double side_p = (dy_p * aim_py + dx_p * aim_px) * polarity;
                sub[py * sub_stride + px] = (side_p >= 0.0) ? pu : pv;
                updated = 1;
            }
        }
        if (!updated) continue;

        // 4-connected diagonal bridge for pu inside tip_pocket_loc
        const int lh = ky1 - ky0, lw = kx1 - kx0;
        for (int ly = 0; ly < lh - 1; ++ly) {
            for (int lx = 0; lx < lw - 1; ++lx) {
                const int gy = ky0 + ly, gx = kx0 + lx;
                const bool m00 = m_comp[gy * sw + gx] && (sub[gy * sub_stride + gx] == pu);
                const bool m11 = m_comp[(gy + 1) * sw + (gx + 1)] && (sub[(gy + 1) * sub_stride + (gx + 1)] == pu);
                const bool m10 = m_comp[(gy + 1) * sw + gx] && (sub[(gy + 1) * sub_stride + gx] == pu);
                const bool m01 = m_comp[gy * sw + (gx + 1)] && (sub[gy * sub_stride + (gx + 1)] == pu);
                if (m00 && m11 && !m10 && !m01) {
                    const float g10 = dt_sub_e[(gy + 1 - dt_off_y) * dt_w + (gx - dt_off_x)];
                    const float g01 = dt_sub_e[(gy - dt_off_y) * dt_w + (gx + 1 - dt_off_x)];
                    if (g10 >= g01) {
                        if (cone_stamp[(gy + 1) * sw + gx] == cur_cone_stamp) sub[(gy + 1) * sub_stride + gx] = pu;
                    } else {
                        if (cone_stamp[gy * sw + (gx + 1)] == cur_cone_stamp) sub[gy * sub_stride + (gx + 1)] = pu;
                    }
                }
                if (m10 && m01 && !m00 && !m11) {
                    const float g00 = dt_sub_e[(gy - dt_off_y) * dt_w + (gx - dt_off_x)];
                    const float g11 = dt_sub_e[(gy + 1 - dt_off_y) * dt_w + (gx + 1 - dt_off_x)];
                    if (g00 >= g11) {
                        if (cone_stamp[gy * sw + gx] == cur_cone_stamp) sub[gy * sub_stride + gx] = pu;
                    } else {
                        if (cone_stamp[(gy + 1) * sw + (gx + 1)] == cur_cone_stamp) sub[(gy + 1) * sub_stride + (gx + 1)] = pu;
                    }
                }
            }
        }

        // 4-connected tiny island cleanup for both (pu, pv) and (pv, pu) inside [ky0:ky1, kx0:kx1]
        const bool crop_top = (ky0 > 0) || crop_top_ext;
        const bool crop_bot = (ky1 < sh) || crop_bot_ext;
        const bool crop_lft = (kx0 > 0) || crop_lft_ext;
        const bool crop_rgt = (kx1 < sw) || crop_rgt_ext;

        cc_buf.assign(lh * lw, 0);
        for (int pass_c = 0; pass_c < 2; ++pass_c) {
            const int self_c = (pass_c == 0) ? pu : pv;
            const int oth_c = (pass_c == 0) ? pv : pu;
            std::fill(cc_buf.begin(), cc_buf.end(), 0);
            int n_cc = 0;
            std::vector<int> cc_area(1, 0);
            std::vector<uint8_t> cc_border(1, 0);

            for (int ly = 0; ly < lh; ++ly) {
                for (int lx = 0; lx < lw; ++lx) {
                    const int gy = ky0 + ly, gx = kx0 + lx;
                    if (cc_buf[ly * lw + lx] != 0) continue;
                    if (!m_comp[gy * sw + gx] || sub[gy * sub_stride + gx] != self_c) continue;
                    ++n_cc;
                    cc_area.push_back(0);
                    cc_border.push_back(0);
                    bfs_q.clear();
                    bfs_q.push_back(ly * lw + lx);
                    cc_buf[ly * lw + lx] = n_cc;
                    size_t qh = 0;
                    while (qh < bfs_q.size()) {
                        const int cur = bfs_q[qh++];
                        const int cly = cur / lw, clx = cur % lw;
                        ++cc_area[n_cc];
                        if ((crop_top && cly == 0) || (crop_bot && cly == lh - 1) ||
                            (crop_lft && clx == 0) || (crop_rgt && clx == lw - 1)) {
                            cc_border[n_cc] = 1;
                        }
                        for (int k = 0; k < 4; ++k) {
                            const int nly = cly + d4y[k], nlx = clx + d4x[k];
                            if (nly < 0 || nly >= lh || nlx < 0 || nlx >= lw) continue;
                            if (cc_buf[nly * lw + nlx] != 0) continue;
                            const int ngy = ky0 + nly, ngx = kx0 + nlx;
                            if (!m_comp[ngy * sw + ngx] || sub[ngy * sub_stride + ngx] != self_c) continue;
                            cc_buf[nly * lw + nlx] = n_cc;
                            bfs_q.push_back(nly * lw + nlx);
                        }
                    }
                }
            }
            if (n_cc > 1) {
                int best_id = 1, best_score = -1;
                for (int cid = 1; cid <= n_cc; ++cid) {
                    const int sc = cc_area[cid] + (cc_border[cid] ? 100 : 0);
                    if (sc > best_score) { best_score = sc; best_id = cid; }
                }
                for (int ly = 0; ly < lh; ++ly) {
                    for (int lx = 0; lx < lw; ++lx) {
                        const int cid = cc_buf[ly * lw + lx];
                        if (cid > 0 && cid != best_id) {
                            const int sc = cc_area[cid] + (cc_border[cid] ? 100 : 0);
                            if (sc < 6) {
                                sub[(ky0 + ly) * sub_stride + (kx0 + lx)] = oth_c;
                            }
                        }
                    }
                }
            }
        }

        any_mod = 1;
        g_my0 = std::min(g_my0, std::max(0, ky0 - 2));
        g_my1 = std::max(g_my1, std::min(sh, ky1 + 2));
        g_mx0 = std::min(g_mx0, std::max(0, kx0 - 2));
        g_mx1 = std::max(g_mx1, std::min(sw, kx1 + 2));
    }

    if (any_mod && out_bbox) {
        out_bbox[0] = g_my0; out_bbox[1] = g_my1;
        out_bbox[2] = g_mx0; out_bbox[3] = g_mx1;
    }
    return any_mod;
}

// Kind codes: 0 = 'L', 1 = 'Q', 2 = 'C'. ctrl layout: (N, 4, 2) float64.
LUMINA_API int sample_mixed_path_cpp(
    const uint8_t* kinds,   // (n_seg,)
    const double* ctrl,     // (n_seg, 4, 2)
    int n_seg,
    double step,
    double* out_xy,         // capacity >= max_pts * 2; if nullptr, returns required point count
    int max_pts
) {
    if (n_seg <= 0) return 0;
    const double inv_step = 1.0 / std::max(step, 0.05);
    int out_idx = 0;

    // Emit start point
    if (out_xy && out_idx < max_pts) {
        out_xy[0] = ctrl[0];
        out_xy[1] = ctrl[1];
    }
    ++out_idx;

    for (int s = 0; s < n_seg; ++s) {
        const uint8_t k = kinds[s];
        const double* c = ctrl + s * 8;
        if (k == 0) {
            // Line: c[0..1] -> c[2..3]
            const double dx = c[2] - c[0], dy = c[3] - c[1];
            const double dist = std::hypot(dx, dy);
            const int n = std::max(1, (int)std::ceil(dist * inv_step));
            if (out_xy) {
                const double inv_n = 1.0 / (double)n;
                for (int i = 1; i <= n && out_idx < max_pts; ++i) {
                    const double t = (double)i * inv_n;
                    out_xy[out_idx * 2 + 0] = c[0] + t * dx;
                    out_xy[out_idx * 2 + 1] = c[1] + t * dy;
                    ++out_idx;
                }
            } else {
                out_idx += n;
            }
        } else if (k == 1) {
            // Quadratic: c[0..1], c[2..3], c[4..5]
            const double d1 = std::hypot(c[2] - c[0], c[3] - c[1]);
            const double d2 = std::hypot(c[4] - c[2], c[5] - c[3]);
            const int n = std::max(2, (int)std::ceil((d1 + d2) * inv_step));
            if (out_xy) {
                const double inv_n = 1.0 / (double)n;
                for (int i = 1; i <= n && out_idx < max_pts; ++i) {
                    const double t = (double)i * inv_n, mt = 1.0 - t;
                    const double w0 = mt * mt, w1 = 2.0 * mt * t, w2 = t * t;
                    out_xy[out_idx * 2 + 0] = w0 * c[0] + w1 * c[2] + w2 * c[4];
                    out_xy[out_idx * 2 + 1] = w0 * c[1] + w1 * c[3] + w2 * c[5];
                    ++out_idx;
                }
            } else {
                out_idx += n;
            }
        } else {
            // Cubic: c[0..7] -> quick 8-step arc estimate
            double arc = 0.0;
            double px = c[0], py = c[1];
            for (int i = 1; i <= 8; ++i) {
                const double t = (double)i * 0.125, mt = 1.0 - t;
                const double mt2 = mt * mt, t2 = t * t;
                const double w0 = mt2 * mt, w1 = 3.0 * mt2 * t, w2 = 3.0 * mt * t2, w3 = t2 * t;
                const double nx = w0 * c[0] + w1 * c[2] + w2 * c[4] + w3 * c[6];
                const double ny = w0 * c[1] + w1 * c[3] + w2 * c[5] + w3 * c[7];
                arc += std::hypot(nx - px, ny - py);
                px = nx; py = ny;
            }
            const int n = std::max(2, (int)std::ceil(arc * inv_step));
            if (out_xy) {
                const double inv_n = 1.0 / (double)n;
                for (int i = 1; i <= n && out_idx < max_pts; ++i) {
                    const double t = (double)i * inv_n, mt = 1.0 - t;
                    const double mt2 = mt * mt, t2 = t * t;
                    const double w0 = mt2 * mt, w1 = 3.0 * mt2 * t, w2 = 3.0 * mt * t2, w3 = t2 * t;
                    out_xy[out_idx * 2 + 0] = w0 * c[0] + w1 * c[2] + w2 * c[4] + w3 * c[6];
                    out_xy[out_idx * 2 + 1] = w0 * c[1] + w1 * c[3] + w2 * c[5] + w3 * c[7];
                    ++out_idx;
                }
            } else if (k == 3) {
            // Circular/elliptical arc: c[0..1]=p0, c[2..3]=(rx,ry), c[4..5]=(x_rot,sweep), c[6..7]=p3
            const double x1 = c[0], y1 = c[1];
            double rx = std::abs(c[2]), ry = std::abs(c[3]);
            const int sweep = (c[5] >= 0.5) ? 1 : 0;
            const double x2 = c[6], y2 = c[7];
            const double chord = std::hypot(x2 - x1, y2 - y1);
            if (rx < 1e-6 || ry < 1e-6 || chord < 1e-6) {
                const int n = std::max(1, (int)std::ceil(chord * inv_step));
                if (out_xy) {
                    const double inv_n = 1.0 / (double)n;
                    for (int i = 1; i <= n && out_idx < max_pts; ++i) {
                        const double t = (double)i * inv_n;
                        out_xy[out_idx * 2 + 0] = x1 + t * (x2 - x1);
                        out_xy[out_idx * 2 + 1] = y1 + t * (y2 - y1);
                        ++out_idx;
                    }
                } else {
                    out_idx += n;
                }
            } else {
                const double dx2 = 0.5 * (x1 - x2), dy2 = 0.5 * (y1 - y2);
                const double lam = (dx2 * dx2) / (rx * rx) + (dy2 * dy2) / (ry * ry);
                if (lam > 1.0) {
                    const double s_rad = std::sqrt(lam);
                    rx *= s_rad; ry *= s_rad;
                }
                const double rx2 = rx * rx, ry2 = ry * ry;
                const double num = std::max(0.0, rx2 * ry2 - rx2 * dy2 * dy2 - ry2 * dx2 * dx2);
                const double den = rx2 * dy2 * dy2 + ry2 * dx2 * dx2;
                const double fac = (den > 1e-18) ? std::sqrt(num / den) : 0.0;
                const double sign = (sweep != 0) ? 1.0 : -1.0;
                const double cx = sign * fac * (rx * dy2 / ry) + 0.5 * (x1 + x2);
                const double cy = sign * fac * (-ry * dx2 / rx) + 0.5 * (y1 + y2);
                const double theta1 = std::atan2((y1 - cy) / ry, (x1 - cx) / rx);
                const double theta2 = std::atan2((y2 - cy) / ry, (x2 - cx) / rx);
                double dtheta = theta2 - theta1;
                const double two_pi = 6.28318530717958647692;
                if (sweep != 0 && dtheta < 0.0) dtheta += two_pi;
                if (sweep == 0 && dtheta > 0.0) dtheta -= two_pi;
                const double arc = std::abs(dtheta) * 0.5 * (rx + ry);
                const int n = std::max(2, (int)std::ceil(arc * inv_step));
                if (out_xy) {
                    const double inv_n = 1.0 / (double)n;
                    for (int i = 1; i <= n && out_idx < max_pts; ++i) {
                        const double ang = theta1 + dtheta * ((double)i * inv_n);
                        out_xy[out_idx * 2 + 0] = cx + rx * std::cos(ang);
                        out_xy[out_idx * 2 + 1] = cy + ry * std::sin(ang);
                        ++out_idx;
                    }
                } else {
                    out_idx += n;
                }
            }
        } else {
                out_idx += n;
            }
        }
    }
    return out_idx;
}

static bool _try_merge_g1_cubics_c(const double* c1, const double* c2, double merge_tol, double* out_c) {
    const double t_out_x = c1[6] - c1[4], t_out_y = c1[7] - c1[5];
    const double t_in_x  = c2[2] - c2[0], t_in_y  = c2[3] - c2[1];
    const double n_out = std::hypot(t_out_x, t_out_y);
    const double n_in  = std::hypot(t_in_x, t_in_y);
    if (n_out < 1e-6 || n_in < 1e-6) return false;
    if ((t_out_x * t_in_x + t_out_y * t_in_y) / (n_out * n_in) < 0.996) return false;

    const double p0x = c1[0], p0y = c1[1];
    const double p3x = c2[6], p3y = c2[7];
    const double usx = c1[2] - c1[0], usy = c1[3] - c1[1];
    const double uex = c2[6] - c2[4], uey = c2[7] - c2[5];
    const double ns = std::hypot(usx, usy), ne = std::hypot(uex, uey);
    if (ns < 1e-6 || ne < 1e-6) return false;
    const double t0x = usx / ns, t0y = usy / ns;
    const double t1x = uex / ne, t1y = uey / ne;

    double pts_x[7], pts_y[7];
    const double ts3[3] = {0.25, 0.5, 0.75};
    for (int i = 0; i < 3; ++i) {
        const double t = ts3[i], mt = 1.0 - t;
        const double mt2 = mt * mt, t2 = t * t;
        const double w0 = mt2 * mt, w1 = 3.0 * mt2 * t, w2 = 3.0 * mt * t2, w3 = t2 * t;
        pts_x[i]     = w0 * c1[0] + w1 * c1[2] + w2 * c1[4] + w3 * c1[6];
        pts_y[i]     = w0 * c1[1] + w1 * c1[3] + w2 * c1[5] + w3 * c1[7];
        pts_x[i + 4] = w0 * c2[0] + w1 * c2[2] + w2 * c2[4] + w3 * c2[6];
        pts_y[i + 4] = w0 * c2[1] + w1 * c2[3] + w2 * c2[5] + w3 * c2[7];
    }
    pts_x[3] = c1[6]; pts_y[3] = c1[7];

    static const double jw0[7] = {0.669921875, 0.421875, 0.244140625, 0.125, 0.052734375, 0.015625, 0.001953125};
    static const double jw1[7] = {0.287109375, 0.421875, 0.439453125, 0.375, 0.263671875, 0.140625, 0.041015625};
    static const double jw2[7] = {0.041015625, 0.140625, 0.263671875, 0.375, 0.439453125, 0.421875, 0.287109375};
    static const double jw3[7] = {0.001953125, 0.015625, 0.052734375, 0.125, 0.244140625, 0.421875, 0.669921875};
    static const double QA1  = 0.662109375;
    static const double QA2  = 0.662109375;
    static const double QA12 = 0.4833984375;

    double b1 = 0.0, b2 = 0.0;
    for (int i = 0; i < 7; ++i) {
        const double rx = pts_x[i] - (jw0[i] + jw1[i]) * p0x - (jw2[i] + jw3[i]) * p3x;
        const double ry = pts_y[i] - (jw0[i] + jw1[i]) * p0y - (jw2[i] + jw3[i]) * p3y;
        b1 += jw1[i] * (rx * t0x + ry * t0y);
        b2 -= jw2[i] * (rx * t1x + ry * t1y);
    }
    const double m12 = -QA12 * (t0x * t1x + t0y * t1y);
    const double det = QA1 * QA2 - m12 * m12;
    if (std::abs(det) < 1e-9) return false;
    const double alpha1 = (b1 * QA2 - b2 * m12) / det;
    const double alpha2 = (QA1 * b2 - m12 * b1) / det;
    if (alpha1 <= 0.1 || alpha2 <= 0.1) return false;

    const double q1x = p0x + alpha1 * t0x, q1y = p0y + alpha1 * t0y;
    const double q2x = p3x - alpha2 * t1x, q2y = p3y - alpha2 * t1y;
    double max_err = 0.0;
    for (int i = 0; i < 7; ++i) {
        const double px = jw0[i] * p0x + jw1[i] * q1x + jw2[i] * q2x + jw3[i] * p3x;
        const double py = jw0[i] * p0y + jw1[i] * q1y + jw2[i] * q2y + jw3[i] * p3y;
        max_err = std::max(max_err, std::hypot(pts_x[i] - px, pts_y[i] - py));
    }
    if (max_err > merge_tol) return false;
    out_c[0] = p0x; out_c[1] = p0y;
    out_c[2] = q1x; out_c[3] = q1y;
    out_c[4] = q2x; out_c[5] = q2y;
    out_c[6] = p3x; out_c[7] = p3y;
    return true;
}

LUMINA_API int simplify_bezier_batch_cpp(
    const uint8_t* in_kinds,  // (n_seg,)
    const double* in_ctrl,    // (n_seg, 4, 2)
    int n_seg,
    int allow_span_merge,
    double merge_tol,
    double quad_tol,
    uint8_t* out_kinds,       // (n_seg,)
    double* out_ctrl          // (n_seg, 4, 2)
) {
    if (n_seg <= 0) return 0;
    int m_cnt = 0;

    for (int i = 0; i < n_seg; ++i) {
        const uint8_t k = in_kinds[i];
        const double* c = in_ctrl + i * 8;
        if (allow_span_merge && m_cnt > 0 && out_kinds[m_cnt - 1] == 2 && k == 2) {
            double merged_c[8];
            if (_try_merge_g1_cubics_c(out_ctrl + (m_cnt - 1) * 8, c, merge_tol, merged_c)) {
                for (int j = 0; j < 8; ++j) out_ctrl[(m_cnt - 1) * 8 + j] = merged_c[j];
                continue;
            }
        }
        out_kinds[m_cnt] = k;
        for (int j = 0; j < 8; ++j) out_ctrl[m_cnt * 8 + j] = c[j];
        ++m_cnt;
    }

    // Pass 2: C -> L or C -> Q degree reduction in-place
    for (int i = 0; i < m_cnt; ++i) {
        if (out_kinds[i] != 2) continue;
        double* c = out_ctrl + i * 8;
        const double p0x = c[0], p0y = c[1], p1x = c[2], p1y = c[3];
        const double p2x = c[4], p2y = c[5], p3x = c[6], p3y = c[7];
        const double vx = p3x - p0x, vy = p3y - p0y;
        const double L = std::hypot(vx, vy);
        if (L > 1e-6) {
            const double d1 = std::abs((p1x - p0x) * vy - (p1y - p0y) * vx) / L;
            const double d2 = std::abs((p2x - p0x) * vy - (p2y - p0y) * vx) / L;
            const double proj1 = ((p1x - p0x) * vx + (p1y - p0y) * vy) / L;
            const double proj2 = ((p2x - p0x) * vx + (p2y - p0y) * vy) / L;
            if (std::max(d1, d2) <= quad_tol && proj1 >= -0.05 && proj1 <= L + 0.05 && proj2 >= -0.05 && proj2 <= L + 0.05) {
                out_kinds[i] = 0;  // L
                c[2] = p3x; c[3] = p3y;
                continue;
            }
        }
        const double ex = p3x - 3.0 * p2x + 3.0 * p1x - p0x;
        const double ey = p3y - 3.0 * p2y + 3.0 * p1y - p0y;
        if (std::hypot(ex, ey) / 36.0 <= quad_tol) {
            out_kinds[i] = 1;  // Q
            c[2] = 0.75 * (p1x + p2x) - 0.25 * (p0x + p3x);
            c[3] = 0.75 * (p1y + p2y) - 0.25 * (p0y + p3y);
            c[4] = p3x; c[5] = p3y;
            continue;
        }
        // Symmetric single-segment C -> A circle fit
        double pts_x[7], pts_y[7];
        for (int k = 0; k < 7; ++k) {
            const double t = (double)k / 6.0, mt = 1.0 - t;
            const double mt2 = mt * mt, t2 = t * t;
            const double w0 = mt2 * mt, w1 = 3.0 * mt2 * t, w2 = 3.0 * mt * t2, w3 = t2 * t;
            pts_x[k] = w0 * p0x + w1 * p1x + w2 * p2x + w3 * p3x;
            pts_y[k] = w0 * p0y + w1 * p1y + w2 * p2y + w3 * p3y;
        }
        double acx, acy, aR;
        int asweep = 0;
        auto _fit_arc_pts = [&](const double* px, const double* py, int n_pts, double tol,
                                double& cx_o, double& cy_o, double& r_o, int& sweep_o) -> bool {
            if (n_pts < 5) return false;
            const double chord = std::hypot(px[n_pts - 1] - px[0], py[n_pts - 1] - py[0]);
            if (chord < 1.0) return false;
            double mx = 0.0, my = 0.0;
            for (int j = 0; j < n_pts; ++j) { mx += px[j]; my += py[j]; }
            mx /= (double)n_pts; my /= (double)n_pts;
            double suu = 0.0, suv = 0.0, svv = 0.0, suq = 0.0, svq = 0.0, sq = 0.0;
            for (int j = 0; j < n_pts; ++j) {
                const double u = px[j] - mx, v = py[j] - my;
                const double q = u * u + v * v;
                suu += u * u; suv += u * v; svv += v * v;
                suq += u * q; svq += v * q; sq += q;
            }
            const double det = suu * svv - suv * suv;
            if (std::abs(det) < 1e-9) return false;
            const double A = (-suq * svv + svq * suv) / det;
            const double B = (-suu * svq + suv * suq) / det;
            const double C = -sq / (double)n_pts;
            const double r2 = 0.25 * (A * A + B * B) - C;
            if (r2 <= 4.0) return false;
            const double R = std::sqrt(r2);
            if (R < 2.0 || R > 2000.0) return false;
            const double cx = mx - 0.5 * A, cy = my - 0.5 * B;
            const double th0 = std::atan2(py[0] - cy, px[0] - cx);
            const double th1 = std::atan2(py[n_pts - 1] - cy, px[n_pts - 1] - cx);
            const double thm = std::atan2(py[n_pts / 2] - cy, px[n_pts / 2] - cx);
            const double two_pi = 6.28318530717958647692;
            double d_ccw = th1 - th0; if (d_ccw < 0.0) d_ccw += two_pi;
            double d_m   = thm - th0; if (d_m   < 0.0) d_m   += two_pi;
            int sw = (d_m <= d_ccw) ? 1 : 0;
            double dth = sw ? d_ccw : (d_ccw - two_pi);
            if (std::abs(dth) < 0.08 || std::abs(dth) > 2.7925268) return false; // [~4.6 deg, 160 deg]
            for (int j = 0; j < n_pts; ++j) {
                const double dr = std::abs(std::hypot(px[j] - cx, py[j] - cy) - R);
                if (dr > tol) return false;
            }
            cx_o = cx; cy_o = cy; r_o = R; sweep_o = sw;
            return true;
        };
        if (_fit_arc_pts(pts_x, pts_y, 7, quad_tol, acx, acy, aR, asweep)) {
            out_kinds[i] = 3;  // A
            c[2] = aR; c[3] = aR;
            c[4] = 0.0; c[5] = (double)asweep;
            c[6] = p3x; c[7] = p3y;
        }
    }

    // Pass 3: when allow_span_merge != 0, merge consecutive Q/C/A runs into single circular arcs A
    if (allow_span_merge && m_cnt > 1) {
        const double arc_tol = std::max(0.06, merge_tol * 0.5);
        std::vector<double> sx, sy;
        auto _sample_seg = [&](uint8_t k, const double* c, std::vector<double>& ox, std::vector<double>& oy, bool include_start) {
            if (k == 1) {
                for (int j = include_start ? 0 : 1; j <= 4; ++j) {
                    const double t = (double)j * 0.25, mt = 1.0 - t;
                    ox.push_back(mt * mt * c[0] + 2.0 * mt * t * c[2] + t * t * c[4]);
                    oy.push_back(mt * mt * c[1] + 2.0 * mt * t * c[3] + t * t * c[5]);
                }
            } else if (k == 2) {
                for (int j = include_start ? 0 : 1; j <= 6; ++j) {
                    const double t = (double)j / 6.0, mt = 1.0 - t;
                    const double mt2 = mt * mt, t2 = t * t;
                    const double w0 = mt2 * mt, w1 = 3.0 * mt2 * t, w2 = 3.0 * mt * t2, w3 = t2 * t;
                    ox.push_back(w0 * c[0] + w1 * c[2] + w2 * c[4] + w3 * c[6]);
                    oy.push_back(w0 * c[1] + w1 * c[3] + w2 * c[5] + w3 * c[7]);
                }
            }
        };
        auto _fit_arc_vec = [&](const std::vector<double>& px, const std::vector<double>& py,
                                double& r_o, int& sweep_o) -> bool {
            const int n_pts = (int)px.size();
            if (n_pts < 5) return false;
            const double chord = std::hypot(px[n_pts - 1] - px[0], py[n_pts - 1] - py[0]);
            if (chord < 2.0) return false;
            double mx = 0.0, my = 0.0;
            for (int j = 0; j < n_pts; ++j) { mx += px[j]; my += py[j]; }
            mx /= (double)n_pts; my /= (double)n_pts;
            double suu = 0.0, suv = 0.0, svv = 0.0, suq = 0.0, svq = 0.0, sq = 0.0;
            for (int j = 0; j < n_pts; ++j) {
                const double u = px[j] - mx, v = py[j] - my;
                const double q = u * u + v * v;
                suu += u * u; suv += u * v; svv += v * v;
                suq += u * q; svq += v * q; sq += q;
            }
            const double det = suu * svv - suv * suv;
            if (std::abs(det) < 1e-9) return false;
            const double A = (-suq * svv + svq * suv) / det;
            const double B = (-suu * svq + suv * suq) / det;
            const double C = -sq / (double)n_pts;
            const double r2 = 0.25 * (A * A + B * B) - C;
            if (r2 <= 4.0) return false;
            const double R = std::sqrt(r2);
            if (R < 2.0 || R > 2000.0) return false;
            const double cx = mx - 0.5 * A, cy = my - 0.5 * B;
            const double th0 = std::atan2(py[0] - cy, px[0] - cx);
            const double th1 = std::atan2(py[n_pts - 1] - cy, px[n_pts - 1] - cx);
            const double thm = std::atan2(py[n_pts / 2] - cy, px[n_pts / 2] - cx);
            const double two_pi = 6.28318530717958647692;
            double d_ccw = th1 - th0; if (d_ccw < 0.0) d_ccw += two_pi;
            double d_m   = thm - th0; if (d_m   < 0.0) d_m   += two_pi;
            int sw = (d_m <= d_ccw) ? 1 : 0;
            double dth = sw ? d_ccw : (d_ccw - two_pi);
            if (std::abs(dth) < 0.12 || std::abs(dth) > 2.7925268) return false;
            for (int j = 0; j < n_pts; ++j) {
                if (std::abs(std::hypot(px[j] - cx, py[j] - cy) - R) > arc_tol) return false;
            }
            r_o = R; sweep_o = sw;
            return true;
        };

        int w_idx = 0;
        int i = 0;
        while (i < m_cnt) {
            if ((out_kinds[i] == 1 || out_kinds[i] == 2) && i + 1 < m_cnt && (out_kinds[i + 1] == 1 || out_kinds[i + 1] == 2)) {
                sx.clear(); sy.clear();
                _sample_seg(out_kinds[i], out_ctrl + i * 8, sx, sy, true);
                double best_R = 0.0; int best_sw = 0;
                int best_end = i;
                int j = i + 1;
                while (j < m_cnt && (out_kinds[j] == 1 || out_kinds[j] == 2)) {
                    // Require G1 continuity at junction
                    const double* cp = out_ctrl + (j - 1) * 8;
                    const double* cn = out_ctrl + j * 8;
                    const double tx0 = (out_kinds[j - 1] == 1) ? (cp[4] - cp[2]) : (cp[6] - cp[4]);
                    const double ty0 = (out_kinds[j - 1] == 1) ? (cp[5] - cp[3]) : (cp[7] - cp[5]);
                    const double tx1 = cn[2] - cn[0];
                    const double ty1 = cn[3] - cn[1];
                    const double n0 = std::hypot(tx0, ty0), n1 = std::hypot(tx1, ty1);
                    if (n0 < 1e-6 || n1 < 1e-6 || (tx0 * tx1 + ty0 * ty1) / (n0 * n1) < 0.992) break;
                    _sample_seg(out_kinds[j], cn, sx, sy, false);
                    double R_cand = 0.0; int sw_cand = 0;
                    if (_fit_arc_vec(sx, sy, R_cand, sw_cand)) {
                        best_R = R_cand; best_sw = sw_cand; best_end = j;
                        ++j;
                    } else {
                        break;
                    }
                }
                if (best_end > i) {
                    const double* c_start = out_ctrl + i * 8;
                    const double* c_end = out_ctrl + best_end * 8;
                    const double ex_end = (out_kinds[best_end] == 1) ? c_end[4] : c_end[6];
                    const double ey_end = (out_kinds[best_end] == 1) ? c_end[5] : c_end[7];
                    double* dst = out_ctrl + w_idx * 8;
                    out_kinds[w_idx] = 3;  // A
                    dst[0] = c_start[0]; dst[1] = c_start[1];
                    dst[2] = best_R;     dst[3] = best_R;
                    dst[4] = 0.0;        dst[5] = (double)best_sw;
                    dst[6] = ex_end;     dst[7] = ey_end;
                    ++w_idx;
                    i = best_end + 1;
                    continue;
                }
            }
            if (w_idx != i) {
                out_kinds[w_idx] = out_kinds[i];
                for (int k = 0; k < 8; ++k) out_ctrl[w_idx * 8 + k] = out_ctrl[i * 8 + k];
            }
            ++w_idx;
            ++i;
        }
        m_cnt = w_idx;
    }
    return m_cnt;
}

}  // extern "C"

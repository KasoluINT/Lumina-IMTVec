// Native C++17 Planar Half-Edge Graph, Junction Pinning & Closed-Ring Bézier Compiler (`core/planar_halfedge_cpp.cpp`)
// Linked together with `core/field_tracer_cpp.cpp` into `core/_field_tracer_cpp.dll`.

#include "planar_curve_core.hpp"
#include <unordered_map>
#include <unordered_set>

namespace {

using namespace lbvec;

struct CompiledRingRec {
    Vec2 start{0.0, 0.0};
    std::vector<PSeg> segs;
};

struct CompiledShapeRec {
    int face_id = 0;
    double area = 0.0;
    CompiledRingRec outer;
    std::vector<CompiledRingRec> holes;
};

struct ChainRec {
    std::vector<int32_t> vids;
    int rf = -1;
    int lf = -1;
    bool is_free_loop = false;
};

struct HedgeRec {
    int u_v = 0;
    int end_v = 0;
    int out_dx = 0;
    int out_dy = 0;
    int in_dx = 0;
    int in_dy = 0;
    std::vector<PSeg> segs;
    bool is_free_loop = false;
};

void pin_planar_junctions_subpixel_cpp(
    const std::vector<int32_t>& junc_vids,
    const std::vector<ChainRec>& chains,
    int stride, int w_1x, int h_1x,
    const V4FieldPtrs* v4,
    std::unordered_map<int32_t, Vec2>& junc_xy,
    std::unordered_set<int32_t>& pinned_vids
) {
    junc_xy.clear();
    pinned_vids.clear();
    junc_xy.reserve(junc_vids.size() * 2 + 1);
    for (int32_t jv : junc_vids) {
        junc_xy[jv] = {double(jv % stride) * 0.5, double(jv / stride) * 0.5};
    }
    if (!v4 || !v4->boundary || !v4->junction || !v4->corner || junc_vids.empty()) return;

    struct IncArm { Vec2 nb; bool touches_bg; };
    std::unordered_map<int32_t, std::vector<IncArm>> inc_info;
    inc_info.reserve(junc_vids.size() * 2 + 1);

    for (const auto& ch : chains) {
        if (ch.is_free_loop || ch.vids.size() < 2) continue;
        bool t_bg = (ch.rf < 0) || (ch.lf < 0);
        size_t k_look = std::min<size_t>(3, ch.vids.size() - 1);
        int32_t v_s = ch.vids.front(), v_e = ch.vids.back();
        int32_t nb_s = ch.vids[k_look], nb_e = ch.vids[ch.vids.size() - 1 - k_look];
        Vec2 p_s_nb{double(nb_s % stride) * 0.5, double(nb_s / stride) * 0.5};
        Vec2 p_e_nb{double(nb_e % stride) * 0.5, double(nb_e / stride) * 0.5};
        if (junc_xy.find(v_s) != junc_xy.end()) inc_info[v_s].push_back({p_s_nb, t_bg});
        if (v_e != v_s && junc_xy.find(v_e) != junc_xy.end()) inc_info[v_e].push_back({p_e_nb, t_bg});
    }

    int h = v4->h, w = v4->w;
    for (int32_t jv : junc_vids) {
        Vec2 p0 = junc_xy[jv];
        double x0 = p0.x, y0 = p0.y;
        if (x0 <= 0.35 || x0 >= w_1x - 0.35 || y0 <= 0.35 || y0 >= h_1x - 0.35) continue;
        auto it = inc_info.find(jv);
        if (it == inc_info.end() || it->second.size() < 2) continue;
        const auto& inc = it->second;
        bool any_bg = false;
        for (const auto& arm : inc) if (arm.touches_bg) { any_bg = true; break; }
        if (any_bg) continue;

        double sc_node = std::max(sample_bilinear(v4->junction, h, w, x0, y0), sample_bilinear(v4->corner, h, w, x0, y0));
        if (sc_node < 0.24 || sample_bilinear(v4->boundary, h, w, x0, y0) < 0.24) continue;

        int cx = std::clamp(int(std::floor(x0)), 0, w - 1);
        int cy = std::clamp(int(std::floor(y0)), 0, h - 1);
        double w_sum = 0.0;
        Vec2 acc{0.0, 0.0};
        for (int oy = -1; oy <= 1; ++oy) {
            int iy = cy + oy;
            if (iy < 0 || iy >= h) continue;
            for (int ox = -1; ox <= 1; ++ox) {
                int ix = cx + ox;
                if (ix < 0 || ix >= w) continue;
                size_t idx = size_t(iy) * w + ix;
                double nw = double(v4->junction[idx]) + double(v4->corner[idx]) + 0.35 * double(v4->boundary[idx]);
                if (nw < 0.25) continue;
                double px = ix + 0.5, py = iy + 0.5;
                double d2 = (px - x0) * (px - x0) + (py - y0) * (py - y0);
                double wt = nw * std::exp(-0.95 * d2);
                Vec2 pc{px + double(v4->dx[idx]), py + double(v4->dy[idx])};
                w_sum += wt;
                acc = acc + wt * pc;
            }
        }
        if (w_sum <= 1e-6) continue;

        double min_len = 1e18;
        for (const auto& arm : inc) min_len = std::min(min_len, norm(arm.nb - p0));
        if (min_len < 0.65) continue;
        double max_r = std::min(0.42, 0.25 * min_len);
        Vec2 delta = (1.0 / w_sum) * acc - p0;
        double d_norm = norm(delta);
        if (d_norm < 0.02) continue;
        if (d_norm > max_r) delta = (max_r / d_norm) * delta;
        Vec2 p_new{
            std::clamp(x0 + delta.x, 0.05, double(w_1x) - 0.05),
            std::clamp(y0 + delta.y, 0.05, double(h_1x) - 0.05),
        };

        bool fold_ok = true;
        int n_i = int(inc.size());
        std::vector<double> old_angs(n_i), new_angs(n_i);
        for (int k = 0; k < n_i; ++k) {
            Vec2 vo = inc[k].nb - p0;
            Vec2 vn = inc[k].nb - p_new;
            double lo_v = norm(vo), ln_v = norm(vn);
            if (ln_v < 0.35 || dot(vo, vn) / std::max(lo_v * ln_v, 1e-9) < 0.86) {
                fold_ok = false; break;
            }
            old_angs[k] = std::atan2(vo.y, vo.x);
            new_angs[k] = std::atan2(vn.y, vn.x);
        }
        if (!fold_ok) continue;

        if (n_i >= 3) {
            std::vector<int> ord_old(n_i), ord_new(n_i);
            for (int k = 0; k < n_i; ++k) { ord_old[k] = k; ord_new[k] = k; }
            std::stable_sort(ord_old.begin(), ord_old.end(), [&](int a, int b) { return old_angs[a] < old_angs[b]; });
            std::stable_sort(ord_new.begin(), ord_new.end(), [&](int a, int b) { return new_angs[a] < new_angs[b]; });
            bool cyc_ok = false;
            for (int sh = 0; sh < n_i; ++sh) {
                bool match = true;
                for (int k = 0; k < n_i; ++k) {
                    if (ord_new[k] != ord_old[(k + sh) % n_i]) { match = false; break; }
                }
                if (match) { cyc_ok = true; break; }
            }
            if (!cyc_ok) continue;
        }
        junc_xy[jv] = p_new;
        pinned_vids.insert(jv);
    }
}

} // namespace

struct CppPlanarShapesResult {
    int n_shapes = 0;
    int n_snapped = 0;
    std::vector<int32_t> shape_face_id;
    std::vector<double> shape_area;
    std::vector<int32_t> shape_ring_off;
    std::vector<int32_t> ring_seg_off;
    std::vector<double> ring_start_xy;
    std::vector<int32_t> seg_kind;
    std::vector<double> seg_ctrl;

    void pack(const std::vector<CompiledShapeRec>& shapes, int snapped_cnt) {
        n_shapes = int(shapes.size());
        n_snapped = snapped_cnt;
        shape_face_id.resize(n_shapes);
        shape_area.resize(n_shapes);
        shape_ring_off.resize(n_shapes + 1, 0);
        ring_seg_off.push_back(0);

        auto append_ring = [&](const CompiledRingRec& r) {
            ring_start_xy.push_back(r.start.x);
            ring_start_xy.push_back(r.start.y);
            for (const auto& s : r.segs) {
                seg_kind.push_back(s.kind);
                for (int k = 0; k < 4; ++k) {
                    seg_ctrl.push_back(s.c[k].x);
                    seg_ctrl.push_back(s.c[k].y);
                }
            }
            ring_seg_off.push_back(int(seg_kind.size()));
        };

        int cur_rings = 0;
        for (int i = 0; i < n_shapes; ++i) {
            shape_face_id[i] = shapes[i].face_id;
            shape_area[i] = shapes[i].area;
            append_ring(shapes[i].outer);
            cur_rings++;
            for (const auto& h : shapes[i].holes) {
                append_ring(h);
                cur_rings++;
            }
            shape_ring_off[i + 1] = cur_rings;
        }
    }
};

EXPORT_API CppPlanarShapesResult* compile_component_rings_v4(
    int n_rings,
    const int32_t* ring_offsets,
    const double* all_ring_xy,
    const double* ring_areas,
    const uint8_t* solid_hole_skip,
    int w_1x, int h_1x,
    double min_outer_area_1x,
    double min_hole_area_1x,
    double tol,
    int fair_iters,
    const float* v4_corner_comb,
    int has_v4,
    int head_ink_valid,
    int h_v4, int w_v4,
    const float* boundary, const float* fg_cov, const float* corner,
    const float* dx_map, const float* dy_map,
    const float* tx_map, const float* ty_map,
    const float* ridge_bins, const float* kappa_mag,
    const float* g1_map, const float* junction_map,
    const float* ink_cov, const float* ink_half_w
) {
    auto* out = new CppPlanarShapesResult();
    if (n_rings <= 0) return out;

    lbvec::V4FieldPtrs v4_ptrs{
        h_v4, w_v4, head_ink_valid != 0, boundary, fg_cov, corner, dx_map, dy_map, tx_map, ty_map,
        ridge_bins, kappa_mag, g1_map, junction_map, ink_cov, ink_half_w
    };
    const lbvec::V4FieldPtrs* v4_p = has_v4 ? &v4_ptrs : nullptr;

    std::vector<std::vector<lbvec::Vec2>> rings(n_rings);
    for (int i = 0; i < n_rings; ++i) {
        int a = ring_offsets[i], b = ring_offsets[i + 1];
        rings[i].resize(b - a);
        for (int k = a; k < b; ++k) {
            rings[i][k - a] = {all_ring_xy[2 * k + 0], all_ring_xy[2 * k + 1]};
        }
    }

    std::vector<int> parent(n_rings, -1), depth(n_rings, 0);
    for (int i = 0; i < n_rings; ++i) {
        const auto& ri = rings[i];
        int m_len = int(ri.size());
        if (m_len < 3) continue;
        lbvec::Vec2 p0 = ri[0], p1 = ri[m_len / 3], p2 = ri[(2 * m_len) / 3];
        for (int j = i - 1; j >= 0; --j) {
            int votes = int(lbvec::point_in_ring_f64(p0, rings[j])) +
                        int(lbvec::point_in_ring_f64(p1, rings[j])) +
                        int(lbvec::point_in_ring_f64(p2, rings[j]));
            if (votes >= 2) {
                parent[i] = j;
                depth[i] = depth[j] + 1;
                break;
            }
        }
    }

    std::vector<std::vector<int>> holes_by_outer(n_rings);
    for (int i = 0; i < n_rings; ++i) {
        if ((depth[i] % 2 == 1) && parent[i] >= 0) {
            if (ring_areas[i] < min_hole_area_1x) continue;
            if (solid_hole_skip && solid_hole_skip[i]) continue;
            holes_by_outer[parent[i]].push_back(i);
        }
    }

    std::vector<CompiledShapeRec> shapes;
    int n_snapped = 0;
    for (int i = 0; i < n_rings; ++i) {
        if ((depth[i] % 2 != 0) || ring_areas[i] < min_outer_area_1x) continue;
        std::vector<lbvec::PSeg> o_segs;
        bool sn_o = false;
        if (!lbvec::compile_ring_smooth_g1_cpp(
                rings[i], v4_corner_comb, w_1x, h_1x,
                tol, fair_iters, 5.8, v4_p, true, true, false, 128.0, 128.0,
                o_segs, sn_o) || o_segs.empty()) {
            continue;
        }
        if (sn_o) n_snapped++;

        CompiledShapeRec sh;
        sh.face_id = 0;
        sh.area = ring_areas[i];
        sh.outer = {o_segs.front().c[0], std::move(o_segs)};

        for (int hi : holes_by_outer[i]) {
            std::vector<lbvec::PSeg> h_segs;
            bool sn_h = false;
            if (lbvec::compile_ring_smooth_g1_cpp(
                    rings[hi], v4_corner_comb, w_1x, h_1x,
                    tol, fair_iters, 5.8, v4_p, true, false, false, 128.0, 128.0,
                    h_segs, sn_h) && !h_segs.empty()) {
                if (sn_h) n_snapped++;
                sh.holes.push_back({h_segs.front().c[0], std::move(h_segs)});
            }
        }
        shapes.push_back(std::move(sh));
    }

    out->pack(shapes, n_snapped);
    return out;
}

EXPORT_API CppPlanarShapesResult* compile_planar_halfedges_v4(
    int h2, int w2,
    const int32_t* planar_reg,
    int n_reg,
    const double* reg_lumas,
    double bg_luma,
    int w_1x, int h_1x,
    double tol,
    const float* hm_1x,
    const float* v4_corner_color,
    int has_v4,
    int head_ink_valid,
    int h_v4, int w_v4,
    const float* boundary, const float* fg_cov, const float* corner,
    const float* dx_map, const float* dy_map,
    const float* tx_map, const float* ty_map,
    const float* ridge_bins, const float* kappa_mag,
    const float* g1_map, const float* junction_map,
    const float* ink_cov, const float* ink_half_w
) {
    auto* out = new CppPlanarShapesResult();
    if (n_reg <= 0 || h2 <= 0 || w2 <= 0) return out;

    bool any_fg = false;
    size_t tot_px = size_t(h2) * w2;
    for (size_t i = 0; i < tot_px; ++i) if (planar_reg[i] >= 0) { any_fg = true; break; }
    if (!any_fg) return out;

    lbvec::V4FieldPtrs v4_ptrs{
        h_v4, w_v4, head_ink_valid != 0, boundary, fg_cov, corner, dx_map, dy_map, tx_map, ty_map,
        ridge_bins, kappa_mag, g1_map, junction_map, ink_cov, ink_half_w
    };
    const lbvec::V4FieldPtrs* v4_p = has_v4 ? &v4_ptrs : nullptr;

    int stride = w2 + 1;
    int pw = w2 + 2, ph = h2 + 2;
    std::vector<int32_t> pad(size_t(ph) * pw, -1);
    for (int y = 0; y < h2; ++y) {
        std::memcpy(pad.data() + size_t(y + 1) * pw + 1, planar_reg + size_t(y) * w2, size_t(w2) * sizeof(int32_t));
    }

    std::vector<int32_t> u_all, v_all, r_all, l_all;
    u_all.reserve(tot_px / 2); v_all.reserve(tot_px / 2);
    r_all.reserve(tot_px / 2); l_all.reserve(tot_px / 2);

    // 1. Horizontal grid edges `(ys_h, xs_h)` in exact row-major order
    for (int y = 0; y <= h2; ++y) {
        const int32_t* r_up = pad.data() + size_t(y) * pw;
        const int32_t* r_dn = pad.data() + size_t(y + 1) * pw;
        for (int x = 0; x < w2; ++x) {
            int32_t lf = r_up[x + 1], rf = r_dn[x + 1];
            if (lf != rf && (rf >= 0 || lf >= 0)) {
                u_all.push_back(y * stride + x);
                v_all.push_back(y * stride + (x + 1));
                r_all.push_back(rf);
                l_all.push_back(lf);
            }
        }
    }
    // 2. Vertical grid edges `(ys_v, xs_v)` in exact row-major order
    for (int y = 0; y < h2; ++y) {
        const int32_t* row = pad.data() + size_t(y + 1) * pw;
        for (int x = 0; x <= w2; ++x) {
            int32_t rf = row[x], lf = row[x + 1];
            if (rf != lf && (rf >= 0 || lf >= 0)) {
                u_all.push_back(y * stride + x);
                v_all.push_back((y + 1) * stride + x);
                r_all.push_back(rf);
                l_all.push_back(lf);
            }
        }
    }

    int n_edges = int(u_all.size());
    if (n_edges == 0) return out;

    int n_verts = (h2 + 1) * stride;
    std::vector<int32_t> deg(n_verts, 0);
    for (int ei = 0; ei < n_edges; ++ei) {
        deg[u_all[ei]]++;
        deg[v_all[ei]]++;
    }
    std::vector<uint8_t> is_junc(n_verts, 0);
    for (int v = 0; v < n_verts; ++v) if (deg[v] != 2) is_junc[v] = 1;
    for (int cv : {0, w2, h2 * stride, h2 * stride + w2}) if (deg[cv] > 0) is_junc[cv] = 1;

    // Compact CSR-like adjacency per active vertex
    std::vector<int32_t> v_head(n_verts + 1, 0);
    for (int v = 0; v < n_verts; ++v) v_head[v + 1] = v_head[v] + deg[v];
    std::vector<int32_t> v_edges(v_head.back());
    std::vector<int32_t> v_cur = v_head;
    for (int ei = 0; ei < n_edges; ++ei) {
        v_edges[v_cur[u_all[ei]]++] = ei;
        v_edges[v_cur[v_all[ei]]++] = ei;
    }

    std::vector<uint8_t> used_e(n_edges, 0);
    std::vector<ChainRec> chains;
    std::vector<int32_t> junc_vids;
    for (int v = 0; v < n_verts; ++v) {
        if (is_junc[v] && deg[v] > 0) junc_vids.push_back(v);
    }

    for (int32_t jv : junc_vids) {
        for (int p = v_head[jv]; p < v_head[jv + 1]; ++p) {
            int e0 = v_edges[p];
            if (used_e[e0]) continue;
            used_e[e0] = 1;
            int32_t nxt; int rf, lf;
            if (u_all[e0] == jv) { nxt = v_all[e0]; rf = r_all[e0]; lf = l_all[e0]; }
            else { nxt = u_all[e0]; rf = l_all[e0]; lf = r_all[e0]; }
            ChainRec ch;
            ch.vids = {jv, nxt}; ch.rf = rf; ch.lf = lf; ch.is_free_loop = false;
            int32_t cur = nxt;
            while (!is_junc[cur]) {
                int p0 = v_head[cur], p1 = v_head[cur + 1];
                int e_nxt = -1;
                if (p0 < p1 && !used_e[v_edges[p0]]) e_nxt = v_edges[p0];
                else if (p0 + 1 < p1 && !used_e[v_edges[p0 + 1]]) e_nxt = v_edges[p0 + 1];
                if (e_nxt < 0) break;
                used_e[e_nxt] = 1;
                cur = (u_all[e_nxt] == cur) ? v_all[e_nxt] : u_all[e_nxt];
                ch.vids.push_back(cur);
            }
            chains.push_back(std::move(ch));
        }
    }

    for (int e0 = 0; e0 < n_edges; ++e0) {
        if (used_e[e0]) continue;
        used_e[e0] = 1;
        int32_t sv = u_all[e0], cur = v_all[e0];
        ChainRec ch;
        ch.vids = {sv, cur}; ch.rf = r_all[e0]; ch.lf = l_all[e0];
        while (cur != sv) {
            int p0 = v_head[cur], p1 = v_head[cur + 1];
            int e_nxt = -1;
            if (p0 < p1 && !used_e[v_edges[p0]]) e_nxt = v_edges[p0];
            else if (p0 + 1 < p1 && !used_e[v_edges[p0 + 1]]) e_nxt = v_edges[p0 + 1];
            if (e_nxt < 0) break;
            used_e[e_nxt] = 1;
            cur = (u_all[e_nxt] == cur) ? v_all[e_nxt] : u_all[e_nxt];
            ch.vids.push_back(cur);
        }
        ch.is_free_loop = (cur == sv);
        chains.push_back(std::move(ch));
    }

    std::unordered_map<int32_t, lbvec::Vec2> junc_xy;
    std::unordered_set<int32_t> pinned_vids;
    pin_planar_junctions_subpixel_cpp(junc_vids, chains, stride, w_1x, h_1x, v4_p, junc_xy, pinned_vids);

    int n_vec_snapped = 0;
    std::vector<std::vector<HedgeRec>> face_hedges(n_reg);

    for (const auto& ch : chains) {
        size_t nv = ch.vids.size();
        if (nv < 2) continue;
        std::vector<lbvec::Vec2> pts_1x(nv);
        for (size_t k = 0; k < nv; ++k) {
            pts_1x[k] = {double(ch.vids[k] % stride) * 0.5, double(ch.vids[k] / stride) * 0.5};
        }
        bool touches_bg = (ch.rf < 0) || (ch.lf < 0);
        double rf_lum = (ch.rf >= 0) ? reg_lumas[ch.rf] : bg_luma;
        double lf_lum = (ch.lf >= 0) ? reg_lumas[ch.lf] : bg_luma;

        std::vector<lbvec::PSeg> fwd_segs;
        if (ch.is_free_loop) {
            std::vector<lbvec::Vec2> ring_in(pts_1x.begin(), pts_1x.end() - 1);
            bool sn_l = false;
            if (!lbvec::compile_ring_smooth_g1_cpp(
                    ring_in, v4_corner_color, w_1x, h_1x,
                    tol, 5, 5.8, v4_p, false, (ch.lf < 0 || ch.rf >= 0),
                    touches_bg, rf_lum, lf_lum, fwd_segs, sn_l) || fwd_segs.empty()) {
                continue;
            }
            if (sn_l) n_vec_snapped++;
        } else {
            auto it_s = junc_xy.find(ch.vids.front());
            if (it_s != junc_xy.end()) pts_1x.front() = it_s->second;
            auto it_e = junc_xy.find(ch.vids.back());
            if (it_e != junc_xy.end()) pts_1x.back() = it_e->second;

            bool sn_c = false;
            lbvec::fit_shared_open_chain_cpp(
                pts_1x, v4_corner_color, w_1x, h_1x, tol, hm_1x, v4_p,
                touches_bg, rf_lum, lf_lum, fwd_segs, sn_c
            );
            if (fwd_segs.empty()) continue;
            if (sn_c || pinned_vids.count(ch.vids.front()) || pinned_vids.count(ch.vids.back())) {
                n_vec_snapped++;
            }
        }

        int x0 = ch.vids[0] % stride, y0 = ch.vids[0] / stride;
        int x1 = ch.vids[1] % stride, y1 = ch.vids[1] / stride;
        int xm2 = ch.vids[nv - 2] % stride, ym2 = ch.vids[nv - 2] / stride;
        int xm1 = ch.vids[nv - 1] % stride, ym1 = ch.vids[nv - 1] / stride;
        int out_dx = x1 - x0, out_dy = y1 - y0;
        int in_dx = xm1 - xm2, in_dy = ym1 - ym2;

        if (ch.lf >= 0) {
            std::vector<lbvec::PSeg> rev_segs;
            rev_segs.reserve(fwd_segs.size());
            for (auto it = fwd_segs.rbegin(); it != fwd_segs.rend(); ++it) {
                lbvec::PSeg rs; rs.kind = it->kind;
                if (it->kind == 0) {
                    rs.c[0] = it->c[1]; rs.c[1] = it->c[0]; rs.c[2] = it->c[0]; rs.c[3] = it->c[0];
                } else {
                    rs.c[0] = it->c[3]; rs.c[1] = it->c[2]; rs.c[2] = it->c[1]; rs.c[3] = it->c[0];
                }
                rev_segs.push_back(rs);
            }
            face_hedges[ch.lf].push_back({
                ch.vids.back(), ch.vids.front(), -in_dx, -in_dy, -out_dx, -out_dy,
                std::move(rev_segs), ch.is_free_loop
            });
        }
        if (ch.rf >= 0) {
            face_hedges[ch.rf].push_back({
                ch.vids.front(), ch.vids.back(), out_dx, out_dy, in_dx, in_dy,
                std::move(fwd_segs), ch.is_free_loop
            });
        }
    }

    constexpr double min_cycle_area = 1.5;
    std::vector<CompiledShapeRec> all_shapes;

    for (int f_id = 0; f_id < n_reg; ++f_id) {
        const auto& hedges = face_hedges[f_id];
        if (hedges.empty()) continue;

        int nh = int(hedges.size());
        std::vector<uint8_t> used_h(nh, 0);
        std::unordered_map<int, std::vector<int>> out_at;
        for (int hi = 0; hi < nh; ++hi) {
            if (!hedges[hi].is_free_loop) out_at[hedges[hi].u_v].push_back(hi);
        }

        std::vector<std::vector<lbvec::PSeg>> cycles_segs;
        for (int hi = 0; hi < nh; ++hi) {
            if (hedges[hi].is_free_loop) {
                used_h[hi] = 1;
                cycles_segs.push_back(hedges[hi].segs);
            }
        }

        for (int hi0 = 0; hi0 < nh; ++hi0) {
            if (used_h[hi0]) continue;
            used_h[hi0] = 1;
            std::vector<int> pending = {hi0};
            std::unordered_map<int, int> pos_at_vert;
            pos_at_vert[hedges[hi0].u_v] = 0;
            int cur_hi = hi0;

            while (true) {
                int end_v = hedges[cur_hi].end_v;
                int in_dx = hedges[cur_hi].in_dx, in_dy = hedges[cur_hi].in_dy;
                auto it_pos = pos_at_vert.find(end_v);
                if (it_pos != pos_at_vert.end()) {
                    int cut = it_pos->second;
                    std::vector<lbvec::PSeg> segs_c;
                    for (int k = cut; k < int(pending.size()); ++k) {
                        const auto& hs = hedges[pending[k]].segs;
                        segs_c.insert(segs_c.end(), hs.begin(), hs.end());
                    }
                    if (!segs_c.empty()) cycles_segs.push_back(std::move(segs_c));
                    pending.resize(cut);
                    pos_at_vert.clear();
                    for (int k = 0; k < int(pending.size()); ++k) pos_at_vert[hedges[pending[k]].u_v] = k;
                    if (pending.empty()) break;
                    cur_hi = pending.back();
                    continue;
                }

                int nxt_hi = -1;
                auto it_out = out_at.find(end_v);
                if (it_out != out_at.end()) {
                    double best_ang = -1e18;
                    int c_cnt = 0, single_ci = -1;
                    for (int ci : it_out->second) {
                        if (!used_h[ci]) { c_cnt++; single_ci = ci; }
                    }
                    if (c_cnt == 1) {
                        nxt_hi = single_ci;
                    } else if (c_cnt > 1) {
                        for (int ci : it_out->second) {
                            if (used_h[ci]) continue;
                            int odx = hedges[ci].out_dx, ody = hedges[ci].out_dy;
                            double cross = double(in_dx * ody - in_dy * odx);
                            double dot_v = double(in_dx * odx + in_dy * ody);
                            double ang = std::atan2(cross, dot_v);
                            if (ang > best_ang) { best_ang = ang; nxt_hi = ci; }
                        }
                    }
                }
                if (nxt_hi < 0) break;
                used_h[nxt_hi] = 1;
                pos_at_vert[end_v] = int(pending.size());
                pending.push_back(nxt_hi);
                cur_hi = nxt_hi;
            }
        }
        if (cycles_segs.empty()) continue;

        struct CycItem {
            CompiledRingRec ring;
            std::vector<lbvec::Vec2> samp;
            double area = 0.0;
        };
        std::vector<CycItem> outers, holes;
        for (auto& sc : cycles_segs) {
            auto samp = lbvec::sample_bezier_segs(sc, 0.45, true);
            std::vector<lbvec::Vec2> ring_open = samp;
            if (ring_open.size() > 2 &&
                std::abs(ring_open.front().x - ring_open.back().x) <= 1e-5 &&
                std::abs(ring_open.front().y - ring_open.back().y) <= 1e-5) {
                ring_open.pop_back();
            }
            double sa = lbvec::signed_area_pts(ring_open);
            if (sa >= min_cycle_area) {
                outers.push_back({{sc.front().c[0], std::move(sc)}, std::move(samp), sa});
            } else if (sa <= -min_cycle_area) {
                holes.push_back({{sc.front().c[0], std::move(sc)}, std::move(samp), -sa});
            }
        }
        if (outers.empty()) continue;

        std::stable_sort(outers.begin(), outers.end(), [](const CycItem& a, const CycItem& b) {
            return a.area < b.area;
        });

        int no = int(outers.size());
        std::vector<std::vector<int>> holes_for_outer(no);
        for (int hi = 0; hi < int(holes.size()); ++hi) {
            const auto& hp = holes[hi].samp;
            int m_len = int(hp.size());
            lbvec::Vec2 p0 = hp[0], p1 = hp[m_len / 3], p2 = hp[(2 * m_len) / 3];
            int assigned_oi = -1;
            for (int oi = 0; oi < no; ++oi) {
                if (outers[oi].area <= holes[hi].area) continue;
                int votes = int(lbvec::point_in_ring_f64(p0, outers[oi].samp)) +
                            int(lbvec::point_in_ring_f64(p1, outers[oi].samp)) +
                            int(lbvec::point_in_ring_f64(p2, outers[oi].samp));
                if (votes >= 2) { assigned_oi = oi; break; }
            }
            if (assigned_oi < 0) assigned_oi = no - 1;
            holes_for_outer[assigned_oi].push_back(hi);
        }

        for (int oi = 0; oi < no; ++oi) {
            double h_sum = 0.0;
            CompiledShapeRec sh;
            sh.face_id = f_id;
            sh.outer = std::move(outers[oi].ring);
            for (int hi : holes_for_outer[oi]) {
                h_sum += holes[hi].area;
                sh.holes.push_back(std::move(holes[hi].ring));
            }
            sh.area = std::max(0.1, outers[oi].area - h_sum);
            all_shapes.push_back(std::move(sh));
        }
    }

    std::stable_sort(all_shapes.begin(), all_shapes.end(), [](const CompiledShapeRec& a, const CompiledShapeRec& b) {
        return a.area > b.area;
    });

    out->pack(all_shapes, n_vec_snapped);
    return out;
}

EXPORT_API void get_planar_result_counts(
    const CppPlanarShapesResult* r,
    int* n_shapes, int* n_rings, int* n_segs, int* n_snapped
) {
    *n_shapes = r->n_shapes;
    *n_rings = int(r->ring_start_xy.size() / 2);
    *n_segs = int(r->seg_kind.size());
    *n_snapped = r->n_snapped;
}

EXPORT_API void copy_planar_result_buffers(
    const CppPlanarShapesResult* r,
    int32_t* shape_face_id,
    double* shape_area,
    int32_t* shape_ring_off,
    int32_t* ring_seg_off,
    double* ring_start_xy,
    int32_t* seg_kind,
    double* seg_ctrl
) {
    if (!r->shape_face_id.empty()) std::memcpy(shape_face_id, r->shape_face_id.data(), r->shape_face_id.size() * sizeof(int32_t));
    if (!r->shape_area.empty()) std::memcpy(shape_area, r->shape_area.data(), r->shape_area.size() * sizeof(double));
    if (!r->shape_ring_off.empty()) std::memcpy(shape_ring_off, r->shape_ring_off.data(), r->shape_ring_off.size() * sizeof(int32_t));
    if (!r->ring_seg_off.empty()) std::memcpy(ring_seg_off, r->ring_seg_off.data(), r->ring_seg_off.size() * sizeof(int32_t));
    if (!r->ring_start_xy.empty()) std::memcpy(ring_start_xy, r->ring_start_xy.data(), r->ring_start_xy.size() * sizeof(double));
    if (!r->seg_kind.empty()) std::memcpy(seg_kind, r->seg_kind.data(), r->seg_kind.size() * sizeof(int32_t));
    if (!r->seg_ctrl.empty()) std::memcpy(seg_ctrl, r->seg_ctrl.data(), r->seg_ctrl.size() * sizeof(double));
}

EXPORT_API void free_planar_result(CppPlanarShapesResult* r) {
    delete r;
}

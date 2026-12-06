"""Stage 3: Global junction routing (X/T/Y), MILP X-coalescence, branch snapping, and cubic Bézier assembly."""
from __future__ import annotations

from functools import lru_cache
import math

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.optimize import Bounds, LinearConstraint, milp
from scipy.sparse import csr_matrix
from shapely.geometry import LineString, Point

from .bezier import chord_lengths, detect_c0_corners, fit_piecewise_bezier, unit
from .ridge_trace import TraceFragment, TraceJunction
from .svg_io import VectorStroke


def _cov_supports_polyline(cov: np.ndarray, pts: np.ndarray, min_cov: float = 0.32) -> bool:
    if len(pts) < 2:
        return True
    s = chord_lengths(pts)
    n = max(3, int(math.ceil(float(s[-1]) / 0.5)) + 1)
    u = np.linspace(0.0, float(s[-1]), n)
    xs = np.interp(u, s, pts[:, 0]) - 0.5
    ys = np.interp(u, s, pts[:, 1]) - 0.5
    vals = map_coordinates(cov, [ys, xs], order=1, mode="nearest")
    return bool(np.min(vals) >= min_cov)


def route_junction_ports(
    node: TraceJunction,
    fragments: list[TraceFragment],
    min_score: float = 0.62,
    ambiguity: float = 0.06,
) -> list[tuple[tuple[int, int], tuple[int, int], float]]:
    """Pair open ports entering `node` by tangent opposition, width continuity, and color match."""
    ports = [p for p in node.ports if not fragments[p[0]].closed]
    if len(ports) < 2 or len(ports) > 16:
        return []

    weights: dict[tuple[int, int], float] = {}
    for i in range(len(ports)):
        fa_id, sa = ports[i]
        fa = fragments[fa_id]
        ta = fa.outward_tangent(sa)  # points INTO junction
        wa = fa.end_width(sa)
        for j in range(i + 1, len(ports)):
            fb_id, sb = ports[j]
            if fa_id == fb_id:
                # Allow self-loop closure only if fragment is long enough to be a real loop (>= 6 * width)
                if fa.arc_len < 6.0 * max(wa, 2.0):
                    continue
            fb = fragments[fb_id]
            tb = fb.outward_tangent(sb)  # points INTO junction; collinear pass-through has ta @ tb ~ -1!
            opp = -float(ta @ tb)
            wb = fb.end_width(sb)
            w_ratio = min(wa, wb) / max(wa, wb, 0.2)
            c_diff = float(np.linalg.norm(fa.color_rgb.astype(float) - fb.color_rgb.astype(float))) / 255.0
            if opp < 0.50 or w_ratio < 0.35 or c_diff > 0.22:
                continue
            score = 0.78 * opp + 0.22 * w_ratio - 0.8 * c_diff
            if score >= min_score:
                weights[(i, j)] = score

    if not weights:
        return []

    @lru_cache(maxsize=None)
    def _solve(mask: int) -> list[tuple[float, tuple[tuple[int, int], ...]]]:
        if not mask:
            return [(0.0, ())]
        bit = mask & -mask
        i = bit.bit_length() - 1
        rest = mask ^ bit
        options = list(_solve(rest))
        for j in range(i + 1, len(ports)):
            if (rest & (1 << j)) and (i, j) in weights:
                gain = weights[(i, j)] - min_score + 0.12
                for sc, pairs in _solve(rest ^ (1 << j)):
                    options.append((sc + gain, ((i, j), *pairs)))
        options.sort(key=lambda r: (-r[0], r[1]))
        return options[:2]

    ranked = _solve((1 << len(ports)) - 1)
    chosen = set(ranked[0][1])
    if len(ranked) > 1 and (ranked[0][0] - ranked[1][0]) < ambiguity:
        chosen.intersection_update(ranked[1][1])
    return [(ports[i], ports[j], weights[(i, j)]) for i, j in sorted(chosen)]


def _coalesce_x_junctions(
    fragments: list[TraceFragment],
    junctions: list[TraceJunction],
    cov: np.ndarray,
    span_widths: float = 2.85,
) -> tuple[list[TraceJunction], set[int]]:
    """Coalesce adjacent degree-3 skeleton Y-nodes across short internal bridges into true 4-way X-crossings."""
    j_by_id = {j.jid: j for j in junctions}
    candidates = []

    for fid, frag in enumerate(fragments):
        if frag.closed:
            continue
        ja_id, jb_id = frag.end_junc
        if ja_id < 0 or jb_id < 0 or ja_id == jb_id:
            continue
        ja, jb = j_by_id[ja_id], j_by_id[jb_id]
        if len(ja.ports) != 3 or len(jb.ports) != 3:
            continue
        ext_ports = [p for p in (*ja.ports, *jb.ports) if p[0] != fid]
        if len({p[0] for p in ext_ports}) < 3:
            continue
        w_med = float(np.median([fragments[p[0]].end_width(p[1]) for p in ext_ports]))
        span_dist = max(frag.arc_len, float(np.hypot(*(ja.xy - jb.xy))))
        if span_dist > span_widths * max(w_med, 2.0) + 2.0:
            continue

        merged = TraceJunction(
            jid=ja_id,
            xy=0.5 * (ja.xy + jb.xy),
            radius=max(ja.radius, jb.radius),
            ports=ext_ports,
        )
        routes = route_junction_ports(merged, fragments, min_score=0.68)
        if len(routes) != 2:
            continue

        # Verify the two paired lines actually cross inside ink near the merged center
        # Use interior points (~1.5 * width inside each arm) because raw tips `pts[0/-1]` coincide at `ja.xy` / `jb.xy`!
        lines = []
        ok_cov = True
        for (f1, s1), (f2, s2), _ in routes:
            seq1 = fragments[f1].pts if s1 == 0 else fragments[f1].pts[::-1]
            seq2 = fragments[f2].pts if s2 == 0 else fragments[f2].pts[::-1]
            c1_len = chord_lengths(seq1)
            c2_len = chord_lengths(seq2)
            i1 = min(len(seq1) - 1, max(1, int(np.searchsorted(c1_len, min(0.45 * c1_len[-1], 1.5 * w_med + 1.5)))))
            i2 = min(len(seq2) - 1, max(1, int(np.searchsorted(c2_len, min(0.45 * c2_len[-1], 1.5 * w_med + 1.5)))))
            p1, p2 = seq1[i1], seq2[i2]
            bridge_pts = np.array([p1, merged.xy, p2], dtype=float)
            if not _cov_supports_polyline(cov, bridge_pts, min_cov=0.28):
                ok_cov = False
                break
            lines.append(LineString([p1, p2]))
        if not ok_cov:
            continue
        inter = lines[0].intersection(lines[1])
        if inter.is_empty or inter.geom_type != "Point":
            continue
        if max(inter.distance(Point(ja.xy)), inter.distance(Point(jb.xy))) > 1.35 * max(w_med, 2.0):
            continue
        # Update merged.xy to exact geometric intersection of the two crossing arms!
        merged.xy = np.array([inter.x, inter.y], dtype=float)
        pref = sum(sc for _, _, sc in routes) - 0.15 * (span_dist / max(w_med, 1.0))
        candidates.append((ja_id, jb_id, merged, fid, pref))

    if len(candidates) > 1:
        # Joint MILP non-overlapping selection so dense crossing grids never double-consume a node
        node_keys = sorted({k for a, b, *_ in candidates for k in (a, b)})
        n_map = {k: idx for idx, k in enumerate(node_keys)}
        rows = [n_map[k] for a, b, *_ in candidates for k in (a, b)]
        cols = np.repeat(np.arange(len(candidates)), 2)
        inc = csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(len(node_keys), len(candidates)))
        scores = -np.array([1.0 + 0.08 * c[4] for c in candidates], dtype=float)
        res = milp(
            scores,
            integrality=np.ones(len(candidates)),
            bounds=Bounds(0, 1),
            constraints=LinearConstraint(inc, 0, 1),
            options={"time_limit": 2.0},
        )
        if res.success:
            candidates = [c for c, x in zip(candidates, res.x) if x > 0.5]

    consumed_j: set[int] = set()
    internal_fids: set[int] = set()
    merged_list: list[TraceJunction] = []
    for ja_id, jb_id, merged, fid, _ in sorted(candidates, key=lambda r: -r[4]):
        if ja_id in consumed_j or jb_id in consumed_j:
            continue
        consumed_j.update((ja_id, jb_id))
        internal_fids.add(fid)
        merged_list.append(merged)

    # Update fragment `end_junc` references for any jb_id absorbed into ja_id
    remap = {}
    for ja_id, jb_id, merged, _, _ in candidates:
        if merged in merged_list:
            remap[jb_id] = merged.jid
    for f in fragments:
        for s in (0, 1):
            if f.end_junc[s] in remap:
                f.end_junc[s] = remap[f.end_junc[s]]

    final_junctions = [j for j in junctions if j.jid not in consumed_j] + merged_list
    return final_junctions, internal_fids


def _hermite_junction_bridge(
    fa: TraceFragment,
    sa: int,
    fb: TraceFragment,
    sb: int,
    junc_xy: np.ndarray,
    cov: np.ndarray,
) -> tuple[int, int, np.ndarray, float]:
    """Build a smooth, deflection-free cubic Hermite bridge trimming junction-warped skeleton tips."""
    seq_a = fa.pts if sa == 0 else fa.pts[::-1]
    seq_b = fb.pts if sb == 0 else fb.pts[::-1]
    wa = fa.end_width(sa)
    wb = fb.end_width(sb)
    w_bridge = 0.5 * (wa + wb)

    sa_cum = chord_lengths(seq_a)
    sb_cum = chord_lengths(seq_b)
    # Trim 2.05 * w_bridge + 2.0 back from junction border so bridge anchors sit inside recentered interior!
    trim_a = min(2.05 * w_bridge + 2.0, 0.35 * float(sa_cum[-1]))
    trim_b = min(2.05 * w_bridge + 2.0, 0.35 * float(sb_cum[-1]))
    idx_a = min(len(seq_a) - 2, int(np.searchsorted(sa_cum, trim_a))) if len(seq_a) > 2 else 0
    idx_b = min(len(seq_b) - 2, int(np.searchsorted(sb_cum, trim_b))) if len(seq_b) > 2 else 0

    pa = seq_a[idx_a]
    pb = seq_b[idx_b]
    # Forward tangent from pa toward pb sampled cleanly outside the junction zone
    look_a = min(len(seq_a) - 1, max(idx_a + 1, int(np.searchsorted(sa_cum, trim_a + max(2.5, 1.8 * wa)))))
    look_b = min(len(seq_b) - 1, max(idx_b + 1, int(np.searchsorted(sb_cum, trim_b + max(2.5, 1.8 * wb)))))
    ta_fwd = unit(pa - seq_a[look_a])
    tb_fwd = unit(seq_b[look_b] - pb)

    span = float(np.hypot(*(pb - pa)))
    if span < 0.25:
        return idx_a, idx_b, np.array([pa, pb], dtype=float), 0.5 * w_bridge

    n_b = max(4, int(math.ceil(span / 0.75)) + 1)
    t = np.linspace(0.0, 1.0, n_b)[:, None]
    c1 = pa + (span / 3.0) * ta_fwd
    c2 = pb - (span / 3.0) * tb_fwd
    hermite = ((1 - t) ** 3) * pa + 3 * ((1 - t) ** 2) * t * c1 + 3 * (1 - t) * (t ** 2) * c2 + (t ** 3) * pb
    if _cov_supports_polyline(cov, hermite, min_cov=0.28):
        return idx_a, idx_b, hermite, 0.5 * w_bridge

    # Fallback: direct or via junction center
    direct = np.array([pa, junc_xy, pb], dtype=float)
    return 0, 0, np.array([seq_a[0], junc_xy, seq_b[0]], dtype=float), 0.5 * w_bridge


def assemble_vector_strokes(
    fragments: list[TraceFragment],
    junctions: list[TraceJunction],
    cov: np.ndarray,
    bezier_tol: float = 0.24,
) -> list[VectorStroke]:
    """Assemble globally routed `TraceFragment`s into compact single-M cubic Bézier `VectorStroke`s."""
    if not fragments:
        return []

    nodes, internal_fids = _coalesce_x_junctions(fragments, junctions, cov)
    node_map = {n.jid: n for n in nodes}

    # Build bidirectional port links across all junctions
    links: dict[tuple[int, int], tuple[tuple[int, int], int, int, np.ndarray, float]] = {}
    unmatched_stubs: dict[tuple[int, int], np.ndarray] = {}
    through_frags_at_node: dict[int, list[int]] = {}

    for node in nodes:
        pairs = route_junction_ports(node, fragments)
        for a, b, _ in pairs:
            trim_a, trim_b, bridge, hw_b = _hermite_junction_bridge(
                fragments[a[0]], a[1], fragments[b[0]], b[1], node.xy, cov
            )
            links[a] = (b, trim_a, trim_b, bridge, hw_b)
            links[b] = (a, trim_b, trim_a, bridge[::-1].copy(), hw_b)
            through_frags_at_node.setdefault(node.jid, []).extend([a[0], b[0]])
        for port in node.ports:
            if port not in links:
                unmatched_stubs[port] = node.xy.copy()

    visited: set[int] = set(internal_fids)
    assembled_raw: list[dict] = []
    frag_to_stroke_idx: dict[int, int] = {}

    # Walk open terminal chains first (`port not in links`), then remaining closed cycles!
    port_order = sorted(
        ((fid, side) for fid in range(len(fragments)) for side in (0, 1)),
        key=lambda p: (fragments[p[0]].closed, p in links, p),
    )

    for start_fid, start_side in port_order:
        if start_fid in visited:
            continue
        frag0 = fragments[start_fid]
        if frag0.closed:
            visited.add(start_fid)
            s_idx = len(assembled_raw)
            frag_to_stroke_idx[start_fid] = s_idx
            assembled_raw.append({
                "pts": frag0.pts,
                "wl": frag0.w_left,
                "wr": frag0.w_right,
                "rgb": frag0.color_rgb,
                "closed": True,
                "cap": frag0.cap_style,
                "start_stub_junc": -1,
                "end_stub_junc": -1,
            })
            continue

        start_port = (start_fid, start_side)
        pts_blocks: list[np.ndarray] = []
        wl_blocks: list[np.ndarray] = []
        wr_blocks: list[np.ndarray] = []
        rgb_list: list[np.ndarray] = []
        caps: list[str] = []
        member_fids: list[int] = []

        if start_port in unmatched_stubs:
            jxy = unmatched_stubs[start_port]
            hw0 = 0.5 * frag0.end_width(start_side)
            pts_blocks.append(jxy[None, :])
            wl_blocks.append(np.array([hw0]))
            wr_blocks.append(np.array([hw0]))

        curr_fid, enter_side = start_fid, start_side
        in_trim = links[start_port][1] if start_port in links else 0
        is_cycle = False

        while curr_fid not in visited:
            visited.add(curr_fid)
            member_fids.append(curr_fid)
            f_cur = fragments[curr_fid]
            rgb_list.append(f_cur.color_rgb)
            caps.append(f_cur.cap_style)

            p_seq = f_cur.pts if enter_side == 0 else f_cur.pts[::-1]
            wl_seq = f_cur.w_left if enter_side == 0 else f_cur.w_right[::-1]
            wr_seq = f_cur.w_right if enter_side == 0 else f_cur.w_left[::-1]

            exit_port = (curr_fid, 1 - enter_side)
            out_trim = links[exit_port][1] if exit_port in links else 0
            hi = max(in_trim + 1, len(p_seq) - out_trim)

            pts_blocks.append(p_seq[in_trim:hi])
            wl_blocks.append(wl_seq[in_trim:hi])
            wr_blocks.append(wr_seq[in_trim:hi])

            if exit_port not in links:
                if exit_port in unmatched_stubs:
                    jxy = unmatched_stubs[exit_port]
                    hwe = 0.5 * f_cur.end_width(1 - enter_side)
                    pts_blocks.append(jxy[None, :])
                    wl_blocks.append(np.array([hwe]))
                    wr_blocks.append(np.array([hwe]))
                break

            nxt_port, _, nxt_in_trim, bridge_pts, hw_b = links[exit_port]
            pts_blocks.append(bridge_pts[1:-1] if len(bridge_pts) > 2 else bridge_pts)
            n_bp = len(pts_blocks[-1])
            wl_blocks.append(np.full(n_bp, hw_b, dtype=float))
            wr_blocks.append(np.full(n_bp, hw_b, dtype=float))

            if nxt_port == start_port:
                is_cycle = True
                break
            curr_fid, enter_side = nxt_port
            in_trim = nxt_in_trim

        pts_all = np.vstack(pts_blocks)
        wl_all = np.concatenate(wl_blocks)
        wr_all = np.concatenate(wr_blocks)
        if is_cycle and not np.allclose(pts_all[0], pts_all[-1], atol=1e-4):
            pts_all = np.vstack([pts_all, pts_all[0]])
            wl_all = np.r_[wl_all, wl_all[0]]
            wr_all = np.r_[wr_all, wr_all[0]]

        keep = np.r_[True, np.hypot(np.diff(pts_all[:, 0]), np.diff(pts_all[:, 1])) > 1e-4]
        if is_cycle:
            keep[-1] = True
        pts_all, wl_all, wr_all = pts_all[keep], wl_all[keep], wr_all[keep]

        s_idx = len(assembled_raw)
        for m_fid in member_fids:
            frag_to_stroke_idx[m_fid] = s_idx

        start_j = fragments[start_port[0]].end_junc[start_port[1]] if (not is_cycle and start_port in unmatched_stubs) else -1
        end_j = fragments[exit_port[0]].end_junc[exit_port[1]] if (not is_cycle and exit_port in unmatched_stubs) else -1
        col_med = np.rint(np.median(np.stack(rgb_list, axis=0), axis=0)).astype(np.uint8)
        cap_fin = "butt" if caps.count("butt") > caps.count("round") else "round"

        assembled_raw.append({
            "pts": pts_all,
            "wl": wl_all,
            "wr": wr_all,
            "rgb": col_med,
            "closed": is_cycle,
            "cap": cap_fin,
            "start_stub_junc": start_j,
            "end_stub_junc": end_j,
        })

    # Pre-fit closed trunks first so circular/elliptical trunks give exact geometric snap targets for Theta/T chords!
    closed_bps: dict[int, object] = {}
    trunk_lines: list[LineString | None] = []
    for idx, r in enumerate(assembled_raw):
        if len(r["pts"]) < 2:
            trunk_lines.append(None)
            continue
        if r["closed"]:
            w_m = float(np.median(r["wl"] + r["wr"]))
            c_idx = detect_c0_corners(r["pts"], closed=True, min_turn_deg=26.0, arm_px=max(3.5, 1.8 * w_m))
            bp_c = fit_piecewise_bezier(r["pts"], closed=True, tol=bezier_tol, corner_indices=c_idx)
            closed_bps[idx] = (bp_c, c_idx)
            trunk_lines.append(LineString(bp_c.sample(step=1.0)))
        else:
            trunk_lines.append(LineString(r["pts"]))

    # Snap T/Y/Theta branch stubs from their recentered interior straight onto the trunk centerline!
    for idx, row in enumerate(assembled_raw):
        if row["closed"] or len(row["pts"]) < 3:
            continue
        for is_start, jid in ((True, row["start_stub_junc"]), (False, row["end_stub_junc"])):
            if jid < 0:
                continue
            trunk_fids = through_frags_at_node.get(jid, [])
            trunk_sids = {frag_to_stroke_idx[f] for f in trunk_fids if f in frag_to_stroke_idx and frag_to_stroke_idx[f] != idx}
            if not trunk_sids:
                continue
            seq = row["pts"] if is_start else row["pts"][::-1]
            s_c = chord_lengths(seq)
            w_loc = float(np.median(row["wl"] + row["wr"]))
            w_trunk = max(
                [float(np.median(assembled_raw[ts]["wl"] + assembled_raw[ts]["wr"])) for ts in trunk_sids] + [w_loc]
            )
            w_ref = max(w_loc, w_trunk)
            if s_c[-1] < 1.6 * w_loc:
                continue
            d_near = min(0.38 * float(s_c[-1]), 1.95 * w_loc + 2.0)
            d_far = min(0.68 * float(s_c[-1]), max(d_near + 1.5, 3.40 * w_loc + 3.0))
            i_near = min(len(seq) - 2, max(1, int(np.searchsorted(s_c, d_near))))
            i_far = min(len(seq) - 1, max(i_near + 1, int(np.searchsorted(s_c, d_far))))
            ray_dir = unit(seq[i_near] - seq[i_far])
            ray = LineString([seq[i_near] - ray_dir * (1.0 * w_ref), seq[i_near] + ray_dir * (4.0 * w_ref)])
            best_hit = None
            best_dist = 1e9
            for t_sid in trunk_sids:
                t_line = trunk_lines[t_sid]
                if t_line is None:
                    continue
                inter = ray.intersection(t_line)
                if inter.is_empty:
                    continue
                pts_cand = [inter] if inter.geom_type == "Point" else [g for g in inter.geoms if g.geom_type == "Point"]
                for cand_pt in pts_cand:
                    d_h = Point(seq[0]).distance(cand_pt)
                    if d_h < best_dist and d_h <= 2.4 * w_ref:
                        best_dist = d_h
                        best_hit = np.array([cand_pt.x, cand_pt.y], dtype=float)
            if best_hit is not None:
                new_seq = np.vstack([best_hit, seq[i_near:]])
                wl_seq = row["wl"] if is_start else row["wl"][::-1]
                wr_seq = row["wr"] if is_start else row["wr"][::-1]
                new_wl = np.r_[wl_seq[i_near], wl_seq[i_near:]]
                new_wr = np.r_[wr_seq[i_near], wr_seq[i_near:]]
                row["pts"] = new_seq if is_start else new_seq[::-1]
                row["wl"] = new_wl if is_start else new_wl[::-1]
                row["wr"] = new_wr if is_start else new_wr[::-1]

    # Final cubic Bézier fitting (`M ... C/L ... [Z]`) for every assembled stroke!
    strokes: list[VectorStroke] = []
    for k, row in enumerate(assembled_raw, 1):
        pts = row["pts"]
        if len(pts) < 2:
            continue
        w_sum = row["wl"] + row["wr"]
        w_med = float(np.median(w_sum))
        if (k - 1) in closed_bps:
            bp, corners = closed_bps[k - 1]
        else:
            arm = max(3.5, 1.8 * w_med)
            corners = detect_c0_corners(pts, closed=row["closed"], min_turn_deg=26.0, arm_px=arm)
            bp = fit_piecewise_bezier(pts, closed=row["closed"], tol=bezier_tol, corner_indices=corners)
        w_p90, w_p10 = float(np.percentile(w_sum, 90)), float(np.percentile(w_sum, 10))
        is_var = (w_p90 - w_p10) >= max(0.8, 0.18 * w_med)
        hex_col = "#%02x%02x%02x" % (int(row["rgb"][0]), int(row["rgb"][1]), int(row["rgb"][2]))
        strokes.append(VectorStroke(
            stroke_id=f"stroke-{k}",
            centerline=bp,
            color_hex=hex_col,
            mean_width=w_med,
            pts_dense=pts,
            w_left=row["wl"],
            w_right=row["wr"],
            closed=row["closed"],
            cap_style=row["cap"],
            corner_indices=corners,
            is_variable_width=is_var,
        ))
    return strokes

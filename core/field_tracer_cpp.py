"""Python `ctypes` bindings & atomic multi-process auto-builder for `core/_field_tracer_cpp.dll`.

Compiles and links both:
  - Pipeline A (`core/field_tracer_cpp.cpp`): 21-channel curvature-guided field tracer;
  - Pipeline B (`core/planar_halfedge_cpp.cpp`): 25-channel closed-ring & shared half-edge Bézier compiler.

Protected by a Windows `msvcrt.locking(fd, msvcrt.LK_LOCK, 1)` file lock + PID-scoped `.tmp.dll`
atomic `os.replace` so concurrent worker processes never race on `_field_tracer_cpp.dll`.
"""
from __future__ import annotations

import ctypes
import math
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

import numpy as np

from .bezier import BezierPath, BezierSegment
from .translation_canvas import CanvasPin, CompiledBezierCurve, FourierCanvasCurve, TranslationCanvas
from .v4_schema import DecodedV4Field

if os.name == "nt":
    import msvcrt

_KIND_TO_ID = {"junction": 0, "cnn_corner": 1, "g1_transition": 2, "border": 3, "t_snap": 4}
_ID_TO_KIND = {v: k for k, v in _KIND_TO_ID.items()}

_DLL_HANDLE: ctypes.CDLL | None = None
_DLL_TRIED = False
_THREAD_LOCK = threading.Lock()


def _cpp_disabled_by_env() -> bool:
    return os.environ.get("LBVEC_USE_CPP", "1").strip().lower() in ("0", "false", "no", "off")


def _try_ensure_dll() -> ctypes.CDLL | None:
    """Return loaded C++ DLL or None cleanly when LBVEC_USE_CPP=0 or ziglang/DLL is unavailable."""
    global _DLL_TRIED
    if _cpp_disabled_by_env():
        return None
    if _DLL_HANDLE is not None:
        return _DLL_HANDLE
    if _DLL_TRIED:
        return None
    try:
        return _ensure_dll()
    except Exception:
        _DLL_TRIED = True
        return None


def is_cpp_available() -> bool:
    return _try_ensure_dll() is not None


def _acquire_file_lock_win(fd: int, timeout_s: float = 120.0) -> None:
    if os.name != "nt":
        return
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
            return
        except OSError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.10)


def _release_file_lock_win(fd: int) -> None:
    if os.name != "nt":
        return
    os.lseek(fd, 0, os.SEEK_SET)
    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)


def _needs_dll_rebuild(dll_path: Path, src_files: list[Path]) -> bool:
    if not dll_path.is_file():
        return True
    try:
        dll_mtime = dll_path.stat().st_mtime
        max_src_mtime = max(p.stat().st_mtime for p in src_files if p.is_file())
        return max_src_mtime > dll_mtime + 0.5
    except OSError:
        return True


def _ensure_dll() -> ctypes.CDLL:
    global _DLL_HANDLE
    if _DLL_HANDLE is not None:
        return _DLL_HANDLE

    with _THREAD_LOCK:
        if _DLL_HANDLE is not None:
            return _DLL_HANDLE

        here = Path(__file__).resolve().parent
        cpp_tracer = here / "field_tracer_cpp.cpp"
        cpp_planar = here / "planar_halfedge_cpp.cpp"
        cpp_fast = here / "fast_ops_cpp.cpp"
        hdr_common = here / "field_tracer_common.hpp"
        hdr_bspline = here / "planar_bspline_fit.hpp"
        hdr_curve = here / "planar_curve_core.hpp"
        src_all = [cpp_tracer, cpp_planar, cpp_fast, hdr_common, hdr_bspline, hdr_curve]
        import hashlib
        sig = "|".join(f"{p.name}:{p.stat().st_mtime_ns}:{p.stat().st_size}" for p in src_all if p.is_file())
        src_hash = hashlib.sha1(sig.encode("utf-8")).hexdigest()[:10]
        dll_path = here / "_field_tracer_cpp.dll"
        hash_dll = here / f"_field_tracer_cpp.{src_hash}.dll"
        lock_path = here / "_field_tracer_cpp.dll.lock"
        load_path = dll_path

        if _needs_dll_rebuild(dll_path, src_all):
            if hash_dll.is_file() and not _needs_dll_rebuild(hash_dll, src_all):
                load_path = hash_dll
            else:
                fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR)
                try:
                    _acquire_file_lock_win(fd)
                    if hash_dll.is_file() and not _needs_dll_rebuild(hash_dll, src_all):
                        load_path = hash_dll
                    elif _needs_dll_rebuild(dll_path, src_all):
                        tmp_dll = here / f"_field_tracer_cpp.{os.getpid()}.{threading.get_ident()}.tmp.dll"
                        try:
                            cmd = [
                                sys.executable, "-m", "ziglang", "c++",
                                "-target", "x86_64-windows-gnu", "-mcpu=x86_64",
                                "-shared", "-O3", "-std=c++17",
                                str(cpp_tracer), str(cpp_planar), str(cpp_fast),
                                "-o", str(tmp_dll),
                            ]
                            subprocess.run(cmd, check=True)
                            try:
                                os.replace(tmp_dll, dll_path)
                                load_path = dll_path
                            except PermissionError:
                                os.replace(tmp_dll, hash_dll)
                                load_path = hash_dll
                        finally:
                            tmp_dll.unlink(missing_ok=True)
                finally:
                    try:
                        _release_file_lock_win(fd)
                    finally:
                        os.close(fd)

        lib = ctypes.CDLL(str(load_path))
        f32_p = ctypes.POINTER(ctypes.c_float)
        f64_p = ctypes.POINTER(ctypes.c_double)
        i32_p = ctypes.POINTER(ctypes.c_int32)
        u8_p = ctypes.POINTER(ctypes.c_uint8)
        c_int_p = ctypes.POINTER(ctypes.c_int)

        # Pipeline A exports
        lib.trace_and_compile_v4.argtypes = [
            ctypes.c_int, ctypes.c_int,
            f32_p, f32_p, f32_p, f32_p, f32_p, f32_p, f32_p, f32_p, f32_p,
            f32_p, i32_p, f64_p,
            ctypes.c_int, ctypes.c_int, ctypes.c_double,
        ]
        lib.trace_and_compile_v4.restype = ctypes.c_void_p

        lib.get_trace_counts.argtypes = [ctypes.c_void_p, c_int_p, c_int_p, c_int_p, c_int_p, c_int_p]
        lib.get_trace_counts.restype = None

        lib.copy_trace_buffers.argtypes = [
            ctypes.c_void_p,
            f64_p, i32_p, f64_p,
            i32_p, i32_p, f64_p,
            f64_p, i32_p, f64_p,
        ]
        lib.copy_trace_buffers.restype = None

        lib.free_trace_result.argtypes = [ctypes.c_void_p]
        lib.free_trace_result.restype = None

        # Pipeline B (25-channel planar half-edge & closed-ring) exports
        v4_args = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            f32_p, f32_p, f32_p,
            f32_p, f32_p, f32_p, f32_p,
            f32_p, f32_p, f32_p, f32_p,
            f32_p, f32_p,
        ]
        lib.compile_component_rings_v4.argtypes = [
            ctypes.c_int, i32_p, f64_p, f64_p, u8_p,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_int,
            f32_p,
            *v4_args,
        ]
        lib.compile_component_rings_v4.restype = ctypes.c_void_p

        lib.compile_planar_halfedges_v4.argtypes = [
            ctypes.c_int, ctypes.c_int, i32_p,
            ctypes.c_int, f64_p, ctypes.c_double,
            ctypes.c_int, ctypes.c_int, ctypes.c_double,
            f32_p, f32_p,
            *v4_args,
        ]
        lib.compile_planar_halfedges_v4.restype = ctypes.c_void_p

        lib.get_planar_result_counts.argtypes = [ctypes.c_void_p, c_int_p, c_int_p, c_int_p, c_int_p]
        lib.get_planar_result_counts.restype = None

        lib.copy_planar_result_buffers.argtypes = [
            ctypes.c_void_p,
            i32_p, f64_p, i32_p, i32_p, f64_p, i32_p, f64_p,
        ]
        lib.copy_planar_result_buffers.restype = None

        lib.free_planar_result.argtypes = [ctypes.c_void_p]
        lib.free_planar_result.restype = None

        lib.consolidate_lab_palette_cpp.argtypes = [
            f32_p, ctypes.c_int, ctypes.c_float, ctypes.c_float, i32_p, f32_p,
        ]
        lib.consolidate_lab_palette_cpp.restype = ctypes.c_int

        lib.sample_cubic_batch_cpp.argtypes = [
            f64_p, f64_p, f64_p, f64_p, ctypes.c_int, ctypes.c_int, f64_p,
        ]
        lib.sample_cubic_batch_cpp.restype = None

        lib.extend_bevel_seams_component_cpp.argtypes = [
            i32_p, ctypes.c_int,
            u8_p, ctypes.c_int, ctypes.c_int,
            f32_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            u8_p, f32_p,
            u8_p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            i32_p, i32_p, ctypes.c_int,
            ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            u8_p, u8_p, f32_p, f32_p,
            i32_p,
        ]
        lib.extend_bevel_seams_component_cpp.restype = ctypes.c_int

        lib.sample_mixed_path_cpp.argtypes = [
            u8_p, f64_p, ctypes.c_int, ctypes.c_double, f64_p, ctypes.c_int,
        ]
        lib.sample_mixed_path_cpp.restype = ctypes.c_int

        lib.simplify_bezier_batch_cpp.argtypes = [
            u8_p, f64_p, ctypes.c_int, ctypes.c_int, ctypes.c_double, ctypes.c_double, u8_p, f64_p,
        ]
        lib.simplify_bezier_batch_cpp.restype = ctypes.c_int

        _DLL_HANDLE = lib
        return lib


def _f32_ptr(a: np.ndarray | None) -> tuple[np.ndarray | None, ctypes.POINTER(ctypes.c_float)]:
    if a is None:
        return None, ctypes.POINTER(ctypes.c_float)()
    c = np.ascontiguousarray(a, dtype=np.float32)
    return c, c.ctypes.data_as(ctypes.POINTER(ctypes.c_float))


def _pack_v4_args(v4: DecodedV4Field | None, head_ink_valid: bool = True) -> tuple[list[np.ndarray], tuple]:
    null_f32 = ctypes.POINTER(ctypes.c_float)()
    if v4 is None:
        return [], (0, 0, 0, 0) + (null_f32,) * 13
    h, w = v4.boundary.shape[:2]
    fields = (
        v4.boundary, v4.fg_cov, v4.corner,
        v4.dx, v4.dy, v4.tx, v4.ty,
        v4.ridge_bins, v4.kappa_mag, v4.g1, v4.junction,
        v4.ink_cov, v4.ink_half_w,
    )
    keep: list[np.ndarray] = []
    ptrs = []
    for arr in fields:
        c = np.ascontiguousarray(arr, dtype=np.float32)
        keep.append(c)
        ptrs.append(c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)))
    return keep, (1, int(bool(head_ink_valid)), int(h), int(w), *ptrs)


def _unpack_planar_result(
    lib: ctypes.CDLL, res_ptr: int | None
) -> tuple[list[tuple[int, float, BezierPath, list[BezierPath]]], int]:
    if not res_ptr:
        return [], 0
    try:
        n_shapes = ctypes.c_int(0)
        n_rings = ctypes.c_int(0)
        n_segs = ctypes.c_int(0)
        n_snapped = ctypes.c_int(0)
        lib.get_planar_result_counts(
            res_ptr,
            ctypes.byref(n_shapes), ctypes.byref(n_rings),
            ctypes.byref(n_segs), ctypes.byref(n_snapped),
        )
        ns = n_shapes.value
        nr = n_rings.value
        ng = n_segs.value
        if ns <= 0 or nr <= 0 or ng <= 0:
            return [], int(n_snapped.value)

        face_ids = np.zeros(ns, dtype=np.int32)
        areas = np.zeros(ns, dtype=np.float64)
        sh_ring_off = np.zeros(ns + 1, dtype=np.int32)
        ring_seg_off = np.zeros(nr + 1, dtype=np.int32)
        ring_start = np.zeros((nr, 2), dtype=np.float64)
        seg_kind = np.zeros(ng, dtype=np.int32)
        seg_ctrl = np.zeros((ng, 4, 2), dtype=np.float64)

        lib.copy_planar_result_buffers(
            res_ptr,
            face_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            areas.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            sh_ring_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ring_seg_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            ring_start.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            seg_kind.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            seg_ctrl.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
    finally:
        lib.free_planar_result(res_ptr)

    unified_kinds = np.where(seg_kind == 0, 0, 2).astype(np.uint8)
    rings_bp: list[BezierPath] = []
    for ri in range(nr):
        sa, sb = int(ring_seg_off[ri]), int(ring_seg_off[ri + 1])
        rings_bp.append(BezierPath.from_arrays(ring_start[ri].copy(), unified_kinds[sa:sb], seg_ctrl[sa:sb], closed=True))

    out: list[tuple[int, float, BezierPath, list[BezierPath]]] = []
    for si in range(ns):
        ra, rb = int(sh_ring_off[si]), int(sh_ring_off[si + 1])
        if rb <= ra:
            continue
        out.append((int(face_ids[si]), float(areas[si]), rings_bp[ra], rings_bp[ra + 1 : rb]))
    return out, int(n_snapped.value)


def compile_component_rings_cpp(
    rings: list[tuple[np.ndarray, float]],
    solid_hole_skip: np.ndarray,
    v4_corner: np.ndarray,
    w_1x: int,
    h_1x: int,
    *,
    min_outer_area_1x: float,
    min_hole_area_1x: float,
    tol: float,
    fair_iters: int,
    v4: DecodedV4Field | None,
    head_ink_valid: bool = True,
) -> tuple[list[tuple[BezierPath, list[BezierPath], float]], int]:
    """Native C++17 ray-cast containment hierarchy + closed-ring B-spline/Bézier compilation."""
    n_r = len(rings)
    if n_r <= 0:
        return [], 0
    lib = _ensure_dll()

    offsets = np.zeros(n_r + 1, dtype=np.int32)
    areas = np.zeros(n_r, dtype=np.float64)
    for i, (pts, ar) in enumerate(rings):
        offsets[i + 1] = offsets[i] + len(pts)
        areas[i] = ar
    all_xy = np.ascontiguousarray(np.vstack([pts for pts, _ in rings]), dtype=np.float64)
    skip_u8 = np.ascontiguousarray(solid_hole_skip, dtype=np.uint8)
    vc_c, vc_p = _f32_ptr(v4_corner)
    v4_keep, v4_tup = _pack_v4_args(v4, head_ink_valid=head_ink_valid)

    res_ptr = lib.compile_component_rings_v4(
        int(n_r),
        offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        all_xy.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        areas.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        skip_u8.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(w_1x), int(h_1x),
        float(min_outer_area_1x), float(min_hole_area_1x), float(tol), int(fair_iters),
        vc_p,
        *v4_tup,
    )
    _ = vc_c, v4_keep
    unpacked, n_snapped = _unpack_planar_result(lib, res_ptr)
    return [(obp, hbps, area) for _, area, obp, hbps in unpacked], n_snapped


def compile_planar_color_shapes_cpp(
    planar_reg: np.ndarray,
    reg_lumas: list[float],
    bg_luma: float,
    v4_corner: np.ndarray,
    w_1x: int,
    h_1x: int,
    *,
    tol: float,
    hm_1x: np.ndarray | None,
    v4: DecodedV4Field | None,
    head_ink_valid: bool = True,
) -> tuple[list[tuple[int, float, BezierPath, list[BezierPath]]], int]:
    """Native C++17 planar half-edge graph extraction, junction pinning & cycle compilation."""
    h2, w2 = planar_reg.shape
    n_reg = len(reg_lumas)
    if n_reg <= 0:
        return [], 0
    lib = _ensure_dll()

    reg_c = np.ascontiguousarray(planar_reg, dtype=np.int32)
    lum_c = np.ascontiguousarray(reg_lumas, dtype=np.float64)
    hm_c, hm_p = _f32_ptr(hm_1x)
    vc_c, vc_p = _f32_ptr(v4_corner)
    v4_keep, v4_tup = _pack_v4_args(v4, head_ink_valid=head_ink_valid)

    res_ptr = lib.compile_planar_halfedges_v4(
        int(h2), int(w2),
        reg_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        int(n_reg),
        lum_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        float(bg_luma),
        int(w_1x), int(h_1x), float(tol),
        hm_p, vc_p,
        *v4_tup,
    )
    _ = hm_c, vc_c, v4_keep
    return _unpack_planar_result(lib, res_ptr)


def trace_v4_canvas_cpp(
    v4: DecodedV4Field,
    seed_pins: list[CanvasPin],
    raw_c0_cnt: int,
    bezier_tol: float = 0.34,
) -> TranslationCanvas:
    """Run deterministic 21-channel tracing & closed-form Bézier compilation in native C++17."""
    lib = _ensure_dll()
    h, w = v4.boundary.shape[:2]

    b_c, b_p = _f32_ptr(v4.boundary)
    dx_c, dx_p = _f32_ptr(v4.dx)
    dy_c, dy_p = _f32_ptr(v4.dy)
    tx_c, tx_p = _f32_ptr(v4.tx)
    ty_c, ty_p = _f32_ptr(v4.ty)
    kx_c, kx_p = _f32_ptr(v4.kx)
    ky_c, ky_p = _f32_ptr(v4.ky)
    km_c, km_p = _f32_ptr(v4.kappa_mag)
    rb_c, rb_p = _f32_ptr(v4.ridge_bins)

    n_seed = len(seed_pins)
    if n_seed > 0:
        sp_xy = np.array([[p.x, p.y] for p in seed_pins], dtype=np.float32)
        sp_meta = np.array([[_KIND_TO_ID.get(p.kind, 4), int(p.is_c0_sharp)] for p in seed_pins], dtype=np.int32)
        sp_sc = np.array([p.corner_score for p in seed_pins], dtype=np.float64)
    else:
        sp_xy = np.zeros((1, 2), dtype=np.float32)
        sp_meta = np.zeros((1, 2), dtype=np.int32)
        sp_sc = np.zeros((1,), dtype=np.float64)

    res_ptr = lib.trace_and_compile_v4(
        int(h), int(w),
        b_p, dx_p, dy_p, tx_p, ty_p, kx_p, ky_p, km_p, rb_p,
        sp_xy.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        sp_meta.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        sp_sc.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        int(n_seed), int(raw_c0_cnt), float(bezier_tol),
    )
    _ = b_c, dx_c, dy_c, tx_c, ty_c, kx_c, ky_c, km_c, rb_c

    try:
        n_pins = ctypes.c_int(0)
        raw_c0 = ctypes.c_int(0)
        n_edges = ctypes.c_int(0)
        tot_pts = ctypes.c_int(0)
        tot_segs = ctypes.c_int(0)
        lib.get_trace_counts(
            res_ptr,
            ctypes.byref(n_pins), ctypes.byref(raw_c0), ctypes.byref(n_edges),
            ctypes.byref(tot_pts), ctypes.byref(tot_segs),
        )

        np_p = max(1, n_pins.value)
        ne_e = max(1, n_edges.value)
        nt_p = max(1, tot_pts.value)
        nt_s = max(1, tot_segs.value)

        pin_xy = np.zeros((np_p, 2), dtype=np.float64)
        pin_meta = np.zeros((np_p, 2), dtype=np.int32)
        pin_score = np.zeros((np_p,), dtype=np.float64)
        edge_meta = np.zeros((ne_e, 6), dtype=np.int32)
        seg_meta = np.zeros((ne_e, 2), dtype=np.int32)
        edge_floats = np.zeros((ne_e, 2), dtype=np.float64)
        all_pts = np.zeros((nt_p, 2), dtype=np.float64)
        all_seg_k = np.zeros((nt_s,), dtype=np.int32)
        all_seg_ctrl = np.zeros((nt_s, 4, 2), dtype=np.float64)

        lib.copy_trace_buffers(
            res_ptr,
            pin_xy.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            pin_meta.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            pin_score.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            edge_meta.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            seg_meta.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            edge_floats.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            all_pts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            all_seg_k.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            all_seg_ctrl.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
    finally:
        lib.free_trace_result(res_ptr)

    pins: list[CanvasPin] = [
        CanvasPin(
            pin_id=i,
            x=float(pin_xy[i, 0]),
            y=float(pin_xy[i, 1]),
            kind=_ID_TO_KIND.get(int(pin_meta[i, 0]), "t_snap"),
            is_c0_sharp=bool(pin_meta[i, 1]),
            corner_score=float(pin_score[i]),
        )
        for i in range(n_pins.value)
    ]

    fourier_stubs: list[FourierCanvasCurve] = []
    compiled: list[CompiledBezierCurve] = []
    straight_cnt = 0

    for i in range(n_edges.value):
        u_pid = int(edge_meta[i, 0])
        v_pid = int(edge_meta[i, 1])
        is_loop = bool(edge_meta[i, 2])
        mode_id = int(edge_meta[i, 3])
        pts_off = int(edge_meta[i, 4])
        pts_len = int(edge_meta[i, 5])
        seg_off = int(seg_meta[i, 0])
        seg_len = int(seg_meta[i, 1])
        mean_heat = float(edge_floats[i, 0])
        max_err = float(edge_floats[i, 1])

        pts_e = all_pts[pts_off : pts_off + pts_len].copy()
        if not is_loop and u_pid >= 0 and v_pid >= 0:
            pins[u_pid].incident_curve_ids.append(i)
            if v_pid != u_pid:
                pins[v_pid].incident_curve_ids.append(i)

        segs: list[BezierSegment] = []
        for s_idx in range(seg_off, seg_off + seg_len):
            sk = int(all_seg_k[s_idx])
            c4 = all_seg_ctrl[s_idx]
            segs.append(BezierSegment("L", c4[:2].copy()) if sk == 0 else BezierSegment("C", c4.copy()))

        start_pt = segs[0].ctrl[0].copy() if segs else pts_e[0].copy()
        bp = BezierPath(start=start_pt, segments=segs, closed=is_loop)
        single_seg = (not is_loop) and (len(segs) == 1)
        compiled.append(CompiledBezierCurve(
            curve_id=i,
            start_pin_id=-1 if is_loop else u_pid,
            end_pin_id=-1 if is_loop else v_pid,
            bezier_path=bp,
            is_closed_loop=is_loop,
            converted_in_single_segment=single_seg,
            max_compile_err_px=max_err,
            mean_heat=mean_heat,
        ))

        if mode_id == 0:
            straight_cnt += 1
            fc_mode = "straight_line"
        elif is_loop:
            fc_mode = "elliptic_fourier"
        else:
            fc_mode = "pinned_sine"

        fourier_stubs.append(FourierCanvasCurve(
            curve_id=i,
            mode=fc_mode,
            start_pin_id=u_pid,
            end_pin_id=v_pid,
            p_start=pts_e[0].copy(),
            p_end=pts_e[-1].copy(),
            coeffs_sin=np.zeros((0, 2), dtype=np.float64),
            efd_a0=None,
            efd_cos=None,
            scatter_pts=pts_e,
            scatter_wts=np.ones(len(pts_e), dtype=np.float64),
            fourier_fit_rmse_px=max_err,
        ))

    open_cc = [c for c in compiled if not c.is_closed_loop]
    single_ratio = float(sum(1 for c in open_cc if c.converted_in_single_segment)) / float(len(open_cc)) if open_cc else 1.0

    return TranslationCanvas(
        width=w,
        height=h,
        pins=pins,
        fourier_curves=fourier_stubs,
        compiled_curves=compiled,
        cnn_breakpoint_count=int(raw_c0.value),
        single_segment_ratio=single_ratio,
        straight_line_count=straight_cnt,
    )


def consolidate_lab_palette_cpp(
    labs: np.ndarray,
    chroma_weight: float = 2.2,
    tol: float = 0.018,
) -> tuple[np.ndarray, np.ndarray]:
    """C++ accelerated greedy Oklab palette consolidation returning `(pal_idx, pal_labs)`."""
    n_active = int(labs.shape[0])
    if n_active == 0:
        return np.zeros((0,), dtype=np.int32), np.zeros((0, 3), dtype=np.float32)
    lib = _try_ensure_dll()
    if lib is None:
        arr = np.asarray(labs, dtype=np.float32)
        cw = float(chroma_weight)
        t2 = float(tol) * float(tol)
        centers: list[np.ndarray] = []
        idx_out = np.zeros(n_active, dtype=np.int32)
        for i in range(n_active):
            v = arr[i]
            best_c = -1
            best_d2 = t2
            for ci, c in enumerate(centers):
                dl = float(v[0] - c[0])
                da = float(v[1] - c[1]) * cw
                db = float(v[2] - c[2]) * cw
                d2 = dl * dl + da * da + db * db
                if d2 <= best_d2:
                    best_d2 = d2
                    best_c = ci
            if best_c >= 0:
                idx_out[i] = best_c
            else:
                idx_out[i] = len(centers)
                centers.append(v.copy())
        return idx_out, np.asarray(centers, dtype=np.float32)
    labs_c = np.ascontiguousarray(labs, dtype=np.float32)
    out_idx = np.empty((n_active,), dtype=np.int32)
    out_pal = np.empty((n_active, 3), dtype=np.float32)
    n_pal = int(lib.consolidate_lab_palette_cpp(
        labs_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_int(n_active),
        ctypes.c_float(chroma_weight),
        ctypes.c_float(tol),
        out_idx.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        out_pal.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    ))
    return out_idx, out_pal[:n_pal].copy()


def sample_cubic_batch_cpp(ctrl: np.ndarray, steps_per_seg: int = 8) -> np.ndarray:
    """C++ accelerated batch cubic Bezier sampling for `(N_seg, 4, 2)` control points."""
    n_seg = int(ctrl.shape[0])
    if n_seg <= 0 or steps_per_seg <= 0:
        return np.zeros((0, 2), dtype=np.float64)
    lib = _try_ensure_dll()
    if lib is None:
        t = np.linspace(0.0, 1.0, steps_per_seg + 1, dtype=np.float64)
        mt = 1.0 - t
        b0 = (mt ** 3)[:, None]
        b1 = (3.0 * (mt ** 2) * t)[:, None]
        b2 = (3.0 * mt * (t ** 2))[:, None]
        b3 = (t ** 3)[:, None]
        parts = []
        for i in range(n_seg):
            pts = b0 * ctrl[i, 0] + b1 * ctrl[i, 1] + b2 * ctrl[i, 2] + b3 * ctrl[i, 3]
            parts.append(pts if i == 0 else pts[1:])
        return np.vstack(parts) if parts else np.zeros((0, 2), dtype=np.float64)
    p0 = np.ascontiguousarray(ctrl[:, 0, :], dtype=np.float64)
    p1 = np.ascontiguousarray(ctrl[:, 1, :], dtype=np.float64)
    p2 = np.ascontiguousarray(ctrl[:, 2, :], dtype=np.float64)
    p3 = np.ascontiguousarray(ctrl[:, 3, :], dtype=np.float64)
    out_xy = np.empty((n_seg * steps_per_seg + 1, 2), dtype=np.float64)
    lib.sample_cubic_batch_cpp(
        p0.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        p1.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        p2.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        p3.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_int(n_seg),
        ctypes.c_int(steps_per_seg),
        out_xy.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    )
    return out_xy


def extend_bevel_seams_component_cpp(
    sub: np.ndarray,
    m_comp: np.ndarray,
    dt_sub_e: np.ndarray,
    dt_off_y: int,
    dt_off_x: int,
    ink_sub: np.ndarray,
    hm_sub: np.ndarray | None,
    skel_sub: np.ndarray,
    sk_off_y: int,
    sk_off_x: int,
    ep_ys: np.ndarray,
    ep_xs: np.ndarray,
    pu: int,
    pv: int,
    crop_top_ext: bool,
    crop_bot_ext: bool,
    crop_lft_ext: bool,
    crop_rgt_ext: bool,
    raw_ink_sub: np.ndarray | None = None,
    ink_skirt_sub: np.ndarray | None = None,
    lab_den_sub: np.ndarray | None = None,
    lab_uv: np.ndarray | None = None,
) -> tuple[bool, tuple[int, int, int, int]]:
    """Native C++ batch bevel-seam tip extension for one `(pu, pv)` component."""
    n_ep = int(len(ep_ys))
    if n_ep <= 0:
        return False, (0, 0, 0, 0)
    lib = _try_ensure_dll()
    if lib is None:
        return False, (0, 0, 0, 0)
    sh, sw = sub.shape
    sub_c = np.ascontiguousarray(sub, dtype=np.int32)
    m_c = np.ascontiguousarray(m_comp, dtype=np.uint8)
    dt_c = np.ascontiguousarray(dt_sub_e, dtype=np.float32)
    ink_c = np.ascontiguousarray(ink_sub, dtype=np.uint8)
    hm_c = np.ascontiguousarray(hm_sub, dtype=np.float32) if hm_sub is not None else None
    skel_c = np.ascontiguousarray(skel_sub, dtype=np.uint8)
    ey_c = np.ascontiguousarray(ep_ys, dtype=np.int32)
    ex_c = np.ascontiguousarray(ep_xs, dtype=np.int32)
    out_bbox = np.zeros((4,), dtype=np.int32)

    hm_ptr = hm_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if hm_c is not None else ctypes.POINTER(ctypes.c_float)()
    raw_ink_c = np.ascontiguousarray(raw_ink_sub, dtype=np.uint8) if raw_ink_sub is not None else None
    ink_skirt_c = np.ascontiguousarray(ink_skirt_sub, dtype=np.uint8) if ink_skirt_sub is not None else None
    lab_den_c = np.ascontiguousarray(lab_den_sub, dtype=np.float32) if lab_den_sub is not None else None
    lab_uv_c = np.ascontiguousarray(lab_uv, dtype=np.float32) if lab_uv is not None else None
    raw_ink_ptr = raw_ink_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if raw_ink_c is not None else ctypes.POINTER(ctypes.c_uint8)()
    ink_skirt_ptr = ink_skirt_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if ink_skirt_c is not None else ctypes.POINTER(ctypes.c_uint8)()
    lab_den_ptr = lab_den_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if lab_den_c is not None else ctypes.POINTER(ctypes.c_float)()
    lab_uv_ptr = lab_uv_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if lab_uv_c is not None else ctypes.POINTER(ctypes.c_float)()
    any_mod = int(lib.extend_bevel_seams_component_cpp(
        sub_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int(sw),
        m_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.c_int(sh), ctypes.c_int(sw),
        dt_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ctypes.c_int(dt_c.shape[0]), ctypes.c_int(dt_c.shape[1]),
        ctypes.c_int(dt_off_y), ctypes.c_int(dt_off_x),
        ink_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        hm_ptr,
        skel_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        ctypes.c_int(skel_c.shape[0]), ctypes.c_int(skel_c.shape[1]),
        ctypes.c_int(sk_off_y), ctypes.c_int(sk_off_x),
        ey_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ex_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        ctypes.c_int(n_ep),
        ctypes.c_int(pu), ctypes.c_int(pv),
        ctypes.c_int(1 if crop_top_ext else 0),
        ctypes.c_int(1 if crop_bot_ext else 0),
        ctypes.c_int(1 if crop_lft_ext else 0),
        ctypes.c_int(1 if crop_rgt_ext else 0),
        raw_ink_ptr,
        ink_skirt_ptr,
        lab_den_ptr,
        lab_uv_ptr,
        out_bbox.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
    ))
    if any_mod:
        sub[:] = sub_c
        return True, (int(out_bbox[0]), int(out_bbox[1]), int(out_bbox[2]), int(out_bbox[3]))
    return False, (0, 0, 0, 0)


def sample_mixed_path_cpp(kinds: np.ndarray, ctrl: np.ndarray, step: float = 0.5) -> np.ndarray:
    """C++ accelerated sampling for mixed L/Q/C BezierPath arrays."""
    n_seg = int(len(kinds))
    if n_seg <= 0:
        return np.zeros((0, 2), dtype=np.float64)
    lib = _try_ensure_dll()
    if lib is None:
        st = max(float(step), 0.1)
        parts: list[np.ndarray] = []
        for i in range(n_seg):
            k = int(kinds[i])
            c = ctrl[i]
            if k == 0:
                p0, p1 = c[0], c[1]
                d = float(math.hypot(p1[0] - p0[0], p1[1] - p0[1]))
                n = max(1, int(math.ceil(d / st)))
                ts = np.linspace(0.0 if i == 0 else 1.0 / n, 1.0, n + (1 if i == 0 else 0))[:, None]
                parts.append(p0 * (1.0 - ts) + p1 * ts)
            elif k == 1:
                p0, p1, p2 = c[0], c[1], c[2]
                d = float(math.hypot(p1[0] - p0[0], p1[1] - p0[1]) + math.hypot(p2[0] - p1[0], p2[1] - p1[1]))
                n = max(2, int(math.ceil(d / st)))
                t = np.linspace(0.0 if i == 0 else 1.0 / n, 1.0, n + (1 if i == 0 else 0))[:, None]
                mt = 1.0 - t
                parts.append((mt * mt) * p0 + (2.0 * mt * t) * p1 + (t * t) * p2)
            else:
                p0, p1, p2, p3 = c[0], c[1], c[2], c[3]
                d = float(
                    math.hypot(p1[0] - p0[0], p1[1] - p0[1])
                    + math.hypot(p2[0] - p1[0], p2[1] - p1[1])
                    + math.hypot(p3[0] - p2[0], p3[1] - p2[1])
                )
                n = max(2, int(math.ceil(d / st)))
                t = np.linspace(0.0 if i == 0 else 1.0 / n, 1.0, n + (1 if i == 0 else 0))[:, None]
                mt = 1.0 - t
                parts.append((mt ** 3) * p0 + 3.0 * (mt ** 2) * t * p1 + 3.0 * mt * (t ** 2) * p2 + (t ** 3) * p3)
        return np.vstack(parts) if parts else np.zeros((0, 2), dtype=np.float64)
    k_c = np.ascontiguousarray(kinds, dtype=np.uint8)
    c_c = np.ascontiguousarray(ctrl, dtype=np.float64)
    k_ptr = k_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8))
    c_ptr = c_c.ctypes.data_as(ctypes.POINTER(ctypes.c_double))
    req_pts = int(lib.sample_mixed_path_cpp(k_ptr, c_ptr, ctypes.c_int(n_seg), ctypes.c_double(step), ctypes.POINTER(ctypes.c_double)(), ctypes.c_int(0)))
    if req_pts <= 0:
        return np.zeros((0, 2), dtype=np.float64)
    out_xy = np.empty((req_pts, 2), dtype=np.float64)
    lib.sample_mixed_path_cpp(k_ptr, c_ptr, ctypes.c_int(n_seg), ctypes.c_double(step), out_xy.ctypes.data_as(ctypes.POINTER(ctypes.c_double)), ctypes.c_int(req_pts))
    return out_xy


def simplify_bezier_batch_cpp(
    kinds: np.ndarray,
    ctrl: np.ndarray,
    *,
    allow_span_merge: bool = True,
    merge_tol: float = 0.05,
    quad_tol: float = 0.02,
) -> tuple[np.ndarray, np.ndarray]:
    """C++ accelerated G1 cubic span merge + exact C->Q/L degree reduction on contiguous arrays."""
    n_seg = int(len(kinds))
    if n_seg <= 0:
        return kinds, ctrl
    lib = _try_ensure_dll()
    if lib is None:
        from .bezier import _try_merge_g1_cubics

        if not allow_span_merge:
            return np.asarray(kinds, dtype=np.uint8), np.asarray(ctrl, dtype=np.float64)
        out_k = [int(k) for k in kinds.tolist()]
        out_c = [np.asarray(c, dtype=np.float64) for c in ctrl]
        changed = True
        iters = 0
        while changed and len(out_k) >= 2 and iters < 4:
            changed = False
            iters += 1
            nk: list[int] = []
            nc: list[np.ndarray] = []
            i = 0
            while i < len(out_k):
                if i + 1 < len(out_k) and out_k[i] == 2 and out_k[i + 1] == 2:
                    merged = _try_merge_g1_cubics(out_c[i], out_c[i + 1], merge_tol)
                    if merged is not None:
                        nk.append(2)
                        nc.append(merged)
                        i += 2
                        changed = True
                        continue
                nk.append(out_k[i])
                nc.append(out_c[i])
                i += 1
            out_k, out_c = nk, nc
        return np.asarray(out_k, dtype=np.uint8), np.asarray(out_c, dtype=np.float64)
    k_in = np.ascontiguousarray(kinds, dtype=np.uint8)
    c_in = np.ascontiguousarray(ctrl, dtype=np.float64)
    k_out = np.empty((n_seg,), dtype=np.uint8)
    c_out = np.empty((n_seg, 4, 2), dtype=np.float64)
    m_cnt = int(lib.simplify_bezier_batch_cpp(
        k_in.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        c_in.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        ctypes.c_int(n_seg),
        ctypes.c_int(1 if allow_span_merge else 0),
        ctypes.c_double(merge_tol),
        ctypes.c_double(quad_tol),
        k_out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        c_out.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
    ))
    return k_out[:m_cnt], c_out[:m_cnt]

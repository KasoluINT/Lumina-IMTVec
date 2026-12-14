"""Python `ctypes` bindings & portable baseline x86-64 auto-builder for `core/_subpixel_accel_cpp.dll`.

Dual-track architecture:
  - Every C++17 kernel mirrors a 100% readable pure-Python reference implementation kept intact in `core/`.
  - Native C++17 DLL acceleration is enabled by default whenever `_subpixel_accel_cpp.dll` (or `.so`) is available.
  - Set `LUMINA_DISABLE_CPP=1` or `LIMTVEC_DISABLE_CPP=1` to force 100% pure-Python mode at any time
    for algorithm development, debugging, or bit-parity verification.

Compiles with `-target x86_64-windows-gnu -mcpu=x86_64 -shared -O3 -g0 -std=c++17` (via `ziglang` if
rebuilding locally) so the prebuilt DLL runs portably on EVERY x86-64 CPU with zero AVX/SIGILL!
"""
from __future__ import annotations

from collections import Counter
import ctypes
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading

import cv2
import numpy as np

from .planar_graph import PlanarGraph, SharedChain

_DLL: ctypes.CDLL | None = None
_TRIED = False
_LOCK = threading.Lock()


def _is_cpp_disabled_by_env() -> bool:
    return (
        os.environ.get("LUMINA_DISABLE_CPP") == "1"
        or os.environ.get("LIMTVEC_DISABLE_CPP") == "1"
    )


def _setup_signatures(lib: ctypes.CDLL) -> None:
    c_p_i32 = ctypes.POINTER(ctypes.c_int32)
    c_p_i64 = ctypes.POINTER(ctypes.c_int64)
    c_p_u8 = ctypes.POINTER(ctypes.c_uint8)
    c_p_f32 = ctypes.POINTER(ctypes.c_float)
    c_p_f64 = ctypes.POINTER(ctypes.c_double)

    # 1. Boundary-blocked conductance diffusion
    lib.diffuse_level_c.argtypes = [
        c_p_f32, c_p_f32, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_float,
    ]
    lib.diffuse_level_c.restype = None

    # 2. Exact planar half-edge graph + subpixel & smooth T-junction relaxation
    lib.extract_planar_graph_c.argtypes = [
        c_p_i32, c_p_f32, c_p_f32, c_p_f32, c_p_f32, c_p_f32,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_int,
    ]
    lib.extract_planar_graph_c.restype = ctypes.c_void_p

    lib.planar_get_counts_c.argtypes = [ctypes.c_void_p, c_p_i32, c_p_i32, c_p_i32, c_p_i32]
    lib.planar_get_counts_c.restype = None

    lib.planar_copy_data_c.argtypes = [
        ctypes.c_void_p,
        c_p_i32, c_p_f64, c_p_u8, c_p_i32, c_p_i32, c_p_u8, c_p_u8, c_p_u8,
        c_p_i32, c_p_i32, c_p_i32,
    ]
    lib.planar_copy_data_c.restype = None

    lib.planar_free_c.argtypes = [ctypes.c_void_p]
    lib.planar_free_c.restype = None

    # 3. Batch multi-primitive shared-chain fitter (`L`, `A`, `Q`, `C`) + shoelace area
    lib.fit_all_shared_chains_c.argtypes = [
        ctypes.c_int, c_p_i32, c_p_f64, c_p_u8, c_p_u8, c_p_u8, c_p_u8, ctypes.c_double,
    ]
    lib.fit_all_shared_chains_c.restype = ctypes.c_void_p

    lib.fit_get_info_c.argtypes = [ctypes.c_void_p, c_p_i64, c_p_i32, c_p_i32]
    lib.fit_get_info_c.restype = None

    lib.fit_copy_data_c.argtypes = [
        ctypes.c_void_p, c_p_f64, c_p_f64, c_p_f64, c_p_i32, c_p_i32, ctypes.c_char_p, ctypes.c_char_p,
    ]
    lib.fit_copy_data_c.restype = None

    lib.fit_free_c.argtypes = [ctypes.c_void_p]
    lib.fit_free_c.restype = None

    # 4. Plateau-guarded tangential-smoothed bilinear AA unmixing
    lib.unmix_aa_edges_c.argtypes = [
        c_p_u8, c_p_f32, c_p_f32, c_p_f32, c_p_f32, c_p_f32, c_p_u8,
        ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_float, c_p_u8,
    ]
    lib.unmix_aa_edges_c.restype = None

    # 5. Phase F1 V5-wall-blocked atomic face growing
    lib.grow_atomic_faces_c.argtypes = [
        c_p_f32, c_p_f32, c_p_f32, c_p_f32, c_p_u8, c_p_u8,
        ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        c_p_i32,
    ]
    lib.grow_atomic_faces_c.restype = ctypes.c_int32

    # 6. Fast 4-connected RAG & perimeter extraction
    lib.extract_rag_c.argtypes = [c_p_i32, c_p_f32, ctypes.c_int, ctypes.c_int, ctypes.c_int]
    lib.extract_rag_c.restype = ctypes.c_void_p

    lib.rag_get_count_c.argtypes = [ctypes.c_void_p]
    lib.rag_get_count_c.restype = ctypes.c_int32

    lib.rag_copy_data_c.argtypes = [ctypes.c_void_p, c_p_i32, c_p_i32, c_p_i32, c_p_f64, c_p_i64]
    lib.rag_copy_data_c.restype = None

    lib.rag_free_c.argtypes = [ctypes.c_void_p]
    lib.rag_free_c.restype = None

    # 7. First-Class-Line + Bayesian S-CIELAB Mumford-Shah merge
    lib.mumford_shah_scielab_merge_c.argtypes = [
        c_p_i32, c_p_u8, c_p_f32, c_p_u8, c_p_u8,
        ctypes.c_int, ctypes.c_int, ctypes.c_int,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
    ]
    lib.mumford_shah_scielab_merge_c.restype = ctypes.c_int32

    # 8. Separable O(N) Geodesic Domain Transform + V5 wall barrier
    if hasattr(lib, "dt_filter_guided_c"):
        lib.dt_filter_guided_c.argtypes = [
            c_p_f32, c_p_f32, c_p_f32,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_int,
            c_p_f32,
        ]
        lib.dt_filter_guided_c.restype = None

    # 9. V5-Gated 2D Nearest-Clean-Side Shock (100% spine-locked)
    if hasattr(lib, "v5_2d_clean_shock_c"):
        lib.v5_2d_clean_shock_c.argtypes = [
            c_p_f32, c_p_f32, c_p_f32, c_p_u8,
            ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int,
            c_p_f32,
        ]
        lib.v5_2d_clean_shock_c.restype = None


def _native_lib_ext() -> str:
    if os.name == "nt":
        return ".dll"
    if sys.platform == "darwin":
        return ".dylib"
    return ".so"


def build_dll(force: bool = False) -> Path:
    """Compile portable native C++17 accelerator (`_subpixel_accel_cpp.dll` / `.dylib` / `.so`)."""
    here = Path(__file__).resolve().parent
    src = here / "subpixel_accel_cpp.cpp"
    ext = _native_lib_ext()
    dll_path = here / f"_subpixel_accel_cpp{ext}"
    if not force and dll_path.is_file() and dll_path.stat().st_mtime >= src.stat().st_mtime - 0.5:
        return dll_path

    tmp = here / f"_subpixel_accel_cpp.{os.getpid()}.tmp{ext}"
    try:
        if os.name == "nt":
            cmd = [
                sys.executable, "-m", "ziglang", "c++",
                "-target", "x86_64-windows-gnu", "-mcpu=x86_64",
                "-shared", "-O3", "-g0", "-std=c++17",
                str(src), "-o", str(tmp),
            ]
        elif sys.platform == "darwin" and shutil.which("clang++"):
            cmd = [
                "clang++", "-dynamiclib", "-fPIC", "-O3", "-std=c++17",
                "-Wl,-install_name,@loader_path/_subpixel_accel_cpp.dylib",
                str(src), "-o", str(tmp),
            ]
        else:
            cmd = [
                sys.executable, "-m", "ziglang", "c++",
                "-shared", "-fPIC", "-O3", "-std=c++17",
                str(src), "-o", str(tmp),
            ]
        subprocess.run(cmd, check=True)
        os.replace(tmp, dll_path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass
    return dll_path


def _get_dll() -> ctypes.CDLL | None:
    global _DLL, _TRIED
    if _is_cpp_disabled_by_env():
        return None
    if _DLL is not None:
        return _DLL
    if _TRIED:
        return None
    with _LOCK:
        if _DLL is not None:
            return _DLL
        if _TRIED:
            return None
        _TRIED = True
        here = Path(__file__).resolve().parent
        ext = _native_lib_ext()
        dll_path = here / f"_subpixel_accel_cpp{ext}"
        if not dll_path.is_file() and sys.platform == "darwin":
            alt_so = here / "_subpixel_accel_cpp.so"
            if alt_so.is_file():
                dll_path = alt_so
        src = here / "subpixel_accel_cpp.cpp"
        need_build = (not dll_path.is_file()) or (src.is_file() and src.stat().st_mtime > dll_path.stat().st_mtime + 1.0)
        if need_build and src.is_file():
            try:
                dll_path = build_dll(force=True)
            except Exception:
                pass
        if dll_path.is_file():
            try:
                lib = ctypes.CDLL(str(dll_path))
                _setup_signatures(lib)
                _DLL = lib
            except Exception:
                _DLL = None
        return _DLL


def is_cpp_available() -> bool:
    return _get_dll() is not None


def diffuse_level_cpp(
    img: np.ndarray,
    bnd: np.ndarray,
    *,
    n_iters: int,
    sigma_b: float,
    sigma_c: float,
) -> np.ndarray | None:
    lib = _get_dll()
    if lib is None:
        return None
    h, w = img.shape[:2]
    cur = np.ascontiguousarray(img, dtype=np.float32).copy()
    b = np.ascontiguousarray(bnd, dtype=np.float32)
    lib.diffuse_level_c(
        cur.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        b.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(h), int(w), int(n_iters), float(sigma_b), float(sigma_c),
    )
    return cur


def unmix_aa_edges_cpp(
    sr_2x: np.ndarray,
    bnd_2x: np.ndarray,
    nx: np.ndarray,
    ny: np.ndarray,
    glen: np.ndarray,
    *,
    ink_center_2x: np.ndarray | None = None,
    skel_2x: np.ndarray | None = None,
    iters: int = 2,
    plateau_ratio: float = 0.06,
) -> np.ndarray | None:
    lib = _get_dll()
    if lib is None:
        return None
    h2, w2 = sr_2x.shape[:2]
    sr_c = np.ascontiguousarray(sr_2x, dtype=np.uint8)
    bnd_c = np.ascontiguousarray(bnd_2x, dtype=np.float32)
    nx_c = np.ascontiguousarray(nx, dtype=np.float32)
    ny_c = np.ascontiguousarray(ny, dtype=np.float32)
    gl_c = np.ascontiguousarray(glen, dtype=np.float32)
    ic_c = np.ascontiguousarray(ink_center_2x, dtype=np.float32) if ink_center_2x is not None else None
    sk_c = np.ascontiguousarray(skel_2x.astype(np.uint8), dtype=np.uint8) if skel_2x is not None else None
    out = np.empty((h2, w2, 3), dtype=np.uint8)
    null_f32 = ctypes.POINTER(ctypes.c_float)()
    null_u8 = ctypes.POINTER(ctypes.c_uint8)()
    lib.unmix_aa_edges_c(
        sr_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        bnd_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        nx_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ny_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        gl_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        ic_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if ic_c is not None else null_f32,
        sk_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if sk_c is not None else null_u8,
        int(h2), int(w2), int(iters), float(plateau_ratio),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
    )
    return out


def grow_atomic_faces_cpp(
    plab_w: np.ndarray,
    sr_srgb: np.ndarray,
    bnd_2x: np.ndarray,
    ic_2x: np.ndarray | None,
    *,
    skel_2x: np.ndarray | None = None,
    stroke_body_2x: np.ndarray | None = None,
    tau_step: float = 0.040,
    tau_diam: float = 0.036,
    tau_ridge_diam: float = 0.150,
    wall_bnd_thr: float = 0.45,
    ridge_ic_protect: float = 0.26,
) -> tuple[np.ndarray, int] | None:
    lib = _get_dll()
    if lib is None:
        return None
    h2, w2 = bnd_2x.shape
    pl_c = np.ascontiguousarray(plab_w, dtype=np.float32)
    sr_c = np.ascontiguousarray(sr_srgb, dtype=np.float32)
    bnd_c = np.ascontiguousarray(bnd_2x, dtype=np.float32)
    ic_c = np.ascontiguousarray(ic_2x, dtype=np.float32) if ic_2x is not None else None
    sk_c = np.ascontiguousarray(skel_2x.astype(np.uint8), dtype=np.uint8) if skel_2x is not None else None
    bd_c = np.ascontiguousarray(stroke_body_2x.astype(np.uint8), dtype=np.uint8) if stroke_body_2x is not None else None
    out_face = np.empty((h2, w2), dtype=np.int32)
    null_f32 = ctypes.POINTER(ctypes.c_float)()
    null_u8 = ctypes.POINTER(ctypes.c_uint8)()
    n_faces = int(
        lib.grow_atomic_faces_c(
            pl_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            sr_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            bnd_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ic_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if ic_c is not None else null_f32,
            sk_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if sk_c is not None else null_u8,
            bd_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)) if bd_c is not None else null_u8,
            int(h2), int(w2),
            float(tau_step), float(tau_diam), float(tau_ridge_diam),
            float(wall_bnd_thr), float(ridge_ic_protect),
            out_face.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
    )
    return out_face, n_faces


def extract_rag_and_perim_cpp(
    face_id: np.ndarray,
    v4_edge: np.ndarray | None,
    n_faces: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None:
    lib = _get_dll()
    if lib is None:
        return None
    h2, w2 = face_id.shape
    f_c = np.ascontiguousarray(face_id, dtype=np.int32)
    e_c = np.ascontiguousarray(v4_edge, dtype=np.float32) if v4_edge is not None else None
    null_f32 = ctypes.POINTER(ctypes.c_float)()
    handle = lib.extract_rag_c(
        f_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        e_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if e_c is not None else null_f32,
        int(h2), int(w2), int(n_faces),
    )
    if not handle:
        return None
    try:
        ne = int(lib.rag_get_count_c(handle))
        ea = np.empty(ne, dtype=np.int32)
        eb = np.empty(ne, dtype=np.int32)
        cnt = np.empty(ne, dtype=np.int32)
        b_sum = np.empty(ne, dtype=np.float64)
        perim = np.empty(n_faces, dtype=np.int64)
        lib.rag_copy_data_c(
            handle,
            ea.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            eb.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            cnt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            b_sum.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            perim.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
        )
    finally:
        lib.rag_free_c(handle)
    return ea, eb, cnt, b_sum, perim


def mumford_shah_scielab_merge_cpp(
    face_id: np.ndarray,
    sr_clean: np.ndarray,
    v4_edge: np.ndarray,
    skel_u8: np.ndarray,
    body_u8: np.ndarray,
    n_faces: int,
    *,
    jnd_base: float,
    r_fovea: float,
    a_ricco: float,
    bnd_alpha: float,
    along_stroke_mult: float,
    sigma_L: float,
    sigma_C: float,
    y_flare: float,
    y_mesopic: float,
) -> tuple[np.ndarray, int] | None:
    lib = _get_dll()
    if lib is None:
        return None
    h2, w2 = face_id.shape
    out_face = np.ascontiguousarray(face_id, dtype=np.int32).copy()
    sr_c = np.ascontiguousarray(sr_clean, dtype=np.uint8)
    v4_c = np.ascontiguousarray(v4_edge, dtype=np.float32)
    sk_c = np.ascontiguousarray(skel_u8, dtype=np.uint8)
    bd_c = np.ascontiguousarray(body_u8, dtype=np.uint8)
    new_n = int(
        lib.mumford_shah_scielab_merge_c(
            out_face.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            sr_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            v4_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            sk_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            bd_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(h2), int(w2), int(n_faces),
            float(jnd_base), float(r_fovea), float(a_ricco), float(bnd_alpha),
            float(along_stroke_mult), float(sigma_L), float(sigma_C),
            float(y_flare), float(y_mesopic),
        )
    )
    return out_face, new_n


def extract_subpixel_planar_graph_cpp(
    reg_2x: np.ndarray,
    sr_orig_2x: np.ndarray,
    v4,
    *,
    reg_gray: np.ndarray | None = None,
    reg_plab: np.ndarray | None = None,
    n_taubin: int = 8,
    disp_scale: float = 1.0,
    preserve_fine_rims: bool = False,
) -> PlanarGraph | None:
    lib = _get_dll()
    if lib is None:
        return None
    h2, w2 = reg_2x.shape
    n_reg = int(reg_2x.max()) + 1

    reg_c = np.ascontiguousarray(reg_2x, dtype=np.int32)
    sr_gray_raw = (
        0.299 * sr_orig_2x[:, :, 0].astype(np.float32)
        + 0.587 * sr_orig_2x[:, :, 1].astype(np.float32)
        + 0.114 * sr_orig_2x[:, :, 2].astype(np.float32)
    ) / 255.0
    sr_gray = np.ascontiguousarray(
        cv2.GaussianBlur(sr_gray_raw, (0, 0), 0.65, borderType=cv2.BORDER_REPLICATE),
        dtype=np.float32,
    )
    cor_2x = np.ascontiguousarray(cv2.resize(v4.corner.astype(np.float32), (w2, h2), interpolation=cv2.INTER_LINEAR), dtype=np.float32)
    bnd_2x = np.ascontiguousarray(cv2.resize(v4.boundary.astype(np.float32), (w2, h2), interpolation=cv2.INTER_LINEAR), dtype=np.float32)

    rg_arr = np.ascontiguousarray(reg_gray, dtype=np.float32) if reg_gray is not None else None
    rp_arr = np.ascontiguousarray(reg_plab, dtype=np.float32) if reg_plab is not None else None
    null_f32 = ctypes.POINTER(ctypes.c_float)()

    handle = lib.extract_planar_graph_c(
        reg_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        sr_gray.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        cor_2x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        bnd_2x.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        rg_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if rg_arr is not None else null_f32,
        rp_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if rp_arr is not None else null_f32,
        int(h2), int(w2), int(n_reg), int(n_taubin),
        float(disp_scale), 1 if preserve_fine_rims else 0,
    )
    if not handle:
        return None
    try:
        n_chains = ctypes.c_int32(0)
        tot_pts = ctypes.c_int32(0)
        n_loops = ctypes.c_int32(0)
        tot_lcids = ctypes.c_int32(0)
        lib.planar_get_counts_c(
            handle, ctypes.byref(n_chains), ctypes.byref(tot_pts), ctypes.byref(n_loops), ctypes.byref(tot_lcids)
        )
        nc = int(n_chains.value)
        np_tot = int(tot_pts.value)
        nl = int(n_loops.value)
        nlc = int(tot_lcids.value)

        c_pt_off = np.empty(nc + 1, dtype=np.int32)
        c_pts = np.empty((max(np_tot, 1), 2), dtype=np.float64)
        c_cor = np.empty(max(np_tot, 1), dtype=np.uint8)
        c_rr = np.empty(max(nc, 1), dtype=np.int32)
        c_rl = np.empty(max(nc, 1), dtype=np.int32)
        c_cls = np.empty(max(nc, 1), dtype=np.uint8)
        c_soft = np.empty(max(nc, 1), dtype=np.uint8)
        c_fine = np.empty(max(nc, 1), dtype=np.uint8)
        r_lp_off = np.empty(n_reg + 1, dtype=np.int32)
        lp_cid_off = np.empty(nl + 1, dtype=np.int32)
        lp_cids = np.empty(max(nlc, 1), dtype=np.int32)

        lib.planar_copy_data_c(
            handle,
            c_pt_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            c_pts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            c_cor.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            c_rr.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            c_rl.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            c_cls.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            c_soft.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            c_fine.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            r_lp_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            lp_cid_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            lp_cids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        )
    finally:
        lib.planar_free_c(handle)

    chains: list[SharedChain] = []
    off_l = c_pt_off.tolist()
    rr_l = c_rr.tolist()
    rl_l = c_rl.tolist()
    cls_l = c_cls.tolist()
    soft_l = c_soft.tolist()
    fine_l = c_fine.tolist()
    c_cor_bool = c_cor.astype(bool)
    for i in range(nc):
        p0, p1 = off_l[i], off_l[i + 1]
        chains.append(
            SharedChain(
                chain_id=i + 1,
                pts_1x=c_pts[p0:p1],
                reg_right=rr_l[i],
                reg_left=rl_l[i],
                is_closed=bool(cls_l[i]),
                corner_flags=c_cor_bool[p0:p1],
                is_soft_grad=bool(soft_l[i]),
                is_fine_rim=bool(fine_l[i]),
            )
        )

    r_off_l = r_lp_off.tolist()
    lp_off_l = lp_cid_off.tolist()
    lc_l = lp_cids.tolist()
    region_loops: list[list[list[int]]] = []
    for r in range(n_reg):
        l0, l1 = r_off_l[r], r_off_l[r + 1]
        if l0 == l1:
            region_loops.append([])
        else:
            region_loops.append([lc_l[lp_off_l[k] : lp_off_l[k + 1]] for k in range(l0, l1)])

    return PlanarGraph(
        width_1x=w2 // 2,
        height_1x=h2 // 2,
        n_regions=n_reg,
        chains=chains,
        region_loops=region_loops,
    )


def fit_all_shared_chains_cpp(
    chains: list[SharedChain],
    *,
    tol: float = 0.30,
) -> tuple[
    dict[int, tuple[tuple[float, float], str, float]],
    dict[int, tuple[tuple[float, float], str, float]],
    Counter[str],
] | None:
    lib = _get_dll()
    if lib is None:
        return None
    nc = len(chains)
    if nc == 0:
        return {}, {}, Counter()

    pt_offsets = np.empty(nc + 1, dtype=np.int32)
    acc = 0
    for i, ch in enumerate(chains):
        pt_offsets[i] = acc
        acc += len(ch.pts_1x)
    pt_offsets[nc] = acc

    pts_flat = np.empty((max(acc, 1), 2), dtype=np.float64)
    cor_flat = np.empty(max(acc, 1), dtype=np.uint8)
    cls_arr = np.empty(nc, dtype=np.uint8)
    soft_arr = np.empty(nc, dtype=np.uint8)
    fine_arr = np.empty(nc, dtype=np.uint8)

    for i, ch in enumerate(chains):
        p0, p1 = int(pt_offsets[i]), int(pt_offsets[i + 1])
        pts_flat[p0:p1] = ch.pts_1x
        cor_flat[p0:p1] = ch.corner_flags.astype(np.uint8)
        cls_arr[i] = 1 if ch.is_closed else 0
        soft_arr[i] = 1 if ch.is_soft_grad else 0
        fine_arr[i] = 1 if ch.is_fine_rim else 0

    handle = lib.fit_all_shared_chains_c(
        int(nc),
        pt_offsets.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
        pts_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        cor_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        cls_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        soft_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        fine_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        float(tol),
    )
    if not handle:
        return None
    try:
        cmd4 = np.zeros(4, dtype=np.int64)
        fwd_bytes = ctypes.c_int32(0)
        rev_bytes = ctypes.c_int32(0)
        lib.fit_get_info_c(
            handle,
            cmd4.ctypes.data_as(ctypes.POINTER(ctypes.c_int64)),
            ctypes.byref(fwd_bytes),
            ctypes.byref(rev_bytes),
        )
        fb = int(fwd_bytes.value)
        rb = int(rev_bytes.value)

        fwd_starts = np.empty((nc, 2), dtype=np.float64)
        rev_starts = np.empty((nc, 2), dtype=np.float64)
        fwd_shoe = np.empty(nc, dtype=np.float64)
        fwd_off = np.empty(nc + 1, dtype=np.int32)
        rev_off = np.empty(nc + 1, dtype=np.int32)
        fwd_buf = ctypes.create_string_buffer(max(fb, 1))
        rev_buf = ctypes.create_string_buffer(max(rb, 1))

        lib.fit_copy_data_c(
            handle,
            fwd_starts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            rev_starts.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            fwd_shoe.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            fwd_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            rev_off.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            fwd_buf,
            rev_buf,
        )
    finally:
        lib.fit_free_c(handle)

    fwd_str = fwd_buf.raw[:fb].decode("ascii")
    rev_str = rev_buf.raw[:rb].decode("ascii")
    fo_l = fwd_off.tolist()
    ro_l = rev_off.tolist()
    fs_l = fwd_starts.tolist()
    rs_l = rev_starts.tolist()
    sh_l = fwd_shoe.tolist()

    fitted_fwd: dict[int, tuple[tuple[float, float], str, float]] = {}
    fitted_rev: dict[int, tuple[tuple[float, float], str, float]] = {}
    for i, ch in enumerate(chains):
        cid = ch.chain_id
        s_val = float(sh_l[i])
        fitted_fwd[cid] = ((fs_l[i][0], fs_l[i][1]), fwd_str[fo_l[i] : fo_l[i + 1]], s_val)
        fitted_rev[cid] = ((rs_l[i][0], rs_l[i][1]), rev_str[ro_l[i] : ro_l[i + 1]], -s_val)

    cnt = Counter()
    for idx_k, name in enumerate(("L", "A", "Q", "C")):
        if int(cmd4[idx_k]) > 0:
            cnt[name] = int(cmd4[idx_k])
    return fitted_fwd, fitted_rev, cnt


def dt_filter_guided_cpp(
    img: np.ndarray,
    guide: np.ndarray,
    wall: np.ndarray,
    *,
    sigma_s: float,
    sigma_r: float,
    alpha_b: float,
    n_iters: int = 3,
) -> np.ndarray | None:
    lib = _get_dll()
    if lib is None or not hasattr(lib, "dt_filter_guided_c"):
        return None
    img_c = np.ascontiguousarray(img, dtype=np.float32)
    squeeze_out = img_c.ndim == 2
    if squeeze_out:
        img_c = img_c[:, :, None]
    g_c = np.ascontiguousarray(guide, dtype=np.float32)
    if g_c.ndim == 2:
        g_c = g_c[:, :, None]
    w_c = np.ascontiguousarray(wall, dtype=np.float32)
    h, w, c_img = img_c.shape
    c_guide = g_c.shape[2]
    out = np.empty((h, w, c_img), dtype=np.float32)
    lib.dt_filter_guided_c(
        img_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        g_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        w_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        int(h), int(w), int(c_img), int(c_guide),
        float(sigma_s), float(sigma_r), float(alpha_b), int(n_iters),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return out[:, :, 0] if squeeze_out else out


def v5_2d_clean_shock_cpp(
    comp: np.ndarray,
    bnd_2x: np.ndarray,
    lc_2x: np.ndarray,
    skel: np.ndarray,
    pat: float,
    *,
    n_iters: int = 3,
) -> np.ndarray | None:
    lib = _get_dll()
    if lib is None or not hasattr(lib, "v5_2d_clean_shock_c"):
        return None
    c_c = np.ascontiguousarray(comp, dtype=np.float32)
    b_c = np.ascontiguousarray(bnd_2x, dtype=np.float32)
    l_c = np.ascontiguousarray(lc_2x, dtype=np.float32)
    s_c = np.ascontiguousarray(skel.astype(np.uint8), dtype=np.uint8)
    h, w = c_c.shape[:2]
    out = np.empty((h, w, 3), dtype=np.float32)
    lib.v5_2d_clean_shock_c(
        c_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        b_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        l_c.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        s_c.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        int(h), int(w), float(pat), int(n_iters),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
    )
    return out

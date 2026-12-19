"""Lumina-IMTVec · Subpixel-Vec Studio v3.3.1 WebUI Server (`python -B webui.py --port 8092`).

Zero-framework multithreaded HTTP server built on Python standard library `ThreadingHTTPServer`:
  - V5 Two-Stage Line-Boundary CNN + Lightweight ONNX Adaptive Meta-Parameter Predictor (`1.37 KB`)
  - 4 Pure Flat-Color Stepped Gradient Tiers (`low` 低 / `medium` 中 / `high` 高 / `ultra` 极致)
  - Native Lumina Layer Studio top-level flat `<path>` output + byte-fast-strip anti-seam underlay
  - 1-click pure zero-stroke Lumina 3D SVG export (`?pure_fill=1`) & topological wireframe (`?mode=wireframe`)
  - Persistent history (`data/jobs.json`) + non-blocking GitHub release notifier (`KasoluINT/Lumina-IMTVec`)
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from email.parser import BytesParser
from email.policy import default as email_default_policy
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import re
import threading
import time
from urllib.parse import parse_qs, urlparse
import uuid

import numpy as np
from PIL import Image

from core.subpixel_accel_cpp import is_cpp_available
from core.svg_render import render_svg_rgba
from core.updater import (
    RELEASE_BUILD,
    check_remote_update,
    get_install_status,
    start_incremental_update,
)
from core.vectorizer import COLOR_TIERS, vectorize_image_subpixel

HERE = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("LIMTVEC_DATA") or os.environ.get("LBVEC_DATA") or (HERE / "data"))
UP_DIR = DATA_DIR / "uploads"
OUT_DIR = DATA_DIR / "outputs"
JOBS_FILE = DATA_DIR / "jobs.json"
INDEX_HTML = HERE / "index.html"
ASSETS_DIR = HERE / "assets"

UP_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

PARENT_PROJECT = "Lumina-IMTVec"
SUBPROJECT_NAME = "Lumina-Subpixel-Vec"
RELEASE_VERSION = "3.3.1"
GITHUB_REPO = "KasoluINT/Lumina-IMTVec"
_VALID_JOB_ID_RE = re.compile(r"^[A-Za-z0-9_-]{4,64}$")

MAX_UPLOAD_BYTES = 100 * 1024 * 1024
THUMB_PX = 240
VOLATILE_KEYS = ("progress", "stage")

jobs: OrderedDict[str, dict] = OrderedDict()
jobs_lock = threading.Lock()
worker_sem = threading.Semaphore(1)
_server_ref: dict[str, object] = {"server": None, "host": "127.0.0.1", "port": 8092}


def _has_active_jobs() -> bool:
    with jobs_lock:
        return any(str(rec.get("status") or "") in ("running", "queued") for rec in jobs.values())


def _check_remote_update(*, force: bool = False) -> dict[str, object]:
    return check_remote_update(RELEASE_VERSION, GITHUB_REPO, current_build=RELEASE_BUILD, force=force)


def _request_server_restart() -> None:
    srv = _server_ref.get("server")
    if srv is not None:
        try:
            srv.shutdown()  # type: ignore[attr-defined]
            return
        except Exception:
            pass
    os._exit(0)


def _detect_onnx_providers() -> list[str]:
    try:
        import onnxruntime as ort

        return list(ort.get_available_providers())
    except Exception:
        return ["CPUExecutionProvider"]


def _save_jobs_locked() -> None:
    tmp = JOBS_FILE.with_suffix(".tmp")
    clean = {jid: {k: v for k, v in rec.items() if k not in VOLATILE_KEYS} for jid, rec in jobs.items()}
    payload = json.dumps(clean, ensure_ascii=False, indent=2)
    tmp.write_text(payload, encoding="utf-8")
    for attempt in range(5):
        try:
            os.replace(tmp, JOBS_FILE)
            return
        except PermissionError:
            time.sleep(0.03 * (attempt + 1))
    JOBS_FILE.write_text(payload, encoding="utf-8")
    try:
        tmp.unlink(missing_ok=True)
    except OSError:
        pass


def _load_jobs() -> None:
    if not JOBS_FILE.is_file():
        return
    dirty = False
    try:
        raw = json.loads(JOBS_FILE.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            for raw_jid, rec in raw.items():
                jid = str(raw_jid or "").strip()
                if not jid or not isinstance(rec, dict):
                    dirty = True
                    continue
                src_exists = _VALID_JOB_ID_RE.fullmatch(jid) is not None and (UP_DIR / f"{jid}.source").is_file()
                svg_exists = _VALID_JOB_ID_RE.fullmatch(jid) is not None and (OUT_DIR / f"{jid}.svg").is_file()
                if not src_exists:
                    dirty = True
                    continue
                fname = str(rec.get("filename") or "").strip()
                # Prune corrupted/legacy ghost entries (no filename AND no rendered SVG)
                if not fname and not svg_exists:
                    dirty = True
                    continue
                if rec.get("id") != jid:
                    rec["id"] = jid
                    dirty = True
                if not fname:
                    rec["filename"] = f"{jid}.png"
                    dirty = True
                status = str(rec.get("status") or "").strip()
                if status in ("running", "queued"):
                    rec["status"] = "error"
                    rec["error"] = "服务重启中断，请点击重算或删除"
                    dirty = True
                elif status == "done" and not svg_exists:
                    rec["status"] = "error"
                    rec["error"] = "矢量输出已丢失，请点击重算或删除"
                    dirty = True
                jobs[jid] = rec
            if dirty:
                _save_jobs_locked()
    except Exception:
        pass


def _update_job(jid: str, **kw) -> None:
    with jobs_lock:
        if jid not in jobs:
            return
        jobs[jid].update(kw)
        if set(kw) - set(VOLATILE_KEYS):
            _save_jobs_locked()


def _image_has_alpha(im: Image.Image) -> bool:
    bands = im.getbands()
    return ("A" in bands) or ("a" in bands) or (im.info.get("transparency") is not None)


def _make_thumb(src_path: Path, dst_path: Path) -> None:
    try:
        with Image.open(src_path) as im:
            if _image_has_alpha(im):
                rgba = im.convert("RGBA")
                bg = Image.new("RGBA", rgba.size, (245, 247, 250, 255))
                rgb = Image.alpha_composite(bg, rgba).convert("RGB")
            else:
                rgb = im.convert("RGB")
            rgb.thumbnail((THUMB_PX, THUMB_PX), Image.Resampling.LANCZOS)
            rgb.save(dst_path, format="JPEG", quality=88)
    except Exception:
        pass


def _strip_gap_filler(svg_text: str) -> str:
    """Instantly strip display-only gap-filler strokes & group wrappers for pure zero-stroke Lumina/CAD 3D export."""
    out = re.sub(r'\s*<g id="gap-filler"[^>]*>.*?</g>', "", svg_text, flags=re.DOTALL)
    out = re.sub(r'\s*<path\b[^>]*\bclass="[^"]*\bqq3d-gap-filler\b[^"]*"[^>]*/>', "", out)
    # Unwrap `<g id="planar-fills">` if present so output is strictly top-level `<path>` for Lumina fast parser
    out = re.sub(r'\s*<g id="planar-fills"[^>]*>\s*', "\n", out)
    out = re.sub(r'\s*</g>\s*</svg>', "\n</svg>", out)
    return out


def _to_wireframe_svg(svg_text: str) -> str:
    """Convert planar SVG (grouped or top-level Lumina format) into a crisp topological shared-boundary wireframe."""
    base = re.sub(r'\s*<g id="gap-filler"[^>]*>.*?</g>', "", svg_text, flags=re.DOTALL)
    base = re.sub(r'\s*<path\b[^>]*\bclass="[^"]*\bqq3d-gap-filler\b[^"]*"[^>]*/>', "", base)
    base = re.sub(r'\s*<rect\b[^>]*\bclass="[^"]*\bgrad-overlay\b[^"]*"[^>]*/>', "", base)
    base = re.sub(r'\s*<path\b[^>]*\bfill="url\(#ov-glow-[^"]+\)"[^>]*/>', "", base)
    base = re.sub(r"\s*<defs>.*?</defs>", "", base, flags=re.DOTALL)
    base = re.sub(r'\sclip-path="url\(#[^"]+\)"', "", base)
    if 'id="planar-fills"' in base:
        base = re.sub(
            r'<g id="planar-fills"[^>]*>',
            '<g id="planar-fills" fill="rgba(56,189,248,0.06)" stroke="#38bdf8" stroke-width="0.65" vector-effect="non-scaling-stroke">',
            base,
            count=1,
        )
        base = re.sub(r'\sfill="[^"]*"', "", base)
        base = re.sub(r'\sstroke="none"', "", base)
    else:
        base = re.sub(r'\sfill="[^"]*"', ' fill="rgba(56,189,248,0.06)"', base)
        base = re.sub(
            r'\sstroke="none"',
            ' stroke="#38bdf8" stroke-width="0.65" vector-effect="non-scaling-stroke"',
            base,
        )
    return base


def _decode_multipart_filename(raw_name: str) -> str:
    """Repair UTF-8 filenames mojibaked via latin-1 by HTTP/MIME header parsers."""
    try:
        repaired = raw_name.encode("latin-1").decode("utf-8")
        if repaired:
            return repaired
    except (UnicodeEncodeError, UnicodeDecodeError):
        pass
    return raw_name


def _parse_multipart(content_type: str, body: bytes) -> tuple[dict[str, str], dict[str, tuple[str, bytes]]]:
    fields: dict[str, str] = {}
    files: dict[str, tuple[str, bytes]] = {}
    raw = b"Content-Type: " + content_type.encode("utf-8", errors="ignore") + b"\r\nMIME-Version: 1.0\r\n\r\n" + body
    msg = BytesParser(policy=email_default_policy).parsebytes(raw)
    if not msg.is_multipart():
        return fields, files
    for part in msg.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if not name:
            continue
        filename = part.get_filename()
        payload = part.get_payload(decode=True) or b""
        if filename is not None:
            files[str(name)] = (_decode_multipart_filename(str(filename)), payload)
        else:
            fields[str(name)] = payload.decode("utf-8", errors="replace").strip()
    return fields, files


def _run_vectorize_job(jid: str, src_path: Path, params: dict) -> None:
    with worker_sem:
        with jobs_lock:
            if jid not in jobs or not src_path.is_file():
                return
        _update_job(jid, status="running", progress=0.02, stage="进入亚像素引擎队列...")
        try:
            weights_dir = HERE / "weights"
            if not (weights_dir / "line_boundary_v5.onnx").is_file() and not (
                weights_dir / "boundary_contour_v4.onnx"
            ).is_file():
                raise RuntimeError(
                    "当前目录缺少 weights/ 模型权重文件：请确认未直接解压启动增量补丁包；"
                    "已安装旧版用户请运行 apply_patch.bat 覆盖旧目录，全新安装请下载完整包 Lumina-IMTVec-v"
                    + RELEASE_VERSION
                    + "-windows.zip。"
                )

            def _on_prog(p: float, msg: str) -> None:
                _update_job(jid, progress=round(float(p), 3), stage=msg)

            res = vectorize_image_subpixel(
                src_path,
                color_tier=str(params.get("color_tier", "high")),
                target_colors=params.get("target_colors"),
                tol=params.get("tol"),
                preprocess_mode=str(params.get("preprocess_mode", "auto")),
                gap_filler_width=float(params.get("gap_filler_width", 1.0)),
                min_region_area=float(params.get("min_region_area") or 0.0),
                gradient_mode=str(params.get("gradient_mode", "solid")),
                output_profile=str(params.get("output_profile", "auto")),
                auto_params=str(params.get("auto_params", "model")),
                max_grad_rmse=params.get("max_grad_rmse"),
                auto_matting=bool(params.get("auto_matting", False)),
                matting_remove_holes=bool(params.get("matting_remove_holes", True)),
                matting_tol=float(params.get("matting_tol") or 24.0),
                outer_border_width=float(params.get("outer_border_width") or 0.0),
                outer_border_color=str(params.get("outer_border_color") or "#ffffff"),
                progress_cb=_on_prog,
            )

            with jobs_lock:
                if jid not in jobs:
                    return

            svg_out = OUT_DIR / f"{jid}.svg"
            svg_out.write_text(res.svg_text, encoding="utf-8")

            # Rasterize 1x PNG preview & compute exact PSNR vs original
            _on_prog(0.97, "计算画质 PSNR 与生成预览...")
            png_out = OUT_DIR / f"{jid}.png"
            ren_rgba = render_svg_rgba(res.svg_text, width=res.width, height=res.height)
            Image.fromarray(ren_rgba, mode="RGBA").save(png_out, format="PNG")
            _make_thumb(png_out, OUT_DIR / f"{jid}.thumb.jpg")

            with Image.open(src_path) as im_orig:
                if _image_has_alpha(im_orig):
                    bg = Image.new("RGBA", im_orig.size, (255, 255, 255, 255))
                    orig_rgb = np.asarray(Image.alpha_composite(bg, im_orig.convert("RGBA")).convert("RGB"), dtype=np.float32)
                else:
                    orig_rgb = np.asarray(im_orig.convert("RGB"), dtype=np.float32)
            # Composite transparent SVG render over matching white backdrop for accurate PSNR
            if res.has_transparency or bool(np.any(ren_rgba[:, :, 3] < 255)):
                ren_a = ren_rgba[:, :, 3:4].astype(np.float32) * (1.0 / 255.0)
                ren_rgb = ren_rgba[:, :, :3].astype(np.float32) * ren_a + 255.0 * (1.0 - ren_a)
            else:
                ren_rgb = ren_rgba[:, :, :3].astype(np.float32)
            mse = float(np.mean((orig_rgb - ren_rgb) ** 2))
            psnr_db = round(float(10.0 * np.log10((255.0 ** 2) / max(mse, 1e-6))), 2)

            _update_job(
                jid,
                status="done",
                progress=1.0,
                stage="完成",
                width=res.width,
                height=res.height,
                n_regions=res.n_regions,
                n_chains=res.n_chains,
                n_colors=res.n_colors,
                cmd_counts=res.cmd_counts,
                n_linear_grads=res.n_linear_grads,
                n_radial_grads=res.n_radial_grads,
                preprocess_used=res.preprocess_used,
                patina_score=round(res.patina_score, 3),
                svg_kb=round(len(res.svg_text.encode("utf-8")) / 1024.0, 1),
                seconds=round(res.seconds, 2),
                psnr_db=psnr_db,
                cpp_accelerated=res.cpp_accelerated,
                has_transparency=res.has_transparency,
                matting_used=res.matting_used,
                outer_border_width=res.outer_border_width,
                outer_border_color=res.outer_border_color,
                error="",
            )
        except Exception as exc:
            _update_job(jid, status="error", progress=0.0, stage="失败", error=str(exc))


class StudioHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:
        return

    def _send_bytes(self, code: int, body: bytes, ctype: str, extra_headers: dict[str, str] | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        if not extra_headers or not any(k.lower() == "cache-control" for k in extra_headers):
            self.send_header("Cache-Control", "no-store")
        if extra_headers:
            for k, v in extra_headers.items():
                self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _send_json(self, code: int, obj: object) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._send_bytes(code, data, "application/json; charset=utf-8")

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            if INDEX_HTML.is_file():
                self._send_bytes(200, INDEX_HTML.read_bytes(), "text/html; charset=utf-8")
            else:
                self._send_bytes(404, b"index.html not found", "text/plain")
            return

        if path == "/favicon.ico":
            ico = ASSETS_DIR / "icon.ico"
            if ico.is_file():
                self._send_bytes(200, ico.read_bytes(), "image/x-icon")
            else:
                self._send_bytes(404, b"", "image/x-icon")
            return

        if path.startswith("/assets/"):
            fname = Path(path).name
            f = ASSETS_DIR / fname
            if f.is_file():
                ct = mimetypes.guess_type(f.name)[0] or "application/octet-stream"
                self._send_bytes(200, f.read_bytes(), ct)
            else:
                self._send_bytes(404, b"not found", "text/plain")
            return

        if path == "/api/info":
            self._send_json(
                200,
                {
                    "parent_project": PARENT_PROJECT,
                    "subproject_name": SUBPROJECT_NAME,
                    "release_version": RELEASE_VERSION,
                    "release_build": RELEASE_BUILD,
                    "github_repo": GITHUB_REPO,
                    "cpp_available": is_cpp_available(),
                    "onnx_providers": _detect_onnx_providers(),
                    "tiers": COLOR_TIERS,
                },
            )
            return

        if path == "/api/check_update":
            force = (qs.get("force") or ["0"])[0] in ("1", "true", "yes")
            self._send_json(200, _check_remote_update(force=force))
            return

        if path == "/api/update_status":
            self._send_json(200, get_install_status())
            return

        if path == "/api/jobs":
            with jobs_lock:
                items = [{**rec, "id": str(rec.get("id") or jid)} for jid, rec in reversed(list(jobs.items()))]
            self._send_json(200, {"jobs": items})
            return

        if path == "/api/status":
            jid = (qs.get("id") or [""])[0]
            with jobs_lock:
                rec = dict(jobs[jid]) if jid in jobs else None
            if rec is None:
                self._send_json(404, {"error": "job not found"})
            else:
                self._send_json(200, rec)
            return

        if path.startswith("/file/"):
            parts = [p for p in path.split("/") if p]
            if len(parts) != 3:
                self._send_bytes(404, b"bad file path", "text/plain")
                return
            _, jid, kind = parts
            if not _VALID_JOB_ID_RE.fullmatch(jid):
                self._send_bytes(400, b"invalid job id", "text/plain")
                return

            if kind == "source":
                fp = UP_DIR / f"{jid}.source"
                if not fp.is_file():
                    self._send_bytes(404, b"source missing", "text/plain")
                    return
                with jobs_lock:
                    fname = str((jobs.get(jid) or {}).get("filename") or "image.png")
                ct = mimetypes.guess_type(fname)[0] or "image/png"
                self._send_bytes(200, fp.read_bytes(), ct, {"Cache-Control": "private, max-age=3600"})
                return

            if kind == "thumb":
                fp = OUT_DIR / f"{jid}.thumb.jpg"
                if not fp.is_file():
                    src = UP_DIR / f"{jid}.source"
                    if src.is_file():
                        _make_thumb(src, fp)
                if fp.is_file():
                    self._send_bytes(200, fp.read_bytes(), "image/jpeg")
                else:
                    self._send_bytes(404, b"thumb missing", "text/plain")
                return

            if kind == "svg":
                fp = OUT_DIR / f"{jid}.svg"
                if not fp.is_file():
                    self._send_bytes(404, b"svg missing", "text/plain")
                    return
                txt = fp.read_text(encoding="utf-8")
                mode = (qs.get("mode") or [""])[0]
                pure_fill = (qs.get("pure_fill") or ["0"])[0] == "1"
                dl = (qs.get("download") or ["0"])[0] == "1"
                if mode == "wireframe":
                    txt = _to_wireframe_svg(txt)
                elif pure_fill:
                    txt = _strip_gap_filler(txt)
                hdrs = {} if dl else {"Cache-Control": "private, max-age=3600"}
                if dl:
                    with jobs_lock:
                        stem = Path(str((jobs.get(jid) or {}).get("filename") or jid)).stem
                    suffix = "_purefill.svg" if pure_fill else ".svg"
                    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", stem) + suffix
                    hdrs["Content-Disposition"] = f'attachment; filename="{safe_name}"'
                self._send_bytes(200, txt.encode("utf-8"), "image/svg+xml; charset=utf-8", hdrs)
                return

            if kind == "png":
                fp = OUT_DIR / f"{jid}.png"
                svg_fp = OUT_DIR / f"{jid}.svg"
                scale = int((qs.get("scale") or ["1"])[0] or "1")
                scale = max(1, min(3, scale))
                dl = (qs.get("download") or ["0"])[0] == "1"
                hdrs = {} if dl else {"Cache-Control": "private, max-age=3600"}
                if dl:
                    with jobs_lock:
                        stem = Path(str((jobs.get(jid) or {}).get("filename") or jid)).stem
                    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", stem) + f"_{scale}x.png"
                    hdrs["Content-Disposition"] = f'attachment; filename="{safe_name}"'
                if scale == 1 and fp.is_file():
                    self._send_bytes(200, fp.read_bytes(), "image/png", hdrs)
                    return
                if svg_fp.is_file():
                    with jobs_lock:
                        rec = jobs.get(jid) or {}
                        w = int(rec.get("width") or 1024)
                        h = int(rec.get("height") or 1024)
                    rgba = render_svg_rgba(svg_fp.read_text(encoding="utf-8"), width=w * scale, height=h * scale)
                    import io

                    buf = io.BytesIO()
                    Image.fromarray(rgba, mode="RGBA").save(buf, format="PNG")
                    self._send_bytes(200, buf.getvalue(), "image/png", hdrs)
                    return
                self._send_bytes(404, b"png missing", "text/plain")
                return

        self._send_bytes(404, b"not found", "text/plain")

    def _handle_delete_job(self, parsed) -> None:
        qs = parse_qs(parsed.query)
        jid = (qs.get("id") or [""])[0].strip()
        if not jid:
            self._send_json(400, {"error": "missing id"})
            return
        with jobs_lock:
            existed = jid in jobs
            if existed:
                jobs.pop(jid, None)
                _save_jobs_locked()
        valid_fs_id = _VALID_JOB_ID_RE.fullmatch(jid) is not None
        if not existed and not valid_fs_id:
            self._send_json(400, {"error": "invalid id"})
            return
        if valid_fs_id:
            for p in (
                UP_DIR / f"{jid}.source",
                OUT_DIR / f"{jid}.svg",
                OUT_DIR / f"{jid}.png",
                OUT_DIR / f"{jid}.thumb.jpg",
            ):
                try:
                    p.unlink(missing_ok=True)
                except OSError:
                    pass
        self._send_json(200, {"ok": True, "id": jid})

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/api/delete_job":
            clen = int(self.headers.get("Content-Length") or "0")
            if 0 < clen <= 4096:
                _ = self.rfile.read(clen)
            self._handle_delete_job(parsed)
            return
        if parsed.path == "/api/apply_incremental_update":
            clen = int(self.headers.get("Content-Length") or "0")
            if 0 < clen <= 4096:
                _ = self.rfile.read(clen)
            ok, payload = start_incremental_update(
                HERE,
                current_version=RELEASE_VERSION,
                github_repo=GITHUB_REPO,
                host=str(_server_ref.get("host") or "127.0.0.1"),
                port=int(_server_ref.get("port") or 8092),
                has_running_jobs=_has_active_jobs,
                on_restart_ready=_request_server_restart,
                current_build=RELEASE_BUILD,
            )
            self._send_json(200 if ok else 409, payload)
            return
        if parsed.path != "/api/vectorize":
            self._send_json(404, {"error": "unknown endpoint"})
            return

        clen = int(self.headers.get("Content-Length") or "0")
        if clen <= 0 or clen > MAX_UPLOAD_BYTES:
            self._send_json(413, {"error": "invalid upload size"})
            return
        body = self.rfile.read(clen)
        ctype = self.headers.get("Content-Type") or ""

        fields: dict[str, str] = {}
        files: dict[str, tuple[str, bytes]] = {}
        if "multipart/form-data" in ctype:
            fields, files = _parse_multipart(ctype, body)
        elif "application/json" in ctype:
            try:
                raw_j = json.loads(body.decode("utf-8"))
                if isinstance(raw_j, dict):
                    fields = {str(k): str(v) for k, v in raw_j.items() if v is not None}
            except Exception:
                pass

        def _opt_int(k: str) -> int | None:
            v = fields.get(k, "").strip()
            return int(v) if v else None

        def _opt_float(k: str) -> float | None:
            v = fields.get(k, "").strip()
            return float(v) if v else None

        def _opt_bool(k: str, default: bool = False) -> bool:
            if k not in fields:
                return default
            v = fields.get(k, "").strip().lower()
            if not v:
                return default
            return v in ("1", "true", "yes", "on")

        params = {
            "color_tier": fields.get("color_tier") or "high",
            "target_colors": _opt_int("target_colors"),
            "tol": _opt_float("tol"),
            "preprocess_mode": fields.get("preprocess_mode") or "auto",
            "gradient_mode": fields.get("gradient_mode") or "solid",
            "output_profile": fields.get("output_profile") or "auto",
            "auto_params": fields.get("auto_params") or "model",
            "gap_filler_width": float(fields.get("gap_filler_width") or "1.0"),
            "min_region_area": float(fields.get("min_region_area") or "0.0"),
            "max_grad_rmse": _opt_float("max_grad_rmse"),
            "auto_matting": _opt_bool("auto_matting", False),
            "matting_remove_holes": _opt_bool("matting_remove_holes", True),
            "matting_tol": float(fields.get("matting_tol") or "24.0"),
            "outer_border_width": max(0.0, min(60.0, float(fields.get("outer_border_width") or "0.0"))),
            "outer_border_color": str(fields.get("outer_border_color") or "#ffffff").strip(),
        }

        re_jid = fields.get("reprocess_job_id", "").strip()
        if re_jid and _VALID_JOB_ID_RE.fullmatch(re_jid) and (UP_DIR / f"{re_jid}.source").is_file():
            src_path = UP_DIR / f"{re_jid}.source"
            with jobs_lock:
                old_rec = jobs.get(re_jid) or {}
                fname = str(old_rec.get("filename") or f"{re_jid}.png")
            jid = uuid.uuid4().hex[:16]
            new_src = UP_DIR / f"{jid}.source"
            new_src.write_bytes(src_path.read_bytes())
        else:
            finfo = files.get("file") or files.get("image")
            if finfo is None or not finfo[1]:
                self._send_json(400, {"error": "请上传图片文件"})
                return
            fname, fbytes = finfo
            jid = uuid.uuid4().hex[:16]
            new_src = UP_DIR / f"{jid}.source"
            new_src.write_bytes(fbytes)
            # Validate image readability
            try:
                with Image.open(new_src) as im:
                    im.verify()
            except Exception:
                new_src.unlink(missing_ok=True)
                self._send_json(400, {"error": "无法识别的图像格式"})
                return

        _make_thumb(new_src, OUT_DIR / f"{jid}.thumb.jpg")
        rec = {
            "id": jid,
            "filename": Path(fname).name,
            "created_at": int(time.time()),
            "status": "queued",
            "progress": 0.0,
            "stage": "等待处理...",
            "params": params,
        }
        with jobs_lock:
            jobs[jid] = rec
            _save_jobs_locked()

        t = threading.Thread(target=_run_vectorize_job, args=(jid, new_src, params), daemon=True)
        t.start()
        self._send_json(200, {"id": jid, "status": "queued"})

    def do_DELETE(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path != "/api/job":
            self._send_json(404, {"error": "unknown endpoint"})
            return
        clen = int(self.headers.get("Content-Length") or "0")
        if 0 < clen <= 4096:
            _ = self.rfile.read(clen)
        self._handle_delete_job(parsed)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Lumina-IMTVec · Subpixel-Vec Studio WebUI")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8092)
    ap.add_argument("--check-only", action="store_true", help="Verify runtime environment and exit")
    args = ap.parse_args(argv)

    cpp_ok = is_cpp_available()
    if args.check_only:
        print(f"[CHECK-OK] Lumina-IMTVec Subpixel-Vec v{RELEASE_VERSION} | C++17={cpp_ok}", flush=True)
        return 0

    _load_jobs()
    srv = ThreadingHTTPServer((args.host, args.port), StudioHandler)
    _server_ref["server"] = srv
    _server_ref["host"] = args.host
    _server_ref["port"] = args.port
    print(
        f"[Lumina-IMTVec · Subpixel-Vec v{RELEASE_VERSION} ({RELEASE_BUILD})] "
        f"Listening on http://{args.host}:{args.port} | C++17={cpp_ok}",
        flush=True,
    )
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        srv.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

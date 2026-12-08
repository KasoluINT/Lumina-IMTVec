"""Lumina-Bezier-Vec Web Studio Server (`python -B webui.py --port 8092`).

Zero-dependency multithreaded HTTP server built on Python 3.11+ `ThreadingHTTPServer`:
  - Subprocess worker isolation (`core.worker`) keeps `/api/status` & `/file` sub-millisecond responsive;
  - Live SVG layer & topology wireframe inspection (`?layer=ink|color|wireframe`);
  - Built-in showcase sample gallery + persistent `/data/jobs.json` history across restarts.
"""
from __future__ import annotations

import argparse
from collections import Counter, OrderedDict
from email.parser import BytesParser
from email.policy import default as email_default_policy
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import mimetypes
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import threading
import time
from urllib.parse import parse_qs, urlparse
import uuid
import xml.etree.ElementTree as ET

from PIL import Image

HERE = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("LBVEC_DATA") or (HERE / "data"))
UP_DIR = DATA_DIR / "uploads"
OUT_DIR = DATA_DIR / "outputs"
JOBS_FILE = DATA_DIR / "jobs.json"
INDEX_HTML = HERE / "index.html"
V4_ONNX = HERE / "weights" / "boundary_contour_v4.onnx"
PREP_ONNX = HERE / "weights" / "preprocess" / "realcugan_pro_denoise3x_2x.onnx"
CPP_DLL = HERE / "core" / "_field_tracer_cpp.dll"

UP_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)

NS_SVG = "http://www.w3.org/2000/svg"
ET.register_namespace("", NS_SVG)

VERSION = "4.5.5"
RELEASE_VERSION = "2.1.5"
GITHUB_REPO = "KasoluINT/Lumina-IMTVec"
_UPDATE_CACHE_TTL = 600.0
_update_cache_lock = threading.Lock()
_update_cache: dict[str, object] = {"ts": 0.0, "data": None}


def _parse_semver(v: str) -> tuple[int, ...]:
    nums = re.findall(r"\d+", str(v or ""))
    return tuple(int(x) for x in nums[:4]) if nums else (0,)


def _check_remote_update() -> dict[str, object]:
    now = time.time()
    with _update_cache_lock:
        if _update_cache["data"] is not None and (now - float(_update_cache["ts"])) < _UPDATE_CACHE_TTL:
            return dict(_update_cache["data"])  # type: ignore[arg-type]

    result: dict[str, object] = {
        "ok": False,
        "current_version": RELEASE_VERSION,
        "latest_version": RELEASE_VERSION,
        "has_update": False,
        "release_url": f"https://github.com/{GITHUB_REPO}/releases/latest",
        "release_name": "",
    }
    try:
        import urllib.request
        req = urllib.request.Request(
            f"https://api.github.com/repos/{GITHUB_REPO}/releases/latest",
            headers={
                "Accept": "application/vnd.github+json",
                "User-Agent": f"Lumina-IMTVec/{RELEASE_VERSION}",
            },
        )
        with urllib.request.urlopen(req, timeout=4.0) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
        tag = str(payload.get("tag_name") or "").strip()
        latest_v = tag.lstrip("vV")
        if latest_v:
            has_upd = _parse_semver(latest_v) > _parse_semver(RELEASE_VERSION)
            result = {
                "ok": True,
                "current_version": RELEASE_VERSION,
                "latest_version": latest_v,
                "has_update": has_upd,
                "release_url": str(payload.get("html_url") or result["release_url"]),
                "release_name": str(payload.get("name") or tag),
            }
    except Exception:
        pass

    with _update_cache_lock:
        _update_cache["ts"] = now
        _update_cache["data"] = dict(result)
    return result
THUMB_PX = 220
MAX_UPLOAD_BYTES = 100 * 1024 * 1024
VOLATILE_KEYS = ("progress", "stage")

BUILTIN_SAMPLES = [
    {
        "key": "hope",
        "title": "THE HOPE 塔罗牌",
        "subtitle": "精细手绘长线 + 切面星徽",
        "src": HERE / "outputs" / "M4_V4_Cavities" / "Group3_Real_Illustrations" / "real_15" / "source.png",
        "seed_svg": HERE / "outputs" / "GoldenBench" / "P4" / "R03_real_15_hope.svg",
        "seed_png": HERE / "outputs" / "GoldenBench" / "P4" / "R03_real_15_hope.png",
    },
    {
        "key": "real_1",
        "title": "水彩紫发贴纸",
        "subtitle": "无重叠水彩分阶 + 彩线睫毛",
        "src": HERE / "outputs" / "M4_V4_Cavities" / "Group3_Real_Illustrations" / "real_1" / "source.png",
        "seed_svg": HERE / "outputs" / "GoldenBench" / "P4" / "R01_real_1_watercolor.svg",
        "seed_png": HERE / "outputs" / "GoldenBench" / "P4" / "R01_real_1_watercolor.png",
    },
    {
        "key": "real_14",
        "title": "群猫插画与肉垫",
        "subtitle": "复杂多色闭合线 + 粉色肉垫岛",
        "src": HERE / "outputs" / "M4_V4_Cavities" / "Group3_Real_Illustrations" / "real_14" / "source.png",
        "seed_svg": HERE / "outputs" / "GoldenBench" / "P4" / "R02_real_14_cats.svg",
        "seed_png": HERE / "outputs" / "GoldenBench" / "P4" / "R02_real_14_cats.png",
    },
    {
        "key": "g9_card",
        "title": "深底描边徽章",
        "subtitle": "深底亮线对称精确提取",
        "src": HERE / "outputs" / "M3_Cavities" / "Group2_Outlined_G8_G9" / "G9_white_card" / "source.png",
        "seed_svg": HERE / "outputs" / "GoldenBench" / "P4" / "O07_g9_white_dark_card.svg",
        "seed_png": HERE / "outputs" / "GoldenBench" / "P4" / "O07_g9_white_dark_card.png",
    },
]

jobs: OrderedDict[str, dict] = OrderedDict()
jobs_lock = threading.Lock()
worker_sem = threading.Semaphore(1)


def _save_jobs_locked() -> None:
    tmp = JOBS_FILE.with_suffix(".tmp")
    clean = {jid: {k: v for k, v in rec.items() if k not in VOLATILE_KEYS} for jid, rec in jobs.items()}
    tmp.write_text(json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, JOBS_FILE)


def _update_job(jid: str, **kw) -> None:
    with jobs_lock:
        if jid not in jobs:
            return
        jobs[jid].update(kw)
        if set(kw) - set(VOLATILE_KEYS):
            _save_jobs_locked()


def _make_thumb(jid: str, *, overwrite: bool = False) -> Path | None:
    dst = OUT_DIR / f"{jid}.thumb.jpg"
    if dst.is_file() and not overwrite:
        return dst
    src = OUT_DIR / f"{jid}.png"
    if not src.is_file():
        src = UP_DIR / f"{jid}.source"
    if not src.is_file():
        return None
    try:
        with Image.open(src) as im:
            if im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info):
                rgba = im.convert("RGBA")
                bg = Image.new("RGBA", rgba.size, (240, 239, 235, 255))
                im_rgb = Image.alpha_composite(bg, rgba).convert("RGB")
            else:
                im_rgb = im.convert("RGB")
            im_rgb.thumbnail((THUMB_PX, THUMB_PX), Image.Resampling.LANCZOS)
            im_rgb.save(dst, "JPEG", quality=86)
        return dst
    except OSError:
        return None


def _inspect_svg_quick(svg_text: str) -> dict:
    ink_p = svg_text.count('data-layer="ink"')
    col_p = svg_text.count('data-layer="color"')
    tot_p = svg_text.count("<path")
    hexes = [m.lower() for m in re.findall(r'fill="(#[0-9a-fA-F]{6})"', svg_text)]
    pal = [hx for hx, _ in Counter(hexes).most_common(20)]
    c_cnt = len(re.findall(r"C[-0-9.]", svg_text))
    l_cnt = len(re.findall(r"L[-0-9.]", svg_text))
    return {
        "paths": tot_p,
        "ink_paths": ink_p,
        "color_paths": col_p,
        "colors": len(set(hexes)),
        "palette": pal,
        "cubic_c": c_cnt,
        "line_l": l_cnt,
    }


def _seed_showcase_if_empty() -> None:
    """Populate initial history strip from existing verified M5 outputs on very first launch."""
    if JOBS_FILE.is_file():
        return
    now = time.time()
    for idx, item in enumerate(reversed(BUILTIN_SAMPLES[:3])):
        src_p: Path = item["src"]
        svg_p: Path = item["seed_svg"]
        png_p: Path = item["seed_png"]
        if not (src_p.is_file() and svg_p.is_file() and png_p.is_file()):
            continue
        jid = uuid.uuid5(uuid.NAMESPACE_DNS, f"lumina-bezier-seed-{item['key']}").hex
        shutil.copyfile(src_p, UP_DIR / f"{jid}.source")
        shutil.copyfile(svg_p, OUT_DIR / f"{jid}.svg")
        shutil.copyfile(png_p, OUT_DIR / f"{jid}.png")
        _make_thumb(jid)
        with Image.open(src_p) as im:
            w, h = im.size
        svg_txt = svg_p.read_text(encoding="utf-8", errors="ignore")
        info = _inspect_svg_quick(svg_txt)
        ts = now - (3 - idx) * 60
        jobs[jid] = {
            "status": "done",
            "name": f"{item['title']}.png",
            "created": ts,
            "finished": ts + 11.5,
            "svg": f"/file/{jid}.svg",
            "png": f"/file/{jid}.png",
            "width": w,
            "height": h,
            "bytes": svg_p.stat().st_size,
            "seconds": 11.8,
            "mode": "layered-color",
            "zero_overlap": True,
            "version": VERSION,
            "params": {"tol": 0.34, "gradients": True, "islands": True, "transparent": False},
            "request": {"mode": "layered-color", "tol": 0.34, "gradients": True, "islands": True, "transparent": False},
            **info,
        }
    with jobs_lock:
        _save_jobs_locked()


def _load_jobs() -> None:
    _seed_showcase_if_empty()
    if not JOBS_FILE.is_file():
        return
    try:
        raw = json.loads(JOBS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    for jid, rec in sorted(raw.items(), key=lambda kv: kv[1].get("created", 0)):
        if rec.get("status") in ("queued", "running"):
            rec.update(status="interrupted", error="服务已重启，任务中断（可点击重试）")
        jobs[jid] = rec
    with jobs_lock:
        _save_jobs_locked()


def _queue_ahead(jid: str) -> int:
    with jobs_lock:
        waiting = [k for k, v in jobs.items() if v.get("status") == "queued"]
    return waiting.index(jid) if jid in waiting else 0


def _run_conversion_job(jid: str, req_cfg: dict) -> None:
    src_p = UP_DIR / f"{jid}.source"
    svg_p = OUT_DIR / f"{jid}.svg"
    png_p = OUT_DIR / f"{jid}.png"
    hm_p = OUT_DIR / f"{jid}.heatmap.png"

    try:
        if not src_p.is_file():
            raise RuntimeError("找不到上传的原始图片")

        cmd = [
            sys.executable, "-B", "-m", "core.worker",
            "--image", str(src_p),
            "--out", str(svg_p),
            "--preview", str(png_p),
            "--heatmap", str(hm_p),
            "--mode", str(req_cfg.get("mode", "layered-color")),
            "--tol", str(req_cfg.get("tol", 0.34)),
            "--preprocess", str(req_cfg.get("preprocess", "auto")),
            "--gradients", "1" if req_cfg.get("gradients", True) else "0",
            "--islands", "1" if req_cfg.get("islands", True) else "0",
            "--transparent", "1" if req_cfg.get("transparent", False) else "0",
            "--force-fallback", "1" if req_cfg.get("force_fallback", False) else "0",
            "--target-colors", str(req_cfg.get("target_colors", 128)),
            "--grad-scope", str(req_cfg.get("grad_scope", "large")),
            "--grad-max-line", str(req_cfg.get("grad_max_line", 36)),
            "--ink-min", str(req_cfg.get("ink_min", 1.4)),
            "--ink-max", str(req_cfg.get("ink_max", 3.3)),
            "--osc-span", str(req_cfg.get("osc_span", 10.0)),
        ]
        if V4_ONNX.is_file():
            cmd += ["--weights", str(V4_ONNX)]

        with worker_sem:
            _update_job(jid, status="running", started=time.time(), progress=0.03, stage="启动 25 通道矢量化工作进程")
            env = dict(os.environ)
            env["PYTHONIOENCODING"] = "utf-8"
            env["LBVEC_USE_CPP"] = "1" if req_cfg.get("use_cpp", True) else "0"
            proc = subprocess.Popen(
                cmd,
                cwd=str(HERE),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
            result: dict = {}
            assert proc.stdout is not None
            for line in proc.stdout:
                if line.startswith("#PROGRESS "):
                    parts = line.rstrip("\r\n").split(" ", 2)
                    if len(parts) == 3:
                        try:
                            _update_job(jid, progress=round(min(0.98, float(parts[1])), 4), stage=parts[2].strip())
                        except ValueError:
                            pass
                elif line.startswith("#RESULT "):
                    try:
                        result = json.loads(line[len("#RESULT "):])
                    except ValueError:
                        result = {}
            proc.wait()
            err_txt = (proc.stderr.read() if proc.stderr else "") or ""
            if proc.returncode != 0 or not svg_p.is_file():
                raise RuntimeError(err_txt.strip()[-420:] or f"子进程异常退出 (code={proc.returncode})")

            _make_thumb(jid, overwrite=True)
            _update_job(
                jid,
                status="done",
                progress=1.0,
                stage="完成",
                finished=time.time(),
                version=VERSION,
                svg=f"/file/{jid}.svg",
                **({"png": f"/file/{jid}.png"} if png_p.is_file() else {}),
                **({"heatmap": f"/file/{jid}.heatmap.png"} if hm_p.is_file() else {}),
                width=result.get("width"),
                height=result.get("height"),
                paths=result.get("paths", 0),
                ink_paths=result.get("ink_paths", 0),
                color_paths=result.get("color_paths", 0),
                cubic_c=result.get("cubic_c", 0),
                line_l=result.get("line_l", 0),
                colors=result.get("colors", 0),
                palette=result.get("palette", []),
                background_hex=result.get("background_hex", "#ffffff"),
                grad_bands=result.get("grad_bands", 0),
                islands=result.get("islands", 0),
                preprocess_mode=result.get("preprocess_mode", req_cfg.get("preprocess", "auto")),
                preprocess_used=result.get("preprocess_used", "off"),
                patina_score=result.get("patina_score", 0.0),
                head_ink_valid=bool(result.get("head_ink_valid", True)),
                fallback_reason=str(result.get("fallback_reason", "ok")),
                vector_snapped_chains=int(result.get("vector_snapped_chains", 0)),
                zero_overlap=bool(result.get("zero_overlap", True)),
                bytes=result.get("bytes") or svg_p.stat().st_size,
                seconds=result.get("seconds", 0.0),
                mode=result.get("mode", req_cfg.get("mode")),
                params=result.get("params", req_cfg),
            )
    except Exception as exc:
        _update_job(jid, status="error", error=str(exc)[:500])


def _transform_svg_layer_view(svg_path: Path, layer: str) -> str:
    """Generate live filtered SVG (`ink`, `color`, or diagnostic `wireframe`) without touching disk SVG."""
    root = ET.fromstring(svg_path.read_text(encoding="utf-8"))
    if layer == "ink":
        for g in list(root):
            gid = g.get("id", "")
            if gid in ("background-layer", "lighting-overlay"):
                root.remove(g)
            elif gid == "filled-shapes":
                for p in list(g):
                    if p.get("data-layer") != "ink":
                        g.remove(p)
        return ET.tostring(root, encoding="unicode")

    if layer == "color":
        for g in list(root):
            if g.get("id") == "filled-shapes":
                for p in list(g):
                    if p.get("data-layer") != "color":
                        g.remove(p)
        return ET.tostring(root, encoding="unicode")

    if layer == "wireframe":
        # Crisp CAD-style topological wireframe: light blueprint sheet + vivid cyan color seams + orange ink contours
        try:
            vw = float(root.get("width", "800"))
            vh = float(root.get("height", "800"))
        except ValueError:
            vw, vh = 800.0, 800.0
        sw_col = f"{max(0.85, min(vw, vh) / 520.0):.2f}"
        sw_ink = f"{max(1.15, min(vw, vh) / 380.0):.2f}"
        for g in list(root):
            gid = g.get("id", "")
            if gid == "lighting-overlay":
                root.remove(g)
            elif gid == "background-layer":
                g.clear()
                ET.SubElement(g, f"{{{NS_SVG}}}rect", {
                    "x": "0", "y": "0", "width": str(int(vw)), "height": str(int(vh)), "fill": "#f8fafc",
                })
            elif gid == "filled-shapes":
                for p in list(g):
                    ly = p.get("data-layer", "color")
                    if ly == "ink":
                        p.set("fill", "#fed7aa")
                        p.set("fill-opacity", "0.32")
                        p.set("stroke", "#ea580c")
                        p.set("stroke-width", sw_ink)
                    else:
                        p.set("fill-opacity", "0.10")
                        p.set("stroke", "#0284c7")
                        p.set("stroke-width", sw_col)
        return ET.tostring(root, encoding="unicode")

    return svg_path.read_text(encoding="utf-8")


def _ensure_heatmap_on_demand(jid: str) -> Path | None:
    hm_p = OUT_DIR / f"{jid}.heatmap.png"
    if hm_p.is_file():
        return hm_p
    src_p = UP_DIR / f"{jid}.source"
    if not src_p.is_file() or not V4_ONNX.is_file():
        return None
    try:
        from core.boundary_net_v4 import infer_v4_field_onnx
        from core.layered_channel_health import validate_and_calibrate_v4_field
        from core.layered_vec import _save_v4_diagnostic_heatmap
        from core.pipeline import _normalize_input_rgb

        rgb = _normalize_input_rgb(src_p)
        chk = validate_and_calibrate_v4_field(infer_v4_field_onnx(rgb, V4_ONNX))
        v4 = chk.field
        _save_v4_diagnostic_heatmap(
            rgb, v4.boundary, v4.ink_edge, v4.corner, v4.junction, hm_p,
            head_ink_valid=chk.head_ink_valid,
        )
        return hm_p if hm_p.is_file() else None
    except Exception:
        return None


def _hardware_health() -> dict:
    providers: list[str] = []
    try:
        import onnxruntime as ort
        providers = list(ort.get_available_providers())
    except Exception:
        pass

    gpu_name = None
    try:
        res = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=1.8,
        )
        if res.returncode == 0 and res.stdout.strip():
            parts = [x.strip() for x in res.stdout.splitlines()[0].split(",")]
            if len(parts) >= 3:
                gpu_name = f"{parts[0]} ({float(parts[2])/1024:.1f}/{float(parts[1])/1024:.1f} GB 空闲)"
    except Exception:
        pass

    accel = "CUDA" if "CUDAExecutionProvider" in providers else ("DirectML" if "DmlExecutionProvider" in providers else "CPU")
    return {
        "status": "ok",
        "version": VERSION,
        "v4_onnx": V4_ONNX.is_file(),
        "prep_onnx": PREP_ONNX.is_file(),
        "cpp_tracer": CPP_DLL.is_file(),
        "accel": accel,
        "gpu": gpu_name,
        "providers": providers,
    }


def _parse_multipart_form(headers, body: bytes) -> tuple[dict[str, str], dict[str, tuple[str, bytes]]]:
    ctype = headers.get("Content-Type", "")
    raw_msg = f"Content-Type: {ctype}\r\nMIME-Version: 1.0\r\n\r\n".encode("latin-1") + body
    msg = BytesParser(policy=email_default_policy).parsebytes(raw_msg)
    fields: dict[str, str] = {}
    files: dict[str, tuple[str, bytes]] = {}
    if msg.is_multipart():
        for part in msg.iter_parts():
            cd = part.get("Content-Disposition", "")
            if "form-data" not in cd:
                continue
            name = part.get_param("name", header="content-disposition")
            fname = part.get_param("filename", header="content-disposition")
            payload = part.get_payload(decode=True) or b""
            if not name:
                continue
            if fname is not None:
                files[name] = (fname, payload)
            else:
                fields[name] = payload.decode("utf-8", errors="replace")
    return fields, files


class StudioRequestHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args) -> None:
        # Quiet clean single-line logging, skipping 1Hz status polling noise
        if args and isinstance(args[0], str) and ("/api/status/" in args[0] or "/healthz" in args[0]):
            return
        sys.stderr.write(f"[WebStudio] {self.address_string()} - {fmt % args}\n")

    def _send_json(self, obj: dict, status: int = 200) -> None:
        raw = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_bytes(
        self,
        data: bytes,
        content_type: str,
        *,
        status: int = 200,
        cache: str = "no-cache",
        download_name: str | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", cache)
        if download_name:
            safe_ascii = re.sub(r"[^A-Za-z0-9._-]", "_", download_name)
            self.send_header("Content-Disposition", f'attachment; filename="{safe_ascii}"')
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path
        qs = parse_qs(parsed.query)

        if path in ("/", "/index.html"):
            if not INDEX_HTML.is_file():
                return self._send_json({"error": "index.html missing"}, 404)
            return self._send_bytes(INDEX_HTML.read_bytes(), "text/html; charset=utf-8")

        if path == "/favicon.ico":
            ico = HERE / "assets" / "icon.ico"
            if ico.is_file():
                return self._send_bytes(ico.read_bytes(), "image/x-icon", cache="public, max-age=86400")
            return self._send_json({"error": "not found"}, 404)

        if path.startswith("/assets/"):
            rel = path[len("/assets/"):]
            if "/" not in rel and "\\" not in rel:
                ap = HERE / "assets" / rel
                if ap.is_file():
                    mime = mimetypes.guess_type(ap.name)[0] or "application/octet-stream"
                    return self._send_bytes(ap.read_bytes(), mime, cache="public, max-age=86400")
            return self._send_json({"error": "not found"}, 404)

        if path == "/healthz":
            return self._send_json(_hardware_health())

        if path == "/api/samples":
            items = [
                {
                    "key": s["key"],
                    "title": s["title"],
                    "subtitle": s["subtitle"],
                    "url": f"/sample/{s['key']}",
                }
                for s in BUILTIN_SAMPLES
                if s["src"].is_file()
            ]
            return self._send_json({"items": items})

        if path.startswith("/sample/"):
            key = path[len("/sample/"):]
            match = next((s for s in BUILTIN_SAMPLES if s["key"] == key and s["src"].is_file()), None)
            if not match:
                return self._send_json({"error": "示例不存在"}, 404)
            return self._send_bytes(match["src"].read_bytes(), "image/png", cache="public, max-age=3600")

        if path == "/api/jobs":
            try:
                limit = min(max(int(qs.get("limit", ["24"])[0]), 1), 200)
                offset = max(int(qs.get("offset", ["0"])[0]), 0)
            except ValueError:
                limit, offset = 24, 0
            with jobs_lock:
                all_items = list(reversed(jobs.items()))
                page = all_items[offset : offset + limit]
                out_list = [
                    {
                        "id": jid,
                        "retry": bool(rec.get("request")),
                        "thumb": f"/thumb/{jid}" if (rec.get("png") or (UP_DIR / f"{jid}.source").is_file()) else None,
                        **{
                            k: rec.get(k)
                            for k in (
                                "status", "name", "png", "svg", "mode", "seconds",
                                "paths", "ink_paths", "color_paths", "error", "created",
                            )
                        },
                    }
                    for jid, rec in page
                ]
            return self._send_json({"items": out_list, "total": len(all_items), "offset": offset})

        if path.startswith("/api/status/"):
            jid = path[len("/api/status/"):]
            with jobs_lock:
                rec = dict(jobs[jid]) if jid in jobs else None
            if not rec:
                return self._send_json({"error": "任务不存在"}, 404)
            if rec.get("status") == "queued":
                rec["ahead"] = _queue_ahead(jid)
            elif rec.get("status") == "running":
                rec["elapsed"] = round(time.time() - float(rec.get("started", time.time())), 1)
            return self._send_json(rec)

        if path == "/api/check_update":
            return self._send_json(_check_remote_update())

        if path.startswith("/thumb/"):
            jid = path[len("/thumb/"):]
            if not re.fullmatch(r"[0-9a-f]{32}", jid):
                return self._send_json({"error": "invalid id"}, 404)
            tp = _make_thumb(jid)
            if not tp:
                return self._send_json({"error": "no thumb"}, 404)
            return self._send_bytes(tp.read_bytes(), "image/jpeg", cache="public, max-age=86400")

        if path.startswith("/file/"):
            fname = path[len("/file/"):]
            if Path(fname).name != fname or not fname.endswith((".svg", ".png", ".source")):
                return self._send_json({"error": "forbidden"}, 404)
            if fname.endswith(".heatmap.png"):
                jid = fname[:-len(".heatmap.png")]
                hm_p = _ensure_heatmap_on_demand(jid)
                if not hm_p:
                    return self._send_json({"error": "热力图尚未生成"}, 404)
                return self._send_bytes(hm_p.read_bytes(), "image/png")

            fp = (UP_DIR if fname.endswith(".source") else OUT_DIR) / fname
            if not fp.is_file():
                return self._send_json({"error": "文件不存在"}, 404)

            is_dl = qs.get("download", ["0"])[0] == "1"
            layer = qs.get("layer", [""])[0].strip()
            if fname.endswith(".svg") and layer in ("ink", "color", "wireframe"):
                svg_out = _transform_svg_layer_view(fp, layer).encode("utf-8")
                dl_name = f"{fp.stem}_{layer}.svg" if is_dl else None
                return self._send_bytes(svg_out, "image/svg+xml; charset=utf-8", download_name=dl_name)

            if fname.endswith(".source"):
                with Image.open(fp) as im:
                    fmt = (im.format or "PNG").lower()
                mime = f"image/{'jpeg' if fmt == 'jpg' else fmt}"
            elif fname.endswith(".svg"):
                mime = "image/svg+xml; charset=utf-8"
            else:
                mime = "image/png"
            return self._send_bytes(fp.read_bytes(), mime, download_name=fname if is_dl else None)

        return self._send_json({"error": "not found"}, 404)

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        path = parsed.path

        if path == "/api/process":
            clen = int(self.headers.get("Content-Length", "0") or "0")
            if clen <= 0 or clen > MAX_UPLOAD_BYTES:
                return self._send_json({"error": "图片大小无效或超过 100 MB 上限"}, 400)
            body = self.rfile.read(clen)
            fields, files = _parse_multipart_form(self.headers, body)
            if "image" not in files or not files["image"][1]:
                return self._send_json({"error": "请先选择或粘贴一张图片"}, 400)

            orig_name, raw_bytes = files["image"]
            try:
                with Image.open(io_bytes := __import__("io").BytesIO(raw_bytes)) as im:
                    w, h = im.size
                    if w * h > 40_000_000:
                        return self._send_json({"error": "图片总像素超过 40 MP 上限"}, 400)
            except Exception:
                return self._send_json({"error": "无法解析该图片格式（支持 PNG / JPG / WebP）"}, 400)

            mode = fields.get("mode", "layered-color").strip()
            if mode not in ("layered-color", "flat-cel", "ink-lineart"):
                mode = "layered-color"
            try:
                tol = float(fields.get("tol", "0.34"))
                tol = min(max(tol, 0.16), 0.80)
            except ValueError:
                tol = 0.34

            preprocess = fields.get("preprocess", "auto").strip().lower()
            if preprocess not in ("auto", "off", "light", "heavy", "cel_flat"):
                preprocess = "auto"

            try:
                target_colors = int(fields.get("target_colors", "128"))
            except ValueError:
                target_colors = 128
            target_colors = max(48, min(256, target_colors))

            grad_scope = fields.get("grad_scope", "large").strip().lower()
            if grad_scope not in ("medium", "large", "aggressive"):
                grad_scope = "large"

            try:
                grad_max_line = int(fields.get("grad_max_line", "36"))
            except ValueError:
                grad_max_line = 36
            grad_max_line = max(0, min(300, grad_max_line))

            try:
                ink_min = float(fields.get("ink_min", "1.4"))
            except ValueError:
                ink_min = 1.4
            ink_min = round(max(0.4, min(6.0, ink_min)), 2)

            try:
                ink_max = float(fields.get("ink_max", "3.3"))
            except ValueError:
                ink_max = 3.3
            ink_max = round(max(ink_min, min(10.0, ink_max)), 2)

            try:
                osc_span = float(fields.get("osc_span", "10.0"))
            except ValueError:
                osc_span = 10.0
            osc_span = round(max(0.0, min(30.0, osc_span)), 2)

            req_cfg = {
                "mode": mode,
                "tol": round(tol, 2),
                "preprocess": preprocess,
                "gradients": fields.get("gradients", "1") == "1",
                "islands": fields.get("islands", "1") == "1",
                "transparent": fields.get("transparent", "0") == "1",
                "use_cpp": fields.get("use_cpp", "1") == "1",
                "force_fallback": fields.get("force_fallback", "0") == "1",
                "target_colors": target_colors,
                "grad_scope": grad_scope,
                "grad_max_line": grad_max_line,
                "ink_min": ink_min,
                "ink_max": ink_max,
                "osc_span": osc_span,
            }
            jid = uuid.uuid4().hex
            (UP_DIR / f"{jid}.source").write_bytes(raw_bytes)
            with jobs_lock:
                jobs[jid] = {
                    "status": "queued",
                    "name": Path(orig_name or "image.png").name[:120],
                    "created": time.time(),
                    "mode": mode,
                    "request": req_cfg,
                }
                _save_jobs_locked()
            threading.Thread(target=_run_conversion_job, args=(jid, req_cfg), daemon=True).start()
            return self._send_json({"job": jid, "status": "queued"})

        m_retry = re.fullmatch(r"/api/jobs/([0-9a-f]{32})/retry", path)
        if m_retry:
            jid = m_retry.group(1)
            src_p = UP_DIR / f"{jid}.source"
            with jobs_lock:
                rec = jobs.get(jid)
                if not rec:
                    return self._send_json({"error": "任务不存在"}, 404)
                if rec.get("status") in ("queued", "running"):
                    return self._send_json({"error": "任务正在执行中"}, 409)
                req_cfg = rec.get("request")
                if not req_cfg or not src_p.is_file():
                    return self._send_json({"error": "缺少原始图片或配置，无法重试"}, 409)
                for k in ("error", "svg", "png", "heatmap", "started", "finished", "seconds", "paths"):
                    rec.pop(k, None)
                rec.update(status="queued", created=time.time())
                jobs.move_to_end(jid)
                _save_jobs_locked()
            threading.Thread(target=_run_conversion_job, args=(jid, req_cfg), daemon=True).start()
            return self._send_json({"job": jid, "status": "queued"})

        return self._send_json({"error": "not found"}, 404)

    def do_DELETE(self) -> None:
        m_del = re.fullmatch(r"/api/jobs/([0-9a-f]{32})", urlparse(self.path).path)
        if not m_del:
            return self._send_json({"error": "not found"}, 404)
        jid = m_del.group(1)
        with jobs_lock:
            rec = jobs.get(jid)
            if not rec:
                return self._send_json({"error": "任务不存在"}, 404)
            if rec.get("status") in ("queued", "running"):
                return self._send_json({"error": "转换进行中，暂不可删除"}, 409)
            jobs.pop(jid, None)
            _save_jobs_locked()
        for fp in (
            UP_DIR / f"{jid}.source",
            OUT_DIR / f"{jid}.svg",
            OUT_DIR / f"{jid}.png",
            OUT_DIR / f"{jid}.thumb.jpg",
            OUT_DIR / f"{jid}.heatmap.png",
        ):
            fp.unlink(missing_ok=True)
        return self._send_json({"ok": True})


def main() -> None:
    ap = argparse.ArgumentParser(description="Lumina-Bezier-Vec Web Studio")
    ap.add_argument("--host", default=os.environ.get("LBVEC_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("LBVEC_PORT", "8092")))
    args = ap.parse_args()

    try:
        from core.field_tracer_cpp import is_cpp_available
        if not is_cpp_available():
            sys.stderr.write("[WebStudio] Info: C++17 kernel unavailable or disabled (LBVEC_USE_CPP=0); using pure-Python fallback.\n")
    except Exception as exc:
        sys.stderr.write(f"[WebStudio] Warning: C++17 kernel check failed ({exc}); using pure-Python fallback.\n")

    _load_jobs()
    hw = _hardware_health()
    print("=" * 62)
    print(f"  Lumina-Bezier-Vec Studio v{VERSION} (25-ch V4 · Zero-Overlap Bézier)")
    print("=" * 62)
    print(f"  URL     : http://{args.host}:{args.port}")
    print(f"  Data    : {DATA_DIR}")
    print(f"  V4 ONNX : {V4_ONNX.name} (ready={hw['v4_onnx']}, C++17={hw['cpp_tracer']})")
    print(f"  Device  : {hw['gpu'] or hw['accel']}")
    print("=" * 62, flush=True)

    srv = ThreadingHTTPServer((args.host, args.port), StudioRequestHandler)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down Web Studio...")
        srv.server_close()


if __name__ == "__main__":
    main()

"""Dual-track GitHub Release updater for Lumina-IMTVec (`incremental` auto-install vs `full` manual upgrade).

Design:
  - Every GitHub Release can optionally attach a tiny static `patch_manifest.json` (~450 B) alongside
    `Lumina-IMTVec-v<ver>-update-patch.zip` (~560 KB, code/UI/DLL without the 28.8 MB ONNX weights)
    and `Lumina-IMTVec-v<ver>-windows.zip` (~29.2 MB full package).
  - **Incremental updates** (`update_type == "incremental"`, compatible `min_incremental_version`,
    same major version, valid `patch_asset` + `patch_sha256`): WebUI exposes a 1-click "一键下载并安装"
    button that downloads directly from GitHub Release CDN, verifies exact SHA-256, rejects Zip-Slip
    and protected paths (`.venv/`, `weights/`, `data/`, `.git/`), skips identical files, stages any
    Windows-locked DLLs as `*.pending`, and spawns a detached helper to finalize & restart `webui.py`.
  - **Full major updates** (`update_type == "full"`, major version bump, incompatible
    `min_incremental_version`, or no `patch_manifest.json`): WebUI displays a non-blocking banner
    directing the user to download the full package manually.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import zipfile
from typing import Callable

RELEASE_BUILD = "20261216.4"

_UPDATE_CACHE_TTL_OK = 600.0
_UPDATE_CACHE_TTL_FAIL = 15.0
_update_cache_lock = threading.Lock()
_update_cache: dict[str, object] = {"ts": 0.0, "ok": False, "data": None}

_install_lock = threading.Lock()
_install_state: dict[str, object] = {
    "state": "idle",  # idle | downloading | verifying | installing | restarting | done | error
    "progress": 0.0,
    "message": "",
    "error": "",
    "target_version": "",
    "target_build": "",
    "updated_files": 0,
    "skipped_files": 0,
    "pending_files": 0,
}

# Strictly forbidden top-level directories/files that an incremental patch may NEVER touch
_PROTECTED_TOP = frozenset({".venv", "venv", "runtime", "weights", "data", ".git", ".tools"})
_SKIP_PATCH_META = frozenset({"apply_patch.bat", "apply_patch.sh", "apply_patch.command", "README_UPDATE.txt", "patch_manifest.json"})
_ALLOWED_TOP_FILES = frozenset(
    {
        ".gitignore",
        "CHANGELOG.md",
        "COMMERCIAL-LICENSE.md",
        "LICENSE",
        "LICENSE-APACHE-2.0",
        "NOTICE",
        "README.md",
        "THIRD_PARTY_LICENSES.md",
        "cli.py",
        "index.html",
        "pyproject.toml",
        "requirements.txt",
        "start_webui.bat",
        "start_webui.command",
        "start_webui.sh",
        "webui.py",
    }
)
_ALLOWED_TOP_DIRS = frozenset({"core", "tests"})
_SAFE_ASSET_RE = re.compile(r"^[A-Za-z0-9._-]+\.zip$")
_SAFE_SHA256_RE = re.compile(r"^[a-fA-F0-9]{64}$")


def parse_semver(v: str) -> tuple[int, int, int, int]:
    nums = [int(x) for x in re.findall(r"\d+", str(v or ""))[:4]]
    while len(nums) < 4:
        nums.append(0)
    return (nums[0], nums[1], nums[2], nums[3])


def parse_build(b: str) -> tuple[int, ...]:
    nums = [int(x) for x in re.findall(r"\d+", str(b or ""))[:6]]
    return tuple(nums) if nums else (0,)


def _sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _fetch_latest_github_release(github_repo: str, current_version: str) -> tuple[str, str, str, str, str]:
    """Try 3 independent GitHub endpoints (redirect -> REST API -> Atom feed) to bypass 60/hr API rate limits.

    Returns `(latest_version, release_url, release_name, tag_name, source)`.
    """
    ua = f"Lumina-IMTVec/{current_version}"
    default_url = f"https://github.com/{github_repo}/releases/latest"

    # 1. Direct /releases/latest HTTP redirect (zero API rate limit, lightweight & reliable)
    try:
        req = urllib.request.Request(default_url, headers={"User-Agent": ua}, method="HEAD")
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            final_url = str(resp.geturl() or "")
        m = re.search(r"/releases/tag/([^/?#]+)", final_url)
        if m:
            tag = m.group(1).strip()
            latest_v = tag.lstrip("vV")
            if latest_v:
                return latest_v, final_url, tag, tag, "redirect"
    except Exception:
        pass

    # 2. GitHub REST API
    try:
        req = urllib.request.Request(
            f"https://api.github.com/repos/{github_repo}/releases/latest",
            headers={"Accept": "application/vnd.github+json", "User-Agent": ua},
        )
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            payload = json.loads(resp.read().decode("utf-8", errors="replace"))
        tag = str(payload.get("tag_name") or "").strip()
        latest_v = tag.lstrip("vV")
        if latest_v:
            return latest_v, str(payload.get("html_url") or default_url), str(payload.get("name") or tag), tag, "api"
    except Exception:
        pass

    # 3. GitHub Releases Atom feed (zero API rate limit XML fallback)
    try:
        req = urllib.request.Request(
            f"https://github.com/{github_repo}/releases.atom",
            headers={"User-Agent": ua},
        )
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            xml_txt = resp.read().decode("utf-8", errors="replace")
        m = re.search(r'href="(https://github\.com/[^"]+/releases/tag/([^"]+))"', xml_txt)
        if m:
            url_tag, tag = m.group(1).strip(), m.group(2).strip()
            latest_v = tag.lstrip("vV")
            if latest_v:
                return latest_v, url_tag, tag, tag, "atom"
    except Exception:
        pass

    return "", default_url, "", "", "none"


def _fetch_patch_manifest(github_repo: str, tag: str, current_version: str) -> dict[str, object] | None:
    """Fetch static `patch_manifest.json` from GitHub Release CDN (zero API rate limit)."""
    if not tag:
        return None
    ua = f"Lumina-IMTVec/{current_version}"
    url = f"https://github.com/{github_repo}/releases/download/{tag}/patch_manifest.json"
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": ua, "Cache-Control": "no-cache", "Pragma": "no-cache"},
        )
        with urllib.request.urlopen(req, timeout=8.0) as resp:
            raw = resp.read(65536)
        obj = json.loads(raw.decode("utf-8"))
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def classify_update(
    current_version: str,
    current_build: str,
    latest_version: str,
    manifest: dict[str, object] | None,
    *,
    tag: str = "",
    release_url: str = "",
    release_name: str = "",
    source: str = "manifest",
) -> dict[str, object]:
    """Pure, deterministic classifier separating `incremental` (in-WebUI auto-install) vs `full` (manual upgrade)."""
    cur_sv = parse_semver(current_version)
    lat_sv = parse_semver(latest_version)
    lat_build = str((manifest or {}).get("build") or "").strip()

    if lat_sv > cur_sv:
        has_update = True
    elif lat_sv == cur_sv and lat_build and parse_build(lat_build) > parse_build(current_build):
        has_update = True
    else:
        has_update = False

    update_kind = "none"
    can_auto_install = False
    patch_asset = ""
    patch_sha256 = ""
    patch_size_kb = 0.0
    summary = str((manifest or {}).get("summary") or "").strip()

    if has_update:
        m_type = str((manifest or {}).get("update_type") or "full").strip().lower()
        m_min = str((manifest or {}).get("min_incremental_version") or "").strip()
        m_asset = str((manifest or {}).get("patch_asset") or "").strip()
        m_sha = str((manifest or {}).get("patch_sha256") or "").strip().lower()
        m_bytes = int((manifest or {}).get("patch_size_bytes") or 0)

        same_major = lat_sv[0] == cur_sv[0]
        min_ok = (not m_min) or (cur_sv >= parse_semver(m_min))
        asset_ok = bool(_SAFE_ASSET_RE.fullmatch(m_asset)) and bool(_SAFE_SHA256_RE.fullmatch(m_sha))

        if m_type == "incremental" and same_major and min_ok and asset_ok:
            update_kind = "incremental"
            can_auto_install = True
            patch_asset = m_asset
            patch_sha256 = m_sha
            patch_size_kb = round(m_bytes / 1024.0, 1) if m_bytes > 0 else 0.0
        else:
            update_kind = "full"
            can_auto_install = False

    return {
        "ok": True,
        "current_version": current_version,
        "current_build": current_build,
        "latest_version": latest_version,
        "latest_build": lat_build,
        "tag_name": tag or f"v{latest_version}",
        "has_update": has_update,
        "update_kind": update_kind,  # "none" | "incremental" | "full"
        "can_auto_install": can_auto_install,
        "patch_asset": patch_asset,
        "patch_sha256": patch_sha256,
        "patch_size_kb": patch_size_kb,
        "summary": summary,
        "release_url": release_url,
        "release_name": release_name,
        "source": source,
    }


def check_remote_update(
    current_version: str,
    github_repo: str,
    *,
    current_build: str = RELEASE_BUILD,
    force: bool = False,
) -> dict[str, object]:
    now = time.time()
    if not force:
        with _update_cache_lock:
            cached = _update_cache["data"]
            ttl = _UPDATE_CACHE_TTL_OK if _update_cache["ok"] else _UPDATE_CACHE_TTL_FAIL
            if cached is not None and (now - float(_update_cache["ts"])) < ttl:
                return dict(cached)  # type: ignore[arg-type]

    default_url = f"https://github.com/{github_repo}/releases/latest"
    result: dict[str, object] = {
        "ok": False,
        "current_version": current_version,
        "current_build": current_build,
        "latest_version": current_version,
        "latest_build": current_build,
        "tag_name": "",
        "has_update": False,
        "update_kind": "none",
        "can_auto_install": False,
        "patch_asset": "",
        "patch_sha256": "",
        "patch_size_kb": 0.0,
        "summary": "",
        "release_url": default_url,
        "release_name": "",
        "source": "none",
    }

    latest_v, rel_url, rel_name, tag, src = _fetch_latest_github_release(github_repo, current_version)
    if latest_v:
        manifest = _fetch_patch_manifest(github_repo, tag, current_version)
        result = classify_update(
            current_version,
            current_build,
            latest_v,
            manifest,
            tag=tag,
            release_url=rel_url,
            release_name=rel_name,
            source=src,
        )

    with _update_cache_lock:
        _update_cache["ts"] = now
        _update_cache["ok"] = bool(result["ok"])
        _update_cache["data"] = dict(result)
    return result


def validate_patch_member(name: str) -> str | None:
    """Validate and normalize a zip member path for incremental patching.

    Returns normalized relative POSIX path if allowed to install, `""` if ignorable metadata/directory,
    or raises `ValueError` on unsafe path traversal / forbidden protected targets.
    """
    raw = str(name or "").replace("\\", "/")
    if not raw or raw.endswith("/"):
        return ""
    if raw.startswith("/") or re.match(r"^[A-Za-z]:", raw):
        raise ValueError(f"Refusing absolute patch entry: {name}")
    parts = [p for p in raw.split("/") if p]
    if any(p in (".", "..") for p in parts):
        raise ValueError(f"Refusing path traversal entry: {name}")

    top = parts[0]
    if top in _PROTECTED_TOP:
        raise ValueError(f"Refusing protected directory entry: {name}")
    if len(parts) == 1 and top in _SKIP_PATCH_META:
        return ""
    if len(parts) == 1:
        if top not in _ALLOWED_TOP_FILES:
            raise ValueError(f"Refusing unexpected root patch file: {name}")
        return top
    if top not in _ALLOWED_TOP_DIRS:
        raise ValueError(f"Refusing unexpected patch directory: {name}")
    if "__pycache__" in parts or parts[-1].endswith((".pyc", ".pyo", ".pdb")):
        return ""
    return "/".join(parts)


def apply_patch_zip_bytes(
    zip_bytes: bytes,
    target_dir: Path,
    *,
    expected_sha256: str = "",
    simulate_locked_rels: set[str] | None = None,
) -> dict[str, object]:
    """Verify SHA-256 + Zip-Slip allowlist, then apply changed files into `target_dir`.

    Files locked by a running Windows process (e.g. `core/_subpixel_accel_cpp.dll`) are staged as
    `<file>.pending` so the post-exit restart helper atomically swaps them before relaunching WebUI.
    """
    actual_sha = _sha256_bytes(zip_bytes).lower()
    if expected_sha256 and actual_sha != expected_sha256.strip().lower():
        raise ValueError(f"增量包 SHA-256 校验失败（期望 {expected_sha256[:12]}…，实际 {actual_sha[:12]}…）")

    root = target_dir.resolve()
    planned: list[tuple[str, bytes]] = []
    with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
        for info in zf.infolist():
            rel = validate_patch_member(info.filename)
            if not rel:
                continue
            dst = (root / rel).resolve()
            try:
                dst.relative_to(root)
            except ValueError as exc:
                raise ValueError(f"Patch entry escapes target root: {info.filename}") from exc
            planned.append((rel, zf.read(info.filename)))

    if not planned:
        raise ValueError("增量更新包为空，未包含可安装文件")

    updated = 0
    skipped = 0
    pending: list[str] = []
    sim_locked = simulate_locked_rels or set()

    for rel, data in planned:
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.is_file() and _sha256_file(dst).lower() == _sha256_bytes(data).lower():
            skipped += 1
            continue

        tmp = dst.with_name(dst.name + ".upd_tmp")
        tmp.write_bytes(data)
        try:
            if rel in sim_locked:
                raise PermissionError("simulated lock")
            os.replace(tmp, dst)
            if os.name != "nt" and rel.endswith((".sh", ".command")):
                try:
                    os.chmod(dst, 0o755)
                except OSError:
                    pass
            updated += 1
        except PermissionError:
            pend = dst.with_name(dst.name + ".pending")
            try:
                os.replace(tmp, pend)
            except Exception:
                tmp.unlink(missing_ok=True)
                raise
            pending.append(rel)

    return {
        "updated": updated,
        "skipped": skipped,
        "pending": pending,
        "sha256": actual_sha,
    }


def _spawn_standalone_updater(
    app_dir: Path,
    stage_dir: Path,
    zip_path: Path,
    expected_sha256: str,
    *,
    host: str,
    port: int,
    old_pid: int,
) -> None:
    """Write & launch a completely independent detached updater script (`run_updater.py`) inside `stage_dir`.

    The standalone process waits until `old_pid` (the old `webui.py`) has 100% exited and released all
    sockets/DLLs, then atomically extracts and replaces ONLY changed whitelisted files while zero
    application processes are running, cleans up `stage_dir`, and relaunches `webui.py`.
    """
    updater_script = stage_dir / "run_updater.py"
    script_body = f"""from __future__ import annotations
import hashlib, os, re, shutil, subprocess, sys, time, zipfile
from pathlib import Path

APP_DIR = Path({str(app_dir)!r}).resolve()
STAGE_DIR = Path({str(stage_dir)!r}).resolve()
ZIP_PATH = Path({str(zip_path)!r}).resolve()
EXPECTED_SHA = {str(expected_sha256).lower()!r}
OLD_PID = {int(old_pid)}
HOST = {str(host)!r}
PORT = {int(port)}

PROTECTED_TOP = {set(_PROTECTED_TOP)!r}
SKIP_META = {set(_SKIP_PATCH_META)!r}
ALLOWED_FILES = {set(_ALLOWED_TOP_FILES)!r}
ALLOWED_DIRS = {set(_ALLOWED_TOP_DIRS)!r}

def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest().lower()

def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with p.open('rb') as f:
        for ch in iter(lambda: f.read(1 << 20), b''):
            h.update(ch)
    return h.hexdigest().lower()

def pid_alive(pid: int) -> bool:
    if os.name == 'nt':
        import ctypes
        h = ctypes.windll.kernel32.OpenProcess(0x100000, False, pid)
        if not h:
            return False
        res = ctypes.windll.kernel32.WaitForSingleObject(h, 0)
        ctypes.windll.kernel32.CloseHandle(h)
        return res == 258
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False

def validate_member(name: str) -> str:
    raw = str(name or '').replace('\\\\', '/')
    if not raw or raw.endswith('/'):
        return ''
    if raw.startswith('/') or re.match(r'^[A-Za-z]:', raw):
        raise ValueError(f'absolute path: {{name}}')
    parts = [p for p in raw.split('/') if p]
    if any(p in ('.', '..') for p in parts):
        raise ValueError(f'path traversal: {{name}}')
    top = parts[0]
    if top in PROTECTED_TOP:
        raise ValueError(f'protected path: {{name}}')
    if len(parts) == 1 and top in SKIP_META:
        return ''
    if len(parts) == 1:
        if top not in ALLOWED_FILES:
            raise ValueError(f'unexpected file: {{name}}')
        return top
    if top not in ALLOWED_DIRS:
        raise ValueError(f'unexpected dir: {{name}}')
    if '__pycache__' in parts or parts[-1].endswith(('.pyc', '.pyo', '.pdb')):
        return ''
    return '/'.join(parts)

def main() -> int:
    # 1. Wait until old webui.py process completely exits and releases DLLs + port
    deadline = time.time() + 15.0
    while time.time() < deadline and pid_alive(OLD_PID):
        time.sleep(0.15)
    time.sleep(0.25)

    # 2. Verify SHA-256 and atomically replace changed files with zero processes holding locks
    raw_zip = ZIP_PATH.read_bytes()
    if EXPECTED_SHA and sha256_bytes(raw_zip) != EXPECTED_SHA:
        raise RuntimeError('SHA-256 mismatch in standalone updater')

    with zipfile.ZipFile(ZIP_PATH, 'r') as zf:
        for info in zf.infolist():
            rel = validate_member(info.filename)
            if not rel:
                continue
            dst = (APP_DIR / rel).resolve()
            dst.relative_to(APP_DIR)
            data = zf.read(info.filename)
            dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.is_file() and sha256_file(dst) == sha256_bytes(data):
                continue
            tmp = dst.with_name(dst.name + '.upd_tmp')
            tmp.write_bytes(data)
            for _ in range(25):
                try:
                    os.replace(tmp, dst)
                    if os.name != 'nt' and rel.endswith(('.sh', '.command')):
                        try:
                            os.chmod(dst, 0o755)
                        except OSError:
                            pass
                    break
                except PermissionError:
                    time.sleep(0.2)
            else:
                tmp.unlink(missing_ok=True)

    # 3. Relaunch updated webui.py cleanly
    cmd = [sys.executable, '-B', str(APP_DIR / 'webui.py'), '--host', HOST, '--port', str(PORT)]
    kw = {{'cwd': str(APP_DIR)}}
    if os.name == 'nt':
        kw['creationflags'] = getattr(subprocess, 'CREATE_NEW_CONSOLE', 0x10) | getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0x200)
    else:
        kw['start_new_session'] = True
    subprocess.Popen(cmd, **kw)

    # 4. Best-effort cleanup of zip (leave directory cleanup harmless)
    try:
        ZIP_PATH.unlink(missing_ok=True)
    except OSError:
        pass
    return 0

if __name__ == '__main__':
    raise SystemExit(main())
"""
    updater_script.write_text(script_body, encoding="utf-8")
    kw: dict[str, object] = {"cwd": str(stage_dir)}
    if os.name == "nt":
        kw["creationflags"] = getattr(subprocess, "DETACHED_PROCESS", 0x8) | getattr(
            subprocess, "CREATE_NEW_PROCESS_GROUP", 0x200
        )
    else:
        kw["start_new_session"] = True
    subprocess.Popen([sys.executable, "-B", str(updater_script)], **kw)  # type: ignore[arg-type]


def get_install_status() -> dict[str, object]:
    with _install_lock:
        return dict(_install_state)


def _set_install_state(**kw: object) -> None:
    with _install_lock:
        _install_state.update(kw)


def start_incremental_update(
    app_dir: Path,
    *,
    current_version: str,
    github_repo: str,
    host: str,
    port: int,
    has_running_jobs: Callable[[], bool],
    on_restart_ready: Callable[[], None],
    current_build: str = RELEASE_BUILD,
) -> tuple[bool, dict[str, object]]:
    """Validate eligibility and launch background download -> SHA-256 verify -> install -> auto-restart."""
    if has_running_jobs():
        return False, {"error": "当前有矢量化任务正在运行，请等待任务完成后再执行自动更新"}

    with _install_lock:
        if _install_state["state"] in ("downloading", "verifying", "installing", "restarting"):
            return True, dict(_install_state)
        _install_state.update(
            state="downloading",
            progress=0.05,
            message="正在检查最新增量更新清单...",
            error="",
            updated_files=0,
            skipped_files=0,
            pending_files=0,
        )

    def _worker() -> None:
        try:
            info = check_remote_update(
                current_version, github_repo, current_build=current_build, force=True
            )
            if not info.get("ok"):
                raise RuntimeError("无法连接 GitHub 获取更新信息，请检查网络")
            if not info.get("has_update"):
                _set_install_state(state="done", progress=1.0, message="当前已是最新版本，无需更新")
                return
            if info.get("update_kind") != "incremental" or not info.get("can_auto_install"):
                raise RuntimeError("当前新版本为全量大版本更新，请前往 GitHub 手动下载完整安装包")

            tag = str(info["tag_name"])
            asset = str(info["patch_asset"])
            sha = str(info["patch_sha256"])
            target_ver = str(info["latest_version"])
            target_bld = str(info.get("latest_build") or "")
            _set_install_state(
                target_version=target_ver,
                target_build=target_bld,
                progress=0.10,
                message=f"正在下载增量更新包 {asset}...",
            )

            dl_url = f"https://github.com/{github_repo}/releases/download/{tag}/{asset}"
            req = urllib.request.Request(dl_url, headers={"User-Agent": f"Lumina-IMTVec/{current_version}"})
            chunks: list[bytes] = []
            with urllib.request.urlopen(req, timeout=45.0) as resp:
                tot = int(resp.headers.get("Content-Length") or 0)
                got = 0
                while True:
                    blk = resp.read(65536)
                    if not blk:
                        break
                    chunks.append(blk)
                    got += len(blk)
                    if tot > 0:
                        pct = 0.10 + 0.55 * min(1.0, got / float(tot))
                        _set_install_state(
                            progress=round(pct, 3),
                            message=f"正在下载增量更新包 ({got / 1024:.0f} / {tot / 1024:.0f} KB)...",
                        )
            zip_bytes = b"".join(chunks)

            _set_install_state(state="verifying", progress=0.70, message="正在校验 SHA-256 与文件安全清单...")
            if has_running_jobs():
                raise RuntimeError("检测到新提交的矢量化任务正在运行，已安全取消本次自动更新")

            # Verify SHA-256 & all zip entries BEFORE exiting or touching any file in app_dir!
            actual_sha = _sha256_bytes(zip_bytes).lower()
            if sha and actual_sha != sha.strip().lower():
                raise ValueError(f"增量包 SHA-256 校验失败（期望 {sha[:12]}…，实际 {actual_sha[:12]}…）")
            n_upd = 0
            n_skip = 0
            root_res = app_dir.resolve()
            with zipfile.ZipFile(io.BytesIO(zip_bytes), "r") as zf:
                for zinfo in zf.infolist():
                    rel = validate_patch_member(zinfo.filename)
                    if not rel:
                        continue
                    dst = (root_res / rel).resolve()
                    dst.relative_to(root_res)
                    data_m = zf.read(zinfo.filename)
                    if dst.is_file() and _sha256_file(dst).lower() == _sha256_bytes(data_m).lower():
                        n_skip += 1
                    else:
                        n_upd += 1
            if n_upd + n_skip == 0:
                raise ValueError("增量更新包为空，未包含可安装文件")

            _set_install_state(state="installing", progress=0.84, message="校验通过，正在交由独立更新进程接管替换...")
            stage_dir = app_dir / "data" / ".update_stage"
            stage_dir.mkdir(parents=True, exist_ok=True)
            zip_stage = stage_dir / "patch.zip"
            zip_stage.write_bytes(zip_bytes)

            _set_install_state(
                state="restarting",
                progress=0.95,
                message=(
                    f"独立更新进程已就绪（将更新 {n_upd} 个文件、跳过 {n_skip} 个未变更文件），正在退出并自动替换重启..."
                ),
                updated_files=n_upd,
                skipped_files=n_skip,
                pending_files=0,
            )

            _spawn_standalone_updater(
                app_dir,
                stage_dir,
                zip_stage,
                actual_sha,
                host=host,
                port=port,
                old_pid=os.getpid(),
            )
            # Allow browser polling request to observe `restarting` before shutting down
            def _delayed_shutdown() -> None:
                time.sleep(0.85)
                on_restart_ready()

            threading.Thread(target=_delayed_shutdown, daemon=True).start()
        except Exception as exc:
            _set_install_state(
                state="error",
                progress=0.0,
                message="增量自动更新失败",
                error=str(exc),
            )

    threading.Thread(target=_worker, daemon=True).start()
    return True, get_install_status()

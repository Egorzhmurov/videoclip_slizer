"""Скрипт сборки портативного приложения YouTubeShorts (.exe для Windows / бинарник для macOS) через PyInstaller."""

from __future__ import annotations

import argparse
import os
import platform
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent
DIST_DIR = ROOT_DIR / "dist"
BUILD_DIR = ROOT_DIR / "build"
VENDOR_FFMPEG_DIR = ROOT_DIR / "vendor" / "ffmpeg"
APP_NAME = "YouTubeShorts"
MIN_WINDOWS_STANDALONE_BYTES = 5 * 1024 * 1024  # 5 MB — real static Windows ffmpeg/ffprobe are tens of MB

_STANDALONE_INSTALL_HINT = (
    "Download a static standalone Windows FFmpeg build (for example, ffmpeg-release-essentials "
    "from https://www.gyan.dev/ffmpeg/builds/ or https://github.com/BtbN/FFmpeg-Builds/releases), "
    "and either place ffmpeg.exe and ffprobe.exe into 'vendor/ffmpeg/' inside the project root "
    "or set the FFMPEG_PATH and FFPROBE_PATH environment variables to the real standalone binaries."
)


def _exe_name(name: str) -> str:
    if os.name == "nt" and not name.lower().endswith(".exe"):
        return f"{name}.exe"
    return name


def _is_chocolatey_shim(path: Path) -> bool:
    """Определяет, находится ли бинарник в папке shim-лаунчеров Chocolatey."""
    parts = [part.lower() for part in path.parts]
    for idx in range(len(parts) - 1):
        if parts[idx] == "chocolatey" and parts[idx + 1] == "bin":
            return True
    return False


def _clean_env_for_standalone_check() -> dict[str, str]:
    """Создаёт минимальное окружение с пустым PATH для проверки автономного запуска бинарника."""
    if os.name == "nt":
        return {
            "PATH": "",
            "SYSTEMROOT": os.environ.get("SYSTEMROOT", r"C:\Windows"),
            "WINDIR": os.environ.get("WINDIR", r"C:\Windows"),
        }
    return {"PATH": ""}


def validate_standalone_binary(
    path: Path,
    name: str,
    *,
    require_min_size: bool | None = None,
) -> Path:
    """Проверяет, что бинарник является полноценным standalone-файлом, а не Chocolatey shim."""
    resolved = path.resolve()
    if not resolved.is_file():
        raise RuntimeError(
            f"Binary '{name}' does not exist at {resolved}. {_STANDALONE_INSTALL_HINT}"
        )

    enforce_win_checks = (os.name == "nt") if require_min_size is None else require_min_size

    if _is_chocolatey_shim(resolved):
        raise RuntimeError(
            f"Refusing to bundle Chocolatey shim for '{name}': {resolved}. "
            f"Chocolatey shims do not work on other machines. {_STANDALONE_INSTALL_HINT}"
        )

    size_bytes = resolved.stat().st_size
    if enforce_win_checks and size_bytes < MIN_WINDOWS_STANDALONE_BYTES:
        size_kb = size_bytes / 1024
        min_mb = MIN_WINDOWS_STANDALONE_BYTES / (1024 * 1024)
        raise RuntimeError(
            f"Refusing to bundle '{name}' at {resolved}: file size is only {size_kb:.1f} KB "
            f"(minimum required for standalone Windows binary is {min_mb:.0f} MB). "
            f"This looks like a shim or stub launcher rather than a real standalone binary. "
            f"{_STANDALONE_INSTALL_HINT}"
        )

    try:
        proc = subprocess.run(
            [str(resolved), "-version"],
            cwd=str(resolved.parent),
            env=_clean_env_for_standalone_check(),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=15,
            check=False,
        )
    except OSError as exc:
        raise RuntimeError(
            f"Failed to execute standalone '{name}' at {resolved} with empty PATH: {exc}. "
            f"{_STANDALONE_INSTALL_HINT}"
        ) from exc

    first_line = (proc.stdout.splitlines()[0] if proc.stdout else "").strip()
    if proc.returncode != 0 or f"{name.lower()} version" not in (proc.stdout or "").lower():
        detail = (proc.stderr or proc.stdout or f"exit code {proc.returncode}").strip()
        raise RuntimeError(
            f"Standalone validation failed for '{name}' at {resolved} (executed with empty PATH): "
            f"{detail}. The binary may depend on external DLLs or be a shim. {_STANDALONE_INSTALL_HINT}"
        )

    size_mb = size_bytes / (1024 * 1024)
    print(f"[OK] Validated standalone {name}: {resolved} ({size_mb:.1f} MB) — {first_line}")
    return resolved


def _search_windows_real_binaries(name: str) -> list[Path]:
    """Ищет настоящие бинарники FFmpeg/FFprobe в реальных каталогах Chocolatey, WinGet и Scoop."""
    if os.name != "nt":
        return []

    exe = _exe_name(name)
    search_roots: list[Path] = []

    choco_root = Path(os.environ.get("ChocolateyInstall", r"C:\ProgramData\chocolatey"))
    if (choco_root / "lib").is_dir():
        for pkg_dir in sorted((choco_root / "lib").glob("ffmpeg*")):
            if pkg_dir.is_dir():
                search_roots.append(pkg_dir)

    local_appdata = os.environ.get("LOCALAPPDATA")
    if local_appdata:
        winget_packages = Path(local_appdata) / "Microsoft" / "WinGet" / "Packages"
        if winget_packages.is_dir():
            for pkg_dir in sorted(winget_packages.glob("*FFmpeg*")):
                if pkg_dir.is_dir():
                    search_roots.append(pkg_dir)

    scoop_bin = Path.home() / "scoop" / "apps" / "ffmpeg" / "current" / "bin"
    if scoop_bin.is_dir():
        search_roots.append(scoop_bin)

    candidates: list[Path] = []
    seen: set[Path] = set()
    for root in search_roots:
        for match in root.rglob(exe):
            if not match.is_file():
                continue
            resolved = match.resolve()
            if resolved in seen or _is_chocolatey_shim(resolved):
                continue
            if resolved.stat().st_size < MIN_WINDOWS_STANDALONE_BYTES:
                continue
            seen.add(resolved)
            candidates.append(resolved)

    candidates.sort(key=lambda p: p.stat().st_size, reverse=True)
    return candidates


def find_standalone_binary(name: str) -> Path:
    """Находит и валидирует полноценный standalone-бинарник ffmpeg/ffprobe для упаковки.

    Приоритет поиска:
      1. Переменная окружения FFMPEG_PATH / FFPROBE_PATH (строгая валидация без тихого фолбэка).
      2. Локальная папка проекта vendor/ffmpeg/ (или vendor/ffmpeg/bin/).
      3. Системный PATH (с автоматическим обходом Chocolatey shim -> реальный пакет в lib/ffmpeg*/).
      4. Реальные директории установки Chocolatey / WinGet / Scoop на Windows.
    """
    exe = _exe_name(name)
    env_var = f"{name.upper()}_PATH"
    explicit_env = os.environ.get(env_var, "").strip()
    if explicit_env:
        print(f"Using explicit {env_var}: {explicit_env}")
        return validate_standalone_binary(Path(explicit_env), name)

    vendor_candidates = (
        VENDOR_FFMPEG_DIR / "bin" / exe,
        VENDOR_FFMPEG_DIR / exe,
    )
    for vendor_path in vendor_candidates:
        if vendor_path.is_file():
            print(f"Using local vendor binary for {name}: {vendor_path}")
            return validate_standalone_binary(vendor_path, name)

    found_in_path = shutil.which(name)
    if found_in_path:
        path_candidate = Path(found_in_path).resolve()
        is_small_win = (
            os.name == "nt" and path_candidate.stat().st_size < MIN_WINDOWS_STANDALONE_BYTES
        )
        if _is_chocolatey_shim(path_candidate) or is_small_win:
            size_kb = path_candidate.stat().st_size / 1024
            print(
                f"[WARN] Detected shim/stub for '{name}' in PATH: {path_candidate} ({size_kb:.1f} KB). "
                "Searching for real standalone binary..."
            )
            real_candidates = _search_windows_real_binaries(name)
            for candidate in real_candidates:
                try:
                    return validate_standalone_binary(candidate, name)
                except RuntimeError:
                    continue
            raise RuntimeError(
                f"Only a shim/stub '{name}' was found in PATH ({path_candidate}, {size_kb:.1f} KB), "
                f"and no standalone binary could be located automatically. {_STANDALONE_INSTALL_HINT}"
            )
        return validate_standalone_binary(path_candidate, name)

    for candidate in _search_windows_real_binaries(name):
        try:
            return validate_standalone_binary(candidate, name)
        except RuntimeError:
            continue

    raise RuntimeError(
        f"Standalone binary '{name}' was not found. {_STANDALONE_INSTALL_HINT}"
    )


def validate_bundled_binaries(app_folder: Path) -> None:
    """Проверяет упакованные ffmpeg/ffprobe внутри итогового бандла с пустым PATH."""
    bin_dirs = (app_folder / "_internal" / "bin", app_folder / "bin")
    for name in ("ffmpeg", "ffprobe"):
        exe = _exe_name(name)
        bundled_path = next((d / exe for d in bin_dirs if (d / exe).is_file()), None)
        if bundled_path is None:
            raise RuntimeError(
                f"Post-build check failed: bundled '{exe}' was not found inside {app_folder}."
            )
        validate_standalone_binary(bundled_path, name)


def build(onefile: bool = False, bundle_ffmpeg: bool = True, make_zip: bool = True) -> Path:
    """Собирает портативное приложение с встроенными index.html, YuNet и FFmpeg."""
    sep = ";" if os.name == "nt" else ":"
    index_html = ROOT_DIR / "web" / "static" / "index.html"
    yunet_model = ROOT_DIR / "models" / "face_detection_yunet_2023mar.onnx"
    icon_path = ROOT_DIR / "assets" / "app.ico"

    if not index_html.is_file():
        raise RuntimeError(f"Missing frontend file: {index_html}")
    if not yunet_model.is_file():
        raise RuntimeError(f"Missing YuNet model: {yunet_model}")

    cmd: list[str] = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--name",
        APP_NAME,
        "--onefile" if onefile else "--onedir",
        "--windowed",
        "--add-data",
        f"{index_html}{sep}web/static",
        "--add-data",
        f"{yunet_model}{sep}models",
        "--hidden-import",
        "yt_dlp",
        "--hidden-import",
        "cv2",
        "--hidden-import",
        "numpy",
    ]

    if os.name == "nt" and icon_path.is_file():
        cmd.extend(["--icon", str(icon_path)])

    if bundle_ffmpeg:
        ffmpeg_path = find_standalone_binary("ffmpeg")
        ffprobe_path = find_standalone_binary("ffprobe")
        print(f"Bundling FFmpeg:  {ffmpeg_path}")
        print(f"Bundling FFprobe: {ffprobe_path}")
        cmd.extend(["--add-binary", f"{ffmpeg_path}{sep}bin"])
        cmd.extend(["--add-binary", f"{ffprobe_path}{sep}bin"])

    cmd.append(str(ROOT_DIR / "main.py"))

    print("Running PyInstaller...")
    subprocess.run(cmd, cwd=str(ROOT_DIR), check=True)

    if onefile:
        ext = ".exe" if os.name == "nt" else ""
        artifact = DIST_DIR / f"{APP_NAME}{ext}"
        print(f"Build complete (onefile): {artifact}")
        return artifact

    app_folder = DIST_DIR / APP_NAME
    if bundle_ffmpeg:
        validate_bundled_binaries(app_folder)

    print(f"Build complete (portable folder): {app_folder}")

    if make_zip:
        sys_tag = "Windows" if os.name == "nt" else ("macOS" if platform.system() == "Darwin" else "Linux")
        zip_path = DIST_DIR / f"{APP_NAME}-{sys_tag}.zip"
        if zip_path.exists():
            zip_path.unlink()
        print(f"Packaging archive: {zip_path} ...")
        with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for file_path in app_folder.rglob("*"):
                if file_path.is_file():
                    arcname = Path(APP_NAME) / file_path.relative_to(app_folder)
                    zf.write(file_path, arcname=str(arcname))
        size_mb = zip_path.stat().st_size / (1024 * 1024)
        print(f"Archive ready: {zip_path} ({size_mb:.1f} MB)")

    if os.name == "nt":
        iscc = _find_iscc()
        iss_file = ROOT_DIR / "installer.iss"
        if iscc and iss_file.is_file():
            print(f"Building Windows Setup wizard with Inno Setup: {iscc}")
            subprocess.run([str(iscc), str(iss_file)], cwd=str(ROOT_DIR), check=True)
            setup_exe = DIST_DIR / f"{APP_NAME}-Setup.exe"
            if setup_exe.is_file():
                setup_mb = setup_exe.stat().st_size / (1024 * 1024)
                print(f"Installer ready: {setup_exe} ({setup_mb:.1f} MB)")
                return setup_exe

    return zip_path if make_zip else app_folder


def _find_iscc() -> Path | None:
    found = shutil.which("iscc") or shutil.which("ISCC")
    if found:
        return Path(found)
    candidates = [
        Path(r"C:\Program Files (x86)\Inno Setup 6\ISCC.exe"),
        Path(r"C:\Program Files\Inno Setup 6\ISCC.exe"),
        Path.home() / "AppData" / "Local" / "Programs" / "Inno Setup 6" / "ISCC.exe",
    ]
    for path in candidates:
        if path.is_file():
            return path
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Build portable YouTubeShorts executable")
    parser.add_argument(
        "--onefile",
        action="store_true",
        help="Build a single self-extracting executable (slower startup than --onedir ZIP)",
    )
    parser.add_argument(
        "--no-ffmpeg",
        action="store_true",
        help="Do not bundle system ffmpeg/ffprobe binaries",
    )
    parser.add_argument(
        "--no-zip",
        action="store_true",
        help="Skip creating a ZIP archive for --onedir build",
    )
    args = parser.parse_args()
    build(onefile=args.onefile, bundle_ffmpeg=not args.no_ffmpeg, make_zip=not args.no_zip)


if __name__ == "__main__":
    main()

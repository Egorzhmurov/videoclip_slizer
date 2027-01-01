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
APP_NAME = "YouTubeShorts"


def _find_binary(name: str) -> Path:
    found = shutil.which(name)
    if not found:
        raise RuntimeError(
            f"System binary '{name}' was not found in PATH. "
            "Install FFmpeg first so it can be bundled into the portable app."
        )
    return Path(found).resolve()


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
        ffmpeg_path = _find_binary("ffmpeg")
        ffprobe_path = _find_binary("ffprobe")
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

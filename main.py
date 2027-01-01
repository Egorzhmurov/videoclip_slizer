"""Точка входа локального приложения YouTube → Шортсы (веб-сервер + нативное десктоп-окно)."""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import sys
import threading
import time
import webbrowser
from dataclasses import replace
from pathlib import Path

from config import IS_FROZEN, AppConfig
from services.cutter import ShortsCutter
from services.downloader import VideoDownloader
from services.face_tracker import FaceTracker
from services.processor import ShortsProcessor
from services.subtitles import SubtitleGenerator
from web.server import ShortsHTTPServer


def _suppress_windows_console_popups() -> None:
    """Гарантирует, что ни один дочерний консольный процесс (ffmpeg/ffprobe/yt-dlp) не откроет чёрное окно."""
    if os.name != "nt":
        return
    create_no_window = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    if not create_no_window:
        return
    orig_popen_init = subprocess.Popen.__init__
    if getattr(orig_popen_init, "_shorts_no_window_patched", False):
        return

    def _patched_init(self: subprocess.Popen, *args: object, **kwargs: object) -> None:
        flags = int(kwargs.get("creationflags", 0) or 0)
        kwargs["creationflags"] = flags | create_no_window
        orig_popen_init(self, *args, **kwargs)  # type: ignore[misc]

    _patched_init._shorts_no_window_patched = True  # type: ignore[attr-defined]
    subprocess.Popen.__init__ = _patched_init  # type: ignore[method-assign]


def _safe_print(msg: str) -> None:
    if sys.stdout is not None:
        try:
            print(msg, flush=True)
        except OSError:
            pass


def create_server(config: AppConfig | None = None) -> ShortsHTTPServer:
    """Инициализирует все компоненты приложения и возвращает готовый HTTP-сервер."""
    app_config = config or AppConfig()
    app_config.ensure_directories()

    downloader = VideoDownloader(
        temp_dir=app_config.temp_download_dir,
        max_height=app_config.max_download_height,
        concurrent_fragments=app_config.download_concurrent_fragments,
        http_chunk_size=app_config.download_http_chunk_size,
        ffmpeg_path=app_config.resolve_binary("ffmpeg"),
    )
    cutter = ShortsCutter(config=app_config)
    subtitles = SubtitleGenerator(config=app_config)
    face_tracker = FaceTracker(config=app_config)
    processor = ShortsProcessor(
        config=app_config,
        downloader=downloader,
        cutter=cutter,
        subtitle_generator=subtitles,
        face_tracker=face_tracker,
    )
    return ShortsHTTPServer(config=app_config, processor=processor)


def _bind_with_fallback_port(config: AppConfig) -> tuple[ShortsHTTPServer, AppConfig]:
    """Привязывается к config.port или автоматически выбирает ближайший свободный порт."""
    last_err: OSError | None = None
    for port_offset in range(20):
        candidate_cfg = replace(config, port=config.port + port_offset)
        try:
            server = create_server(candidate_cfg)
            return server, candidate_cfg
        except OSError as exc:
            last_err = exc
    assert last_err is not None
    raise last_err


def _find_chromium_app_binary() -> Path | None:
    """Ищет встроенный Microsoft Edge или Google Chrome/Brave для запуска чистого окна приложения (--app)."""
    if os.name == "nt":
        program_files = [
            Path(os.environ.get("PROGRAMFILES(X86)", r"C:\Program Files (x86)")),
            Path(os.environ.get("PROGRAMFILES", r"C:\Program Files")),
            Path(os.environ.get("LOCALAPPDATA", "")),
        ]
        rel_candidates = [
            Path("Microsoft/Edge/Application/msedge.exe"),
            Path("Google/Chrome/Application/chrome.exe"),
            Path("BraveSoftware/Brave-Browser/Application/brave.exe"),
        ]
        for root in program_files:
            if not str(root):
                continue
            for rel in rel_candidates:
                candidate = root / rel
                if candidate.is_file():
                    return candidate
        for name in ("msedge.exe", "chrome.exe", "brave.exe"):
            found = shutil.which(name)
            if found:
                return Path(found)
        return None

    if platform.system() == "Darwin":
        mac_candidates = [
            Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"),
            Path("/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge"),
            Path("/Applications/Brave Browser.app/Contents/MacOS/Brave Browser"),
        ]
        for candidate in mac_candidates:
            if candidate.is_file():
                return candidate
        return None

    for name in ("google-chrome", "chromium", "chromium-browser", "microsoft-edge"):
        found = shutil.which(name)
        if found:
            return Path(found)
    return None


def _launch_desktop_app_window(url: str, config: AppConfig) -> subprocess.Popen | None:
    """Открывает отдельное чистое окно приложения (без вкладок и адресной строки)."""
    browser_bin = _find_chromium_app_binary()
    if browser_bin is None:
        return None

    profile_dir = config.base_dir / "app_profile"
    profile_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        str(browser_bin),
        f"--app={url}",
        f"--user-data-dir={profile_dir}",
        "--window-size=1220,860",
        "--no-first-run",
        "--no-default-browser-check",
        "--disable-extensions",
    ]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    try:
        return subprocess.Popen(cmd, creationflags=flags)
    except OSError:
        return None


def _show_error_dialog(title: str, message: str) -> None:
    _safe_print(f"{title}: {message}")
    if os.name == "nt" and IS_FROZEN:
        try:
            import ctypes
            ctypes.windll.user32.MessageBoxW(0, message, title, 0x10)
        except Exception:  # noqa: BLE001
            pass


def _find_running_local_url(config: AppConfig) -> str | None:
    """Проверяет, не запущен ли уже экземпляр приложения на базовом порту."""
    import urllib.request

    url = f"http://{config.host}:{config.port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"{url}/api/status", timeout=0.6) as resp:
            if resp.status == 200:
                return url
    except Exception:  # noqa: BLE001
        return None
    return None


def main() -> None:
    """Запускает локальный сервер и (в режиме приложения) открывает нативное десктоп-окно."""
    _suppress_windows_console_popups()
    base_config = AppConfig()

    open_browser_env = os.environ.get("SHORTS_OPEN_BROWSER")
    should_open_ui = (
        open_browser_env.lower() in {"1", "true", "yes"}
        if open_browser_env is not None
        else IS_FROZEN
    )

    # Если приложение уже работает на порту 8000, просто открываем окно к нему без плодения фоновых копий
    if should_open_ui and IS_FROZEN:
        existing_url = _find_running_local_url(base_config)
        if existing_url:
            if _launch_desktop_app_window(existing_url, base_config) is None:
                try:
                    if os.name == "nt":
                        os.startfile(existing_url)  # type: ignore[attr-defined]
                    else:
                        webbrowser.open(existing_url)
                except Exception:  # noqa: BLE001
                    webbrowser.open(existing_url)
            return

    try:
        server, config = _bind_with_fallback_port(base_config)
    except Exception as exc:  # noqa: BLE001
        _show_error_dialog("YouTube Shorts — Error", f"Failed to start local server:\n{exc}")
        sys.exit(1)

    url = f"http://{config.host}:{config.port}"
    bgm_state = (
        f"active ({config.bgm_path.name}, volume {round(config.bgm_volume * 100)}%)"
        if config.bgm_available
        else f"none (drop an audio track in UI or place {config.bgm_path.name} in app folder)"
    )

    hw_profile = server.processor._cutter.detect_hardware()  # noqa: SLF001
    hw_mode = (
        f"{hw_profile.label} + CPU hybrid"
        if hw_profile.gpu_backend and config.enable_hybrid_gpu_cpu
        else hw_profile.label
    )

    _safe_print("=" * 64)
    _safe_print(f"YouTube -> Shorts server started! (default clips: {config.target_clips_count})")
    _safe_print(f"Open in browser: {url}")
    _safe_print(f"Acceleration:    {hw_mode}")
    _safe_print(f"Face tracking:   {'OpenCV YuNet' if server.processor._face_tracker.is_available() else 'Center crop'}")  # noqa: SLF001
    _safe_print(f"Auto export dir: {config.export_downloads_dir}")
    _safe_print(f"Background BGM:  {bgm_state}")
    _safe_print("=" * 64)

    if should_open_ui:
        server_thread = threading.Thread(target=server.serve_forever, daemon=True)
        server_thread.start()
        time.sleep(0.35)

        launch_t0 = time.monotonic()
        app_proc = _launch_desktop_app_window(url, config)
        if app_proc is not None:
            try:
                app_proc.wait()
                # Если Edge/Chrome передал окно фоновому процессу (Startup Boost), ждём пока окно
                # шлёт heartbeat; через 12 секунд после закрытия окна автоматически завершаем сервер.
                if time.monotonic() - launch_t0 < 2.5:
                    # Если Edge/Chrome передал окно фоновому процессу (Startup Boost), даём щедрый
                    # таймаут (10 минут без активности), чтобы сервер не закрывался во время выбора файла
                    # в Проводнике или при свёрнутом окне.
                    grace_deadline = time.monotonic() + 120.0
                    while server_thread.is_alive():
                        time.sleep(2.0)
                        now = time.monotonic()
                        is_busy = server.processor.get_status().get("is_running", False)
                        if is_busy:
                            continue
                        if server.had_client_connection and (now - server.last_client_activity) > 600.0:
                            break
                        if not server.had_client_connection and now > grace_deadline:
                            break
            except KeyboardInterrupt:
                pass
            finally:
                server.shutdown()
                server.server_close()
            return

        # Фолбэк на системный браузер, если ни Edge, ни Chrome не найдены
        try:
            if os.name == "nt":
                os.startfile(url)  # type: ignore[attr-defined]
            else:
                webbrowser.open(url)
        except Exception:  # noqa: BLE001
            webbrowser.open(url)
        try:
            while server_thread.is_alive():
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            server.shutdown()
            server.server_close()
        return

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        _safe_print("\nStopping server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

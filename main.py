"""Точка входа локального веб-сервиса YouTube → Шортсы (поддержка исходников и .exe/.app)."""

from __future__ import annotations

import os
import sys
import threading
import webbrowser
from dataclasses import replace

from config import IS_FROZEN, AppConfig
from services.cutter import ShortsCutter
from services.downloader import VideoDownloader
from services.face_tracker import FaceTracker
from services.processor import ShortsProcessor
from services.subtitles import SubtitleGenerator
from web.server import ShortsHTTPServer


def create_server(config: AppConfig | None = None) -> ShortsHTTPServer:
    """Инициализирует все компоненты приложения и возвращает готовый HTTP-сервер."""
    app_config = config or AppConfig()
    app_config.ensure_directories()

    downloader = VideoDownloader(
        temp_dir=app_config.temp_download_dir,
        max_height=app_config.max_download_height,
        concurrent_fragments=app_config.download_concurrent_fragments,
        http_chunk_size=app_config.download_http_chunk_size,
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


def main() -> None:
    """Запускает локальный веб-сервер и при запуске из .exe/.app автоматически открывает браузер."""
    base_config = AppConfig()
    try:
        server, config = _bind_with_fallback_port(base_config)
    except Exception as exc:  # noqa: BLE001
        print(f"Failed to start server: {exc}")
        if IS_FROZEN:
            try:
                input("Press Enter to close...")
            except EOFError:
                pass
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

    print("=" * 64)
    print(f"YouTube -> Shorts server started! (default clips: {config.target_clips_count})")
    print(f"Open in browser: {url}")
    print(f"Acceleration:    {hw_mode}")
    print(f"Face tracking:   {'OpenCV YuNet' if server.processor._face_tracker.is_available() else 'Center crop'}")  # noqa: SLF001
    print(f"Auto export dir: {config.export_downloads_dir}")
    print(f"Background BGM:  {bgm_state}")
    print("Close this window or press Ctrl+C to stop")
    print("=" * 64)

    open_browser_env = os.environ.get("SHORTS_OPEN_BROWSER")
    should_open_browser = (
        open_browser_env.lower() in {"1", "true", "yes"}
        if open_browser_env is not None
        else IS_FROZEN
    )
    if should_open_browser:
        def _open_url() -> None:
            try:
                if os.name == "nt":
                    os.startfile(url)  # type: ignore[attr-defined]
                else:
                    webbrowser.open(url)
            except Exception:  # noqa: BLE001
                webbrowser.open(url)

        threading.Timer(0.6, _open_url).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

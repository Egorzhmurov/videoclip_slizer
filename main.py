"""Точка входа локального веб-сервиса YouTube → 15 шортсов."""

from __future__ import annotations

from config import AppConfig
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


def main() -> None:
    """Запускает локальный веб-сервер."""
    config = AppConfig()
    server = create_server(config)

    bgm_state = (
        f"подключён ({config.bgm_path.name}, громкость {round(config.bgm_volume * 100)}%)"
        if config.bgm_available
        else f"не найден ({config.bgm_path.name} отсутствует — клипы будут без фонового трека)"
    )

    hw_profile = server.processor._cutter.detect_hardware()  # noqa: SLF001
    hw_mode = (
        f"{hw_profile.label} + CPU hybrid"
        if hw_profile.gpu_backend and config.enable_hybrid_gpu_cpu
        else hw_profile.label
    )

    print("=" * 60)
    print(f"YouTube → Shorts server started! (default clips: {config.target_clips_count})")
    print(f"Open in browser: http://{config.host}:{config.port}")
    print(f"Acceleration: {hw_mode}")
    print(f"Background track: {bgm_state}")
    print("Press Ctrl+C to stop")
    print("=" * 60)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nОстановка сервера...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

"""Точка входа локального веб-сервиса YouTube → 15 шортсов."""

from __future__ import annotations

from config import AppConfig
from services.cutter import ShortsCutter
from services.downloader import VideoDownloader
from services.processor import ShortsProcessor
from web.server import ShortsHTTPServer


def create_server(config: AppConfig | None = None) -> ShortsHTTPServer:
    """Инициализирует все компоненты приложения и возвращает готовый HTTP-сервер."""
    app_config = config or AppConfig()
    app_config.ensure_directories()

    downloader = VideoDownloader(temp_dir=app_config.temp_download_dir)
    cutter = ShortsCutter(config=app_config)
    processor = ShortsProcessor(
        config=app_config,
        downloader=downloader,
        cutter=cutter,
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

    print("=" * 60)
    print(f"Сервис YouTube → Шортсы запущен! (по умолчанию клипов: {config.target_clips_count})")
    print(f"Откройте в браузере: http://{config.host}:{config.port}")
    print(f"Фоновый трек: {bgm_state}")
    print("Для остановки нажмите Ctrl+C")
    print("=" * 60)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nОстановка сервера...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()

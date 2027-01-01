# YouTube → Шортсы (`videoclip_slizer`)

Модульный локальный веб-сервис на чистом Python (ООП-стиль, встроенный `http.server.ThreadingHTTPServer`) для автоматической нарезки YouTube-видео на заданное количество вертикальных клипов формата `9:16` (`1080x1920`) с опциональным наложением фонового трека `zemlya.mp3` на громкости `12%` и поддержкой двух языков (**UA / EN**).

## Требования

- Python 3.10+
- Системные утилиты `ffmpeg` и `ffprobe` в `PATH`
- `yt-dlp` (устанавливается из `requirements.txt`)

## Установка и запуск

```bash
pip install -r requirements.txt
python main.py
```

После запуска откройте в браузере: `http://127.0.0.1:8000`

Для добавления фоновой музыки положите файл `zemlya.mp3` в корень проекта — он автоматически подключится на громкости 12%.

## Структура проекта

```text
├── main.py                # точка входа (инициализация и запуск сервера)
├── config.py              # константы, пути, параметры нарезки, звука, GPU и субтитров
├── i18n.py                # локализация (uk, en) для бэкенда и API
├── requirements.txt       # yt-dlp
├── services/
│   ├── __init__.py
│   ├── downloader.py      # класс VideoDownloader (yt-dlp, 1080p H.264, автосубтитры)
│   ├── cutter.py          # класс ShortsCutter (ffmpeg/ffprobe, автодетект GPU + CPU)
│   ├── subtitles.py       # класс SubtitleGenerator (VTT/SRT парсер, ASS-рендер, Whisper fallback)
│   └── processor.py       # класс ShortsProcessor (оркестратор, параллельные потоки, статус, BGM)
├── web/
│   ├── __init__.py
│   ├── server.py          # HTTP-сервер и API-эндпоинты (/api/process, /api/status, /api/bgm)
│   └── static/
│       └── index.html     # интерфейс: ссылка, кол-во клипов, drag-and-drop трек + громкость, субтитры
├── output/                # создаётся автоматически (готовые клипы)
├── temp_download/         # создаётся автоматически (исходное видео и субтитры)
├── uploads/               # создаётся автоматически (загруженные через UI фоновые треки)
└── zemlya.mp3             # опциональный фоновый трек по умолчанию (лежит в корне)
```

> Опционально: для генерации субтитров у роликов без YouTube-субтитров можно установить `pip install faster-whisper` (автоматически использует CUDA или CPU).

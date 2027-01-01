# YouTube → 15 шортсов (`videoclip_slizer`)

Модульный локальный веб-сервис на чистом Python (ООП-стиль, встроенный `http.server.ThreadingHTTPServer`) для автоматической нарезки YouTube-видео на 15 вертикальных клипов формата `9:16` (`1080x1920`) с опциональным наложением фонового трека `zemlya.mp3` на громкости `12%`.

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
├── config.py              # константы, пути, параметры нарезки и звука
├── requirements.txt       # yt-dlp
├── services/
│   ├── __init__.py
│   ├── downloader.py      # класс VideoDownloader (yt-dlp)
│   ├── cutter.py          # класс ShortsCutter (ffmpeg/ffprobe)
│   └── processor.py       # класс ShortsProcessor (оркестратор, поток, статус)
├── web/
│   ├── __init__.py
│   ├── server.py          # HTTP-сервер и API-эндпоинты
│   └── static/
│       └── index.html     # интерфейс: 1 инпут, кнопка, статус, сетка видео
├── output/                # создаётся автоматически (готовые клипы)
├── temp_download/         # создаётся автоматически (исходное видео)
└── zemlya.mp3             # опциональный фоновый трек (лежит в корне)
```

"""Localization (UK / EN) for backend services and API responses."""

from __future__ import annotations

SUPPORTED_LANGUAGES: tuple[str, ...] = ("uk", "en")
DEFAULT_LANGUAGE: str = "uk"

TRANSLATIONS: dict[str, dict[str, str]] = {
    "uk": {
        "status_idle": "Вставте посилання на YouTube і натисніть «Нарізати».",
        "status_preparing_download": "Підготовка до завантаження відео...",
        "status_downloading": "Завантаження відео: {percent}%",
        "status_merging": "Об'єднання відео та аудіо...",
        "status_downloaded": "Відео успішно завантажено",
        "status_generating_subtitles": "Генерація субтитрів...",
        "status_cutting_init": "Нарізка: 0 з {total}...",
        "status_cutting_clip": "Нарізка кліпу {current} з {total}...",
        "status_completed": "Готово! Нарізано кліпів: {count}.",
        "status_error_prefix": "Помилка: {error}",
        "err_url_empty": "Введіть посилання на відео YouTube.",
        "err_url_scheme": "Посилання має починатися з http:// або https://.",
        "err_url_youtube_only": "Підтримуються лише посилання на YouTube (youtube.com або youtu.be).",
        "err_yt_dlp_missing": "Не знайдено yt-dlp. Встановіть залежності командою: pip install -r requirements.txt",
        "err_yt_dlp_info": "Не вдалося отримати інформацію про відео з YouTube.",
        "err_yt_dlp_failed": "Помилка yt-dlp під час завантаження відео: {detail}",
        "err_downloaded_not_found": "Завантажений відеофайл не знайдено у тимчасовій папці.",
        "err_tools_missing": "Не знайдено системні утиліти: {missing}. Встановіть FFmpeg і додайте його до PATH.",
        "err_ffprobe_failed": "Помилка ffprobe: {detail}",
        "err_ffprobe_json": "ffprobe повернув некоректний JSON.",
        "err_no_video_stream": "У завантаженому файлі не знайдено відеопотік.",
        "err_no_duration": "Не вдалося визначити тривалість відео.",
        "err_duration_positive": "Тривалість відео має бути більшою за 0 секунд.",
        "err_ffmpeg_failed": "Помилка ffmpeg на кліпі #{index}: {detail}",
        "err_segments_failed": "Не вдалося розбити відео на фрагменти.",
        "err_job_running": "Обробка вже виконується. Дочекайтеся завершення поточного завдання.",
        "err_clips_count_int": "Кількість кліпів має бути цілим числом.",
        "err_clips_count_range": "Кількість кліпів має бути від {min_count} до {max_count}.",
        "err_bgm_volume_range": "Гучність фонового треку має бути від 0 до 100%.",
        "err_bgm_format": "Підтримуються лише аудіофайли: {formats}.",
        "err_bgm_size": "Аудіофайл завеликий (максимум {max_mb} МБ).",
        "err_bgm_empty": "Аудіофайл порожній.",
        "err_route_not_found": "Маршрут не знайдено.",
        "err_empty_body": "Порожнє тіло запиту.",
        "err_content_length": "Некоректний заголовок Content-Length.",
        "err_body_size": "Неприпустимий розмір тіла запиту.",
        "err_invalid_json": "Очікувався валідний JSON.",
        "err_json_object": "JSON-тіло має бути об'єктом.",
        "err_url_required": "Поле 'url' є обов'язковим і має бути рядком.",
        "err_index_missing": "Файл index.html не знайдено.",
        "err_clip_not_found": "Кліп не знайдено.",
        "err_forbidden_origin": "Заборонено: недозволений крос-доменний запит або недійсний токен сесії.",
    },
    "en": {
        "status_idle": "Paste a YouTube link and click «Slice».",
        "status_preparing_download": "Preparing video download...",
        "status_downloading": "Downloading video: {percent}%",
        "status_merging": "Merging video and audio...",
        "status_downloaded": "Video downloaded successfully",
        "status_generating_subtitles": "Generating subtitles...",
        "status_cutting_init": "Slicing: 0 of {total}...",
        "status_cutting_clip": "Slicing clip {current} of {total}...",
        "status_completed": "Done! Clips created: {count}.",
        "status_error_prefix": "Error: {error}",
        "err_url_empty": "Please enter a YouTube video link.",
        "err_url_scheme": "The URL must start with http:// or https://.",
        "err_url_youtube_only": "Only YouTube links are supported (youtube.com or youtu.be).",
        "err_yt_dlp_missing": "yt-dlp not found. Install dependencies with: pip install -r requirements.txt",
        "err_yt_dlp_info": "Could not retrieve video information from YouTube.",
        "err_yt_dlp_failed": "yt-dlp error while downloading video: {detail}",
        "err_downloaded_not_found": "Downloaded video file was not found in the temporary folder.",
        "err_tools_missing": "Required system tools not found: {missing}. Install FFmpeg and add it to PATH.",
        "err_ffprobe_failed": "ffprobe error: {detail}",
        "err_ffprobe_json": "ffprobe returned invalid JSON.",
        "err_no_video_stream": "No video stream found in the downloaded file.",
        "err_no_duration": "Could not determine video duration.",
        "err_duration_positive": "Video duration must be greater than 0 seconds.",
        "err_ffmpeg_failed": "ffmpeg error on clip #{index}: {detail}",
        "err_segments_failed": "Could not split video into segments.",
        "err_job_running": "Processing is already in progress. Wait for the current job to finish.",
        "err_clips_count_int": "Clips count must be an integer.",
        "err_clips_count_range": "Clips count must be between {min_count} and {max_count}.",
        "err_bgm_volume_range": "Background track volume must be between 0% and 100%.",
        "err_bgm_format": "Only audio files are supported: {formats}.",
        "err_bgm_size": "Audio file is too large (max {max_mb} MB).",
        "err_bgm_empty": "Audio file is empty.",
        "err_route_not_found": "Route not found.",
        "err_empty_body": "Empty request body.",
        "err_content_length": "Invalid Content-Length header.",
        "err_body_size": "Request body size is not allowed.",
        "err_invalid_json": "Expected valid JSON.",
        "err_json_object": "JSON body must be an object.",
        "err_url_required": "Field 'url' is required and must be a string.",
        "err_index_missing": "index.html file not found.",
        "err_clip_not_found": "Clip not found.",
        "err_forbidden_origin": "Forbidden: cross-origin request or invalid session token.",
    },
}


def normalize_lang(raw_lang: str | None) -> str:
    """Normalizes language code from query param or Accept-Language header."""
    if not raw_lang:
        return DEFAULT_LANGUAGE

    for part in raw_lang.split(","):
        code = part.split(";")[0].strip().lower()
        if not code:
            continue
        primary = code.split("-")[0]
        if primary == "ua":
            return "uk"
        if primary in SUPPORTED_LANGUAGES:
            return primary
    return DEFAULT_LANGUAGE


def translate(key: str, lang: str = DEFAULT_LANGUAGE, **kwargs: object) -> str:
    """Returns a localized string for the given key and language."""
    norm = normalize_lang(lang)
    template = TRANSLATIONS.get(norm, TRANSLATIONS[DEFAULT_LANGUAGE]).get(
        key,
        TRANSLATIONS[DEFAULT_LANGUAGE].get(key, key),
    )
    if kwargs:
        return template.format(**kwargs)
    return template


class LocalizedValueError(ValueError):
    """ValueError carrying a localization key for dynamic translation."""

    def __init__(self, key: str, lang: str = DEFAULT_LANGUAGE, **params: object) -> None:
        self.key = key
        self.params = params
        super().__init__(translate(key, lang=lang, **params))

    def render(self, lang: str) -> str:
        return translate(self.key, lang=lang, **self.params)


class LocalizedRuntimeError(RuntimeError):
    """RuntimeError carrying a localization key for dynamic translation."""

    def __init__(self, key: str, lang: str = DEFAULT_LANGUAGE, **params: object) -> None:
        self.key = key
        self.params = params
        super().__init__(translate(key, lang=lang, **params))

    def render(self, lang: str) -> str:
        return translate(self.key, lang=lang, **self.params)

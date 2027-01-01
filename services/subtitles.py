"""Сервис автоматического извлечения/генерации и форматирования субтитров для шортсов."""

from __future__ import annotations

import html
import re
import threading
from dataclasses import dataclass
from pathlib import Path

from config import AppConfig

_TIMESTAMP_RE = re.compile(
    r"(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})\s*-->\s*(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})"
)
_INLINE_TIME_RE = re.compile(r"<(?:(\d{1,2}):)?(\d{2}):(\d{2})[.,](\d{3})>")
_TAG_RE = re.compile(r"<[^>]+>")
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class SubtitleCue:
    """Одна реплика субтитров с таймкодами в секундах."""

    start_sec: float
    end_sec: float
    text: str


class SubtitleGenerator:
    """Извлекает субтитры из WebVTT/SRT (YouTube) или через faster-whisper и собирает .ass/.srt для клипов."""

    def __init__(self, config: AppConfig) -> None:
        self._config = config
        self._whisper_lock = threading.Lock()
        self._whisper_model: object | None = None

    def load_cues_from_file(self, subtitle_path: Path) -> list[SubtitleCue]:
        """Парсит VTT или SRT файл в чистые, непересекающиеся реплики для Shorts."""
        if not subtitle_path.is_file():
            return []

        raw_text = subtitle_path.read_text(encoding="utf-8-sig", errors="replace")
        raw_text = raw_text.replace("\r\n", "\n").replace("\r", "\n")

        # Если это автосубтитры YouTube с пословными таймкодами <00:00:01.234>, используем точный пословный парсер
        if _INLINE_TIME_RE.search(raw_text):
            word_cues = self._parse_vtt_with_word_timestamps(raw_text)
            if word_cues:
                return word_cues

        return self._parse_standard_subtitles(raw_text)

    def generate_cues_via_whisper(self, media_path: Path) -> list[SubtitleCue]:
        """Опциональный локальный фолбэк через faster-whisper (CUDA/CPU), если на YouTube нет субтитров."""
        model = self._get_whisper_model()
        if model is None:
            return []

        try:
            transcribe = getattr(model, "transcribe")
            segments, _ = transcribe(
                str(media_path),
                beam_size=1,
                vad_filter=True,
                word_timestamps=True,
            )
            cues: list[SubtitleCue] = []
            for seg in segments:
                words = getattr(seg, "words", None) or []
                if words:
                    cues.extend(self._chunk_words([(w.word, float(w.start), float(w.end)) for w in words]))
                else:
                    cleaned = self._clean_text(getattr(seg, "text", ""))
                    if cleaned:
                        cues.append(
                            SubtitleCue(
                                start_sec=float(seg.start),
                                end_sec=float(seg.end),
                                text=cleaned,
                            )
                        )
            return self._normalize_cues(cues)
        except Exception:  # noqa: BLE001
            return []

    def build_clip_ass(
        self,
        all_cues: list[SubtitleCue],
        segment_start: float,
        segment_duration: float,
        output_ass_path: Path,
    ) -> Path | None:
        """Вырезает реплики для конкретного сегмента и сохраняет стилизованный .ass файл (9:16)."""
        clip_cues = self.slice_cues(all_cues, segment_start, segment_duration)
        if not clip_cues:
            return None

        output_ass_path.parent.mkdir(parents=True, exist_ok=True)
        ass_content = self._render_ass(clip_cues)
        output_ass_path.write_text(ass_content, encoding="utf-8")
        return output_ass_path

    def slice_cues(
        self,
        all_cues: list[SubtitleCue],
        segment_start: float,
        segment_duration: float,
    ) -> list[SubtitleCue]:
        """Фильтрует реплики в диапазоне клипа и сдвигает таймкоды к 0.0."""
        segment_end = segment_start + segment_duration
        sliced: list[SubtitleCue] = []
        for cue in all_cues:
            if cue.end_sec <= segment_start or cue.start_sec >= segment_end:
                continue
            rel_start = max(0.0, cue.start_sec - segment_start)
            rel_end = min(segment_duration, cue.end_sec - segment_start)
            if rel_end - rel_start < 0.12:
                continue
            sliced.append(SubtitleCue(start_sec=rel_start, end_sec=rel_end, text=cue.text))
        return self._normalize_cues(sliced)

    def _get_whisper_model(self) -> object | None:
        with self._whisper_lock:
            if self._whisper_model is not None:
                return self._whisper_model
            try:
                from faster_whisper import WhisperModel  # type: ignore[import-not-found]
            except ImportError:
                return None

            model_size = self._config.whisper_model_size
            try:
                self._whisper_model = WhisperModel(model_size, device="cuda", compute_type="float16")
            except Exception:  # noqa: BLE001
                try:
                    self._whisper_model = WhisperModel(model_size, device="cpu", compute_type="int8")
                except Exception:  # noqa: BLE001
                    return None
            return self._whisper_model

    def _parse_vtt_with_word_timestamps(self, raw_text: str) -> list[SubtitleCue]:
        blocks = re.split(r"\n{2,}", raw_text)
        words: list[tuple[str, float, float]] = []

        for block in blocks:
            lines = [line.strip() for line in block.split("\n") if line.strip()]
            if not lines:
                continue
            time_idx = next((i for i, ln in enumerate(lines) if _TIMESTAMP_RE.search(ln)), None)
            if time_idx is None:
                continue
            match = _TIMESTAMP_RE.search(lines[time_idx])
            if not match:
                continue
            cue_start = self._match_to_seconds(match, 1)
            cue_end = self._match_to_seconds(match, 5)
            payload_lines = lines[time_idx + 1 :]
            if not payload_lines:
                continue

            # В автосубтитрах YouTube строка с пословными тегами <HH:MM:SS.mmm> — это новая активная строка.
            # Если в блоке нет пословных тегов (например, короткая реплика из 1-2 слов), берём очищенный текст.
            tagged_lines = [ln for ln in payload_lines if _INLINE_TIME_RE.search(ln)]
            if not tagged_lines:
                fallback_text = self._clean_text(" ".join(payload_lines))
                if fallback_text:
                    split_words = fallback_text.split()
                    step = max(0.1, (cue_end - cue_start) / max(1, len(split_words)))
                    for w_idx, token_word in enumerate(split_words):
                        ws = cue_start + w_idx * step
                        we = min(cue_end, ws + step)
                        words.append((token_word, ws, max(ws + 0.12, we)))
                continue

            for line in tagged_lines:
                tokens = _INLINE_TIME_RE.split(line)
                # Формат split с 4 группами: [text0, h1, m1, s1, ms1, text1, h2, ...]
                first_text = self._clean_text(tokens[0])
                stamped_parts: list[tuple[float, str]] = []
                if first_text:
                    stamped_parts.append((cue_start, first_text))

                i = 1
                while i + 4 < len(tokens):
                    h, m, s, ms = tokens[i], tokens[i + 1], tokens[i + 2], tokens[i + 3]
                    ts = self._parts_to_seconds(h, m, s, ms)
                    txt = self._clean_text(tokens[i + 4])
                    if txt:
                        stamped_parts.append((ts, txt))
                    i += 5

                for idx, (ts, txt) in enumerate(stamped_parts):
                    next_ts = stamped_parts[idx + 1][0] if idx + 1 < len(stamped_parts) else cue_end
                    end_ts = max(ts + 0.15, min(cue_end, next_ts))
                    for token_word in txt.split():
                        words.append((token_word, ts, end_ts))

        if not words:
            return []
        return self._normalize_cues(self._chunk_words(words))

    def _parse_standard_subtitles(self, raw_text: str) -> list[SubtitleCue]:
        blocks = re.split(r"\n{2,}", raw_text)
        raw_cues: list[SubtitleCue] = []
        last_line_text = ""

        for block in blocks:
            lines = [line.strip() for line in block.split("\n") if line.strip()]
            if not lines:
                continue
            time_idx = next((i for i, ln in enumerate(lines) if _TIMESTAMP_RE.search(ln)), None)
            if time_idx is None:
                continue
            match = _TIMESTAMP_RE.search(lines[time_idx])
            if not match:
                continue
            start_sec = self._match_to_seconds(match, 1)
            end_sec = self._match_to_seconds(match, 5)
            if end_sec <= start_sec:
                continue

            cleaned_lines = [self._clean_text(ln) for ln in lines[time_idx + 1 :]]
            cleaned_lines = [ln for ln in cleaned_lines if ln]
            if not cleaned_lines:
                continue

            # Убираем дублирование верхней строки из rolling-автосубтитров YouTube
            if len(cleaned_lines) >= 2 and last_line_text and cleaned_lines[0] == last_line_text:
                cleaned_lines = cleaned_lines[1:]

            joined = " ".join(cleaned_lines).strip()
            if not joined or joined == last_line_text:
                continue

            last_line_text = cleaned_lines[-1]
            # Разбиваем длинные предложения YouTube на короткие 3-4-словные Shorts-фразы,
            # чтобы текст никогда не выходил за края экрана 9:16
            raw_cues.extend(self._split_text_cue(start_sec, end_sec, joined))

        return self._normalize_cues(raw_cues)

    def _split_text_cue(self, start_sec: float, end_sec: float, text: str) -> list[SubtitleCue]:
        max_chars = self._config.subtitle_max_chars_per_cue
        max_words = self._config.subtitle_max_words_per_cue
        words = text.split()
        if not words:
            return []
        if len(words) <= max_words and len(text) <= max_chars:
            return [SubtitleCue(start_sec=start_sec, end_sec=end_sec, text=text)]

        chunks: list[str] = []
        buf: list[str] = []
        for word in words:
            candidate = " ".join(buf + [word])
            if buf and (len(buf) >= max_words or len(candidate) > max_chars):
                chunks.append(" ".join(buf))
                buf = [word]
            else:
                buf.append(word)
        if buf:
            chunks.append(" ".join(buf))

        total_chars = max(1, sum(len(c) for c in chunks))
        total_dur = max(0.2, end_sec - start_sec)
        result: list[SubtitleCue] = []
        cursor = start_sec
        for idx, chunk in enumerate(chunks):
            if idx == len(chunks) - 1:
                chunk_end = end_sec
            else:
                share = total_dur * (len(chunk) / total_chars)
                chunk_end = min(end_sec, cursor + max(0.18, share))
            result.append(SubtitleCue(start_sec=cursor, end_sec=max(cursor + 0.15, chunk_end), text=chunk))
            cursor = chunk_end
        return result

    def _chunk_words(self, words: list[tuple[str, float, float]]) -> list[SubtitleCue]:
        """Группирует слова в короткие динамичные фразы для вертикальных шортсов (3–5 слов)."""
        max_chars = self._config.subtitle_max_chars_per_cue
        max_words = self._config.subtitle_max_words_per_cue
        cues: list[SubtitleCue] = []

        buf_words: list[str] = []
        buf_start = 0.0
        buf_end = 0.0

        for raw_word, start_sec, end_sec in words:
            word = raw_word.strip()
            if not word:
                continue

            if not buf_words:
                buf_words = [word]
                buf_start = start_sec
                buf_end = end_sec
                continue

            candidate = " ".join(buf_words + [word])
            pause_gap = start_sec - buf_end
            ends_sentence = buf_words[-1][-1:] in ".!?"

            if (
                len(buf_words) >= max_words
                or len(candidate) > max_chars
                or pause_gap > 0.65
                or ends_sentence
            ):
                cues.append(SubtitleCue(start_sec=buf_start, end_sec=max(buf_end, buf_start + 0.2), text=" ".join(buf_words)))
                buf_words = [word]
                buf_start = start_sec
                buf_end = end_sec
            else:
                buf_words.append(word)
                buf_end = max(buf_end, end_sec)

        if buf_words:
            cues.append(SubtitleCue(start_sec=buf_start, end_sec=max(buf_end, buf_start + 0.2), text=" ".join(buf_words)))

        return cues

    def _normalize_cues(self, cues: list[SubtitleCue]) -> list[SubtitleCue]:
        if not cues:
            return []
        ordered = sorted(cues, key=lambda c: (c.start_sec, c.end_sec))
        normalized: list[SubtitleCue] = []
        for cue in ordered:
            text = self._clean_text(cue.text)
            if not text:
                continue
            start_sec = max(0.0, cue.start_sec)
            end_sec = max(start_sec + 0.15, cue.end_sec)
            if normalized and start_sec < normalized[-1].end_sec:
                # Предотвращаем наложение двух реплик друг на друга
                prev = normalized[-1]
                adjusted_prev_end = max(prev.start_sec + 0.12, start_sec - 0.02)
                normalized[-1] = SubtitleCue(prev.start_sec, adjusted_prev_end, prev.text)
                if start_sec < normalized[-1].end_sec:
                    start_sec = normalized[-1].end_sec
                    end_sec = max(start_sec + 0.15, end_sec)
            normalized.append(SubtitleCue(start_sec=start_sec, end_sec=end_sec, text=text))
        return normalized

    def _render_ass(self, cues: list[SubtitleCue]) -> str:
        width = self._config.output_width
        height = self._config.output_height
        # Размер шрифта и отступы подобраны так, чтобы текст на 100% помещался в кадре 9:16
        font_size = max(32, round(height * 0.029))  # ~56px для 1080x1920
        margin_v = round(height * 0.155)  # Безопасная нижняя зона над кнопками Shorts/Reels
        margin_h = round(width * 0.085)   # По 92px безопасных полей слева и справа

        header = (
            "[Script Info]\n"
            "ScriptType: v4.00+\n"
            f"PlayResX: {width}\n"
            f"PlayResY: {height}\n"
            "WrapStyle: 0\n"
            "ScaledBorderAndShadow: yes\n\n"
            "[V4+ Styles]\n"
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
            "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
            "Alignment, MarginL, MarginR, MarginV, Encoding\n"
            f"Style: Shorts,{self._config.subtitle_font},{font_size},&H00FFFFFF,&H0000FFFF,&H00000000,&H96000000,"
            f"-1,0,0,0,100,100,0,0,1,4.5,2,2,{margin_h},{margin_h},{margin_v},1\n\n"
            "[Events]\n"
            "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        )

        lines = [header]
        for cue in cues:
            start_str = self._format_ass_time(cue.start_sec)
            end_str = self._format_ass_time(cue.end_sec)
            wrapped = self._wrap_lines(cue.text, max_line_len=18)
            escaped = self._escape_ass_text(wrapped)
            lines.append(f"Dialogue: 0,{start_str},{end_str},Shorts,,0,0,0,,{escaped}\n")
        return "".join(lines)

    @staticmethod
    def _wrap_lines(text: str, max_line_len: int = 24) -> str:
        words = text.split()
        if len(text) <= max_line_len or len(words) <= 1:
            return text
        mid = len(text) / 2.0
        best_split = 1
        best_diff = float("inf")
        running = 0
        for idx in range(1, len(words)):
            running += len(words[idx - 1]) + (1 if idx > 1 else 0)
            diff = abs(running - mid)
            if diff < best_diff:
                best_diff = diff
                best_split = idx
        line1 = " ".join(words[:best_split])
        line2 = " ".join(words[best_split:])
        return f"{line1}\\N{line2}"

    @staticmethod
    def _escape_ass_text(text: str) -> str:
        # Сохраняем управляющий перенос \N, экранируем фигурные скобки ASS
        return text.replace("{", r"\{").replace("}", r"\}")

    @staticmethod
    def _format_ass_time(seconds: float) -> str:
        total_cs = max(0, int(round(seconds * 100)))
        cs = total_cs % 100
        total_s = total_cs // 100
        secs = total_s % 60
        total_m = total_s // 60
        mins = total_m % 60
        hours = total_m // 60
        return f"{hours}:{mins:02d}:{secs:02d}.{cs:02d}"

    @staticmethod
    def _clean_text(text: str) -> str:
        no_tags = _TAG_RE.sub("", text)
        unescaped = html.unescape(no_tags)
        return _WHITESPACE_RE.sub(" ", unescaped).strip()

    @classmethod
    def _match_to_seconds(cls, match: re.Match[str], start_group: int) -> float:
        return cls._parts_to_seconds(
            match.group(start_group),
            match.group(start_group + 1),
            match.group(start_group + 2),
            match.group(start_group + 3),
        )

    @staticmethod
    def _parts_to_seconds(h: str | None, m: str, s: str, ms: str) -> float:
        hours = int(h) if h else 0
        return hours * 3600 + int(m) * 60 + int(s) + int(ms) / 1000.0

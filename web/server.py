"""Локальный HTTP-сервер на базе http.server.ThreadingHTTPServer."""

from __future__ import annotations

import json
import re
import secrets
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import cast
from urllib.parse import parse_qs, unquote, urlparse

from config import AppConfig
from i18n import LocalizedRuntimeError, LocalizedValueError, normalize_lang, translate
from services.processor import JobAlreadyRunningError, ShortsProcessor

_RANGE_RE = re.compile(r"^bytes=(\d*)-(\d*)$")
_CHUNK_SIZE = 64 * 1024
_APP_TOKEN_HEADER = "X-App-Token"
_APP_TOKEN_PLACEHOLDER = "__APP_SESSION_TOKEN__"
_LOCAL_BIND_HOST = "127.0.0.1"


class ShortsHTTPServer(ThreadingHTTPServer):
    """Многопоточный HTTP-сервер с внедрёнными зависимостями приложения."""

    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, config: AppConfig, processor: ShortsProcessor) -> None:
        if config.host != _LOCAL_BIND_HOST:
            raise ValueError(
                f"Local server must bind exclusively to {_LOCAL_BIND_HOST}, got {config.host!r}"
            )
        self.config = config
        self.processor = processor
        self.session_token: str = secrets.token_urlsafe(32)
        self.last_client_activity: float = time.monotonic()
        self.had_client_connection: bool = False
        super().__init__((_LOCAL_BIND_HOST, config.port), ShortsRequestHandler)

    @property
    def allowed_origins(self) -> frozenset[str]:
        port = self.server_port
        origins = {
            f"http://127.0.0.1:{port}",
            f"http://localhost:{port}",
            f"http://[::1]:{port}",
        }
        if port == 80:
            origins.update({"http://127.0.0.1", "http://localhost", "http://[::1]"})
        return frozenset(origins)

    def mark_client_active(self) -> None:
        self.had_client_connection = True
        self.last_client_activity = time.monotonic()


class ShortsRequestHandler(BaseHTTPRequestHandler):
    """Обработчик HTML-страницы, JSON API и потоковой отдачи MP4-клипов."""

    protocol_version = "HTTP/1.1"

    @property
    def app_server(self) -> ShortsHTTPServer:
        return cast(ShortsHTTPServer, self.server)

    def _resolve_lang(self, query: dict[str, list[str]], body: dict | None = None) -> str:
        if body and isinstance(body.get("lang"), str) and body["lang"].strip():
            return normalize_lang(body["lang"])
        query_lang = query.get("lang", [None])[0]
        if query_lang:
            return normalize_lang(query_lang)
        return normalize_lang(self.headers.get("Accept-Language"))

    def do_GET(self) -> None:  # noqa: N802
        self.app_server.mark_client_active()
        parsed = urlparse(self.path)
        path = parsed.path
        query = parse_qs(parsed.query)
        lang = self._resolve_lang(query)

        if path == "/api/heartbeat":
            self.send_response(HTTPStatus.NO_CONTENT)
            self.send_header("Content-Length", "0")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            return

        if path in {"/", "/index.html"}:
            self._serve_index(lang)
            return

        if path == "/api/status":
            self._send_json(HTTPStatus.OK, self.app_server.processor.get_status(lang=lang))
            return

        if path.startswith("/api/download-all/"):
            self._serve_zip(path, lang)
            return

        if path.startswith("/clips/"):
            self._serve_clip(path, query, lang)
            return

        self._send_json(HTTPStatus.NOT_FOUND, {"error": translate("err_route_not_found", lang=lang)})

    def _is_trusted_origin(self, raw_origin: str) -> bool:
        normalized = raw_origin.strip().rstrip("/").lower()
        return normalized in self.app_server.allowed_origins

    def _reject_forbidden(self, lang: str) -> None:
        self.close_connection = True
        self._send_json(
            HTTPStatus.FORBIDDEN,
            {"error": translate("err_forbidden_origin", lang=lang)},
            close_conn=True,
        )

    def _verify_mutating_request(self, lang: str) -> bool:
        """Защищает все изменяющие состояние эндпоинты от CSRF и cross-origin запросов."""
        origin = self.headers.get("Origin")
        if origin is not None and not self._is_trusted_origin(origin):
            self._reject_forbidden(lang)
            return False

        sec_fetch_site = self.headers.get("Sec-Fetch-Site")
        if sec_fetch_site is not None:
            normalized_site = sec_fetch_site.strip().lower()
            if normalized_site == "cross-site" or normalized_site not in {"same-origin", "none"}:
                self._reject_forbidden(lang)
                return False

        if origin is None:
            referer = self.headers.get("Referer")
            if referer is not None:
                parsed_ref = urlparse(referer.strip())
                ref_origin = f"{parsed_ref.scheme}://{parsed_ref.netloc}"
                if not self._is_trusted_origin(ref_origin):
                    self._reject_forbidden(lang)
                    return False

        provided_token = (self.headers.get(_APP_TOKEN_HEADER) or "").strip()
        if not provided_token or not secrets.compare_digest(
            provided_token, self.app_server.session_token
        ):
            self._reject_forbidden(lang)
            return False

        return True

    def do_OPTIONS(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        lang = self._resolve_lang(query)
        origin = self.headers.get("Origin")
        if origin is None or not self._is_trusted_origin(origin):
            self._reject_forbidden(lang)
            return

        self.send_response(HTTPStatus.NO_CONTENT)
        self.send_header("Access-Control-Allow-Origin", origin.strip().rstrip("/"))
        self.send_header("Vary", "Origin")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", f"Content-Type, X-Filename, {_APP_TOKEN_HEADER}")
        self.send_header("Content-Length", "0")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

    def do_PUT(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        lang = self._resolve_lang(query)
        if not self._verify_mutating_request(lang):
            return
        self._send_json(HTTPStatus.METHOD_NOT_ALLOWED, {"error": translate("err_route_not_found", lang=lang)})

    def do_POST(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        lang = self._resolve_lang(query)
        if not self._verify_mutating_request(lang):
            return
        self.app_server.mark_client_active()

        if parsed.path == "/api/bgm":
            self._handle_bgm_upload(query, lang)
            return

        if parsed.path != "/api/process":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": translate("err_route_not_found", lang=lang)})
            return

        try:
            body = self._read_json_body(lang)
        except LocalizedValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": exc.render(lang)})
            return

        lang = self._resolve_lang(query, body=body)

        url = body.get("url")
        if not isinstance(url, str):
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": translate("err_url_required", lang=lang)})
            return

        raw_clips_count = body.get("clips_count")
        clips_count: int | None = None
        if raw_clips_count is not None and raw_clips_count != "":
            if isinstance(raw_clips_count, bool):
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": translate("err_clips_count_int", lang=lang)},
                )
                return
            try:
                clips_count = int(raw_clips_count)
            except (TypeError, ValueError):
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": translate("err_clips_count_int", lang=lang)},
                )
                return

        raw_subtitles = body.get("subtitles")
        subtitles: bool | None = None
        if raw_subtitles is not None:
            subtitles = bool(raw_subtitles)

        raw_bgm_vol = body.get("bgm_volume_percent")
        bgm_volume_percent: int | None = None
        if raw_bgm_vol is not None and raw_bgm_vol != "":
            if isinstance(raw_bgm_vol, bool):
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": translate("err_bgm_volume_range", lang=lang)},
                )
                return
            try:
                bgm_volume_percent = int(raw_bgm_vol)
            except (TypeError, ValueError):
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": translate("err_bgm_volume_range", lang=lang)},
                )
                return

        try:
            status = self.app_server.processor.start_job(
                url,
                clips_count=clips_count,
                lang=lang,
                subtitles=subtitles,
                bgm_volume_percent=bgm_volume_percent,
            )
        except LocalizedValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": exc.render(lang)})
            return
        except ValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
            return
        except JobAlreadyRunningError as exc:
            self._send_json(HTTPStatus.CONFLICT, {"error": exc.render(lang)})
            return
        except LocalizedRuntimeError as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": exc.render(lang)})
            return
        except RuntimeError as exc:
            self._send_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(exc)})
            return

        self._send_json(HTTPStatus.ACCEPTED, status)

    def do_DELETE(self) -> None:  # noqa: N802
        parsed = urlparse(self.path)
        query = parse_qs(parsed.query)
        lang = self._resolve_lang(query)
        if not self._verify_mutating_request(lang):
            return
        self.app_server.mark_client_active()
        if parsed.path != "/api/bgm":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": translate("err_route_not_found", lang=lang)})
            return
        status = self.app_server.processor.clear_custom_bgm(lang=lang)
        self._send_json(HTTPStatus.OK, status)

    def _handle_bgm_upload(self, query: dict[str, list[str]], lang: str) -> None:
        raw_length = self.headers.get("Content-Length")
        if not raw_length:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": translate("err_bgm_empty", lang=lang)})
            return
        try:
            length = int(raw_length)
        except ValueError:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": translate("err_content_length", lang=lang)})
            return

        max_bytes = self.app_server.config.max_bgm_upload_bytes
        if length <= 0:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": translate("err_bgm_empty", lang=lang)})
            return
        if length > max_bytes:
            self._send_json(
                HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                {"error": translate("err_bgm_size", lang=lang, max_mb=max_bytes // (1024 * 1024))},
            )
            return

        raw_name = self.headers.get("X-Filename") or query.get("filename", ["track.mp3"])[0]
        filename = unquote(raw_name)
        raw_bytes = self.rfile.read(length)
        try:
            status = self.app_server.processor.set_custom_bgm(filename, raw_bytes, lang=lang)
        except LocalizedValueError as exc:
            self._send_json(HTTPStatus.BAD_REQUEST, {"error": exc.render(lang)})
            return
        self._send_json(HTTPStatus.OK, status)

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        """Лаконичный вывод логов запросов в консоль (безопасно для --windowed режима)."""
        import sys
        if sys.stdout is not None:
            print(f"[HTTP] {self.address_string()} - {format % args}")

    def _read_json_body(self, lang: str) -> dict:
        raw_length = self.headers.get("Content-Length")
        if not raw_length:
            raise LocalizedValueError("err_empty_body", lang=lang)
        try:
            length = int(raw_length)
        except ValueError as exc:
            raise LocalizedValueError("err_content_length", lang=lang) from exc

        if length <= 0 or length > 1024 * 1024:
            raise LocalizedValueError("err_body_size", lang=lang)

        raw_bytes = self.rfile.read(length)
        try:
            parsed = json.loads(raw_bytes.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise LocalizedValueError("err_invalid_json", lang=lang) from exc

        if not isinstance(parsed, dict):
            raise LocalizedValueError("err_json_object", lang=lang)
        return parsed

    def _serve_index(self, lang: str) -> None:
        index_path = self.app_server.config.web_static_dir / "index.html"
        if not index_path.is_file():
            self._send_json(HTTPStatus.NOT_FOUND, {"error": translate("err_index_missing", lang=lang)})
            return

        html_text = index_path.read_text(encoding="utf-8")
        html_text = html_text.replace(_APP_TOKEN_PLACEHOLDER, self.app_server.session_token)
        content = html_text.encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
        self.end_headers()
        self._safe_write(content)

    def _serve_clip(self, path: str, query: dict[str, list[str]], lang: str) -> None:
        parts = [unquote(p) for p in path.split("/") if p]
        if len(parts) != 3 or parts[0] != "clips":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": translate("err_clip_not_found", lang=lang)})
            return

        _, job_id, filename = parts
        clip_path = self.app_server.processor.resolve_clip_path(job_id, filename)
        if clip_path is None:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": translate("err_clip_not_found", lang=lang)})
            return

        is_download = query.get("download", ["0"])[0] in {"1", "true", "yes"}
        self._stream_mp4(clip_path, is_download=is_download)

    def _serve_zip(self, path: str, lang: str) -> None:
        parts = [unquote(p) for p in path.split("/") if p]
        if len(parts) != 3 or parts[0] != "api" or parts[1] != "download-all":
            self._send_json(HTTPStatus.NOT_FOUND, {"error": translate("err_clip_not_found", lang=lang)})
            return

        job_id = parts[2]
        result = self.app_server.processor.build_job_zip(job_id)
        if result is None:
            self._send_json(HTTPStatus.NOT_FOUND, {"error": translate("err_clip_not_found", lang=lang)})
            return

        zip_path, download_name = result
        file_size = zip_path.stat().st_size
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/zip")
        self.send_header("Content-Length", str(file_size))
        self.send_header("Content-Disposition", f'attachment; filename="{download_name}"')
        self.send_header("Cache-Control", "no-store")
        self.end_headers()

        try:
            with zip_path.open("rb") as zf:
                while True:
                    chunk = zf.read(_CHUNK_SIZE)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return

    def _stream_mp4(self, file_path: Path, is_download: bool) -> None:
        file_size = file_path.stat().st_size
        range_header = self.headers.get("Range")
        start = 0
        end = file_size - 1
        status = HTTPStatus.OK

        if range_header and file_size > 0:
            match = _RANGE_RE.match(range_header.strip())
            if not match:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{file_size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            raw_start, raw_end = match.groups()
            if raw_start == "" and raw_end == "":
                start, end = 0, file_size - 1
            elif raw_start == "":
                suffix_len = int(raw_end)
                start = max(0, file_size - suffix_len)
                end = file_size - 1
            else:
                start = int(raw_start)
                end = int(raw_end) if raw_end else file_size - 1

            if start >= file_size or start > end:
                self.send_response(HTTPStatus.REQUESTED_RANGE_NOT_SATISFIABLE)
                self.send_header("Content-Range", f"bytes */{file_size}")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return

            end = min(end, file_size - 1)
            status = HTTPStatus.PARTIAL_CONTENT

        content_length = max(0, end - start + 1) if file_size > 0 else 0
        self.send_response(status)
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(content_length))
        if status == HTTPStatus.PARTIAL_CONTENT:
            self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
        if is_download:
            self.send_header("Content-Disposition", f'attachment; filename="{file_path.name}"')
        self.end_headers()

        if content_length == 0:
            return

        try:
            with file_path.open("rb") as video_file:
                video_file.seek(start)
                remaining = content_length
                while remaining > 0:
                    chunk = video_file.read(min(_CHUNK_SIZE, remaining))
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    remaining -= len(chunk)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return

    def _send_json(self, status: HTTPStatus, payload: dict, close_conn: bool = False) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        if close_conn:
            self.send_header("Connection", "close")
        self.end_headers()
        self._safe_write(raw)

    def _safe_write(self, data: bytes) -> None:
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            return

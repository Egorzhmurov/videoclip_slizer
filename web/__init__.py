"""Веб-слой приложения: HTTP-сервер и статический интерфейс."""

from web.server import ShortsHTTPServer, ShortsRequestHandler

__all__ = ["ShortsHTTPServer", "ShortsRequestHandler"]

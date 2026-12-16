"""Quiet the HTTP clients the models call, which log a line per request."""

import logging

from nuikit.logging import LogLevel

_CLIENT_LOGGERS = ("httpx", "httpx2")


def quiet_http_logs(level: LogLevel) -> None:
    """Keep the HTTP clients' request lines out of the log unless `level` is debug.

    Call it after `configure_logging`, which has no hook for third-party loggers.
    """
    if level != "debug":
        for name in _CLIENT_LOGGERS:
            logging.getLogger(name).setLevel(logging.WARNING)

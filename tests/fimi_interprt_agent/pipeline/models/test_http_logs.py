"""The HTTP clients' request lines are hidden except at debug level."""

import logging

import pytest

from fimi_interprt_agent.pipeline.models.http_logs import quiet_http_logs


@pytest.fixture
def client_logger():
    logger = logging.getLogger("httpx")
    level = logger.level
    logger.setLevel(logging.NOTSET)
    yield logger
    logger.setLevel(level)


@pytest.mark.parametrize(
    ("level", "expected"), [("info", logging.WARNING), ("debug", logging.NOTSET)]
)
def test_client_loggers_go_quiet_below_debug(client_logger, level, expected):
    quiet_http_logs(level)

    assert client_logger.level == expected

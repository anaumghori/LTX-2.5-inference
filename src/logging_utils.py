import logging
import os

LOGGER_NAME = "src"
ENV_LEVEL = "LTX25_LOG_LEVEL"
DEFAULT_LEVEL = logging.INFO
FORMAT = "%(asctime)s %(levelname)s %(message)s"
DATE_FORMAT = "%H:%M:%S"

_logger = logging.getLogger(LOGGER_NAME)

if not _logger.handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter(FORMAT, datefmt=DATE_FORMAT))
    _logger.addHandler(_handler)
    _logger.propagate = False

_requested_level = os.environ.get(ENV_LEVEL, "").strip().upper()
_logger.setLevel(logging.getLevelNamesMapping().get(_requested_level, DEFAULT_LEVEL))


def get_logger(name):
    return logging.getLogger(name)


def configure_script_logging(level=DEFAULT_LEVEL):
    """Configure root logging for standalone scripts using the engine timestamp format."""
    logging.basicConfig(level=level, format=FORMAT, datefmt=DATE_FORMAT)

import logging
import sys


def setup_logging(name, level=logging.INFO):
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setLevel(level)
        fmt = logging.Formatter("[%(asctime)s] %(levelname)s - %(message)s", datefmt="%H:%M:%S")
        handler.setFormatter(fmt)
        logger.addHandler(handler)
    
    logger.propagate = False
    return logger


def get_logger(name):
    logger = logging.getLogger(name)
    if not logger.handlers:
        return setup_logging(name)
    return logger

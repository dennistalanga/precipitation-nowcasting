from datetime import datetime
import logging
from pathlib import Path


def get_logger(name: str, log_dir: str, log_file: str):

    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)

    # Short-circuit early to avoid duplicate handers if already initialized
    if logger.handlers:
        return logger

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    # Set up the Stream Handler for clean terminal stdout tracking
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # Add the file handler only if a filename is explicitly provided
    if log_file:
        if log_dir:
            # If an explicit path is provided, use it directly
            target_log_dir = Path(log_dir)
        else:
            # Fallback path strategy for offline scripts (preprocess, stratify)
            target_log_dir = Path("output/logs") / name

        target_log_dir.mkdir(parents=True, exist_ok=True)
        log_path = target_log_dir / log_file

        file_handler = logging.FileHandler(log_path)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_log_prefix(name: str) -> str:
    now = datetime.now()
    asctime = now.strftime("%Y-%m-%d %H:%M:%S") + f",{now.microsecond // 1000:03d}"
    return f"{asctime} | INFO | "


def print_configuration(config, logger):
    logger.info("===== CONFIG =====")
    for section, sub_dict in config.items():
        if isinstance(sub_dict, dict):
            for k, v in sub_dict.items():
                # Logs only the clean field name 'k' without the parent 'section.' prefix
                logger.info(f"{k:20}: {v}")
    logger.info("==================")

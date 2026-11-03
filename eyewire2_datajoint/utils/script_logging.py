import logging


def setup_logging(verbose=False, log_file=None):
    """Configure logging for a pipeline script.

    INFO level by default, DEBUG with verbose=True. Always logs to the
    console; if log_file is given, also logs to that file (both get the
    same level/format). Safe to call once at the start of a script's main().
    """
    level = logging.DEBUG if verbose else logging.INFO
    handlers = [logging.StreamHandler()]
    if log_file:
        handlers.append(logging.FileHandler(log_file))
    logging.basicConfig(
        level=level,
        format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S',
        handlers=handlers,
        force=True,
    )

    # Pure noise even at DEBUG (per-font findfont scoring for every installed font);
    # never useful for diagnosing our own pipeline code.
    logging.getLogger('matplotlib.font_manager').setLevel(logging.WARNING)
    # Per-request HTTP lines (one per downloaded chunk) -- floods the log at DEBUG.
    logging.getLogger('urllib3.connectionpool').setLevel(logging.ERROR)

"""
Logger and Color, taken from the course code (Python Code/utils/logger.py) so the project logs the
same way as the lectures:  self.log.info(Color.apply('message', Color.BLUE))

Each message goes to two places:
    - the terminal, in color
    - a plain text file in log/ (one file per run), so every run leaves a written record

One change from the course version: the log file is opened once per run and shared by every class.
The course version opens a new file each time Logger() is created, which would leave one file per
step class in log/.
"""
import os
import re
import logging
from time import strftime, localtime

ANSI_RE = re.compile(r'\x1B\[[0-9;]*[mK]')
LOG_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), 'log')


class PlainFileFormatter(logging.Formatter):
    """Removes the color codes so the log file stays readable."""
    def format(self, record):
        return ANSI_RE.sub('', super().format(record))


class Color():
    GREY        = '\033[90m'
    RED         = '\033[91m'
    GREEN       = '\033[92m'
    YELLOW      = '\033[93m'
    BLUE        = '\033[94m'
    MAGENTA     = '\033[95m'
    CIAN        = '\033[96m'
    WHITE       = '\033[97m'
    END         = '\033[0m'
    BOLD        = '\033[1m'
    ITALIC      = '\033[3m'
    UNDERLINE   = '\033[4m'
    BLACK       = '\033[30m'

    @classmethod
    def apply(cls, msg, color):
        return cls.BLACK + color + msg + cls.END


class ColoredConsoleFormatter(logging.Formatter):
    """Colors each terminal line by its level (info, warning, error)."""
    LEVEL_COLORS = {
        logging.DEBUG:    Color.GREY,
        logging.INFO:     Color.CIAN,
        logging.WARNING:  Color.YELLOW,
        logging.ERROR:    Color.RED,
        logging.CRITICAL: Color.MAGENTA,
    }

    def format(self, record):
        color = getattr(record, 'color', None) or self.LEVEL_COLORS.get(record.levelno, Color.WHITE)
        return Color.BLACK + color + Color.BOLD + super().format(record) + Color.END


class Logger(object):
    loggerName: str             = 'mlPortfolio'
    log:        logging.Logger  = None

    def __init__(self, clr=Color.CIAN):
        self.log = logging.getLogger(self.loggerName)
        if self.log.handlers:            # already set up earlier in this run: reuse it
            return
        self.log.setLevel(logging.INFO)
        fmt = '%(asctime)s - %(levelname)s - %(message)s'

        # File handler: one plain-text file per run in log/
        os.makedirs(LOG_DIR, exist_ok=True)
        filename = os.path.join(LOG_DIR, self.loggerName + strftime('-%Y-%m-%d-%H-%M-%S.log', localtime()))
        fileLogger = logging.FileHandler(filename)
        fileLogger.setFormatter(PlainFileFormatter(fmt))
        self.log.addHandler(fileLogger)

        # Console handler: colored lines in the terminal
        streamLogger = logging.StreamHandler()
        streamLogger.setFormatter(ColoredConsoleFormatter(fmt))
        self.log.addHandler(streamLogger)

        self.log.propagate = False

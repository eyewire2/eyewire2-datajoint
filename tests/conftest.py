"""Shared pytest setup.

Importing the pipeline pulls in ``pywarper``, which prints a warning containing a
non-ASCII character at import time. On a Windows cp1252 console that raises
``UnicodeEncodeError`` and breaks collection, so force UTF-8 on the standard
streams before any test module (and therefore pywarper) is imported.
"""
import sys

for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass

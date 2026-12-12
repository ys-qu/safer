"""Alias module: ``import pickle5`` resolves to the standard-library ``pickle``.

CAT's advgen/structs.py does ``import pickle5 as pickle``. pickle5 is a backport of pickle protocol 5 for
Python < 3.8 and cannot be installed on Python 3.10, whose built-in pickle already provides protocol 5.
Copy this file into the environment's site-packages (README.md, "Environment").
"""
import pickle as _pickle
import sys as _sys

_sys.modules[__name__] = _pickle

#!/usr/bin/env python
"""Merge GC-TMMC windows into one isotherm; same as the ``flames-gctmmc-merge`` command.

python scripts/merge_gctmmc.py run/w*/ --pressures 1000 15000 --out run/merged.json
"""

import sys

from flames.cli import merge_main

if __name__ == "__main__":
    sys.exit(merge_main())

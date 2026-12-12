#!/usr/bin/env python
"""Run one GC-TMMC window (or a plain GCMC chain); same as the ``flames-gctmmc`` command.

python scripts/run_gctmmc.py --help
"""

import sys

from flames.cli import gctmmc_main

if __name__ == "__main__":
    sys.exit(gctmmc_main())

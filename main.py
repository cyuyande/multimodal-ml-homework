#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Repository-level entry point for Experiment 2 (作业二).

The complete Experiment 2 project lives in ``作业二/``. This wrapper simply
forwards all command-line arguments to ``作业二/main.py`` so both of the
following invocations work identically:

    python main.py <command> [options]          # from repository root
    cd 作业二 && python main.py <command> [options]   # from 作业二/
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXP2_DIR = ROOT / "作业二"
EXP2_MAIN = EXP2_DIR / "main.py"


def main() -> int:
    if not EXP2_MAIN.is_file():
        print(f"Error: cannot find {EXP2_MAIN}", file=sys.stderr)
        return 1
    cmd = [sys.executable, str(EXP2_MAIN), *sys.argv[1:]]
    return subprocess.call(cmd, cwd=str(EXP2_DIR))


if __name__ == "__main__":
    sys.exit(main())

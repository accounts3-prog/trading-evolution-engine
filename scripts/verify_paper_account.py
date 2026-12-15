"""Verify the Alpaca credentials belong to a PAPER account without starting the engine.

    python scripts/verify_paper_account.py [--market crypto]

Same check as `python main.py check`. Never prints the keys.
"""
import sys

import _bootstrap  # noqa: F401
from main import main

if __name__ == "__main__":
    sys.exit(main(["check"]))

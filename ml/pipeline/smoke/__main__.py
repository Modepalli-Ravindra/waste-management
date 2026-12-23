"""Module entry point: ``python -m ml.pipeline.smoke``."""

import sys

from ml.pipeline.smoke.cli import main

if __name__ == "__main__":
    sys.exit(main())

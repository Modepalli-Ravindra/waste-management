"""Training entrypoint module: ``python -m ml.pipeline.models.train``.

All logic lives in ``EcoSort AI.models.training``; this module is the
stable import path (``from ml.pipeline.models.train import train``) and
the CLI entry.
"""

from ml.pipeline.models.training import RunResult, train
from ml.pipeline.models.training.cli import main

__all__ = ["RunResult", "main", "train"]

if __name__ == "__main__":
    raise SystemExit(main())

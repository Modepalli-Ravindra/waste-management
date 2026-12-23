"""Training entrypoint (task 009): T7 recipe + T5 stack + runs.jsonl logging.

Public surface re-exported here; ``EcoSort AI.models.train`` is the
thin CLI module on top of this package.
"""

from ml.pipeline.models.training.autobatch import (
    RuntimeProfile,
    apply_runtime,
    detect_runtime,
)
from ml.pipeline.models.training.core import (
    DEFAULT_RUNS_JSONL,
    RunResult,
    smoke_requested,
    train,
)
from ml.pipeline.models.training.escalation import check_escalation, extract_metrics
from ml.pipeline.models.training.guards import (
    MIN_ULTRALYTICS,
    require_augmentations_support,
    validate_train_config,
)
from ml.pipeline.models.training.kwargs import SMOKE_OVERRIDES, build_train_kwargs
from ml.pipeline.models.training.resume import checkpoint_epoch, find_resumable
from ml.pipeline.models.training.runlog import append_run_record, build_run_record
from ml.pipeline.models.training.smoke import build_smoke_dataset

__all__ = [
    "DEFAULT_RUNS_JSONL",
    "MIN_ULTRALYTICS",
    "SMOKE_OVERRIDES",
    "RunResult",
    "RuntimeProfile",
    "append_run_record",
    "apply_runtime",
    "build_run_record",
    "build_smoke_dataset",
    "build_train_kwargs",
    "check_escalation",
    "checkpoint_epoch",
    "detect_runtime",
    "extract_metrics",
    "find_resumable",
    "require_augmentations_support",
    "smoke_requested",
    "train",
    "validate_train_config",
]

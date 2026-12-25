from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CHECKPOINTS = ROOT / "checkpoints"
REPORTS = ROOT / "reports"
DEFAULT_CHECKPOINT = CHECKPOINTS / "ppo.pt"


def checkpoint_path(value):
    path = Path(value)
    return CHECKPOINTS / path if path.parent == Path(".") else path

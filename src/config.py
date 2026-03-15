from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class Paths:
    project_root: Path = Path(__file__).resolve().parents[1]
    data_raw: Path = project_root / "data" / "raw"
    data_splits: Path = project_root / "data" / "splits"
    artifacts: Path = project_root / "artifacts"

@dataclass(frozen=True)

#Data splitting
# - future holdout: 10%
# - remaining 90% split into:
#   - train: 70%
#   - test: 15%
#   - validation: 15%

class SplitConfig:
    random_state: int = 32
    future_holdout_size: float = 0.10   # locked away for later regression tests
    test_size: float = 0.15             # of remaining after future holdout
    val_size: float = 0.15              # of remaining after future holdout

@dataclass(frozen=True)
class ProjectConfig:
    experiment_name: str = "titanic_isalone"
    problem_name: str = "IsAlone (binary)"
    # Feature set can be: "baseline" or "enhanced"
    feature_set: str = "enhanced"
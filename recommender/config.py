from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Config:
    data_dir: Path = Path("data")
    artifacts_dir: Path = Path("artifacts")
    catalogue: Path = Path("catalogue.csv")
    k: int = 10
    recent_orders: int = 5
    sample_users: int | None = None
    seed: int = 7

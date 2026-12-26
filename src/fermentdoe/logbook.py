"""The logbook: a CSV file with one line per batch, and a small file for the limits."""

import csv
from pathlib import Path

import numpy as np
import yaml

from .space import Space


def read_space(path) -> Space:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf8"))
    pair = lambda d: {str(k): tuple(map(float, v[:2])) for k, v in (d or {}).items()}  # noqa: E731
    both = {**raw["shares"], **(raw.get("process") or {})}
    steps = {str(k): float(v[2]) for k, v in both.items() if len(v) > 2}
    return Space(pair(raw["shares"]), pair(raw.get("process")), steps)


def read_log(path, space: Space) -> tuple[np.ndarray, list[np.ndarray]]:
    """Columns named like the settings; every other column with numbers named 'score...' is a taster."""
    path = Path(path)
    if not path.exists():
        return np.empty((0, len(space.names))), []
    with path.open(encoding="utf8", newline="") as f:
        rows = list(csv.DictReader(f))
    tasters = [k for k in (rows[0] if rows else {}) if k and k.lower().startswith("score")]
    X, Y = [], []
    for i, r in enumerate(rows, 2):
        y = np.array([float(r[k]) if (r[k] or "").strip() else np.nan for k in tasters])
        if np.isnan(y).all():
            continue  # still fermenting
        x = np.array([float(r[n]) for n in space.names])
        if abs(x[: space.q].sum() - 1) > 0.02:
            raise ValueError(f"line {i}: the shares sum to {x[: space.q].sum():.2f}, not 1")
        x[: space.q] /= x[: space.q].sum()
        X.append(x)
        Y.append(y)
    return np.array(X).reshape(-1, len(space.names)), Y


def write_plan(path, space: Space, recipes, tasters: int = 3) -> None:
    """Append recipes with empty score columns to the logbook."""
    path = Path(path)
    new = not path.exists()
    if not new:
        with path.open(encoding="utf8", newline="") as f:
            head = next(csv.reader(f))
    else:
        head = [*space.names, *(f"score {i + 1}" for i in range(tasters))]
    with path.open("a", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, head, restval="", lineterminator="\n")
        if new:
            w.writeheader()
        for x in np.atleast_2d(recipes):
            w.writerow({n: f"{v:g}" for n, v in zip(space.names, x)})

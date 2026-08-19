import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fraud_graph.temporal_split import temporal_split, walk_forward_split


def _steps_df(steps: list[int]) -> pd.DataFrame:
    return pd.DataFrame({"step": steps, "value": range(len(steps))})


def test_temporal_split_is_chronological_and_covers_all_rows() -> None:
    df = _steps_df(list(range(1, 101)))
    train, val, test = temporal_split(df, train_frac=0.7, val_frac=0.15)

    assert len(train) + len(val) + len(test) == len(df)
    assert train["step"].max() < val["step"].min()
    assert val["step"].max() < test["step"].min()


def test_walk_forward_split_windows_are_strictly_ordered() -> None:
    df = _steps_df(list(range(1, 101)))
    history, train, val, test = walk_forward_split(df, history_frac=0.4, train_frac=0.7, val_frac=0.15)

    assert len(history) + len(train) + len(val) + len(test) == len(df)
    assert history["step"].max() < train["step"].min()
    assert train["step"].max() < val["step"].min()
    assert val["step"].max() < test["step"].min()

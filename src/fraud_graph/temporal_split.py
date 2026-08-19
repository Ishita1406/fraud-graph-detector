from __future__ import annotations

import pandas as pd


def temporal_split(
    df: pd.DataFrame, train_frac: float = 0.7, val_frac: float = 0.15
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    max_step = int(df["step"].max())
    train_cutoff = int(max_step * train_frac)
    val_cutoff = int(max_step * (train_frac + val_frac))
    train = df[df["step"] <= train_cutoff]
    val = df[(df["step"] > train_cutoff) & (df["step"] <= val_cutoff)]
    test = df[df["step"] > val_cutoff]
    return train, val, test


def walk_forward_split(
    df: pd.DataFrame,
    history_frac: float = 0.47,
    train_frac: float = 0.7,
    val_frac: float = 0.15,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Four strictly-ordered windows: history, train, val, test.

    `history` exists so `train` rows can be scored against a graph profile built
    from data strictly before them, instead of a profile built from train itself
    (which would let a training row's own label leak into its own account's
    graph features). `val` and `test` are scored the same way, against profiles
    built from everything before them (history+train, and history+train+val).
    """
    max_step = int(df["step"].max())
    history_cutoff = int(max_step * history_frac)
    train_cutoff = int(max_step * train_frac)
    val_cutoff = int(max_step * (train_frac + val_frac))

    history = df[df["step"] <= history_cutoff]
    train = df[(df["step"] > history_cutoff) & (df["step"] <= train_cutoff)]
    val = df[(df["step"] > train_cutoff) & (df["step"] <= val_cutoff)]
    test = df[df["step"] > val_cutoff]
    return history, train, val, test

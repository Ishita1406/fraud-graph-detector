from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator

import pandas as pd

from fraud_graph import config

logger = logging.getLogger(__name__)

KAGGLE_DATASET_HANDLE = "ealaxi/paysim1"

COLUMN_RENAME_MAP = {
    "step": "step",
    "type": "transaction_type",
    "amount": "amount",
    "nameOrig": "name_orig",
    "oldbalanceOrg": "old_balance_orig",
    "newbalanceOrig": "new_balance_orig",
    "nameDest": "name_dest",
    "oldbalanceDest": "old_balance_dest",
    "newbalanceDest": "new_balance_dest",
    "isFraud": "is_fraud",
    "isFlaggedFraud": "is_flagged_fraud",
}

READ_DTYPES = {
    "step": "int32",
    "type": "category",
    "amount": "float32",
    "nameOrig": "string",
    "oldbalanceOrg": "float32",
    "newbalanceOrig": "float32",
    "nameDest": "string",
    "oldbalanceDest": "float32",
    "newbalanceDest": "float32",
    "isFraud": "int8",
    "isFlaggedFraud": "int8",
}

FRAUD_LABEL_COLUMN = "is_fraud"
BUSINESS_RULE_FLAG_COLUMN = "is_flagged_fraud"  # a rule-based flag, NOT the ground-truth label
TRANSACTION_FIELDS = [
    "step",
    "transaction_type",
    "amount",
    "old_balance_orig",
    "new_balance_orig",
    "old_balance_dest",
    "new_balance_dest",
]
GRAPH_FIELDS = {
    "name_orig": "source node (originating account)",
    "name_dest": "destination node (receiving account)",
    "amount": "edge weight",
    "transaction_type": "edge attribute (CASH_IN/CASH_OUT/DEBIT/PAYMENT/TRANSFER)",
    "step": "edge timestamp (simulation hour, 1..744), enables time-ordered/temporal graph",
}


def download_dataset() -> Path:
    """Download PaySim via kagglehub (cached under KAGGLEHUB_CACHE) and return its directory."""
    import kagglehub  # imported lazily so config.KAGGLEHUB_CACHE is set first

    dataset_dir = Path(kagglehub.dataset_download(KAGGLE_DATASET_HANDLE))
    logger.info("PaySim dataset available at %s", dataset_dir)
    return dataset_dir


def find_csv_path() -> Path:
    """Locate the single PaySim CSV inside the kagglehub cache, downloading it if absent."""
    dataset_dir = download_dataset()
    csv_files = sorted(dataset_dir.glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV file found in {dataset_dir}")
    if len(csv_files) > 1:
        logger.warning("Expected exactly one CSV, found %d: %s", len(csv_files), csv_files)
    return csv_files[0]


def iter_chunks(chunksize: int = 500_000, csv_path: Path | None = None) -> Iterator[pd.DataFrame]:
    """Yield the PaySim CSV in chunks, with renamed columns and memory-efficient dtypes."""
    path = csv_path or find_csv_path()
    for chunk in pd.read_csv(path, dtype=READ_DTYPES, chunksize=chunksize):
        yield chunk.rename(columns=COLUMN_RENAME_MAP)


def standardize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename a raw-PaySim-schema DataFrame's columns to this project's snake_case names."""
    return df.rename(columns=COLUMN_RENAME_MAP)


def load_paysim(nrows: int | None = None, columns: list[str] | None = None) -> pd.DataFrame:
    """Load PaySim into memory (optionally a row/column subset) with memory-efficient dtypes.

    For full-dataset statistics prefer `iter_chunks` / `compute_dataset_profile`, which never
    hold the whole ~6.3M-row frame at once.
    """
    path = find_csv_path()
    usecols = None
    dtype = READ_DTYPES
    if columns is not None:
        raw_columns = {v: k for k, v in COLUMN_RENAME_MAP.items()}
        usecols = [raw_columns.get(c, c) for c in columns]
        dtype = {k: v for k, v in READ_DTYPES.items() if k in usecols}
    df = pd.read_csv(path, dtype=dtype, usecols=usecols, nrows=nrows)
    return standardize_columns(df)


@dataclass
class DatasetProfile:
    csv_path: str
    file_size_bytes: int
    row_count: int
    columns: list[str]
    dtypes: dict[str, str]
    missing_counts: dict[str, int]
    fraud_label_column: str
    business_rule_flag_column: str
    class_distribution: dict[str, int]
    transaction_type_distribution: dict[str, int] = field(default_factory=dict)

    @property
    def fraud_ratio(self) -> float:
        total = sum(self.class_distribution.values())
        fraud = self.class_distribution.get("1", 0)
        return fraud / total if total else 0.0


def compute_dataset_profile(chunksize: int = 500_000) -> DatasetProfile:
    """Profile the full PaySim CSV via chunked reads (row count, dtypes, missing values,
    class distribution) without ever materializing the whole file as one DataFrame."""
    path = find_csv_path()

    row_count = 0
    missing_counts: dict[str, int] = {}
    class_counts: dict[str, int] = {}
    type_counts: dict[str, int] = {}
    dtypes: dict[str, str] = {}
    columns: list[str] = []

    for i, chunk in enumerate(iter_chunks(chunksize=chunksize, csv_path=path)):
        if i == 0:
            columns = list(chunk.columns)
            dtypes = {col: str(dt) for col, dt in chunk.dtypes.items()}

        row_count += len(chunk)

        for col, n_missing in chunk.isna().sum().items():
            missing_counts[col] = missing_counts.get(col, 0) + int(n_missing)

        for label, count in chunk[FRAUD_LABEL_COLUMN].value_counts().items():
            key = str(label)
            class_counts[key] = class_counts.get(key, 0) + int(count)

        for ttype, count in chunk["transaction_type"].value_counts().items():
            key = str(ttype)
            type_counts[key] = type_counts.get(key, 0) + int(count)

    return DatasetProfile(
        csv_path=str(path),
        file_size_bytes=path.stat().st_size,
        row_count=row_count,
        columns=columns,
        dtypes=dtypes,
        missing_counts=missing_counts,
        fraud_label_column=FRAUD_LABEL_COLUMN,
        business_rule_flag_column=BUSINESS_RULE_FLAG_COLUMN,
        class_distribution=class_counts,
        transaction_type_distribution=type_counts,
    )

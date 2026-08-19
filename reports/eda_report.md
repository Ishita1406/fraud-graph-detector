# PaySim EDA / Preprocessing Report

## Dataset location
- Source: Kaggle `ealaxi/paysim1` via `kagglehub.dataset_download()`
- Cached at: `/mnt/storage/fraud-detection/data/kagglehub_cache/datasets/ealaxi/paysim1/versions/2/PS_20174392719_1491204439457_log.csv`
- File size on disk: 470.7 MB (0.46 GB)
- Single CSV file, no manual download, no duplicate copies created.

## Shape
- Rows: 6,362,620
- Columns: 11

## Columns and dtypes (post-cleaning, memory-optimized)

| column | dtype | missing |
|---|---|---|
| step | int32 | 0 |
| transaction_type | category | 0 |
| amount | float32 | 0 |
| name_orig | string | 0 |
| old_balance_orig | float32 | 0 |
| new_balance_orig | float32 | 0 |
| name_dest | string | 0 |
| old_balance_dest | float32 | 0 |
| new_balance_dest | float32 | 0 |
| is_fraud | int8 | 0 |
| is_flagged_fraud | int8 | 0 |

**Missing values: 0 across all columns.** PaySim is a clean simulated dataset — no imputation needed.

## Fraud label
- Ground-truth label: **`is_fraud`** (binary: 1 = fraud, 0 = legitimate).
- `is_flagged_fraud` is a separate column — an in-simulation business rule that flags illegal attempts to transfer >200,000 in a single transaction. It is **not** the ground-truth label and should not be used as one.

## Class distribution
- Legitimate (`is_fraud=0`): 6,354,407 (99.8709%)
- Fraud (`is_fraud=1`): 8,213 (0.1291%)
- **Fraud ratio: 0.001291 (0.1291%)** — a severe class imbalance; modeling needs to account for this (class weighting / scale_pos_weight / PR-AUC evaluation, not plain accuracy).

## Transaction type distribution

| type | count |
|---|---|
| CASH_OUT | 2,237,500 |
| PAYMENT | 2,151,495 |
| CASH_IN | 1,399,284 |
| TRANSFER | 532,909 |
| DEBIT | 41,432 |

### Fraud only occurs in TRANSFER and CASH_OUT

| type | fraud count |
|---|---|
| CASH_OUT | 4,116 |
| TRANSFER | 4,097 |

CASH_IN, DEBIT, and PAYMENT transactions have zero fraud cases in this dataset. This is a strong signal for later feature engineering and graph construction: the fraud-relevant subgraph is built from TRANSFER/CASH_OUT edges.

## Transaction-related fields

- `step`
- `transaction_type`
- `amount`
- `old_balance_orig`
- `new_balance_orig`
- `old_balance_dest`
- `new_balance_dest`

## Fields useful for graph construction

- `name_orig` — source node (originating account)
- `name_dest` — destination node (receiving account)
- `amount` — edge weight
- `transaction_type` — edge attribute (CASH_IN/CASH_OUT/DEBIT/PAYMENT/TRANSFER)
- `step` — edge timestamp (simulation hour, 1..744), enables time-ordered/temporal graph

The typical fraud pattern in PaySim — empty an account via TRANSFER then CASH_OUT through a second account — is only visible as a *graph* (a chain of `name_orig` -> `name_dest` edges over `step`), not from any single row. This motivates modeling transactions as a graph (NetworkX, then Neo4j) rather than row-by-row.

## Memory-efficiency notes
- Profiling above was computed via chunked reads (`pandas.read_csv(..., chunksize=500_000)`), never holding the full ~6.3M-row file in memory at once. Peak RSS while profiling: ~350 MB.
- For comparison, loading the entire file into a single DataFrame (with dtypes already optimized: int8/int32/float32/category instead of pandas defaults) uses ~980 MB (`df.memory_usage(deep=True)`), with the process peaking at ~1.7 GB RSS.
- No cleaned copy of the dataset was written to disk. `src/fraud_graph/preprocessing.py` loads and cleans PaySim on demand (`load_paysim()`, `iter_chunks()`), so downstream code reuses the same 471 MB source file rather than duplicating it.

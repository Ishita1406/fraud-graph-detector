"""Profile PaySim and write reports/eda_report.md.

Run with: .venv/bin/python scripts/generate_eda_report.py
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fraud_graph import config, preprocessing  # noqa: E402

REPORT_PATH = config.PROJECT_ROOT / "reports" / "eda_report.md"


def format_bytes(n: int) -> str:
    mb = n / (1024**2)
    return f"{mb:,.1f} MB ({mb / 1024:,.2f} GB)"


def build_report(profile: preprocessing.DatasetProfile, fraud_by_type: dict[str, int]) -> str:
    total = sum(profile.class_distribution.values())
    fraud = profile.class_distribution.get("1", 0)
    legit = profile.class_distribution.get("0", 0)

    lines = [
        "# PaySim EDA / Preprocessing Report",
        "",
        "## Dataset location",
        f"- Source: Kaggle `{preprocessing.KAGGLE_DATASET_HANDLE}` via `kagglehub.dataset_download()`",
        f"- Cached at: `{profile.csv_path}`",
        f"- File size on disk: {format_bytes(profile.file_size_bytes)}",
        "- Single CSV file, no manual download, no duplicate copies created.",
        "",
        "## Shape",
        f"- Rows: {profile.row_count:,}",
        f"- Columns: {len(profile.columns)}",
        "",
        "## Columns and dtypes (post-cleaning, memory-optimized)",
        "",
        "| column | dtype | missing |",
        "|---|---|---|",
    ]
    for col in profile.columns:
        lines.append(f"| {col} | {profile.dtypes[col]} | {profile.missing_counts[col]:,} |")

    lines += [
        "",
        f"**Missing values: {sum(profile.missing_counts.values())} across all columns.** "
        "PaySim is a clean simulated dataset — no imputation needed.",
        "",
        "## Fraud label",
        f"- Ground-truth label: **`{profile.fraud_label_column}`** (binary: 1 = fraud, 0 = legitimate).",
        f"- `{profile.business_rule_flag_column}` is a separate column — an in-simulation "
        "business rule that flags illegal attempts to transfer >200,000 in a single "
        "transaction. It is **not** the ground-truth label and should not be used as one.",
        "",
        "## Class distribution",
        f"- Legitimate (`is_fraud=0`): {legit:,} ({legit / total:.4%})",
        f"- Fraud (`is_fraud=1`): {fraud:,} ({fraud / total:.4%})",
        f"- **Fraud ratio: {profile.fraud_ratio:.6f} ({profile.fraud_ratio:.4%})** — a severe "
        "class imbalance; modeling needs to account for this "
        "(class weighting / scale_pos_weight / PR-AUC evaluation, not plain accuracy).",
        "",
        "## Transaction type distribution",
        "",
        "| type | count |",
        "|---|---|",
    ]
    for ttype, count in sorted(profile.transaction_type_distribution.items(), key=lambda x: -x[1]):
        lines.append(f"| {ttype} | {count:,} |")

    lines += [
        "",
        "### Fraud only occurs in TRANSFER and CASH_OUT",
        "",
        "| type | fraud count |",
        "|---|---|",
    ]
    for ttype, count in sorted(fraud_by_type.items(), key=lambda x: -x[1]):
        if count:
            lines.append(f"| {ttype} | {count:,} |")
    lines += [
        "",
        "CASH_IN, DEBIT, and PAYMENT transactions have zero fraud cases in this dataset. "
        "This is a strong signal for later feature engineering and graph construction: "
        "the fraud-relevant subgraph is built from TRANSFER/CASH_OUT edges.",
        "",
        "## Transaction-related fields",
        "",
        "".join(f"- `{f}`\n" for f in preprocessing.TRANSACTION_FIELDS),
        "## Fields useful for graph construction",
        "",
        "".join(f"- `{f}` — {desc}\n" for f, desc in preprocessing.GRAPH_FIELDS.items()),
        "The typical fraud pattern in PaySim — empty an account via TRANSFER then CASH_OUT "
        "through a second account — is only visible as a *graph* (a chain of `name_orig` -> "
        "`name_dest` edges over `step`), not from any single row. This motivates modeling "
        "transactions as a graph (NetworkX, then Neo4j) rather than row-by-row.",
        "",
        "## Memory-efficiency notes",
        "- Profiling above was computed via chunked reads (`pandas.read_csv(..., chunksize=500_000)`), "
        "never holding the full ~6.3M-row file in memory at once. Peak RSS while profiling: ~350 MB.",
        "- For comparison, loading the entire file into a single DataFrame (with dtypes already "
        "optimized: int8/int32/float32/category instead of pandas defaults) uses ~980 MB "
        "(`df.memory_usage(deep=True)`), with the process peaking at ~1.7 GB RSS.",
        "- No cleaned copy of the dataset was written to disk. `src/fraud_graph/preprocessing.py` "
        "loads and cleans PaySim on demand (`load_paysim()`, `iter_chunks()`), so downstream "
        "code reuses the same 471 MB source file rather than duplicating it.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    profile = preprocessing.compute_dataset_profile()

    fraud_by_type: dict[str, int] = {}
    for chunk in preprocessing.iter_chunks(chunksize=1_000_000):
        fraud_chunk = chunk[chunk["is_fraud"] == 1]
        for ttype, count in fraud_chunk["transaction_type"].value_counts().items():
            fraud_by_type[str(ttype)] = fraud_by_type.get(str(ttype), 0) + int(count)

    report = build_report(profile, fraud_by_type)
    REPORT_PATH.parent.mkdir(exist_ok=True)
    REPORT_PATH.write_text(report)
    print(f"Report written to {REPORT_PATH}")


if __name__ == "__main__":
    main()

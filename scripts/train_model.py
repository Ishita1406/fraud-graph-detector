"""Train the XGBoost fraud model on transaction + graph features.

Run with: .venv/bin/python scripts/train_model.py
"""

from __future__ import annotations

import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd  # noqa: E402

from fraud_graph import config  # noqa: E402
from fraud_graph import model as model_module  # noqa: E402
from fraud_graph.features import FEATURE_COLUMNS, build_feature_table  # noqa: E402
from fraud_graph.graph_profile import build_graph_profile  # noqa: E402
from fraud_graph.preprocessing import load_paysim  # noqa: E402
from fraud_graph.temporal_split import walk_forward_split  # noqa: E402

MODEL_DIR = config.PROJECT_ROOT / "models"
REPORT_PATH = config.PROJECT_ROOT / "reports" / "model_report.md"


def main() -> None:
    t0 = time.time()
    df = load_paysim()
    print(f"loaded {len(df)} rows in {time.time() - t0:.1f}s")

    history, train_df, val_df, test_df = walk_forward_split(df)
    print(f"history={len(history)} train={len(train_df)} val={len(val_df)} test={len(test_df)}")
    print(
        f"train fraud={int(train_df['is_fraud'].sum())} "
        f"val fraud={int(val_df['is_fraud'].sum())} "
        f"test fraud={int(test_df['is_fraud'].sum())}"
    )

    t0 = time.time()
    profile_for_train = build_graph_profile(history)
    profile_for_val = build_graph_profile(pd.concat([history, train_df], ignore_index=True))
    profile_for_test = build_graph_profile(
        pd.concat([history, train_df, val_df], ignore_index=True)
    )
    print(f"walk-forward graph profiles built in {time.time() - t0:.1f}s")

    t0 = time.time()
    X_train, y_train = build_feature_table(train_df, profile_for_train)
    X_val, y_val = build_feature_table(val_df, profile_for_val)
    X_test, y_test = build_feature_table(test_df, profile_for_test)
    print(f"feature tables built in {time.time() - t0:.1f}s")

    t0 = time.time()
    model = model_module.train_model(X_train, y_train, X_val, y_val)
    print(f"model trained in {time.time() - t0:.1f}s")

    val_proba = model.predict_proba(X_val)[:, 1]
    threshold = model_module.best_f1_threshold(y_val, val_proba)
    print(f"chosen threshold (best F1 on val): {threshold:.4f}")

    val_metrics = model_module.evaluate_model(model, X_val, y_val, threshold)
    test_metrics = model_module.evaluate_model(model, X_test, y_test, threshold)

    t0 = time.time()
    deployment_profile = build_graph_profile(df)
    print(f"deployment profile (full history) built in {time.time() - t0:.1f}s")

    MODEL_DIR.mkdir(exist_ok=True)
    model_module.save_model(model, MODEL_DIR / "xgb_fraud_model.json")
    with open(MODEL_DIR / "graph_profile.pkl", "wb") as f:
        pickle.dump(deployment_profile, f)
    with open(MODEL_DIR / "threshold.txt", "w") as f:
        f.write(str(threshold))

    importances = sorted(zip(FEATURE_COLUMNS, model.feature_importances_), key=lambda p: -p[1])
    zero_variance = [
        c for c in FEATURE_COLUMNS if c != "transaction_type" and X_train[c].nunique() <= 1
    ]

    lines = [
        "# Fraud Model Report (XGBoost + graph features)",
        "",
        "## Data split (walk-forward, by `step`)",
        f"- history (profile only, never scored): {len(history):,} rows "
        f"(steps <= {int(history['step'].max())})",
        f"- train: {len(train_df):,} rows, {int(train_df['is_fraud'].sum()):,} fraud",
        f"- val: {len(val_df):,} rows, {int(val_df['is_fraud'].sum()):,} fraud",
        f"- test: {len(test_df):,} rows, {int(test_df['is_fraud'].sum()):,} fraud "
        f"(steps > {int(val_df['step'].max())})",
        "",
        "## Avoiding leakage in the graph features",
        "An early version of this pipeline built one graph profile from the whole "
        "train split and used it to score train, val, and test alike. Val/test "
        "ROC-AUC came out at exactly 0.5000 -- no discriminative power at all. "
        "The cause: PaySim mostly uses one-time account ids (only ~0.3% of "
        "val/test origin accounts had ever appeared in train), so the strongest "
        "graph features (`orig_pagerank`, `orig_suspicious_neighbor_count`) were "
        "highly predictive on train purely because a training row's own fraud "
        "label had contributed to its own account's profile, and fell back to a "
        "constant default for almost every val/test row -- a self-referential "
        "leak the model had learned to lean on.",
        "",
        "Fixed with a walk-forward split: `history` -> `train` -> `val` -> `test`, "
        "four strictly ordered windows. Each split's graph profile is built only "
        "from data strictly before it (train's profile comes from `history`; "
        "val's from `history`+`train`; test's from `history`+`train`+`val`), so "
        "no row's own label can ever reach its own features, in any split.",
        "",
        "## Threshold",
        f"Chosen by maximizing F1 on the **validation** set: {threshold:.4f}. "
        "Applied unchanged to test -- the test set is never used for threshold "
        "selection.",
        "",
        "## Validation metrics",
        f"- precision: {val_metrics['precision']:.4f}",
        f"- recall: {val_metrics['recall']:.4f}",
        f"- f1: {val_metrics['f1']:.4f}",
        f"- roc_auc: {val_metrics['roc_auc']:.6f}",
        f"- pr_auc: {val_metrics['pr_auc']:.6f}",
        f"- confusion_matrix (rows=actual, cols=predicted): {val_metrics['confusion_matrix']}",
        "",
        "## Test metrics (final, unbiased)",
        f"- precision: {test_metrics['precision']:.4f}",
        f"- recall: {test_metrics['recall']:.4f}",
        f"- f1: {test_metrics['f1']:.4f}",
        f"- roc_auc: {test_metrics['roc_auc']:.6f}",
        f"- pr_auc: {test_metrics['pr_auc']:.6f}",
        f"- confusion_matrix (rows=actual, cols=predicted): {test_metrics['confusion_matrix']}",
        "",
        "## Feature importance (gain-based, top 15)",
        "",
        "| feature | importance |",
        "|---|---|",
    ]
    for name, imp in importances[:15]:
        lines.append(f"| {name} | {imp:.4f} |")
    if zero_variance:
        lines += [
            "",
            f"Zero-variance features on train (kept in the pipeline, no signal in this "
            f"dataset): {', '.join(zero_variance)}.",
        ]
    lines += [
        "",
        "## Deployed artifact",
        "The saved graph profile (`models/graph_profile.pkl`) is rebuilt from the "
        "**entire** dataset (history+train+val+test) -- the most complete history "
        "available at deployment time. It is not the profile used for any of the "
        "evaluation numbers above.",
        "",
    ]

    REPORT_PATH.parent.mkdir(exist_ok=True)
    REPORT_PATH.write_text("\n".join(lines))
    print(f"report written to {REPORT_PATH}")


if __name__ == "__main__":
    main()

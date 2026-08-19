# Fraud Model Report (XGBoost + graph features)

## Data split (walk-forward, by `step`)
- history (profile only, never scored): 4,915,670 rows (steps <= 349)
- train: 1,166,337 rows, 1,894 fraud
- val: 191,147 rows, 1,180 fraud
- test: 89,466 rows, 1,252 fraud (steps > 631)

## Avoiding leakage in the graph features
An early version of this pipeline built one graph profile from the whole train split and used it to score train, val, and test alike. Val/test ROC-AUC came out at exactly 0.5000 -- no discriminative power at all. The cause: PaySim mostly uses one-time account ids (only ~0.3% of val/test origin accounts had ever appeared in train), so the strongest graph features (`orig_pagerank`, `orig_suspicious_neighbor_count`) were highly predictive on train purely because a training row's own fraud label had contributed to its own account's profile, and fell back to a constant default for almost every val/test row -- a self-referential leak the model had learned to lean on.

Fixed with a walk-forward split: `history` -> `train` -> `val` -> `test`, four strictly ordered windows. Each split's graph profile is built only from data strictly before it (train's profile comes from `history`; val's from `history`+`train`; test's from `history`+`train`+`val`), so no row's own label can ever reach its own features, in any split.

## Threshold
Chosen by maximizing F1 on the **validation** set: 0.9937. Applied unchanged to test -- the test set is never used for threshold selection.

## Validation metrics
- precision: 0.9901
- recall: 0.9347
- f1: 0.9616
- roc_auc: 0.999976
- pr_auc: 0.996206
- confusion_matrix (rows=actual, cols=predicted): [[189956, 11], [77, 1103]]

## Test metrics (final, unbiased)
- precision: 0.9830
- recall: 0.9257
- f1: 0.9535
- roc_auc: 0.999959
- pr_auc: 0.996976
- confusion_matrix (rows=actual, cols=predicted): [[88194, 20], [93, 1159]]

## Feature importance (gain-based, top 15)

| feature | importance |
|---|---|
| orig_balance_delta | 0.5717 |
| new_balance_orig | 0.1455 |
| amount_to_orig_balance_ratio | 0.0833 |
| orig_new_balance_zero | 0.0744 |
| new_balance_dest | 0.0260 |
| step_of_day | 0.0236 |
| amount | 0.0197 |
| transaction_type | 0.0180 |
| dest_balance_delta | 0.0148 |
| dest_degree_centrality | 0.0101 |
| old_balance_orig | 0.0087 |
| dest_pagerank | 0.0013 |
| dest_old_balance_zero | 0.0011 |
| old_balance_dest | 0.0011 |
| dest_degree | 0.0003 |

Zero-variance features on train (kept in the pipeline, no signal in this dataset): orig_cycle_indicator, dest_cycle_indicator.

## Deployed artifact
The saved graph profile (`models/graph_profile.pkl`) is rebuilt from the **entire** dataset (history+train+val+test) -- the most complete history available at deployment time. It is not the profile used for any of the evaluation numbers above.

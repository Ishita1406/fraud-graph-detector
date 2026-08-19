# Neo4j Graph Schema

## Scope

Only the fraud ego subgraph is loaded: every account that appears in a
fraudulent PaySim transaction, plus every other transaction those accounts
made (see `graph_builder.extract_fraud_accounts` /
`extract_ego_subgraph_transactions`, same subset used for the NetworkX
analysis). That's ~65,694 transactions / ~73,863 accounts, against 6.36M
rows / 9.07M accounts in the full dataset. Neo4j runs in a single Docker
container with a 512MB heap / 256MB page cache; loading the full dataset
isn't necessary for graph investigation and wouldn't fit that budget.

## Nodes

`(:Account {id})` — every account. Also carries a role label:

- `(:Account:Customer)` — id starts with `C`. Always the origin of a
  transaction; can also be a destination.
- `(:Account:Merchant)` — id starts with `M`. Only ever a destination
  (PAYMENT transactions), never involved in fraud.

`id` is the only node property — PaySim gives no other account attributes.
`id` has a uniqueness constraint (`account_id_unique`), which Neo4j also
uses as an index for the `MERGE` in the loader.

No `Transaction` node exists. PaySim has no transaction id, so a
transaction is modeled as a relationship, not a node.

## Relationships

`(:Account)-[:TRANSACTION]->(:Account)`, directed origin to destination.
Properties:

| property | type | meaning |
|---|---|---|
| `step` | int | simulation hour, 1-744 |
| `amount` | float | transaction amount |
| `type` | string | CASH_IN / CASH_OUT / DEBIT / PAYMENT / TRANSFER |
| `is_fraud` | bool | ground-truth label |
| `is_flagged_fraud` | bool | PaySim's own rule-based flag, not ground truth |

Balance fields (`oldbalanceOrg`, `newbalanceOrig`, `oldbalanceDest`,
`newbalanceDest`) are not loaded — they're transaction bookkeeping, not
graph structure, and aren't used by any of the queries below. They stay in
the source CSV and get pulled in directly if a later feature needs them.

Indexes: `transaction_step_index` and `transaction_fraud_index`, both on
the `TRANSACTION` relationship, support the time-ordered and fraud-filtered
queries below.

## Cypher queries

All in `src/fraud_graph/neo4j_queries.py`.

1. **Account-to-account transfers** — every outgoing transaction from one
   account, time-ordered.
2. **Shared entities** — accounts received into by more than one distinct
   sender (a fan-in / shared-destination pattern).
3. **High-degree accounts** — ranked by total (in + out) degree.
4. **Suspicious neighborhoods** — accounts with at least `min_edges`
   transactions, ranked by the fraction of those that are fraud, not by raw
   volume.
5. **Transaction paths** — shortest path between two named accounts.
6. **Potential circular flows** — directed cycles of length 2-6.
7. **Connections to known fraudulent transactions** — accounts one hop from
   a fraud transaction, and what non-fraud transactions connect them.

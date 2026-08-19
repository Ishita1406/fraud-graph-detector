# Fraud Graph Report (NetworkX)

## Why the graph is *not* the full 6.36M-row dataset
PaySim has no transaction id, so a transaction is an edge, not a node -- a full-dataset NetworkX `MultiDiGraph` would need ~9.07M account nodes and ~6.36M transaction edges, which is a multi-GB Python object for marginal benefit over direct pandas aggregation. Two strategies are used instead:

1. **Full-dataset degree & connected components**: chunked pandas aggregation + a union-find over account ids -- no NetworkX object built at all.
2. **Everything needing real graph algorithms** (shortest path, centrality, cycle detection, hub ranking): a NetworkX graph built only over the **fraud ego subgraph** -- every account that appears in a fraud transaction, plus every other transaction those accounts made. Fraud accounts barely reuse each other directly (8,213 fraud transactions touch 16,382 distinct accounts), so this 1-hop expansion is what actually gives the graph algorithms something to work with.

## Graph schema

### Node types
PaySim encodes account role directly in the account id prefix (not invented here — read straight from `name_orig`/`name_dest`):

| node type | id prefix | notes |
|---|---|---|
| `customer` | `C...` | Always the origin (`name_orig` is 100% `C` in the full dataset). Can also be a destination. |
| `merchant` | `M...` | Only ever a destination, only for `PAYMENT` transactions. Never originates a transaction, never involved in fraud (0 of 8,213 fraud rows touch an `M` account). |

No `device`, IP, or other identity signal exists in PaySim, so no such node type was added — the dataset genuinely doesn't support one (this will come from the synthetic streaming producer built later, not from PaySim).

No separate `transaction` node type was used, for the reason above: it would multiply node count by ~6.36M for no analytical gain over an edge attribute.

### Edge type
One edge type: a transaction, directed `name_orig -> name_dest`. The graph is a `MultiDiGraph` (parallel edges allowed) since the same account pair can transact more than once. Edge attributes: `step` (hour, 1-744), `amount` (= edge `weight`), `transaction_type` (CASH_IN/CASH_OUT/DEBIT/PAYMENT/TRANSFER), `is_fraud`, `is_flagged_fraud`.

## Graph statistics

### Full dataset (via pandas + union-find, no NetworkX object)
- Unique accounts: 9,073,900
- Top out-degree (sends to N others): [('C1999539787', 3), ('C1065307291', 3), ('C545315117', 3), ('C400299098', 3), ('C2098525306', 3)]
- Top in-degree (receives from N others): [('C1286084959', 113), ('C985934102', 109), ('C665576141', 105), ('C2083562754', 102), ('C248609774', 101)]
- Connected components (weak): 2,711,280
- Largest component size: 121 accounts
- Component size distribution: {'1': 0, '2-10': 2566007, '11-100': 145256, '101-1000': 17, '1000+': 0}

**Finding:** there is no giant connected component. PaySim's graph is naturally fragmented into ~2.7M small clusters (mostly 2-10 accounts); the largest is only 121 accounts. Each simulated account transacts with very few distinct counterparties (max out-degree in the whole dataset is 3), so this is a property of the simulation, not a bug in the computation.

### Fraud ego subgraph (the NetworkX graph)
- Nodes: 73,863
- Edges: 65,694
- Of which fraud edges: 8,213
- Weakly connected components: 8,169
- Largest component: 90 accounts
- Build time: 21.6s, peak RSS during build: 373 MB

## Degree
Top accounts in the ego subgraph by total degree:

| account | node_type | in_degree | out_degree | total_degree |
|---|---|---|---|---|
| C716083600 | customer | 89 | 0 | 89 |
| C667346055 | customer | 86 | 0 | 86 |
| C932583850 | customer | 82 | 0 | 82 |
| C766681183 | customer | 80 | 0 | 80 |
| C803116137 | customer | 77 | 0 | 77 |
| C991505714 | customer | 72 | 0 | 72 |
| C1481851679 | customer | 67 | 0 | 67 |
| C2094777811 | customer | 65 | 0 | 65 |
| C1060563153 | customer | 63 | 0 | 63 |
| C1181708889 | customer | 63 | 0 | 63 |

## Connected components
8,169 components in the ego subgraph, largest 90 accounts. Sizes are small and fragmented here too — consistent with the full-dataset finding above.

## Shortest path (example)
Path from `C1305486145` to `C553264065` (a known fraud edge): `['C1305486145', 'C553264065']` (1 hop). Direct edges naturally have a path length of 1; this becomes meaningful once intermediary accounts (e.g. a mule account) sit between origin and destination.

## Centrality
(computed in 13.3s; betweenness approximated from a 200-node sample since exact betweenness is O(V*E) and this graph has tens of thousands of nodes)

| account | degree_centrality | pagerank | betweenness_centrality |
|---|---|---|---|
| C716083600 | 0.0012049497711949311 | 0.0005712161632079375 | 0.0 |
| C667346055 | 0.00116433348677263 | 0.0005522279609730928 | 0.0 |
| C932583850 | 0.0011101784408762286 | 0.0005269103579932999 | 0.0 |
| C766681183 | 0.001083100917928028 | 0.0005142515565034034 | 0.0 |
| C803116137 | 0.0010424846335057268 | 0.0004952633542685587 | 0.0 |

## Suspicious hubs
Ranked by fraud-edge ratio, not raw degree — a high-degree account with a low fraud ratio (e.g. a busy but legitimate account) is not what this is looking for:

| account | node_type | in_deg | out_deg | counterparties | fraud_edges | fraud_ratio |
|---|---|---|---|---|---|---|
| C668046170 | customer | 5 | 0 | 5 | 2 | 0.40 |
| C1780714769 | customer | 6 | 0 | 6 | 2 | 0.33 |
| C1185292292 | customer | 6 | 0 | 6 | 2 | 0.33 |
| C505532836 | customer | 6 | 0 | 6 | 2 | 0.33 |
| C1259079602 | customer | 9 | 0 | 9 | 2 | 0.22 |

**Contrast:** the single highest-degree account in the ego subgraph (`C716083600`, in-degree 89) does NOT appear in this suspicious-hub list — inspecting it directly shows only 1 of its 89 incoming transactions is fraud-flagged (ratio 0.01), so it's most likely a reused simulation id, not a mule account. This is exactly the false positive that ranking by fraud ratio (instead of raw degree) is meant to avoid.

## Transaction relationship patterns (fan-in / fan-out)
- Fan-in accounts (>=5 distinct senders): 3,802
- Fan-out accounts (>=2 distinct receivers): 28

Fan-in is common; fan-out is essentially absent (max out-degree anywhere in the full 6.36M-row dataset is 3). PaySim customers almost always send at most one or two transactions in the whole simulation, so any fan-out-style structuring pattern (one account splitting money out to many receivers) is not present in this dataset.

## Circular transaction patterns
**None found.** `nx.simple_cycles` (bound to length 6) on the 73,863-node ego subgraph returned 0 cycles. Only 18 of the 73,863 accounts have both an incoming and an outgoing edge at all (a necessary condition for being on any cycle) — money in PaySim mostly moves in one direction per account (in *or* out, rarely both). The documented PaySim fraud pattern is linear (drain an account via TRANSFER, then CASH_OUT through a second account), not a multi-hop laundering ring, and that is what the graph shows. This is worth stating plainly rather than reporting a pattern that isn't there.

## Memory usage
(each figure is `ru_maxrss` captured right after its step, before the next -- heavier -- step runs, since process peak RSS never decreases)
- Ego subgraph build alone (73,863 nodes, 65,694 edges): 21.6s, peak RSS 373 MB.
- Ego subgraph build + every NetworkX analysis above (degree, components, hubs, cycles, fan patterns, centrality): peak RSS 429 MB.
- Full-dataset stats (union-find + degree, 9,073,900 accounts, 6,362,620 rows), run last: 38s, peak RSS 2656 MB.
- For comparison, a full-dataset NetworkX `MultiDiGraph` (~9.07M nodes, 6.36M edges) was deliberately not built — Python object overhead for graphs at that scale runs into multiple GB, for no analytical benefit over the two strategies above.

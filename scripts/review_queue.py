"""Human-in-the-loop review CLI: list pending cases, inspect one in full, and
record an APPROVE/REJECT decision.

There is deliberately no automated or LLM-driven path to a decision here --
`decide` always requires --reviewer-id naming an actual human, and only
operates on a case currently in HUMAN_REVIEW (see fraud_graph.review_store).
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from fraud_graph.review import ReviewState
from fraud_graph.review_store import ReviewStore


def cmd_list(store: ReviewStore, args: argparse.Namespace) -> None:
    cases = store.list_cases(ReviewState.HUMAN_REVIEW)
    if not cases:
        print("No cases pending human review.")
        return
    for case in cases:
        print(
            f"{case.case_id}  probability={case.fraud_probability:.4f}  "
            f"risk_category={case.risk_category}  amount={case.transaction.get('amount')}  "
            f"created={case.created_at}"
        )


def cmd_show(store: ReviewStore, args: argparse.Namespace) -> None:
    case = store.get_case(args.case_id)
    if case is None:
        print(f"No case with id {args.case_id}", file=sys.stderr)
        raise SystemExit(1)
    print(
        json.dumps(
            {
                "case_id": case.case_id,
                "state": case.state.value,
                "transaction": case.transaction,
                "fraud_probability": case.fraud_probability,
                "risk_category": case.risk_category,
                "graph_signals": case.graph_signals,
                "model_signals": case.model_signals,
                "evidence": case.evidence,
                "investigation": case.investigation,
                "investigation_error": case.investigation_error,
                "created_at": case.created_at,
                "reviewer_id": case.reviewer_id,
                "decision_notes": case.decision_notes,
                "decided_at": case.decided_at,
            },
            indent=2,
        )
    )


def cmd_decide(store: ReviewStore, args: argparse.Namespace) -> None:
    case = store.submit_decision(
        args.case_id, ReviewState[args.decision], reviewer_id=args.reviewer_id, notes=args.notes
    )
    print(f"case {case.case_id} -> {case.state.value} (reviewer={case.reviewer_id}, at={case.decided_at})")


def cmd_audit(store: ReviewStore, args: argparse.Namespace) -> None:
    entries = store.get_audit_log(args.case_id)
    if not entries:
        print(f"No audit entries for case {args.case_id}")
        return
    for entry in entries:
        line = f"{entry['at']}  {entry['from_state']} -> {entry['to_state']}  actor={entry['actor']}"
        if entry["notes"]:
            line += f"  notes={entry['notes']!r}"
        print(line)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("list", help="list cases pending human review")

    p_show = sub.add_parser("show", help="show full case detail")
    p_show.add_argument("case_id")

    p_decide = sub.add_parser("decide", help="record a human review decision")
    p_decide.add_argument("case_id")
    p_decide.add_argument("--decision", choices=["APPROVED", "REJECTED"], required=True)
    p_decide.add_argument("--reviewer-id", required=True, help="identifies the human making this decision")
    p_decide.add_argument("--notes", default=None)

    p_audit = sub.add_parser("audit", help="show the full audit trail for a case")
    p_audit.add_argument("case_id")

    return parser.parse_args()


def main() -> None:
    args = parse_args()
    commands = {"list": cmd_list, "show": cmd_show, "decide": cmd_decide, "audit": cmd_audit}
    store = ReviewStore()
    try:
        commands[args.command](store, args)
    finally:
        store.close()


if __name__ == "__main__":
    main()

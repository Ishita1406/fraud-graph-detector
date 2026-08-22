from __future__ import annotations

import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from fraud_graph import config
from fraud_graph.review import Case, ReviewState, DECISION_STATES

DEFAULT_DB_PATH = config.DATA_DIR / "review_store.sqlite3"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS cases (
    case_id TEXT PRIMARY KEY,
    transaction_json TEXT NOT NULL,
    fraud_probability REAL NOT NULL,
    risk_category TEXT NOT NULL,
    graph_signals_json TEXT NOT NULL,
    model_signals_json TEXT NOT NULL,
    evidence_json TEXT,
    investigation_json TEXT,
    investigation_error TEXT,
    state TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    reviewer_id TEXT,
    decision_notes TEXT,
    decided_at TEXT
);

CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    case_id TEXT NOT NULL,
    from_state TEXT,
    to_state TEXT NOT NULL,
    actor TEXT NOT NULL,
    notes TEXT,
    at TEXT NOT NULL
);
"""


class ReviewStore:
    """SQLite-backed store for human-review cases and their audit trail.

    A single local file (no new Docker service) -- consistent with this
    project's "keep dependencies minimal per phase" approach. Every state
    transition, including the system's own initial routing, is written to
    `audit_log` with an actor and a timestamp, so the full decision history
    for a case can always be reconstructed (`get_audit_log`).
    """

    def __init__(self, db_path: Path | str = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        # check_same_thread=False + a lock around every access: this store is shared
        # across requests in the FastAPI app, whose sync route handlers each run in
        # a threadpool worker thread -- sqlite3's default same-thread restriction
        # would otherwise reject the connection the moment two requests land on
        # different threads. The lock (not just the flag) is what actually makes
        # concurrent use safe, since a single sqlite3 connection isn't itself
        # thread-safe for concurrent statements.
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        # RLock, not Lock: submit_decision calls get_case internally while already
        # holding the lock, and a plain Lock would deadlock on that re-entry.
        self._lock = threading.RLock()
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "ReviewStore":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def _log_transition(
        self, case_id: str, from_state: str | None, to_state: str, actor: str, notes: str | None = None
    ) -> None:
        self._conn.execute(
            "INSERT INTO audit_log (case_id, from_state, to_state, actor, notes, at) VALUES (?, ?, ?, ?, ?, ?)",
            (case_id, from_state, to_state, actor, notes, datetime.now(timezone.utc).isoformat()),
        )

    def create_case(self, case: Case) -> Case:
        """Persist a newly-routed case. If it routed as HIGH_RISK, auto-advance it
        into HUMAN_REVIEW and log both transitions -- how the system routed it,
        and that routing is what queued it for a human.
        """
        with self._lock:
            routed_state = case.state
            final_state = ReviewState.HUMAN_REVIEW if routed_state == ReviewState.HIGH_RISK else routed_state

            self._conn.execute(
                """INSERT INTO cases (case_id, transaction_json, fraud_probability, risk_category,
                    graph_signals_json, model_signals_json, evidence_json, investigation_json,
                    investigation_error, state, created_at, updated_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    case.case_id,
                    json.dumps(case.transaction),
                    case.fraud_probability,
                    case.risk_category,
                    json.dumps(case.graph_signals),
                    json.dumps(case.model_signals),
                    json.dumps(case.evidence) if case.evidence is not None else None,
                    json.dumps(case.investigation) if case.investigation is not None else None,
                    case.investigation_error,
                    final_state.value,
                    case.created_at,
                    case.created_at,
                ),
            )
            self._log_transition(case.case_id, None, routed_state.value, actor="system")
            if final_state != routed_state:
                self._log_transition(case.case_id, routed_state.value, final_state.value, actor="system")
            self._conn.commit()

            case.state = final_state
            return case

    def get_case(self, case_id: str) -> Case | None:
        with self._lock:
            row = self._conn.execute("SELECT * FROM cases WHERE case_id = ?", (case_id,)).fetchone()
            return _row_to_case(row) if row is not None else None

    def list_cases(self, state: ReviewState | None = None) -> list[Case]:
        with self._lock:
            if state is None:
                rows = self._conn.execute("SELECT * FROM cases ORDER BY created_at").fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT * FROM cases WHERE state = ? ORDER BY created_at", (state.value,)
                ).fetchall()
            return [_row_to_case(r) for r in rows]

    def submit_decision(
        self, case_id: str, decision: ReviewState, reviewer_id: str, notes: str | None = None
    ) -> Case:
        """Record a human review decision. This is the only way a case can ever
        reach APPROVED or REJECTED -- there is no code path from the ML model
        or the LLM investigation agent into this function. `reviewer_id` must
        name an actual human and the case must currently be in HUMAN_REVIEW;
        both are enforced here, not left to the caller's discipline.
        """
        if decision not in DECISION_STATES:
            raise ValueError(f"decision must be one of {[s.value for s in DECISION_STATES]}, got {decision!r}")
        if not reviewer_id or not reviewer_id.strip():
            raise ValueError("reviewer_id is required to record a review decision")

        with self._lock:
            case = self.get_case(case_id)
            if case is None:
                raise KeyError(f"no case with id {case_id!r}")
            if case.state != ReviewState.HUMAN_REVIEW:
                raise ValueError(
                    f"case {case_id} is in state {case.state.value}, not HUMAN_REVIEW -- cannot record a decision"
                )

            now = datetime.now(timezone.utc).isoformat()
            self._conn.execute(
                """UPDATE cases SET state = ?, reviewer_id = ?, decision_notes = ?, decided_at = ?, updated_at = ?
                   WHERE case_id = ?""",
                (decision.value, reviewer_id, notes, now, now, case_id),
            )
            self._log_transition(case_id, case.state.value, decision.value, actor=reviewer_id, notes=notes)
            self._conn.commit()

            case.state = decision
            case.reviewer_id = reviewer_id
            case.decision_notes = notes
            case.decided_at = now
            case.updated_at = now
            return case

    def get_audit_log(self, case_id: str) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM audit_log WHERE case_id = ? ORDER BY id", (case_id,)
            ).fetchall()
            return [dict(r) for r in rows]


def _row_to_case(row: sqlite3.Row) -> Case:
    return Case(
        case_id=row["case_id"],
        transaction=json.loads(row["transaction_json"]),
        fraud_probability=row["fraud_probability"],
        risk_category=row["risk_category"],
        graph_signals=json.loads(row["graph_signals_json"]),
        model_signals=json.loads(row["model_signals_json"]),
        evidence=json.loads(row["evidence_json"]) if row["evidence_json"] else None,
        investigation=json.loads(row["investigation_json"]) if row["investigation_json"] else None,
        investigation_error=row["investigation_error"],
        state=ReviewState(row["state"]),
        created_at=row["created_at"],
        updated_at=row["updated_at"],
        reviewer_id=row["reviewer_id"],
        decision_notes=row["decision_notes"],
        decided_at=row["decided_at"],
    )

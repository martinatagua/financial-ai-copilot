"""What earlier runs of this database leave open before anything else is paid for: provider calls
whose bill was never determined, the reconciliations an operator recorded for them, and the paid
evaluations of DEV and TEST. It covers ``embed``, ``evaluate-dev`` and ``compare-test``; ``search``
does not record its calls here, so nothing in this module speaks of what it may have cost.

Everything is derived from ``retrieval_runs``: no run is rewritten. A reconciliation is a run of its
own that names the calls it covers. It records who checked them and why, never an amount: the
billing of those calls stays unknown.
"""

import hashlib
import json
import uuid
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import psycopg

from financial_ai_copilot.retrieval.vector_integrity import RetrievalStoreError

SCHEMA = "v2_ingestion"
RECONCILE = "RECONCILE"  # ``config.operation`` of a reconciliation run
_REPETITIONS = uuid.uuid5(uuid.NAMESPACE_URL, "fac-repeat/1")


class UnreconciledChargesError(RetrievalStoreError):
    """Calls of unknown billing that no one has reconciled: nothing more is paid for."""


class RepeatedEvaluationError(RetrievalStoreError):
    """The set was already paid for and this attempt was not explicitly authorised."""


class ReconcileRefusedError(RetrievalStoreError):
    """The reconciliation is not of anything that is open here. Nothing was recorded."""


@dataclass(frozen=True)
class Run:
    run_id: str
    run_type: str
    status: str
    config: dict[str, Any]
    outcome: dict[str, Any]


@dataclass(frozen=True)
class Call:
    ref: str  # of this call and no other
    record: dict[str, Any]


def history(conn: psycopg.Connection) -> list[Run]:
    """Every embedding and evaluation run, the oldest first."""
    rows = conn.execute(
        f"SELECT run_id, run_type, status, config, outcome FROM {SCHEMA}.retrieval_runs "
        "WHERE run_type IN ('EMBED', 'EVALUATE') ORDER BY started_at, run_id"
    ).fetchall()
    return [Run(str(run_id), *rest) for run_id, *rest in rows]


def sent_calls(run: Run) -> list[Call]:
    """The provider calls of a run that were handed to the SDK, whether it finished or not."""
    outcome = run.outcome
    if run.run_type == "EMBED":
        return [
            Call(f"{run.run_id}:{c['batch']}", c)
            for c in outcome.get("provider_calls", [])
            if c.get("sent")
        ]
    if "strategies" in outcome:  # a finished evaluation holds its report and nothing else
        cases = [case for value in outcome["strategies"].values() for case in value["cases"]]
    else:
        cases = outcome.get("cases", [])
    records = [c for case in cases for c in case.get("provider_calls", [])]
    records += outcome.get("open_calls", [])
    return [
        Call(f"{run.run_id}:{c['case_id']}:{c['strategy']}:{c['operation']}", c)
        for c in records
        if c.get("sent")
    ]


def reconciled(runs: Iterable[Run]) -> dict[str, str]:
    """Call reference -> the reconciliation run that covers it."""
    return {
        ref: run.run_id
        for run in runs
        if run.config.get("operation") == RECONCILE and run.status == "SUCCEEDED"
        for ref in run.outcome.get("calls", [])
    }


def unreconciled(runs: list[Run], among: Iterable[Run]) -> list[tuple[Run, list[Call]]]:
    """Of ``among``, the runs with sent calls of unknown billing that ``runs`` does not cover."""
    covered = reconciled(runs)
    found = []
    for run in among:
        calls = [
            c
            for c in sent_calls(run)
            if not c.record.get("billing_reported") and c.ref not in covered
        ]
        if calls:
            found.append((run, calls))
    return found


def embed_runs(runs: Iterable[Run], provider: str | None = None, model: str | None = None) -> list:
    return [
        run
        for run in runs
        if run.run_type == "EMBED"
        and "operation" not in run.config
        and (provider is None or run.config.get("provider") == provider)
        and (model is None or run.config.get("model") == model)
    ]


def evaluation_runs(runs: Iterable[Run], name: str) -> list[Run]:
    """The evaluations of one set: dev or test."""
    return [
        run
        for run in runs
        if run.run_type == "EVALUATE"
        and "operation" not in run.config
        and run.config.get("set") == name
    ]


def chargeable(runs: list[Run]) -> list[Run]:
    """Every run whose calls the ledger holds."""
    return [*embed_runs(runs), *evaluation_runs(runs, "dev"), *evaluation_runs(runs, "test")]


def kind(run: Run) -> str:
    """EMBED, DEV or TEST."""
    return "EMBED" if run.run_type == "EMBED" else str(run.config.get("set", run.run_type)).upper()


def listing_digest(found: list[tuple[Run, list[Call]]]) -> str:
    """Of the open calls exactly as they are listed: which runs, what each was and in what state,
    and which calls. Any change of that set, or of one of its calls, is another digest."""
    listed = sorted(
        [
            run.run_id,
            kind(run),
            run.status,
            sorted(
                [c.ref, *(c.record.get(k) for k in ("operation", "status", "sent_at"))]
                for c in calls
            ),
        ]
        for run, calls in found
    )
    canonical = json.dumps(listed, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _listed(found: list[tuple[Run, list[Call]]]) -> str:
    return ", ".join(
        f"{run.run_id} ({kind(run)} {run.status}, {len(calls)})" for run, calls in found
    )


def require_reconciled(found: list[tuple[Run, list[Call]]]) -> None:
    if found:
        raise UnreconciledChargesError(
            f"calls of unknown billing that are not reconciled, by run: {_listed(found)}. Nothing "
            "was sent. Check the usage in the provider's dashboard and record it with: reconcile "
            "--run <run_id>"
        )


def _attempt(run: Run) -> dict[str, Any]:
    return run.config.get("attempt") or {}


def _attempts(runs: list[Run], name: str) -> list[tuple[Run, list[Call]]]:
    """The evaluations of a set that count as paid for: they sent a call, or they used up an
    authorisation to repeat, whether or not they got to send one. In the order of their attempt
    number, never in that of a clock."""
    found = [(run, sent_calls(run)) for run in evaluation_runs(runs, name)]
    paid = [(run, calls) for run, calls in found if calls or _attempt(run).get("repeat_of")]
    return sorted(paid, key=lambda item: (_attempt(item[0]).get("number") or 0, item[0].run_id))


def repetition_run_id(repeat_of: str) -> str:
    """The id of the only run that can use up the authorisation to repeat ``repeat_of``. It is the
    primary key of ``retrieval_runs``, so the database itself lets it be written once, whatever
    the clocks say and however many sessions try."""
    return str(uuid.uuid5(_REPETITIONS, repeat_of))


def attempt_history(runs: list[Run], name: str, run_id: str | None = None) -> dict[str, Any]:
    """Every paid attempt of a set on record, for the report of ``run_id``: which was the first
    one, what each repeated and why, and how many calls each sent. Empty if there is none."""
    attempts = [
        {
            "run_id": run.run_id,
            "number": _attempt(run).get("number"),
            "status": run.status,
            "repeat_of": _attempt(run).get("repeat_of"),
            "reason": _attempt(run).get("reason"),
            "sent_calls": len(calls),
            "unknown_billing": sum(not c.record.get("billing_reported") for c in calls),
        }
        for run, calls in _attempts(runs, name)
    ]
    if not attempts:
        return {}
    by_id = {a["run_id"]: a for a in attempts}
    original, seen = by_id.get(run_id), set()
    while original and original["repeat_of"] in by_id and original["run_id"] not in seen:
        seen.add(original["run_id"])
        original = by_id[original["repeat_of"]]
    return {
        "set": name,
        "run_id": run_id,
        "original_run_id": original["run_id"] if original else None,
        "attempts": attempts,
    }


def authorise_attempt(
    runs: list[Run],
    name: str,
    planned: dict[str, int],
    repeat_of: str | None,
    reason: str | None,
) -> dict[str, Any]:
    """What a paid evaluation of a set may start with. Raises unless no charge is open and, if the
    set was already paid for, the operator named its last paid run and gave a reason. The run that
    records the authorisation is written under ``repetition_run_id``, so it serves once.
    ``planned``: the most calls of each operation that this attempt can send."""
    require_reconciled(unreconciled(runs, chargeable(runs)))
    paid = _attempts(runs, name)
    reason = (reason or "").strip()
    total = sum(planned.values())
    detail = ", ".join(f"{count} {operation}" for operation, count in planned.items())
    label = name.upper()
    if not paid:
        if repeat_of:
            raise RepeatedEvaluationError(
                f"there is no paid {label} run to repeat: nothing was sent"
            )
    else:
        if used := [
            run for run, _ in paid if repeat_of and _attempt(run).get("repeat_of") == repeat_of
        ]:
            raise RepeatedEvaluationError(
                f"the authorisation to repeat {repeat_of} was already consumed by run "
                f"{used[0].run_id}: nothing was sent"
            )
        last, calls = paid[-1]
        if repeat_of != last.run_id or not reason:
            raise RepeatedEvaluationError(
                f"{label} already has {len(paid)} paid run(s). The last one, {last.run_id}, is "
                f"{last.status} and sent {len(calls)} calls. Another one can send up to {total} "
                f"more paid calls ({detail}). Nothing was sent. To authorise it: --repeat-of "
                f"{last.run_id} --reason '...'"
            )
    return {
        "number": len(paid) + 1,
        "planned_calls": planned,
        "repeat_of": repeat_of,
        "reason": reason or None,
        "previous_runs": [
            {"run_id": run.run_id, "status": run.status, "sent_calls": len(calls)}
            for run, calls in paid
        ],
        "reconciliations": sorted(set(reconciled(runs).values())),
    }


def closing_diagnosis(run: Run, persisted_status: str | None) -> str:
    """What the operator needs when a run could not be closed: what it sent, with which models,
    the last answer on record and what may have been billed. No text, setting or message of an
    error. ``persisted_status``: what the database says, or None if it could not be read."""
    calls = sent_calls(run)
    models = run.config.get("models") or {"embed": run.config.get("model")}
    used = sorted({str(models.get(c.record.get("operation")) or "unknown") for c in calls})
    answered = [c for c in calls if c.record.get("answered_at")]
    last = max(answered, key=lambda c: c.record["answered_at"], default=None)
    unknown = sum(not c.record.get("billing_reported") for c in calls)
    confirmed = (
        f"{last.ref} {last.record.get('status')} at {last.record['answered_at']}"
        if last
        else "none"
    )
    return (
        f"run {run.run_id} ({kind(run)}): {len(calls)} provider calls sent; models: "
        f"{', '.join(used) or 'none'}; last answered call on record: {confirmed}; calls of "
        f"unknown billing: {unknown}; persisted status: "
        f"{persisted_status or 'unknown, it could not be read'}. Sent calls may have been billed "
        "and are not settled by this run: check the provider's usage. It is not a successful run "
        "and nothing is repeated on its own"
    )

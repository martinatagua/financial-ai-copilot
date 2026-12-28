"""Command line of the V2.2 hybrid retrieval (SYNTHETIC documents only).

    uv run --no-sync --env-file .env python -m financial_ai_copilot.retrieval check
    ... retrieval build
    ... retrieval embed --allow-paid-api --allow-synthetic-data-egress
    ... retrieval resend-unreconciled                                  # inspects, sends nothing
    ... retrieval resend-unreconciled --confirm --plan <sha> --target <db> --allow-paid-api ...
    ... retrieval search --strategy lexical "plazo máximo para capital de trabajo"
    ... retrieval search --as-of 2026-07-01 "vigencia de la visita de campo"
    ... retrieval search --all-versions "plazo máximo para capital de trabajo"
    ... retrieval search --strategy rerank --allow-paid-api --allow-synthetic-data-egress "..."
    ... retrieval evaluate-dev
    ... retrieval evaluate-dev --repeat-of <run_id> --reason "..." --allow-paid-api ...
    ... retrieval reconcile                                            # lists, records nothing
    ... retrieval reconcile --run <run_id> --listing <sha> --reason "..." --confirm
    ... retrieval calibrate-dev
    ... retrieval compare-test --allow-paid-api --allow-synthetic-data-egress
    ... retrieval compare-test --repeat-of <run_id> --reason "..." --allow-paid-api ...
    ... retrieval report --set dev
    ... retrieval discard-embeddings --provider simulated              # inspects, deletes nothing
    ... retrieval discard-embeddings --provider simulated --confirm --plan <sha> --target <db>

Real Cohere calls need ``COHERE_API_KEY`` and two separate authorisations: ``--allow-paid-api``
(they are paid) and ``--allow-synthetic-data-egress`` (the query and synthetic texts leave this
machine). Only the canonical synthetic corpus, verified against its files, can be sent (see
``boundary.py``). With ``--provider simulated`` embeddings and reranking are offline stand-ins
that exercise the pipeline and measure nothing. The analyst is a setting of the server process
(``FAC_ANALYST_ID``, by default the demo analyst), never part of a query.

Policies are searched as of the date of the server (CURRENT) unless ``--as-of`` or
``--all-versions`` says otherwise. A question about another time of the policy, or with a date that
may be about it, is not answered in CURRENT: the search says so and returns no policy. If such a
date only describes data of a file, say so with ``--dates-are-data``. An ``--as-of`` date that
does not cover what the question names is a MISMATCH and gets no policy either.

The evaluation commands work only over the frozen synthetic corpus, and TEST additionally needs a
committed tree, a declared temporal plan and a previous DEV evaluation of the very same
experiment. SYNTHETIC documents only: never use real credit files.

``evaluate-dev`` and ``compare-test`` stop at the first provider or database failure, and they
and ``embed`` stop at the first success whose bill cannot be determined: the run ends FAILED and
nothing more is sent.

A call of unknown billing stays open until ``reconcile`` records that the operator checked the
provider's usage; no amount is recorded and the billing stays unknown. While one is open, no paid
evaluation sends anything and ``embed`` sends no new text. A paid evaluation after a previous paid
one of the same set needs ``--repeat-of`` and ``--reason``. ``embed`` sends at most one batch: a
corpus that needs more sends none. One paid operation runs at a time. ``search`` is outside all of
this: its calls are not recorded before they are sent and cannot be reconciled here.

Exit code: 0 correct, 1 invalid settings or benchmark, 2 database failure, 3 provider failure,
open or undetermined bill, refused repetition or unfinished index, 4 credentials or authorisation
required, also when some of the requested strategies could not run.
"""

import argparse
import getpass
import json
import os
import re
import sys
import uuid
from collections import Counter
from functools import partial
from pathlib import Path

import psycopg

from financial_ai_copilot.ingestion.catalog import ROOT, CatalogError
from financial_ai_copilot.ingestion.store import pgvector_version
from financial_ai_copilot.postgres_repository import DatabaseConfigError, conninfo_from_env
from financial_ai_copilot.retrieval import (
    billing,
    calibration,
    corpus,
    evaluation,
    fingerprint,
    ledger,
    providers,
    store,
    vector_integrity,
)
from financial_ai_copilot.retrieval.boundary import (
    AuthorizationRequiredError,
    EgressDeniedError,
    ProviderDataBoundary,
)
from financial_ai_copilot.retrieval.config import (
    DEFAULT_CONFIG,
    ConfigError,
    RetrievalConfig,
    load_config,
)
from financial_ai_copilot.retrieval.search import Retriever, SearchStatus, Strategy
from financial_ai_copilot.retrieval.temporal import TemporalContext
from financial_ai_copilot.retrieval.temporal_signal import TemporalResolution, TemporalSignal
from financial_ai_copilot.synthetic_data import DEMO_ANALYST_ID
from financial_ai_copilot.tools import AnalystContext

ANALYST_VARIABLE = "FAC_ANALYST_ID"
DEFAULT_OUTPUT = ROOT / "data" / "derived" / "v2_retrieval"
PENDING = "PENDING_API_AUTHORIZATION"
SEARCH_NOT_COVERED = (
    "search no está en este registro: sus posibles costes no constan ni se concilian aquí."
)


def server_context() -> AnalystContext:
    return AnalystContext(analyst_id=os.environ.get(ANALYST_VARIABLE, DEMO_ANALYST_ID))


def _temporal(args) -> TemporalContext:
    if args.as_of:
        return TemporalContext.as_of(args.as_of)
    return TemporalContext.all_versions() if args.all_versions else TemporalContext.current()


def _cohere(
    config: RetrievalConfig, args
) -> tuple[providers.EmbeddingProvider, providers.Reranker]:
    """Two separate decisions of the operator: to pay, and to let synthetic data leave. Both come
    from the command line, never from a document or a query."""
    # embed and both evaluations fix the SDK retries: hidden attempts could not be reconciled.
    options = {"max_retries": args.max_retries} if "max_retries" in args else {}
    client = providers.cohere_client(authorized=args.allow_paid_api, **options)
    boundary = ProviderDataBoundary(config, egress_authorized=args.allow_synthetic_data_egress)
    boundary.require_egress()
    return (
        providers.CohereEmbeddings(client, config, boundary),
        providers.CohereReranker(client, config, boundary),
    )


def _providers(
    config: RetrievalConfig, args
) -> tuple[providers.EmbeddingProvider, providers.Reranker]:
    if args.provider == "simulated":
        return providers.SimulatedEmbeddings(), providers.SimulatedReranker()
    return _cohere(config, args)


def _retriever(config, strategy: Strategy, args) -> Retriever:
    embeddings = reranker = None
    if strategy.needs_embeddings:
        embeddings, reranker = _providers(config, args)
    return Retriever(conninfo_from_env(), config, embeddings=embeddings, reranker=reranker)


def _connect() -> psycopg.Connection:
    return psycopg.connect(conninfo_from_env(), autocommit=True)


def _check(config: RetrievalConfig, args) -> int:
    print(f"Configuración: {config.sha256[:12]} · índice {config.chunking.index_id}")
    manifest = evaluation.verify_benchmark()
    print(f"Benchmark: {manifest['benchmark_version']} {manifest['status']}, hashes correctos")
    context = server_context()
    with _connect() as conn:
        conn.read_only = True
        print(f"pgvector: {pgvector_version(conn) or 'NO DISPONIBLE'}")
        exists = store._exists(conn, "retrieval_units")
        statuses = dict(
            conn.execute(
                "SELECT ingestion_status, count(*) FROM v2_ingestion.documents GROUP BY 1"
            ).fetchall()
            if store._exists(conn, "documents")
            else []
        )
        print(f"Documentos ingeridos: {statuses or 'ninguno'}")
        units = embeddings = 0
        if exists:
            units = conn.execute(
                "SELECT count(*) FROM v2_ingestion.retrieval_units WHERE index_id = %s",
                (config.chunking.index_id,),
            ).fetchone()[0]
        print(f"Unidades de recuperación: {units}")
        if store._exists(conn, "retrieval_embeddings"):
            embeddings = conn.execute(
                "SELECT model, count(*) FROM v2_ingestion.retrieval_embeddings "
                "GROUP BY 1 ORDER BY 1"
            ).fetchall()
        print(f"Embeddings por modelo: {dict(embeddings or []) or 'ninguno'}")
        intact = _check_vectors(conn, config, dict(embeddings or []))
        assigned = [
            row[0]
            for row in conn.execute(
                "SELECT application_id FROM public.applications "
                "WHERE assigned_analyst_id = %s ORDER BY 1",
                (context.analyst_id,),
            )
        ]
        print(f"Analista {context.analyst_id}: expedientes {assigned or 'ninguno'}")
        if exists:
            report = corpus.verify_corpus(
                conn, config, manifest, evaluation.benchmark_context().analyst_id
            )
            print(
                "Corpus del benchmark: "
                + (
                    "el índice coincide"
                    if report.ok
                    else f"no coincide, sin evaluación posible ({len(report.problems)}): "
                    + "; ".join(report.problems[:3])
                )
            )
    present = bool(os.environ.get(providers.API_KEY_VARIABLE, "").strip())
    print(f"{providers.API_KEY_VARIABLE}: {'definida' if present else 'no definida'}")
    if not units:
        print("Falta construir el índice: ejecuta 'build'.")
        return 3
    return 0 if intact else 3


def _check_vectors(conn: psycopg.Connection, config: RetrievalConfig, stored: dict) -> bool:
    """Strict inspection of what each provider stored. False: B, C and D would be refused."""
    intact = True
    for name in ("cohere", "simulated"):
        identity = vector_integrity.identity_of(name, config)
        if identity.model not in stored:
            continue
        try:
            report = vector_integrity.inspect_index(conn, config.chunking.index_id, identity)
        except store.IndexNotReadyError as exc:
            print(f"Integridad de vectores: {exc}")
            return False
        counts: dict[str, int] = {}
        for problem in (*report.problems, *report.orphans, *report.duplicates):
            counts[problem.code] = counts.get(problem.code, 0) + 1
        print(
            f"Integridad de vectores ({name}): {report.units} unidades, "
            f"{len(report.missing)} sin vector, problemas: {counts or 'ninguno'}"
        )
        intact = intact and not report.problems
    return intact


def _discard_embeddings(config: RetrievalConfig, args) -> int:
    given = (args.confirm, args.plan is not None, args.target is not None)
    if any(given) and not all(given):
        raise ConfigError(
            "--confirm, --plan and --target go together, as the inspection shows them"
        )
    identity = vector_integrity.identity_of(args.provider, config)
    with _connect() as conn:
        if args.confirm:
            report = store.discard_embeddings(
                conn, identity, plan_sha256=args.plan, target=args.target
            )
            plan = report.plan
        else:
            plan = store.plan_discard(conn, identity)
    destination = plan.destination
    print(
        f"Destino: {destination.target} (clúster {destination.system_identifier}, "
        f"base {destination.database_oid})"
    )
    print(
        f"Alcance: esquema {store.SCHEMA}, proveedor {identity.provider}, modelo {identity.model}"
    )
    print(f"Vectores inválidos o huérfanos: {len(plan.rows)} de {plan.stored} del modelo")
    for row in plan.rows:
        print(
            f"  contenido {row.content_sha256} {row.input_type} {','.join(row.codes)} "
            f"proveedor {row.provider} run {row.run_id} "
            f"hash guardado {(row.stored_sha256 or 'ninguno')[:12]} "
            f"calculado {(row.computed_sha256 or 'ninguno')[:12]} "
            f"bytes {row.vector_sha256[:12]} "
            f"unidades: {', '.join(row.units) or 'ninguna'}"
        )
    print(f"Plan: {plan.digest}")
    if args.confirm:
        print(f"run_id {report.run_id}: {report.deleted} vectores borrados. Ejecuta 'embed'.")
    else:
        print(
            "No se ha borrado nada. Para borrar exactamente este plan, tras revisarlo: "
            f"--confirm --plan {plan.digest} --target {destination.target}"
        )
    return 0


def _build(config: RetrievalConfig, args) -> int:
    with _connect() as conn:
        states = store.apply_migrations(conn)
        print(f"Migraciones: {states}")
        report = store.build_index(conn, config)
    for document, outcome in report.documents.items():
        print(f"  {outcome:24} {document}")
    print(f"run_id {report.run_id}: índice {report.index_id}, {report.units} unidades")
    return 0


def _embed(config: RetrievalConfig, args) -> int:
    embeddings, _ = _providers(config, args)
    with _connect() as conn:
        report = store.embed_index(conn, config, embeddings)
    return _print_embed(report, args)


def _print_embed(report: store.EmbedReport, args) -> int:
    if report.missing:
        print(f"Quedan {report.missing} unidades sin vector: ejecuta 'embed'.")
    unknown = report.billing["calls_with_unknown_billing"]
    print(
        f"run_id {report.run_id}: {report.model}, {report.created} creados, {report.reused} "
        f"reutilizados, {report.calls} llamadas, unidades facturadas "
        f"{report.billed_units or 'no informadas'}"
    )
    print(f"Solicitudes de embedding: {report.planned_calls} previstas, {report.calls} hechas.")
    if unknown:
        print(f"ATENCIÓN: {unknown} llamadas enviadas sin facturación informada (retrieval_runs).")
    if report.egress:
        print(
            f"Frontera de datos: {len(report.egress['eligible'])} documentos elegibles, "
            f"{len(report.egress['rejected'])} rechazados (fuera del envío)."
        )
    if args.provider == "simulated":
        print("Proveedor simulado: estos vectores no son semánticos.")
    return 0


def _operator() -> str:
    """Who confirms, as far as this prototype knows: the user of the operating system."""
    try:
        return getpass.getuser()
    except (KeyError, OSError):
        return "unknown"


def _print_resend_plan(plan: store.ResendPlan) -> None:
    destination, identity = plan.destination, plan.identity
    print(
        f"Destino: {destination.target} (clúster {destination.system_identifier}, "
        f"base {destination.database_oid})"
    )
    print(
        f"Alcance: esquema {store.SCHEMA}, índice {plan.index_id}, proveedor "
        f"{identity.provider}, modelo {identity.model}"
    )
    print(
        f"Lotes con textos bloqueados en el plan: {len(plan.batches)}. Textos que se enviarían "
        f"con esta configuración: {plan.texts}"
    )
    for batch in plan.batches:
        counts = Counter(batch["texts"].values())
        billed = (
            f"conocida {batch['billed_units']}: enviarlo otra vez se vuelve a pagar"
            if batch["billing_reported"]
            else "desconocida: puede haberse cobrado y enviarlo otra vez puede pagarlo dos veces"
        )
        print(f"  lote {batch['ref']} (ejecución {batch['run_id']}, lote {batch['batch']})")
        print(f"    estado {batch['batch_state']}, llamada {batch['call_status']}")
        print(f"    enviado (UTC) {batch['sent_at']}")
        print(f"    facturación {billed}")
        print(
            f"    textos {len(batch['texts'])}: "
            + ", ".join(f"{name} {counts[name]}" for name in store.TEXT_STATES)
        )
        for previous in batch["resend_of"]:
            print(f"    fue reenvío de {previous}")
        for given in batch["authorizations"]:
            print(
                f"    autorización anterior: {given['authorized_at']}, plan "
                f"{given['plan_sha256'][:12]}, ejecución {given['run_id']}"
            )
        for sha, state in batch["texts"].items():
            print(f"      {sha} {state}")
    if plan.not_selected:
        print(f"Fuera del plan, siguen bloqueados: {', '.join(plan.not_selected)}")
    if plan.batches:
        print(
            f"Solo {store.VECTOR_STORED} (vector comprobado) deja de estar bloqueado. "
            f"{store.OUTSIDE_CURRENT_PLAN}: sin vector y fuera de esta configuración."
        )
    print(f"Plan: {plan.digest}")


def _resend_unreconciled(config: RetrievalConfig, args) -> int:
    given = (args.confirm, args.plan is not None, args.target is not None)
    if any(given) and not all(given):
        raise ConfigError(
            "--confirm, --plan and --target go together, as the inspection shows them"
        )
    selection = tuple(args.batch)
    if not args.confirm:  # reads only: no key, no authorisation, no provider
        identity = vector_integrity.identity_of(args.provider, config)
        with _connect() as conn:
            plan = store.plan_resend(conn, config, identity, selection)
        _print_resend_plan(plan)
        if plan.batches and not plan.texts:
            print("Nada que enviar con esta configuración: los textos bloqueados siguen así.")
        if plan.texts:
            chosen = "".join(f" --batch {ref}" for ref in selection)
            print(
                "No se ha enviado nada. Revisa el consumo en el proveedor. Para reenviar "
                f"exactamente este plan: --confirm --plan {plan.digest} --target "
                f"{plan.destination.target}{chosen} --allow-paid-api --allow-synthetic-data-egress"
            )
        return 0
    embeddings, _ = _providers(config, args)
    confirmation = store.ResendConfirmation(args.plan, args.target, _operator(), selection)
    with _connect() as conn:
        report = store.embed_index(conn, config, embeddings, resend=confirmation)
    return _print_embed(report, args)


def _reconcile(config: RetrievalConfig, args) -> int:
    runs = tuple(str(run_id) for run_id in args.run)
    if not runs:
        if args.confirm or args.reason or args.listing:
            raise ConfigError("--reason, --listing and --confirm go with --run")
        with _connect() as conn:
            found = store.open_charges(conn)
        for run, calls in found:
            print(
                f"{run.run_id}: {ledger.kind(run)} {run.status}, {len(calls)} llamadas sin "
                "conciliar"
            )
            for call in calls:
                print(
                    f"    {call.ref.partition(':')[2]} {call.record.get('status')} enviada (UTC) "
                    f"{call.record.get('sent_at')}, facturación desconocida"
                )
        if found:
            digest = ledger.listing_digest(found)
            count = sum(len(calls) for _, calls in found)
            print(f"Listado {digest}: {count} llamadas de {len(found)} ejecuciones.")
            print(
                "No se ha registrado nada. Tras comprobar el consumo en el proveedor: --run "
                f"<run_id> --listing {digest} --reason '...' --confirm"
            )
            print(
                "El programa no consulta el panel de Cohere: --confirm es la declaración del "
                "operador."
            )
        else:
            print("No hay llamadas sin conciliar de embed, evaluate-dev ni compare-test.")
        print(SEARCH_NOT_COVERED)
        return 0
    if not (args.confirm and args.reason and args.reason.strip() and args.listing):
        raise ConfigError(
            "--run needs --listing, --reason and --confirm: the listing that was looked at, and "
            "that the usage was checked in the provider"
        )
    with _connect() as conn:
        done = store.reconcile(conn, runs, args.reason, _operator(), args.listing)
    print(
        f"run_id {done.run_id}: {len(done.calls)} llamadas conciliadas por {_operator()}. Su "
        "facturación sigue siendo desconocida: no se ha anotado ningún importe."
    )
    print(SEARCH_NOT_COVERED)
    return 0


def _print_temporal(signal: TemporalSignal) -> None:
    named = ", ".join([*signal.policy_dates, *signal.mentioned_versions, *signal.cues])
    unclear = ", ".join(signal.unclear_dates)
    for label, first, last in signal.relative_periods:
        print(f"«{label}» desde el {signal.applied.anchor_date}: {first or '…'} a {last or '…'}")
    if signal.status is TemporalResolution.TEMPORAL_CONTEXT_REQUIRED:
        print(
            f"SE REQUIERE CONTEXTO TEMPORAL: la consulta pide otro momento ({named}). No se "
            "devuelve ninguna política. Repite con --as-of o --all-versions."
        )
    elif signal.status is TemporalResolution.AMBIGUOUS:
        print(
            f"AMBIGUO: no está claro si la fecha ({unclear}) es de la política o de los datos. No "
            "se devuelve ninguna política. Repite con --as-of, --all-versions o, si la fecha solo "
            "describe datos, --dates-are-data."
        )
    elif signal.status is TemporalResolution.MISMATCH:
        asked = ", ".join(filter(None, [named, unclear]))
        print(
            f"MISMATCH: la fecha indicada, {signal.applied.reference_date}, no cubre lo que "
            f"nombra la consulta ({asked}). No se devuelve ninguna política. Repite con la fecha "
            "que pide, con --all-versions o, si una fecha dudosa solo describe datos, "
            "--dates-are-data."
        )
    elif signal.status is TemporalResolution.DATA_DATES_CONFIRMED:
        confirmed = ", ".join(signal.confirmed_dates)
        print(
            f"Fechas confirmadas como datos ({confirmed}): se aplica "
            f"{signal.applied.reference_date}."
        )
    elif signal.status is not TemporalResolution.NOT_DETECTED:
        print(f"Referencia temporal de la consulta ({named or unclear}): {signal.status}")


def _search(config: RetrievalConfig, args) -> int:
    strategy = Strategy(args.strategy)
    temporal = _temporal(args)
    retriever = _retriever(config, strategy, args)
    retriever.check_ready(server_context(), strategy)  # says what is missing: build or embed
    outcome = retriever.search(
        args.query,
        context=server_context(),
        strategy=strategy,
        application_id=args.application,
        temporal=temporal,
        dates_describe_data=args.dates_are_data,
    )
    if args.json:
        print(json.dumps({"run_id": outcome.run_id, **outcome.trace}, ensure_ascii=False, indent=2))
    else:
        print(f"run_id {outcome.run_id} · {strategy.label} {strategy} · {outcome.status}")
        if outcome.status is SearchStatus.NOT_FOUND_OR_DENIED:
            print("El expediente solicitado no existe o no está disponible.")
        else:
            policy = outcome.trace["policy"]
            print(f"Vigencia {temporal.mode} a {temporal.reference_date}: {outcome.policy_status}")
            for label, versions in (
                ("excluida", policy["excluded_versions"]),
                ("NO DISPONIBLE", policy["unavailable_versions"]),
            ):
                for version in versions:
                    reason = (
                        version["validity_status"]
                        if label == "excluida"
                        else f"{version['availability']}, {version['validity_status']}"
                    )
                    print(
                        f"   {label} {version['document_id']}/{version['version']} "
                        f"({reason}: {version['effective_from']} a "
                        f"{version['effective_to'] or 'sin fin'})"
                    )
            _print_temporal(outcome.temporal_signal)
        for position, (section, item) in enumerate(outcome.sections, 1):
            unit = item.unit
            print(
                f"{position}. {section}  score={item.score:.4f}  {unit.trust_level}/"
                f"{unit.verification_status}  {unit.application_id or 'compartido'}"
                + (
                    ""
                    if unit.validity_status == "NOT_APPLICABLE"
                    else f"  {unit.validity_status} ({unit.effective_from} a "
                    f"{unit.effective_to or 'sin fin'})"
                )
            )
            print("   " + unit.content.replace("\n", "\n   ")[: args.chars])
        print(
            f"Candidatos: {len(outcome.ranked)}, examinados {outcome.candidates_examined}; "
            f"latencia ms {outcome.trace['latency_ms']}"
        )
        rerank = outcome.trace.get("egress", {}).get("rerank", {})
        if excluded := rerank.get("excluded"):
            print(
                f"Excluidos del reordenamiento externo por la frontera de datos: {len(excluded)} "
                "unidades (motivos en --json)."
            )
        if args.provider == "simulated" and strategy.needs_embeddings:
            print("Proveedor simulado: el orden no refleja calidad semántica.")
    return 0


def _save(report: dict, output: Path) -> Path:
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{report['set']}-{report['run_id']}.json"
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    path.with_suffix(".md").write_text(evaluation.ablation_table(report), encoding="utf-8")
    return path


def _vectors(conn: psycopg.Connection, config: RetrievalConfig, retrievers: dict) -> dict | None:
    """What identifies the vectors the strategies would rank, after a strict verification of the
    whole index. None: none of them uses vectors."""
    embeddings = next((r.embeddings for r in retrievers.values() if r.embeddings), None)
    if embeddings is None:
        return None
    identity = vector_integrity.EmbeddingIdentity.of(embeddings)
    report = vector_integrity.inspect_index(conn, config.chunking.index_id, identity)
    return report.require(identity, strict=True).fingerprint(identity)


def _model(models: dict, role: str, provider, described: dict) -> None:
    """One provider per role for the whole experiment, with the client settings that decide how
    many attempts a call can make: they are part of the fingerprint."""
    if settings := getattr(provider, "sdk_settings", None):
        described["client"] = settings
    if models[role] not in (None, described):
        raise ConfigError(f"the strategies do not use one configuration of {role}")
    models[role] = described


def _preflight(
    conn: psycopg.Connection,
    config: RetrievalConfig,
    retrievers: dict,
    plan: evaluation.TemporalPlan,
) -> tuple[dict, corpus.CorpusReport, dict]:
    """(manifest, corpus, experiment). Stops unless the index is the frozen corpus.

    ``plan`` is the one the cases are searched with: the fingerprint reads none of its own."""
    manifest = evaluation.verify_benchmark()
    if not store._exists(conn, "retrieval_units"):
        raise store.IndexNotReadyError("no retrieval tables: run build first")
    report = corpus.verify_corpus(conn, config, manifest, evaluation.benchmark_context().analyst_id)
    if not report.ok:
        raise corpus.CorpusMismatchError(
            "the index is not the frozen corpus: " + "; ".join(report.problems[:5])
        )
    models: dict = {"embeddings": None, "reranker": None}
    for retriever in retrievers.values():
        if embeddings := retriever.embeddings:
            _model(
                models,
                "embeddings",
                embeddings,
                {
                    "provider": embeddings.name,
                    "index_model": embeddings.index_model,
                    "query_model": embeddings.query_model,
                },
            )
        if reranker := retriever.reranker:
            _model(
                models, "reranker", reranker, {"provider": reranker.name, "model": reranker.model}
            )
    experiment = fingerprint.experiment(
        conn,
        config,
        models=models,
        manifest=manifest,
        temporal_plan=plan.model_dump(),
        corpus_sha256=report.snapshot_sha256,
        vectors=_vectors(conn, config, retrievers),
    )
    return manifest, report, experiment


def _run_cases(
    conn: psycopg.Connection,
    config: RetrievalConfig,
    retrievers: dict,
    run_id: str,
    outcome: dict,
    name: str,
    pending: list[str],
    manifest: dict,
    checked: corpus.CorpusReport,
    experiment: dict,
    cases: list,
    plan,
) -> dict:
    """Every case of every strategy, and the final checks. What is done is saved as it happens."""
    evidence = evaluation.Evidence(outcome, partial(store.save_progress, conn, run_id))
    report = {
        "run_id": run_id,
        "set": name,
        "config_sha256": config.sha256,
        "fingerprint": experiment["digest"],
        "experiment": experiment,
        "benchmark_version": manifest["benchmark_version"],
        "benchmark_status": manifest["status"],
        "benchmark_files": manifest["files"],
        "analyst_id": evaluation.benchmark_context().analyst_id,
        "temporal_plan": plan.model_dump(),
        "pending_strategies": pending,
        "strategies": {
            strategy.label: evaluation.evaluate_strategy(
                retriever,
                strategy,
                name,
                cases,
                corpus_verified=checked.ok,
                plan=plan,
                on_case=evidence.case,
                on_calls=evidence.calls,  # the first failure stops the run, of DEV and TEST
            )
            for strategy, retriever in retrievers.items()
        },
    }
    report["billing"] = evaluation.run_billing(report["strategies"])
    evidence.report(report)  # before the checks that may reject it
    after = corpus.verify_corpus(conn, config, manifest, evaluation.benchmark_context().analyst_id)
    if after.snapshot_sha256 != checked.snapshot_sha256 or not after.ok:
        raise corpus.CorpusMismatchError("the corpus changed during the evaluation")
    if _vectors(conn, config, retrievers) != experiment["identity"]["vectors"]:
        raise vector_integrity.EmbeddingIntegrityError("the vectors changed during the evaluation")
    return report


def _paid_calls(retrievers: dict, cases: int) -> dict[str, int]:
    """The most calls of a paid provider that an evaluation can send, by operation."""
    planned: Counter = Counter()
    for strategy, retriever in retrievers.items():
        adapters = {"embed": retriever.embeddings, "rerank": retriever.reranker}
        for operation in evaluation.CALLS_OF[strategy]:
            if getattr(adapters[operation], "name", None) != "simulated":
                planned[operation] += cases
    return dict(planned)


def _sent_models(retrievers: dict) -> dict[str, str]:
    """Operation -> model that an evaluation sends it to: queries are embedded, not documents."""
    models = {}
    for retriever in retrievers.values():
        if retriever.embeddings:
            models["embed"] = retriever.embeddings.query_model
        if retriever.reranker:
            models["rerank"] = retriever.reranker.model
    return models


def _require_test_plan(plan: evaluation.TemporalPlan) -> None:
    """A case without a declared context is searched in CURRENT: for these that has to be a
    decision, not an omission."""
    if "test" not in plan.declared_sets:
        raise ConfigError(
            "the temporal contexts of TEST are not declared: read its questions (not its "
            "evidence), add them to evaluation_temporal.json and rerun DEV"
        )
    if missing := [c for c in evaluation.TEST_CASES_THAT_NEED_A_CONTEXT if c not in plan.cases]:
        raise ConfigError(
            f"TEST needs a declared temporal context for {', '.join(missing)}: add it to "
            "evaluation_temporal.json and rerun DEV. No query was loaded or sent"
        )


def _evaluate(
    config: RetrievalConfig,
    name: str,
    retrievers: dict,
    pending: list[str],
    output: Path,
    *,
    gated: str | None = None,
    plan: evaluation.TemporalPlan | None = None,
    repeat_of: str | None = None,
    reason: str | None = None,
) -> int:
    """``gated``: the fingerprint that passed the gates of TEST. Nothing runs under another.
    ``plan``: the one that passed them. It is read here only when none is given, once.
    Whether it pays is read from the providers of the retrievers, never told by the caller: a paid
    evaluation is checked against the ledger. ``repeat_of``, ``reason``: what the operator said
    about paying for this set again."""
    plan = plan or evaluation.load_temporal_plan()
    if name == "test":  # the plan that the cases will be searched with
        _require_test_plan(plan)
    cases = evaluation.load_cases(name)
    with _connect() as conn, store.paid_lock(conn):
        manifest, checked, experiment = _preflight(conn, config, retrievers, plan)
        if gated is not None and experiment["digest"] != gated:
            raise ConfigError("the experiment changed after the gates of TEST: nothing was run")
        settings = {
            "set": name,
            "config_sha256": config.sha256,
            "config": config.model_dump(),
            "strategies": [s.value for s in retrievers],
            "fingerprint": experiment["digest"],
            "experiment": experiment,
        }
        earlier = ledger.history(conn)  # nobody else pays while the lock is held
        single_use = None
        if planned := _paid_calls(retrievers, len(cases)):  # checked before the first call
            settings["models"] = _sent_models(retrievers)
            settings["attempt"] = ledger.authorise_attempt(
                earlier, name, planned, repeat_of, reason
            ) | {"os_user": _operator()}
            if repeat_of:  # consumed by the insert of the run, before anything is sent
                single_use = ledger.repetition_run_id(repeat_of)
        elif repeat_of or reason:
            raise ledger.RepeatedEvaluationError(
                "--repeat-of and --reason authorise paid calls and this evaluation makes none: "
                "nothing was run"
            )
        with store.recorded_run(
            conn, "EVALUATE", config.chunking.index_id, settings, run_id=single_use
        ) as (run_id, outcome):
            try:
                report = _run_cases(
                    conn,
                    config,
                    retrievers,
                    run_id,
                    outcome,
                    name,
                    pending,
                    manifest,
                    checked,
                    experiment,
                    cases,
                    plan,
                )
            except BaseException as exc:
                if isinstance(exc, vector_integrity.EmbeddingIntegrityError):
                    outcome["vector_integrity"] = exc.record
                print(
                    f"run_id {run_id}: la evaluación no terminó. Lo ejecutado queda en "
                    "retrieval_runs como evidencia, no como resultado.",
                    file=sys.stderr,
                )
                raise
            outcome.clear()  # a finished run holds its report and nothing else
            outcome.update(report)
    this = ledger.Run(run_id, "EVALUATE", "SUCCEEDED", settings, report)
    report = _with_history(report, [*earlier, this], name)  # the stored report does not change
    path = _save(report, output)
    print(evaluation.ablation_table(report))
    if pending:
        print(
            f"{PENDING}: sin ejecutar {', '.join(pending)} (--allow-paid-api, "
            "--allow-synthetic-data-egress y COHERE_API_KEY)."
        )
    print(f"run_id {run_id}: huella {experiment['digest'][:12]}; detalle por caso en {path}")
    errors = sum(v["run"]["execution_error_count"] for v in report["strategies"].values())
    return 3 if errors else 4 if pending else 0


def _with_history(report: dict, runs: list[ledger.Run], name: str) -> dict:
    """The report with the paid attempts of its set on record, if there is any."""
    history = ledger.attempt_history(runs, name, report["run_id"])
    return report | {"attempt_history": history} if history else report


def _repetition(args) -> dict[str, str | None]:
    return {
        "repeat_of": str(args.repeat_of) if args.repeat_of else None,
        "reason": args.reason,
    }


def _evaluate_dev(config: RetrievalConfig, args) -> int:
    retrievers, pending = {}, []
    for value in args.strategies.split(","):
        strategy = Strategy(value.strip())
        try:
            retrievers[strategy] = _retriever(config, strategy, args)
        except AuthorizationRequiredError as exc:
            print(f"{strategy.label} {strategy}: {exc}", file=sys.stderr)
            pending.append(strategy.value)
    if not retrievers:
        return 4
    for strategy, retriever in retrievers.items():
        retriever.check_ready(evaluation.benchmark_context(), strategy)
    return _evaluate(config, "dev", retrievers, pending, args.output, **_repetition(args))


def _qualifies_for_test(report: dict) -> bool:
    """A DEV evaluation with the four strategies, real providers and no error."""
    strategies = report.get("strategies", {})
    return set(strategies) == {s.label for s in Strategy} and all(
        v["corpus_verified"]
        and not v["simulated_provider"]
        and not v["run"]["execution_error_count"]
        for v in strategies.values()
    )


def _check_test_gates(conn: psycopg.Connection, experiment: dict) -> None:
    digest = experiment["digest"]
    if not store._exists(conn, "retrieval_runs"):
        raise store.IndexNotReadyError("no retrieval tables: run build first")
    if conn.execute(
        "SELECT EXISTS (SELECT 1 FROM v2_ingestion.retrieval_runs WHERE run_type = 'EVALUATE' "
        "AND config ->> 'set' = 'test' AND config ->> 'fingerprint' IS DISTINCT FROM %s)",
        (digest,),
    ).fetchone()[0]:
        raise ConfigError(
            "TEST was already run as another experiment: nothing (configuration, code, models, "
            "corpus or versions) can change after seeing TEST results"
        )
    if not experiment["working_tree"]["clean"]:
        raise ConfigError("TEST needs a committed, clean working tree")
    rows = conn.execute(
        "SELECT outcome FROM v2_ingestion.retrieval_runs WHERE run_type = 'EVALUATE' "
        "AND status = 'SUCCEEDED' AND config ->> 'set' = 'dev' AND config ->> 'fingerprint' = %s",
        (digest,),
    ).fetchall()
    if not any(_qualifies_for_test(row[0]) for row in rows):
        raise ConfigError(
            "TEST needs a previous DEV evaluation of this same experiment (the four strategies, "
            "real providers, no error): something changed since DEV or DEV was not run"
        )


def _compare_test(config: RetrievalConfig, args) -> int:
    """The four strategies with real providers and the preselected configuration, or nothing."""
    embeddings, reranker = _cohere(config, args)
    plan = evaluation.load_temporal_plan()
    _require_test_plan(plan)
    retrievers = {
        strategy: Retriever(conninfo_from_env(), config, embeddings=embeddings, reranker=reranker)
        for strategy in Strategy
    }
    with _connect() as conn:
        _, _, experiment = _preflight(conn, config, retrievers, plan)
        _check_test_gates(conn, experiment)
    for strategy, retriever in retrievers.items():  # before any TEST query is run
        retriever.check_ready(evaluation.benchmark_context(), strategy)
    return _evaluate(
        config,
        "test",
        retrievers,
        [],
        args.output,
        gated=experiment["digest"],
        plan=plan,
        **_repetition(args),
    )


def _calibrate_dev(config: RetrievalConfig, args) -> int:
    with _connect() as conn:
        _preflight(conn, config, {}, evaluation.load_temporal_plan())
    report = calibration.calibrate(conninfo_from_env(), config)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
    )
    print(f"{report['configurations']} configuraciones probadas solo con DEV. {report['rule']}")
    for name in ("incumbent", "selected"):
        print(f"{name}: {json.dumps(report[name], ensure_ascii=False)}")
    print(f"Detalle: {args.output}")
    return 0


def _described(report: dict) -> str:
    origin = "SIMULADA" if evaluation.is_simulated(report) else "REAL"
    return f"{origin} y {'PARCIAL' if evaluation.missing_strategies(report) else 'COMPLETA'}"


def _report(config: RetrievalConfig, args) -> int:
    with _connect() as conn:
        conn.read_only = True
        if not store._exists(conn, "retrieval_runs"):
            raise store.IndexNotReadyError("there are no runs")
        rows = conn.execute(
            "SELECT outcome FROM v2_ingestion.retrieval_runs WHERE run_type = 'EVALUATE' "
            "AND status = 'SUCCEEDED' AND config ->> 'set' = %s "
            "AND (%s::uuid IS NULL OR run_id = %s::uuid) ORDER BY started_at DESC",
            (args.set, args.run_id, args.run_id),
        ).fetchall()
        history = ledger.history(conn)
    if not rows:
        of_run = f" con run_id {args.run_id}" if args.run_id else ""
        print(f"No hay evaluaciones terminadas de {args.set}{of_run}.", file=sys.stderr)
        if attempts := ledger.attempt_history(history, args.set):
            for line in evaluation.attempt_lines(attempts):
                print(line, file=sys.stderr)
        return 3
    reports = [report for (report,) in rows]  # the latest first
    # A real run before a simulated one, then a complete one before a partial one, then the last
    # paid attempt, then the latest: the attempt number does not depend on any clock.
    attempts = ledger.attempt_history(history, args.set).get("attempts", [])
    number = {a["run_id"]: a["number"] or 0 for a in attempts}
    chosen = min(
        reports,
        key=lambda r: (
            evaluation.is_simulated(r),
            bool(evaluation.missing_strategies(r)),
            -number.get(r["run_id"], 0),
        ),
    )
    print(f"run_id {chosen['run_id']}: ejecución {_described(chosen)}.")
    if evaluation.is_simulated(chosen):
        print(
            "Es una simulación: no mide calidad."
            if args.run_id
            else f"Solo hay resultados simulados de {args.set}: no miden calidad."
        )
    if newer := reports[: reports.index(chosen)]:
        listed = ", ".join(f"{r['run_id']} ({_described(r)})" for r in newer)
        print(f"Aviso: hay ejecuciones más recientes que no se eligen (--run-id): {listed}.")
    chosen = _with_history(chosen, history, args.set)
    path = _save(chosen, args.output)
    print(evaluation.ablation_table(chosen))
    print(f"Informe: {path.with_suffix('.md')}")
    return 0


class _Parser(argparse.ArgumentParser):
    """A usage error must not repeat the arguments: one of them is the query."""

    def error(self, message: str) -> None:
        safe = (
            r"the following arguments are required: [\w ,-]+|argument [-\w]+: expected .*argument"
        )
        if not re.fullmatch(safe, message):
            message = "argumentos no válidos (no se repiten: pueden contener la consulta); --help"
        super().error(message)


def _add_repetition(command: argparse.ArgumentParser, label: str) -> None:
    command.add_argument(
        "--repeat-of",
        type=uuid.UUID,
        help=f"the last paid {label} run: authorise paying for another",
    )
    command.add_argument("--reason", help="with --repeat-of: why it is paid for again")


def _parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="financial_ai_copilot.retrieval",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    commands = parser.add_subparsers(dest="command", required=True)

    def command(name: str, handler, *, config=True, provider=False, paid=False, output=False):
        sub = commands.add_parser(name)
        sub.set_defaults(handler=handler, config=DEFAULT_CONFIG)
        if config:
            sub.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
        if provider:
            sub.add_argument("--provider", choices=("cohere", "simulated"), default="cohere")
        if paid:
            sub.add_argument(
                "--allow-paid-api",
                action="store_true",
                help="authorise real, paid Cohere calls",
            )
            sub.add_argument(
                "--allow-synthetic-data-egress",
                action="store_true",
                help="authorise sending the synthetic corpus and the query to Cohere",
            )
        if output:
            sub.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
        return sub

    command("check", _check)
    command("build", _build)
    embed = command("embed", _embed, provider=True, paid=True)
    embed.set_defaults(max_retries=0)
    resend = command("resend-unreconciled", _resend_unreconciled, provider=True, paid=True)
    resend.set_defaults(max_retries=0)
    resend.add_argument("--batch", action="append", default=[], metavar="RUN:N")
    resend.add_argument("--confirm", action="store_true", help="send the inspected plan")
    resend.add_argument("--plan", help="with --confirm: the SHA-256 that the inspection showed")
    resend.add_argument("--target", help="with --confirm: the host:port/database it showed")
    search = command("search", _search, provider=True, paid=True)
    search.add_argument("query")
    search.add_argument("--strategy", choices=[s.value for s in Strategy], default="lexical")
    search.add_argument("--application", help="narrow to one assigned file")
    when = search.add_mutually_exclusive_group()
    when.add_argument("--as-of", metavar="YYYY-MM-DD", help="policies in force on that date")
    when.add_argument("--all-versions", action="store_true", help="every version, labelled")
    search.add_argument(
        "--dates-are-data",
        action="store_true",
        help="confirm that the dates of the query describe data, not the policy",
    )
    search.add_argument("--json", action="store_true", help="print the full trace")
    search.add_argument("--chars", type=int, default=300, help="characters shown per result")
    dev = command("evaluate-dev", _evaluate_dev, provider=True, paid=True, output=True)
    dev.set_defaults(max_retries=0)
    dev.add_argument("--strategies", default=",".join(s.value for s in Strategy))
    _add_repetition(dev, "DEV")
    charges = command("reconcile", _reconcile)
    charges.add_argument("--run", type=uuid.UUID, action="append", default=[])
    charges.add_argument("--listing", help="with --run: the SHA-256 that the listing showed")
    charges.add_argument("--reason", help="with --run: what was checked and found")
    charges.add_argument(
        "--confirm", action="store_true", help="with --run: the provider's usage was checked"
    )
    calibrate = command("calibrate-dev", _calibrate_dev)
    calibrate.add_argument("--output", type=Path, default=DEFAULT_OUTPUT / "dev-calibration.json")
    # No --config and no --provider: TEST uses the preselected values and the real models.
    compare = command("compare-test", _compare_test, config=False, paid=True, output=True)
    compare.set_defaults(max_retries=0)
    _add_repetition(compare, "TEST")
    report = command("report", _report, output=True)
    report.add_argument("--set", choices=("dev", "test"), default="dev")
    report.add_argument("--run-id", type=uuid.UUID)
    discard = command("discard-embeddings", _discard_embeddings)
    discard.add_argument("--provider", choices=("cohere", "simulated"), required=True)
    discard.add_argument(
        "--confirm", action="store_true", help="delete an inspected plan; without it, only list"
    )
    discard.add_argument("--plan", help="with --confirm: the SHA-256 the inspection showed")
    discard.add_argument("--target", help="with --confirm: the host:port/database it showed")
    return parser


def _earlier_errors(failure: BaseException) -> list[str]:
    """What else went wrong with a failure: what it was raised while handling, the first cause
    last, and what could not be saved or closed. Only classes of errors that may carry settings."""
    links, seen = [], set()
    link: BaseException | None = failure
    while link is not None and id(link) not in seen:
        seen.add(id(link))
        links.append(link)
        link = link.__cause__ or (None if link.__suppress_context__ else link.__context__)
    lines = []
    for position, link in enumerate(links[1:], 2):
        said = (
            f": {link}"
            if isinstance(link, (providers.ProviderError, store.RetrievalStoreError))
            else ""
        )
        label = "Causa inicial" if position == len(links) else "Error anterior"
        lines.append(f"{label}: {type(link).__name__}{said}")
    for link in links:
        lines += [f"Además: {note}" for note in getattr(link, "__notes__", [])]
    return lines


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return args.handler(load_config(args.config), args)
    except Exception as exc:
        code = _exit_code(exc)  # prints the failure itself, or raises what it does not know
        for line in _earlier_errors(exc):
            print(line, file=sys.stderr)
        return code


def _exit_code(failure: Exception) -> int:
    try:
        raise failure
    except AuthorizationRequiredError as exc:  # credential, spending or data egress
        print(str(exc), file=sys.stderr)
        return 4
    except EgressDeniedError as exc:
        print(f"Frontera de datos: {exc}", file=sys.stderr)
        for item in [*exc.record.get("rejected", []), *exc.record.get("excluded", [])]:
            units = item.get("units", [item.get("unit")])
            print(
                f"  {item['document_id']}/{item['version']} {','.join(item['reasons'])} "
                f"fuente {item['source_sha256'][:12]} contenido {item['content_sha256'][:12]} "
                f"unidades: {', '.join(units) or 'ninguna'}",
                file=sys.stderr,
            )
        return 3
    except (
        ConfigError,
        DatabaseConfigError,
        CatalogError,
        evaluation.BenchmarkIntegrityError,
        corpus.CorpusMismatchError,
    ) as exc:
        print(f"Configuración o benchmark no válidos: {exc}", file=sys.stderr)
        return 1
    except vector_integrity.EmbeddingIntegrityError as exc:
        print(f"Integridad de vectores: {exc}", file=sys.stderr)
        for item in exc.record.get("problems", []):
            print(
                f"  {item['code']} contenido {item['content_sha256'][:12]} "
                f"unidades: {', '.join(item['units']) or 'ninguna'}",
                file=sys.stderr,
            )
        return 3
    except (store.UnreconciledCallsError, store.EmbedInProgressError) as exc:
        print(f"Embed no enviado: {exc}", file=sys.stderr)
        return 3
    except store.ResendRefusedError as exc:
        print(f"Reenvío rechazado: {exc}", file=sys.stderr)
        return 3
    except store.DiscardRefusedError as exc:
        print(f"Descarte rechazado: {exc}", file=sys.stderr)
        return 3
    except ledger.ReconcileRefusedError as exc:
        print(f"Conciliación rechazada: {exc}", file=sys.stderr)
        return 3
    except (
        billing.UnknownBillingError,
        billing.CallLimitError,
        ledger.UnreconciledChargesError,
        ledger.RepeatedEvaluationError,
        store.PaidOperationInProgressError,
    ) as exc:
        print(f"Detenido sin enviar nada más: {exc}", file=sys.stderr)
        return 3
    except (providers.ProviderError, store.IndexNotReadyError) as exc:
        print(f"No se pudo completar la búsqueda o la indexación: {exc}", file=sys.stderr)
        return 3
    except ValueError as exc:
        print(f"Argumento no válido: {exc}", file=sys.stderr)
        return 1
    except psycopg.Error as exc:
        # Only the class: the text of a database error may carry connection settings.
        print(f"Fallo de base de datos ({type(exc).__name__}).", file=sys.stderr)
        return 2
    except store.RetrievalStoreError as exc:
        print(f"Fallo de almacenamiento: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

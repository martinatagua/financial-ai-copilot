"""Command line of the V2.2 hybrid retrieval (SYNTHETIC documents only).

    uv run --no-sync --env-file .env python -m financial_ai_copilot.retrieval check
    ... retrieval build
    ... retrieval embed --allow-paid-api --allow-synthetic-data-egress
    ... retrieval search --strategy lexical "plazo máximo para capital de trabajo"
    ... retrieval search --as-of 2026-07-01 "vigencia de la visita de campo"
    ... retrieval search --all-versions "plazo máximo para capital de trabajo"
    ... retrieval search --strategy rerank --allow-paid-api --allow-synthetic-data-egress "..."
    ... retrieval evaluate-dev
    ... retrieval calibrate-dev
    ... retrieval compare-test --allow-paid-api --allow-synthetic-data-egress
    ... retrieval report --set dev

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

Exit code: 0 correct, 1 invalid settings or benchmark, 2 database failure, 3 provider failure or
unfinished index, 4 credentials or authorisation required.
"""

import argparse
import json
import os
import re
import sys
import uuid
from pathlib import Path

import psycopg

from financial_ai_copilot.ingestion.catalog import ROOT, CatalogError
from financial_ai_copilot.ingestion.store import pgvector_version
from financial_ai_copilot.postgres_repository import DatabaseConfigError, conninfo_from_env
from financial_ai_copilot.retrieval import (
    calibration,
    corpus,
    evaluation,
    fingerprint,
    providers,
    store,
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
    client = providers.cohere_client(authorized=args.allow_paid_api)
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
    print(
        f"run_id {report.run_id}: {report.model}, {report.created} creados, {report.reused} "
        f"reutilizados, {report.calls} llamadas, unidades facturadas "
        f"{report.billed_units or 'no informadas'}"
    )
    if report.egress:
        print(
            f"Frontera de datos: {len(report.egress['eligible'])} documentos elegibles, "
            f"{len(report.egress['rejected'])} rechazados (fuera del envío)."
        )
    if args.provider == "simulated":
        print("Proveedor simulado: estos vectores no son semánticos.")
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


def _preflight(
    conn: psycopg.Connection, config: RetrievalConfig, retrievers: dict
) -> tuple[dict, corpus.CorpusReport, dict]:
    """(manifest, corpus, experiment). Stops unless the index is the frozen corpus."""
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
            models["embeddings"] = {
                "provider": embeddings.name,
                "index_model": embeddings.index_model,
                "query_model": embeddings.query_model,
            }
        if reranker := retriever.reranker:
            models["reranker"] = {"provider": reranker.name, "model": reranker.model}
    experiment = fingerprint.experiment(
        conn,
        config,
        models=models,
        manifest=manifest,
        temporal_plan=evaluation.load_temporal_plan().model_dump(),
        corpus_sha256=report.snapshot_sha256,
    )
    return manifest, report, experiment


def _evaluate(
    config: RetrievalConfig, name: str, retrievers: dict, pending: list[str], output: Path
) -> int:
    cases = evaluation.load_cases(name)
    plan = evaluation.load_temporal_plan()
    with _connect() as conn:
        manifest, checked, experiment = _preflight(conn, config, retrievers)
        settings = {
            "set": name,
            "config_sha256": config.sha256,
            "config": config.model_dump(),
            "strategies": [s.value for s in retrievers],
            "fingerprint": experiment["digest"],
            "experiment": experiment,
        }
        with store.recorded_run(conn, "EVALUATE", config.chunking.index_id, settings) as (
            run_id,
            outcome,
        ):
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
                        retriever, strategy, name, cases, corpus_verified=checked.ok, plan=plan
                    )
                    for strategy, retriever in retrievers.items()
                },
            }
            after = corpus.verify_corpus(
                conn, config, manifest, evaluation.benchmark_context().analyst_id
            )
            if after.snapshot_sha256 != checked.snapshot_sha256 or not after.ok:
                raise corpus.CorpusMismatchError("the corpus changed during the evaluation")
            outcome.update(report)
    path = _save(report, output)
    print(evaluation.ablation_table(report))
    if pending:
        print(
            f"{PENDING}: sin ejecutar {', '.join(pending)} (--allow-paid-api, "
            "--allow-synthetic-data-egress y COHERE_API_KEY)."
        )
    print(f"run_id {run_id}: huella {experiment['digest'][:12]}; detalle por caso en {path}")
    errors = sum(v["run"]["execution_error_count"] for v in report["strategies"].values())
    return 3 if errors else 0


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
    return _evaluate(config, "dev", retrievers, pending, args.output)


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
    if "test" not in evaluation.load_temporal_plan().declared_sets:
        raise ConfigError(
            "the temporal contexts of TEST are not declared: read its questions (not its "
            "evidence), add them to evaluation_temporal.json and rerun DEV"
        )
    retrievers = {
        strategy: Retriever(conninfo_from_env(), config, embeddings=embeddings, reranker=reranker)
        for strategy in Strategy
    }
    with _connect() as conn:
        _, _, experiment = _preflight(conn, config, retrievers)
        _check_test_gates(conn, experiment)
    for strategy, retriever in retrievers.items():  # before any TEST query is run
        retriever.check_ready(evaluation.benchmark_context(), strategy)
    return _evaluate(config, "test", retrievers, [], args.output)


def _calibrate_dev(config: RetrievalConfig, args) -> int:
    with _connect() as conn:
        _preflight(conn, config, {})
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


def _report(config: RetrievalConfig, args) -> int:
    with _connect() as conn:
        conn.read_only = True
        if not store._exists(conn, "retrieval_runs"):
            raise store.IndexNotReadyError("there are no runs")
        row = conn.execute(
            "SELECT outcome FROM v2_ingestion.retrieval_runs WHERE run_type = 'EVALUATE' "
            "AND status = 'SUCCEEDED' AND config ->> 'set' = %s "
            "AND (%s::uuid IS NULL OR run_id = %s::uuid) ORDER BY started_at DESC LIMIT 1",
            (args.set, args.run_id, args.run_id),
        ).fetchone()
    if row is None:
        print(f"No hay evaluaciones de {args.set}.", file=sys.stderr)
        return 3
    path = _save(row[0], args.output)
    print(evaluation.ablation_table(row[0]))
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
    command("embed", _embed, provider=True, paid=True)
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
    dev.add_argument("--strategies", default=",".join(s.value for s in Strategy))
    calibrate = command("calibrate-dev", _calibrate_dev)
    calibrate.add_argument("--output", type=Path, default=DEFAULT_OUTPUT / "dev-calibration.json")
    # No --config and no --provider: TEST uses the preselected values and the real models.
    command("compare-test", _compare_test, config=False, paid=True, output=True)
    report = command("report", _report, output=True)
    report.add_argument("--set", choices=("dev", "test"), default="dev")
    report.add_argument("--run-id", type=uuid.UUID)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return args.handler(load_config(args.config), args)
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

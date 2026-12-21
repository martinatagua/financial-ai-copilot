"""Demonstration of retrieval, citation validation and abstention over the SYNTHETIC corpus.

    uv run --no-sync --env-file .env python -m financial_ai_copilot.ingest_regulatory
    uv run --no-sync --env-file .env python -m financial_ai_copilot.regulatory_demo

The model is SIMULATED (fixed rules, not a language model). Every text shown as evidence is the
synthetic register's own summary of an invented provision (``registry_summary``), never a literal
quotation and never a real norm. No API key, network service other than the local PostgreSQL, or
language model is used.
"""

import sys

import psycopg

from financial_ai_copilot.agent import SIMULATED_MODEL, build_agent_graph, run_agent
from financial_ai_copilot.evidence import (
    CITATION_FORM_LITERAL_QUOTE,
    CITATION_FORM_REGISTRY_SUMMARY_EXCERPT,
    Citation,
    validate_citation,
)
from financial_ai_copilot.postgres_repository import (
    ApplicationRepositoryError,
    DatabaseConfigError,
    PostgresApplicationRepository,
    conninfo_from_env,
)
from financial_ai_copilot.regulatory_registry import REGULATORY_REFERENCE_DATE
from financial_ai_copilot.regulatory_retrieval import (
    PostgresRegulatoryRetriever,
    RetrievalUnavailableError,
)
from financial_ai_copilot.synthetic_data import DEMO_ANALYST_ID
from financial_ai_copilot.tools import AnalystContext, CreditTools

ELIGIBLE_QUERY = "Consulta normativa: capacidad de pago"
NO_EVIDENCE_QUERY = "Consulta normativa: tasa máxima de interés"
NON_ELIGIBLE_QUERY = "Consulta normativa: pruebas de estrés"
AMBIGUOUS_QUERY = "Consulta normativa: ¿y eso qué?"
APPLICATION_REQUEST = "Analiza el expediente SYN-APP-0001."
# A synthetic provision of the demonstration corpus that is excluded (REPEALED, not grounding).
EXCLUDED_PROVISION = ("SRC-SYN-REPEALED", "PRV-SYN-X01")
# An identifier that does not exist in the register, as an invented citation would carry.
INVENTED_PROVISION = ("SRC-SYN-ALPHA", "PRV-SYN-N99")


def _database_state(conninfo: str) -> dict[str, int]:
    with psycopg.connect(conninfo) as conn:
        conn.read_only = True
        row = conn.execute(
            "SELECT current_setting('server_version_num')::int, "
            "(SELECT count(*) FROM documents), (SELECT count(*) FROM chunks), "
            "(SELECT count(*) FROM chunks WHERE grounding_eligible), "
            "(SELECT count(*) FROM applications)"
        ).fetchone()
    return dict(
        zip(("version", "documents", "chunks", "eligible", "applications"), row, strict=True)
    )


def _print_state(title: str, state: dict) -> dict:
    response = state["response"]
    print(f"\n=== {title}")
    print(f"  Solicitud: {state['request']}")
    for step in state["trace"]:
        print(f"  · {step}")
    print(
        f"  Resultado: {response['status']}"
        + (f" ({response['reason']})" if "reason" in response else "")
    )
    for item in response.get("evidence", []):
        label = (
            "RESUMEN DEL REGISTRO, no es cita literal"
            if item["is_registry_summary"]
            else ("TEXTO LITERAL VERIFICADO")
        )
        print(f"  - {item['provision_id']} [{item['source_id']}, {item['source_short_name']}]")
        print(f"    {item['provision_ref']}")
        print(
            f"    estado={item['status_at_cutoff']} desde={item['effective_from']} "
            f"({item['effective_date_basis']}) aplicabilidad={item['mvp_applicability']} "
            f"rango={item['rank']}"
        )
        print(f"    tipo={item['content_type']} ({label})")
        print(f"    texto: {item['text']}")
        print(f"    evidencia: {item['evidence_url']} — {item['evidence_location']}")
    if response.get("excluded_match_count"):
        print(
            f"  Coincidencias no habilitadas (solo se cuentan, su texto no se usa): "
            f"{response['excluded_match_count']}"
        )
    for key, title in (
        ("context_sources", "CONTEXTO (no fundamenta)"),
        ("applicability_limits", "LÍMITE DE APLICACIÓN (no es norma aplicable ni fundamento)"),
    ):
        for item in response.get(key, []):
            print(f"  - {title}: {item['provision_id']} [{item['source_short_name']}]")
            print(f"    {item['provision_ref']}")
    counts = response.get("non_grounding_source_counts")
    if counts and any(counts.values()):
        print(
            "  Recuperadas pero no autorizadas como fundamento (solo conteo por categoría): "
            f"{counts}"
        )
    if response.get("rejected_citation_reasons"):
        print(f"  Motivos de rechazo de citas: {response['rejected_citation_reasons']}")
    print(f"  Mensaje: {response['message']}")
    return response


def _incomplete(step: str) -> int:
    """Controlled failure: the demonstration cannot show its result (exit code 3)."""
    print(
        f"No se pudo completar la demostración: {step}. "
        "Compruebe que la base contiene el corpus sintético (ingest_regulatory).",
        file=sys.stderr,
    )
    return 3


def _print_check(title: str, check) -> None:
    status = "VÁLIDA" if check.valid else "RECHAZADA"
    print(f"  {title}: {status} {list(check.reasons)}")


def main() -> int:
    print("Financial AI Copilot — recuperación normativa con MODELO SIMULADO")
    print(f"Modelo: {SIMULATED_MODEL['kind']} / {SIMULATED_MODEL['name']}")
    print(SIMULATED_MODEL["note"])
    print(f"Fecha de referencia fija de la demostración: {REGULATORY_REFERENCE_DATE.isoformat()}")
    try:
        conninfo = conninfo_from_env()
        db = _database_state(conninfo)
    except DatabaseConfigError as exc:
        print(f"Configuración incompleta: {exc}", file=sys.stderr)
        return 1
    except psycopg.Error as exc:
        print(f"PostgreSQL no disponible o sin esquema ({type(exc).__name__}).", file=sys.stderr)
        return 2
    print(
        f"PostgreSQL {db['version'] // 10000}.{db['version'] % 10000}: {db['documents']} "
        f"documents, {db['chunks']} chunks ({db['eligible']} habilitados como fundamento), "
        f"{db['applications']} expedientes"
    )
    if not db["eligible"]:
        print("Ejecute antes financial_ai_copilot.ingest_regulatory.", file=sys.stderr)
        return 1

    analyst = AnalystContext(analyst_id=DEMO_ANALYST_ID)  # server side, never from the request
    retriever = PostgresRegulatoryRetriever(conninfo)
    tools = CreditTools(PostgresApplicationRepository(conninfo))
    graph = build_agent_graph(tools, retriever=retriever)
    try:
        # 1. Eligible query: sources, provisions and validated citations.
        eligible = run_agent(graph, ELIGIBLE_QUERY, analyst=analyst)
        response = _print_state("1. Consulta con evidencia habilitada", eligible)
        retrieved = retriever.search(ELIGIBLE_QUERY.partition(":")[2].strip()).results
        citations = response.get("citations")
        if not retrieved:
            return _incomplete("la búsqueda de la consulta habilitada no devolvió resultados")
        if not citations:
            return _incomplete("la consulta habilitada no devolvió citas validadas")
        first = citations[0]
        if not isinstance(first, dict) or not {"provision_id", "source_id", "form"} <= set(first):
            return _incomplete("la primera cita no tiene la forma esperada")

        # 2. A validated citation, checked again against the current query's results.
        print("\n=== 2. Cita validada en el servidor")
        print(f"  {first['provision_id']} ({first['source_id']}), forma {first['form']}")
        _print_check("Validación", validate_citation(first, retrieved))

        # 3. Summary versus literal: the register holds summaries, so a literal quote is refused.
        print("\n=== 3. Resumen del registro frente a cita literal")
        print(
            "  Tipos de contenido recuperados: "
            f"{sorted({r.content_type for r in retrieved})} (ningún texto literal verificado)"
        )
        top = retrieved[0]
        as_summary = Citation(
            source_id=top.source_id,
            provision_id=top.provision_id,
            fragment=top.content,
            form=CITATION_FORM_REGISTRY_SUMMARY_EXCERPT,
        )
        as_literal = as_summary.model_copy(update={"form": CITATION_FORM_LITERAL_QUOTE})
        _print_check("Como extracto del resumen", validate_citation(as_summary, retrieved))
        _print_check("Como cita literal", validate_citation(as_literal, retrieved))

        # 4. No evidence at all.
        _print_state(
            "4. Consulta sin evidencia", run_agent(graph, NO_EVIDENCE_QUERY, analyst=analyst)
        )
        _print_state(
            "4b. Consulta ambigua (sin términos buscables)",
            run_agent(graph, AMBIGUOUS_QUERY, analyst=analyst),
        )

        # 5. Non-enabled content never grounds an answer.
        _print_state(
            "5. Consulta que solo coincide con contenido no habilitado",
            run_agent(graph, NON_ELIGIBLE_QUERY, analyst=analyst),
        )
        print("\n=== 5b. Citas de disposiciones no habilitadas o inventadas")
        for title, (source_id, provision_id) in (
            ("Disposición excluida del registro", EXCLUDED_PROVISION),
            ("Identificador inventado", INVENTED_PROVISION),
        ):
            attempt = {
                "source_id": source_id,
                "provision_id": provision_id,
                "fragment": top.content,
                "form": CITATION_FORM_REGISTRY_SUMMARY_EXCERPT,
            }
            _print_check(f"{title} {provision_id}", validate_citation(attempt, retrieved))

        def hostile_proposer(request, evidence):
            if not evidence:
                return []
            source_id, provision_id = EXCLUDED_PROVISION
            return [
                {
                    "source_id": source_id,
                    "provision_id": provision_id,
                    "fragment": evidence[0].content,
                    "form": CITATION_FORM_REGISTRY_SUMMARY_EXCERPT,
                }
            ]

        hostile = build_agent_graph(tools, retriever=retriever, citation_proposer=hostile_proposer)
        _print_state(
            "5c. Un modelo propone citar una disposición no habilitada",
            run_agent(hostile, ELIGIBLE_QUERY, analyst=analyst),
        )

        # 6. The application route is unchanged.
        application = run_agent(graph, APPLICATION_REQUEST, analyst=analyst)
        print("\n=== 6. Ruta de expedientes (sin cambios)")
        for step in application["trace"]:
            print(f"  · {step}")
        print(f"  Resultado: {application['response']['status']}")
    except (RetrievalUnavailableError, ApplicationRepositoryError) as exc:
        print(f"Servicio no disponible: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

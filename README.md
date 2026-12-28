# Financial AI Copilot

**Asistente de demostración para analistas de crédito a pequeñas empresas que explora cómo combinar cálculos financieros deterministas, orquestación controlada y recuperación documental con evidencia y mecanismos de abstención.**

> **Executive summary (EN).** Demo assistant for small-business credit analysts. A LangGraph workflow computes repayment capacity with deterministic code, flags missing data and abstains when a regulatory question lacks valid evidence. A separate hybrid retrieval CLI was benchmarked across four strategies, and a local LLM planner was evaluated and not adopted. Fictional entity, synthetic data; not a production system.

> **Alcance.** *Financiera Andina Demo* es una entidad ficticia, y los expedientes y el corpus son sintéticos. El proyecto **no aprueba ni rechaza créditos** ni ejecuta operaciones. No hay despliegue productivo, API, autenticación real ni LLM generativo, y la recuperación híbrida V2.2 **no está integrada como RAG generativo** en el asistente (V1). Ninguna salida es una afirmación sobre una norma real, su vigencia o su aplicabilidad, ni asesoría legal.

**Contenido:** [Problema de negocio](#problema-de-negocio) · [Ejemplo sintético](#ejemplo-sintético) · [Arquitectura](#arquitectura) · [Capacidades](#capacidades) · [Resultados de evaluación](#resultados-de-evaluación) · [Decisiones técnicas](#decisiones-técnicas) · [Tecnologías](#tecnologías) · [Inicio rápido](#inicio-rápido) · [Documentación especializada](#documentación-especializada) · [Limitaciones](#limitaciones) · [Autoría](#autoría)

## Problema de negocio

Un analista de crédito reúne flujos, deudas, plazos y normas, y tiene que explicar en qué se apoya su conclusión. Un asistente que rellena un dato ausente o cita una norma que no corresponde puede resultar peor que no tener asistente.

Este proyecto explora cómo ayudar **sin inventar cifras ni normas**: separa lo que se calcula, lo que se recupera y lo que se puede afirmar, y lo comprueba en el servidor. La decisión es siempre del analista.

## Ejemplo sintético

El expediente `SYN-APP-0003` solicita S/ 90 000 a 36 meses. Consulta: «Analiza la capacidad de pago del expediente SYN-APP-0003». Salida abreviada de la demostración en memoria:

| Indicador | Resultado |
|---|---|
| Flujo disponible mensual | S/ 31 000.00 |
| Cuota propuesta | S/ 3 347.05 |
| Cobertura de la nueva cuota, sin otras deudas | 9.26 veces |
| Cobertura total de deuda | **No calculable:** se desconoce la cuota de la obligación `OBL-0003-02` |

El 9.26 por sí solo daría una imagen incompleta: existe otra deuda cuya cuota no consta, y el asistente advierte que ese indicador la excluye. Además pide revisión humana, porque las ventas del expediente son una estimación de campo.

<!-- Demostraciones audiovisuales: añadir aquí la sección cuando existan URL públicas. -->

## Arquitectura

El proyecto tiene tres líneas. **V1** es el asistente; **V2.1** y **V2.2** son trabajo posterior sobre documentos: no reemplazan a V1 y el asistente no las invoca. En el flujo, la única conexión es que V2.2 busca sobre lo que ingiere V2.1. Para saber qué expedientes puede ver el analista, V2.2 lee la tabla de asignaciones de V1, `public.applications`, en PostgreSQL.

```mermaid
%%{init: {'flowchart': {'rankSpacing': 24, 'nodeSpacing': 24}}}%%
flowchart TB
    subgraph V1["V1 · Asistente principal · LangGraph StateGraph"]
        direction TB
        Q["Solicitud"] --> R{"Ruta"}
        R -->|expediente| P["Planificador determinista"] --> VP["Validación del plan"] --> T["2 herramientas"] --> A["Respuesta estructurada"]
        R -->|evidencia normativa| RE["Búsqueda de texto completo"] --> G["Grounding y citas"] --> B["Evidencia o abstención"]
    end
    subgraph V21["V2.1 · Ingesta documental"]
        direction TB
        SC["Source Catalog"] --> SH["Verificación SHA-256"] --> DL["Docling"] --> EL["Elementos y procedencia"] --> PG[("PostgreSQL")]
    end
    subgraph V22["V2.2 · Recuperación híbrida · CLI independiente"]
        direction TB
        CQ["Consulta y unidades autorizadas"] --> FTS["PostgreSQL Full Text Search"] --> RRF["Reciprocal Rank Fusion"]
        CQ --> EMB["Cohere Embed y pgvector"] --> RRF
        RRF --> RK["Cohere Rerank"] --> S["Hasta 5 secciones distintas"]
    end
    V21 --> V22
```

### V1: asistente principal

El grafo de LangGraph elige la ruta al empezar:

- **Expediente:** `plan → validate_plan → execute_tool → synthesize`, con un máximo de 2 llamadas. Una consulta con un identificador `SYN-APP-…` sigue siempre esta ruta.
- **Evidencia normativa:** `retrieve_evidence → validate_evidence → synthesize_regulatory`, sin herramientas.

El planificador y el clasificador de intención son **reglas fijas y deterministas** (un «modelo simulado»): no son un LLM y no comprenden lenguaje natural general. El servidor ejecuta exactamente dos herramientas: `get_application_record`, que devuelve el expediente asignado al analista, y `calculate_small_business_capacity_metrics`, que calcula los indicadores y la tipificación (si el crédito cuenta como crédito a pequeñas empresas).

**Controles:**

- **Cálculo:** un dato desconocido nunca se lee como cero.
- **Plan:** se valida antes de ejecutar; solo admite las dos herramientas y ningún cálculo sin consultar antes el mismo expediente.
- **Acceso:** un expediente inexistente y uno asignado a otro analista devuelven el mismo `NOT_FOUND_OR_DENIED`, sin datos. El `analyst_id` lo fija el código de la demostración y viaja solo en el contexto de ejecución, nunca en el estado, la solicitud ni los argumentos.
- **Argumentos:** las herramientas los validan y rechazan claves adicionales.
- **Grounding:** recuperar una fuente no autoriza a usarla. El servidor comprueba que sea elegible, que esté vigente, que su uso permita fundamentar y que cada cita corresponda a lo recuperado.
- **Abstención:** sin fundamento válido la respuesta es `INSUFFICIENT_EVIDENCE`, sin conclusión favorable ni desfavorable. Una sola cita inválida hace que toda la respuesta se abstenga.
- **Fallos:** un error de infraestructura lanza una excepción (`RepositoryUnavailableError`, `RetrievalUnavailableError`); nunca se convierte en «no encontrado» ni en «sin evidencia», y no hay paso silencioso al repositorio en memoria.
- **Texto recuperado:** se trata como dato, no como instrucción. No se ha probado la resistencia a inyección de instrucciones con un modelo generativo.
- **Trazado con LangSmith, control parcial:** LangSmith llega como dependencia transitiva de LangGraph y el código propio no lo usa. El grafo puede construirse; al ejecutarlo mediante `run_agent` o `run_regulatory_effective_date`, `_run()` comprueba `LANGSMITH_TRACING` y `LANGCHAIN_TRACING_V2` y se detiene si están activadas. Se identificó que `LANGSMITH_TRACING_V2` y `LANGCHAIN_TRACING` **pueden activar el trazado sin que este control las bloquee** (`langsmith` 0.18.0). Tampoco cubre una invocación directa del grafo compilado. No ofrece una protección general ni garantiza la privacidad.

<details>
<summary><strong>Cálculos, corpus sintético y operación temporal</strong></summary>

**Cálculos y tipificación**

- Todo cálculo monetario usa `Decimal`, nunca `float`; montos a 2 decimales y ratios a 4, con `ROUND_HALF_EVEN`.
- `None` representa lo desconocido. Una TEA (tasa efectiva anual) de 0 es válida y distinta de una TEA ausente, que es inválida.
- Indicadores del proyecto: `MONTHLY_AVAILABLE_CASH_FLOW`, `INTERNAL_TOTAL_DEBT_SERVICE_COVERAGE`, `PROPOSED_INSTALLMENT_COVERAGE_EXCL_OTHER_DEBT` y `TOTAL_DEBT_TO_ANNUALIZED_NET_BUSINESS_INCOME_PROXY`. Son indicadores internos de demostración: **no se atribuyen a ningún regulador**.
- La tipificación es independiente de los indicadores y de la política interna. Sus criterios son **parámetros de demostración**, documentados por las disposiciones sintéticas `PRV-SYN-TYP-01` y `PRV-SYN-TYP-02`: ventas anuales de hasta S/ 5 000 000 y deuda (o crédito nuevo) superior a S/ 20 000. Son parámetros de una entidad ficticia (`FICTIONAL — Financiera Andina Demo`); no representan criterios aprobados de ninguna entidad financiera real ni umbrales oficiales del regulador, y no constituyen una afirmación regulatoria. Una única referencia bibliográfica externa figura, solo como metadatos, en [`docs/REAL_REFERENCES_METADATA.md`](docs/REAL_REFERENCES_METADATA.md).
- **RCC:** serie de seis saldos mensuales de deuda con otras entidades, dato sintético del expediente. **Ente jurídico:** deudor que es una persona jurídica.

**Corpus normativo sintético**

- 5 fuentes y 23 disposiciones **inventadas para esta demostración** (identificadores `SRC-SYN-*` y `PRV-SYN-*`, enlaces `.invalid`, emisor ficticio). 14 disposiciones superan el filtro de elegibilidad y vigencia; de ellas, 10 pueden llegar a fundamentar una respuesta, una solo en la operación temporal.
- Los estados de verificación (`VERIFIED`, etc.) son **etiquetas de escenario**, no verificaciones reales.
- La búsqueda usa texto completo de PostgreSQL (diccionario `spanish`, índice GIN, `plainto_tsquery`). El servidor filtra por elegibilidad y vigencia a una fecha de referencia fija y limita los resultados a 5; la consulta no puede cambiarlos.
- La aptitud de uso está en [`SYNTHETIC_PROVISION_USE_SUITABILITY.csv`](docs/governance/SYNTHETIC_PROVISION_USE_SUITABILITY.csv), separada del registro. El contexto y los límites de aplicación se muestran aparte y rotulados **solo con al menos un fundamento válido**. Lo pendiente de revisión, bloqueado o sin clasificar (`UNCLASSIFIED`) nunca fundamenta.
- Otros regímenes no se extrapolan: la disposición sintética de «cooperativas ficticias» es `NOT_APPLICABLE` y solo explica su límite.
- El paquete no carga registros normativos reales: el código solo lee los tres archivos sintéticos, rechaza identificadores que no sean `SRC-SYN-`/`PRV-SYN-` y una prueba lo comprueba. El esquema `schema.sql` admite identificadores genéricos; la restricción la impone la aplicación.

**Operación temporal**

`REGULATORY_EFFECTIVE_DATE` es una operación cerrada que fija el **servidor**. Devuelve la fecha de **entrada en vigor** de `PRV-SYN-TMP-01` (2026-07-01) por búsqueda exacta de identificador, con un aviso de límites obligatorio; no devuelve la de publicación (2026-05-15), no afirma vigencia actual ni aplicabilidad y no incluye el resumen. Si la disposición aún no está en vigor o su intervalo concluyó, se abstiene.

</details>

### V2.1: ingesta documental

Toma los ocho documentos sintéticos del [benchmark V2](evals/v2/README.md), verifica cada fuente contra el catálogo y su SHA-256, extrae su estructura con Docling (una biblioteca de análisis de documentos) y guarda en PostgreSQL cada elemento con su procedencia. Lo que no puede leer con seguridad queda `NEEDS_REVIEW` o `BLOCKED`. `INGESTED` significa sin pérdidas conocidas, no contenido verificado.

### V2.2: recuperación híbrida

Subsistema con su propia línea de comandos. Antes de ordenar, filtra en SQL por autorización y vigencia. Combina la búsqueda de texto completo de PostgreSQL con vectores de Cohere Embed 5 en pgvector mediante Reciprocal Rank Fusion, que une las dos listas según la posición de cada resultado. Después reordena con Cohere Rerank 5 y devuelve hasta **cinco secciones documentales distintas**, no respuestas redactadas.

## Capacidades

| Estado | Qué significa aquí |
|---|---|
| **IMPLEMENTED** | Hay código en este repositorio. No implica producción ni integración con V1 |
| **EVALUATED** | Resultado de un experimento o benchmark. Es una medición, no una función del producto |
| **FUTURE** | No existe hoy y requeriría implementación. No es una hoja de ruta comprometida |

| Capacidad | Estado | Línea |
|---|---|---|
| Grafo con dos rutas, planificador determinista y validación de planes | IMPLEMENTED | V1 |
| Dos herramientas, indicadores y tipificación de demostración | IMPLEMENTED | V1 |
| Control de asignación por expediente | IMPLEMENTED | V1 |
| Grounding, validación de citas y abstención | IMPLEMENTED | V1 |
| Operación cerrada de fecha de entrada en vigor | IMPLEMENTED | V1 |
| Ingesta documental con procedencia | IMPLEMENTED | V2.1 |
| Recuperación por línea de comandos: léxica, vectorial, híbrida y con reordenación | IMPLEMENTED | V2.2 |
| Comparación de esas cuatro estrategias sobre el benchmark sintético | EVALUATED | V2.2 |
| Qwen 3.5 9B como planificador, redactor o selector de evidencia (no adoptado) | EVALUATED | Experimento |
| Integración generativa de V2.2 con V1, con evaluación propia | FUTURE | |
| Umbrales de política interna (requieren decisión humana) | FUTURE | V1 |
| Autenticación, API desplegada, ruta mixta, memoria conversacional y OCR | FUTURE | |
| Evaluación con un corpus mayor y un conjunto de prueba nuevo | FUTURE | V2.2 |

## Resultados de evaluación

### Recuperación híbrida V2.2

Benchmark **sintético** congelado (8 documentos, 50 unidades de texto y tablas), conjunto TEST: **50 consultas, 45 evaluables y 66 secciones relevantes**. La latencia se mide sobre las 50 búsquedas.

Cómo leer la tabla: **Recall@5 macro** indica qué parte de las secciones relevantes aparece entre las cinco primeras, promediada por consulta; **nDCG@5** premia además que aparezcan más arriba; **p95** es el tiempo que no superó el 95 % de las búsquedas.

| Estrategia | Recall@5 macro | Secciones halladas @5 | nDCG@5 | p95 (ms) |
|---|---:|---:|---:|---:|
| Léxica | 0.8778 | 56/66 | 0.7744 | 33.616 |
| Vectorial | 0.9500 | 61/66 | 0.8837 | 399.112 |
| Híbrida | 0.9278 | 58/66 | 0.8795 | 422.552 |
| Híbrida + rerank | 0.9574 | 60/66 | 0.9182 | 1230.783 |

- La reordenación obtiene el mayor Recall@5 macro y nDCG@5, con la latencia más alta.
- La búsqueda vectorial halla una sección más en el recuento total y responde antes. El Recall@5 macro promedia el recall de cada caso, por lo que puede ordenar distinto que el recuento.
- En el conjunto de desarrollo el orden por Recall@5 macro es otro. **No hay un ganador universal** ni se hizo ninguna prueba estadística.
- Las métricas miden recuperación: **no evalúan generación ni factualidad de respuestas**, y no se extrapolan a documentos, políticas ni clientes reales.

Método, resultados de desarrollo, consumo y límites: [informe de evaluación V2.2](docs/experiments/V2.2-COHERE-RETRIEVAL-EVALUATION.md).

### Un LLM local como planificador (experimento G14)

Se compararon las reglas actuales con Qwen 3.5 9B, un modelo ejecutado en el equipo local, en **15 solicitudes sintéticas** con una inferencia por caso. **Qwen no forma parte del producto.**

| Métrica | Reglas actuales | Qwen 3.5 9B |
|---|---:|---:|
| Plan completo según la intención del usuario | 14/15 | 11/15 |
| Plan completo según el contrato actual | 15/15 (por construcción) | 10/15 |
| Herramientas correctas | 15/15 | 12/15 |
| Latencia | 7.8 µs de media | 1.18 s de mediana (en caliente) |
| Memoria de GPU adicional | 0 | 6716 MiB |

Las expectativas «por contrato» se derivan del propio planificador. La muestra es pequeña, favorecía en parte al planificador actual y no incluyó paráfrasis. En experimentos previos, el mismo modelo alteró importes y siguió instrucciones de un documento adversarial; como selector de evidencia, su contribución quedó sin demostrar (`NOT VERIFIED`). El código experimental y las respuestas completas del modelo no están en el repositorio. Detalle en el [informe G14](docs/experiments/G14-llm-evaluation.md).

## Decisiones técnicas

| Decisión | Motivo | Coste asumido |
|---|---|---|
| Mantener el planificador determinista | Qwen no lo superó en la muestra y añadía latencia y consumo de GPU | Depende de palabras concretas y puede fallar con paráfrasis |
| Abstenerse ante evidencia insuficiente | Evita conclusiones sin sustento | Puede abstenerse aunque exista información relacionada |
| Mantener V2.2 separada del asistente | Permite medir la recuperación por sí sola antes de integrarla | El asistente no usa todavía esa recuperación |
| Búsqueda vectorial exacta, sin índice aproximado | Con 50 unidades no hay evidencia que justifique un índice HNSW o IVFFlat | Habrá que revisarlo con un corpus mayor |

La primera decisión está registrada en [ADR-001](docs/adr/ADR-001-no-integrar-qwen-como-planificador-del-mvp.md). No descarta los LLM de forma permanente y fija las condiciones para reabrirla.

## Tecnologías

| Línea | Tecnologías |
|---|---|
| Común | Python 3.12, [uv](https://docs.astral.sh/uv/), Pydantic, PostgreSQL 17 con `psycopg` (SQL parametrizado, sin ORM), Docker Compose (solo para la base) |
| V1 | LangGraph |
| V2.1 | Docling |
| V2.2 | PostgreSQL Full Text Search, pgvector, Cohere Embed 5 y Rerank 5 |
| Calidad | pytest, Ruff, GitHub Actions |

## Inicio rápido

Requisitos: Python 3.12 y [uv](https://docs.astral.sh/uv/). Desde la raíz del repositorio:

```bash
uv sync                                                      # crea el entorno fijado en uv.lock
uv run --no-sync python -m financial_ai_copilot.agent_demo   # el grafo con el modelo simulado
```

La demostración usa datos sintéticos en memoria: no necesita claves, base de datos ni LLM. La instalación incluye PyTorch y Docling, que usa la ingesta, así que la primera descarga es grande.

**Instalación editable obligatoria.** El código lee los CSV del corpus sintético y la clasificación de aptitud de uso desde `docs/`, con rutas relativas a la raíz. `uv sync` instala el proyecto en modo editable. Una instalación no editable (por ejemplo, un wheel instalado en otro lugar) no incluye esos archivos, falla de forma explícita al cargarlos y no está soportada.

Otras comprobaciones sin base de datos:

```bash
uv run --no-sync python -m financial_ai_copilot.demo         # las dos herramientas
uv run --no-sync pytest -q                                   # pruebas sin PostgreSQL
uv run --no-sync ruff check .                                # lint
uv run --no-sync ruff format --check .                       # formato, sin modificar archivos
```

<details>
<summary><strong>Ejecución con PostgreSQL, ingesta y recuperación</strong></summary>

Requiere Docker.

```bash
cp .env.example .env       # y define tu propia POSTGRES_PASSWORD en .env
docker compose up -d db
uv run --no-sync --env-file .env python -m financial_ai_copilot.db_setup
uv run --no-sync --env-file .env python -m financial_ai_copilot.seed_demo
uv run --no-sync --env-file .env python -m financial_ai_copilot.postgres_agent_demo
uv run --no-sync --env-file .env python -m financial_ai_copilot.ingest_regulatory
uv run --no-sync --env-file .env python -m financial_ai_copilot.regulatory_demo
```

`.env.example` es una **plantilla**: `POSTGRES_PASSWORD` está vacío a propósito. **No compartas ni versiones `.env`** (está excluido de Git). La imagen de PostgreSQL solo usa `POSTGRES_PASSWORD` al **inicializar** un volumen vacío. `db_setup`, `seed_demo` e `ingest_regulatory` son idempotentes y **escriben en la base**: ejecútalos solo contra tu base de demostración local.

**Ingesta V2.1** (ver la [guía de ingesta](docs/v2_ingestion/README.md)):

```bash
uv run --no-sync python -m financial_ai_copilot.ingestion validate
uv run --no-sync python -m financial_ai_copilot.ingestion convert
uv run --no-sync --env-file .env python -m financial_ai_copilot.ingestion ingest
uv run --no-sync --env-file .env python -m financial_ai_copilot.ingestion verify
```

**Recuperación V2.2:** `compose.yaml` usa la etiqueta flotante `postgres:17`, que no incluye pgvector; la [guía de ingesta explica cómo levantar una base que sí lo tenga](docs/v2_ingestion/README.md#postgresql-y-pgvector). Sin pgvector ni autorización de pago funciona la búsqueda léxica. Las estrategias con Cohere exigen `COHERE_API_KEY` y dos autorizaciones explícitas, hacen llamadas de pago y **solo están autorizadas para datos sintéticos**. Los comandos están en la [guía de recuperación](docs/v2_retrieval/README.md).

</details>

<details>
<summary><strong>Pruebas: ejecución local, CI y resultados históricos</strong></summary>

**Local**

Las pruebas de integración con PostgreSQL exigen `TEST_DATABASE_URL` hacia una **base aislada y desechable** (nunca el `.env` de trabajo); `tests/pg_isolation.py` rechaza cualquier otro destino. Sin esa variable se omiten los 11 módulos `tests/integration/test_postgres_*.py`. Las pruebas de `tests/unit/test_postgres_adapters.py` usan dobles de conexión y se ejecutan siempre.

El script siguiente levanta **un único contenedor desechable**, con los datos en memoria (`tmpfs`), sin volumen ni montaje, en un puerto local que asigna Docker (nunca el de trabajo, 55432) y con una contraseña aleatoria que no se imprime; genera `TEST_DATABASE_URL` solo para las pruebas y elimina exclusivamente ese contenedor, también ante errores o señales. No se conecta a tu base de trabajo ni ejecuta `prune`, `down` ni borrados de volúmenes.

```bash
bash tests/tools/run_isolated_pg_tests.sh
```

Se ajusta con variables antepuestas al comando:

| Variable | Valor por defecto | Cuándo cambiarla |
|---|---|---|
| `DOCKER_BIN` | `docker.exe` (Docker Desktop desde WSL) | `docker` con Docker nativo |
| `G135_IMAGE` | `postgres:17` | `pgvector/pgvector:1.0.0-pg17` para incluir las pruebas que necesitan pgvector |
| `RUNS` | `2` | Número de ejecuciones de la suite |

La imagen debe estar descargada, porque el script no la descarga. Con la imagen por defecto, las pruebas que necesitan pgvector se omiten: no es la suite completa de V2.

**CI**

El [flujo de CI](.github/workflows/ci.yml) se define para los push a `main`, las pull requests y la ejecución manual, y tiene dos trabajos:

- Ruff, pruebas sin PostgreSQL y validación del benchmark congelado.
- Integración con PostgreSQL 17.12 y pgvector 1.0.0, con la imagen **fijada por digest**.

No usa claves de Cohere: los proveedores son simulados.

**Resultados históricos**

Corresponden a revisiones anteriores. **No son resultados de la versión actual**, y este repositorio no registra una ejecución de la suite completa para ella. Entorno: Linux (Ubuntu 24.04 sobre WSL2), Python 3.12 y uv, con datos sintéticos.

| Revisión | Condiciones | Resultado |
|---|---|---|
| V1, `30bcb5e52ca34528aa81d79e993f79891b77fbd5` (G14.16) | PostgreSQL 17.12 (`postgres:17`), dos ejecuciones | 795 aprobadas en cada una: 658 sin PostgreSQL más 137 de integración ([informe G14, §10](docs/experiments/G14-llm-evaluation.md#10-g1416-regresión-completa-con-postgresql-aislado)) |
| V1, tras G14.11-R4 | Sin PostgreSQL | 658 aprobadas y 4 módulos de integración omitidos; Ruff sin avisos |
| Ingesta V2.1, cifras incorporadas al README en `335c340`, sin commit evaluado anotado | PostgreSQL 17.12 y pgvector 1.0.0 | 993 aprobadas, sin omisiones |
| Ídem | `postgres:17`, sin pgvector | 992 aprobadas y 1 omitida |
| Ídem | Sin PostgreSQL | 766 aprobadas y 6 módulos omitidos |
| Ídem, sin los modelos de Docling en caché | Con pgvector / sin PostgreSQL | 967 aprobadas y 17 omisiones / 748 aprobadas y 15 omisiones |
| V1, `2501705775662678c12a6b6417fd52794956403e` | Con PostgreSQL / sin base de datos | 709 / 572 pruebas. También se comprobaron las dos demostraciones sin base y `uv sync --frozen` en un entorno limpio; no se han repetido después |

Las pruebas con PostgreSQL de V1 cubren la persistencia de expedientes, la búsqueda de texto completo y por identificador, la ingesta idempotente, las restricciones SQL y el rollback, la operación temporal y el grafo sobre la base. En esas ejecuciones **no se verificaron** concurrencia, `statement_timeout`, rendimiento ni otras versiones de PostgreSQL, y no son una validación en producción.

</details>

## Documentación especializada

| Documento | Contenido |
|---|---|
| [Grounding y abstención](docs/GROUNDING_AND_ABSTENTION_POLICY.md) | Cuándo una fuente puede sustentar una respuesta |
| [Modelo de confianza del `claim_scope`](docs/CLAIM_SCOPE_TRUST_MODEL.md) | Quién decide qué tipo de afirmación se permite |
| [Corpus sintético](docs/regulatory_synthetic/README.md) | Escenarios y etiquetas del corpus normativo |
| [Ingesta V2.1](docs/v2_ingestion/README.md) | Pipeline, estados e integridad. Escrita antes de V2.2: donde dice que no hay recuperador, ver la guía V2.2 |
| [Recuperación V2.2](docs/v2_retrieval/README.md) | Arquitectura, vigencia, costes y proveedor |
| [Evaluación V2.2](docs/experiments/V2.2-COHERE-RETRIEVAL-EVALUATION.md) | Método, resultados y límites |
| [Benchmark V2](evals/v2/README.md) | Corpus y casos congelados. Describe el proyecto al momento de congelarse |
| [Informe G14](docs/experiments/G14-llm-evaluation.md) y [ADR-001](docs/adr/ADR-001-no-integrar-qwen-como-planificador-del-mvp.md) | Experimentos con Qwen y decisión |

<details>
<summary><strong>Mapa del código</strong></summary>

| Componente | Ubicación en `src/financial_ai_copilot/` |
|---|---|
| Dominio determinista | `domain/models.py`, `domain/typification.py`, `domain/metrics.py` |
| Herramientas y autorización | `tools.py`, `repository.py` |
| Persistencia de expedientes | `postgres_repository.py`, `schema.sql`, `db_setup.py`, `seed_demo.py` |
| Orquestación | `agent.py`, `operations.py` |
| Evidencia | `regulatory_registry.py`, `ingest_regulatory.py`, `regulatory_retrieval.py`, `evidence.py`, `grounding_policy.py` |
| Operación temporal | `effective_date.py` |
| Demostraciones | `demo.py`, `agent_demo.py`, `postgres_agent_demo.py`, `regulatory_demo.py` |
| Ingesta V2.1 | `ingestion/` |
| Recuperación V2.2 | `retrieval/` |

El resto del repositorio: `tests/`, `evals/v2/` (benchmark), `docs/`, `.github/workflows/` (CI), `compose.yaml` (PostgreSQL local) y `.env.example` (plantilla sin contraseña).

</details>

## Limitaciones

Además del alcance indicado al principio:

- **Funciones ausentes:** memoria conversacional, OCR, pool de conexiones y ruta mixta (una consulta con expediente y pregunta normativa sigue la ruta de expedientes). Las tablas de V1 no tienen migraciones; la ingesta V2.1 tiene las suyas.
- **Falsas abstenciones:** la búsqueda normativa de V1 exige que aparezcan **todos** los términos de la consulta (semántica AND). No se ha relajado para evitarlo, y este paquete no incluye evaluaciones históricas de esa búsqueda ni afirma que puedan reejecutarse.
- **Evidencia:** toda es un resumen del registro (`registry_summary`), sin valor normativo; no hay texto literal verificado y nunca se presenta como cita literal.
- **Alcance de la ruta normativa:** sus resultados demuestran los **controles** (elegibilidad, aptitud, citas, abstención), no el contenido de una regulación, y no son una validación regulatoria.
- **Política interna:** `internal_policy_checks()` devuelve siempre `NOT_EVALUATED`. Los umbrales no están definidos y necesitan validación humana. Que los parámetros de tipificación coincidan numéricamente con valores públicos no los convierte en una afirmación regulatoria; cualquier uso real exige revisión jurídica.
- **Fecha de referencia:** `2026-12-18` es una fecha fija del servidor, no «la fecha de hoy».
- **Trazas:** el código propio del asistente no escribe trazas persistentes; sus pasos de ejecución quedan en memoria. Esto no cubre a LangSmith: si su trazado se activa por una vía que el control no bloquea, la librería puede enviar el estado del grafo a un servicio externo que lo conserve (ver [Trazado con LangSmith, control parcial](#v1-asistente-principal)). La V2.2 persiste en PostgreSQL local sus ejecuciones y determinados datos de consumo, aunque no todas las operaciones están cubiertas por el registro de cargos ni por su reconciliación.

## Autoría

Proyecto de portafolio de **Martin Atagua** ([GitHub](https://github.com/martinatagua)).

Se publica bajo licencia MIT (ver [`LICENSE`](LICENSE)), con copyright de Martin Atagua. Las dependencias conservan sus propias licencias: su inventario, incluidas las que quedan `NOT_VERIFIED`, está en [`docs/DEPENDENCY_LICENSE_INVENTORY.md`](docs/DEPENDENCY_LICENSE_INVENTORY.md). El inventario no es asesoría legal ni garantiza la compatibilidad de una redistribución concreta.

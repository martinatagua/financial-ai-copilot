# Financial AI Copilot

Asistente de demostración para analistas de **créditos a pequeñas empresas (capital de trabajo)** de una entidad **ficticia**, *Financiera Andina Demo*. Es un proyecto de portafolio con **datos y un corpus normativo totalmente sintéticos**: no está en producción, no usa datos de personas ni empresas reales, no contiene normas reales y **no aprueba ni rechaza créditos ni ejecuta operaciones**.

> Qué es y qué no es. El asistente principal es un sistema determinista con un grafo de orquestación (LangGraph) y un **modelo simulado**, no un LLM. No hay LLM generativo, API desplegada ni autenticación, y el asistente no guarda trazas persistentes (ver [§12](#12-limitaciones-conocidas)). La recuperación híbrida V2.2 es un subsistema aparte, con su propia línea de comandos: usa Cohere para embeddings y reordenación, se [evaluó con llamadas reales sobre datos sintéticos](docs/experiments/V2.2-COHERE-RETRIEVAL-EVALUATION.md) y no genera respuestas. Nada de lo que devuelve es una afirmación sobre una norma real, su vigencia ni su aplicabilidad, ni asesoría legal.

## Índice

1. [Descripción](#1-descripción)
2. [Objetivos del MVP](#2-objetivos-del-mvp)
3. [Arquitectura y componentes](#3-arquitectura-y-componentes)
4. [Flujo funcional](#4-flujo-funcional)
5. [Herramientas determinísticas y cálculos financieros](#5-herramientas-determinísticas-y-cálculos-financieros)
6. [Corpus normativo sintético, evidencia y abstención](#6-corpus-normativo-sintético-evidencia-y-abstención)
7. [Operación temporal sintética](#7-operación-temporal-sintética)
8. [Seguridad y aislamiento del contexto del analista](#8-seguridad-y-aislamiento-del-contexto-del-analista)
9. [Tecnologías](#9-tecnologías)
10. [Estructura del repositorio](#10-estructura-del-repositorio)
11. [Ejecución](#11-ejecución)
12. [Limitaciones conocidas](#12-limitaciones-conocidas)

## 1. Descripción

**Financial AI Copilot** ayuda a un analista a revisar expedientes de crédito a pequeñas empresas: calcula indicadores de capacidad de pago de forma determinista, tipifica el crédito con criterios de demostración y recupera evidencia de un **corpus sintético** con citas validadas por el servidor. Cuando no hay evidencia suficiente, **se abstiene** en lugar de responder.

El problema que explora: cómo un asistente puede ayudar **sin inventar cifras ni normas**. Los números salen de código determinista y las afirmaciones apoyadas en documentos solo se respaldan en disposiciones de un registro que pasan controles de elegibilidad, vigencia, aptitud de uso y validación de citas.

## 2. Objetivos del MVP

- Cálculos financieros reproducibles, con aritmética decimal y tratamiento explícito de lo desconocido.
- Autorización por expediente: cada analista ve solo lo que tiene asignado.
- Evidencia con elegibilidad y vigencia comprobadas por el servidor, citas validadas y abstención explícita.
- Un grafo diseñado para que, en el futuro, el modelo simulado pueda sustituirse por un LLM real sin cambiar los controles. Es un **objetivo de diseño, no una capacidad probada**.
- Pruebas que documenten el comportamiento, incluidos los casos de rechazo y abstención.

## 3. Arquitectura y componentes

```
Solicitud ──► StateGraph (LangGraph) ──► respuesta estructurada
                │
                ├─ Ruta de expedientes ─► 2 herramientas ─► repositorio (memoria o PostgreSQL)
                │                          └─► dominio: modelos, tipificación, indicadores
                └─ Ruta normativa ──────► recuperación ─► puerta de grounding ─► citas validadas
                                           └─► corpus sintético + aptitud de uso sintética
```

| Componente | Módulos |
|---|---|
| Dominio determinista | `domain/models.py`, `domain/typification.py`, `domain/metrics.py` |
| Herramientas y autorización | `tools.py`, `repository.py` |
| Persistencia de expedientes | `postgres_repository.py`, `schema.sql`, `db_setup.py`, `seed_demo.py` |
| Orquestación | `agent.py`, `operations.py` |
| Evidencia | `regulatory_registry.py`, `ingest_regulatory.py`, `regulatory_retrieval.py`, `evidence.py`, `grounding_policy.py` |
| Operación temporal | `effective_date.py` |
| Demostraciones | `demo.py`, `agent_demo.py`, `postgres_agent_demo.py`, `regulatory_demo.py` |

El diagrama y la tabla describen el asistente principal. La [recuperación híbrida V2.2](docs/v2_retrieval/README.md) (`retrieval/`) queda fuera de este grafo: busca con texto completo de PostgreSQL, vectores de Cohere Embed 5 en pgvector, Reciprocal Rank Fusion y Cohere Rerank 5 sobre los documentos sintéticos ingeridos. No está integrada en el asistente como RAG generativo.

Las políticas y el modelo de confianza están en [`docs/GROUNDING_AND_ABSTENTION_POLICY.md`](docs/GROUNDING_AND_ABSTENTION_POLICY.md) y [`docs/CLAIM_SCOPE_TRUST_MODEL.md`](docs/CLAIM_SCOPE_TRUST_MODEL.md).

Se evaluó de forma experimental un LLM local (Qwen 3.5 9B) como posible planificador y se decidió no incorporarlo al MVP: ver el [informe experimental G14](docs/experiments/G14-llm-evaluation.md) y la decisión [ADR-001](docs/adr/ADR-001-no-integrar-qwen-como-planificador-del-mvp.md).

## 4. Flujo funcional

El grafo elige la ruta al empezar:

- **Ruta de expedientes:** `plan → validate_plan → execute_tool → synthesize`, con un máximo de 2 llamadas a herramientas. Una consulta con un identificador `SYN-APP-…` sigue siempre esta ruta.
- **Ruta normativa:** `retrieve_evidence → validate_evidence → synthesize_regulatory`, sin herramientas.

El planificador y el clasificador de intención son **reglas fijas y deterministas** (un modelo simulado), no un LLM, y no comprenden lenguaje natural general. No existe una ruta mixta: una consulta con expediente y pregunta normativa sigue la ruta de expedientes.

## 5. Herramientas determinísticas y cálculos financieros

La ruta de expedientes dispone de **exactamente dos herramientas**:

- `get_application_record`: devuelve el expediente asignado al analista.
- `calculate_small_business_capacity_metrics`: calcula indicadores y la tipificación.

Reglas del núcleo:

- Todo cálculo monetario usa `Decimal`, nunca `float`; montos a 2 decimales y ratios a 4, con `ROUND_HALF_EVEN`.
- `None` significa desconocido o ausente y nunca se lee como cero. Una TEA de 0 (válida) es distinta de una TEA ausente (inválida).
- Indicadores del proyecto: `MONTHLY_AVAILABLE_CASH_FLOW`, `INTERNAL_TOTAL_DEBT_SERVICE_COVERAGE`, `PROPOSED_INSTALLMENT_COVERAGE_EXCL_OTHER_DEBT` y `TOTAL_DEBT_TO_ANNUALIZED_NET_BUSINESS_INCOME_PROXY`. Son indicadores internos de demostración: **no se atribuyen a ningún regulador**.
- La tipificación (crédito a pequeñas empresas) es independiente de los indicadores y de la política interna. Sus criterios son **parámetros de demostración**, documentados por las disposiciones sintéticas `PRV-SYN-TYP-01` y `PRV-SYN-TYP-02`: ventas anuales de hasta S/ 5 000 000 y deuda (o crédito nuevo) superior a S/ 20 000. Son parámetros de demostración de una entidad ficticia (`FICTIONAL — Financiera Andina Demo`); no representan criterios aprobados de ninguna entidad financiera real ni umbrales oficiales del regulador, y no constituyen una afirmación regulatoria. Una única referencia bibliográfica externa figura, solo como metadatos, en [`docs/REAL_REFERENCES_METADATA.md`](docs/REAL_REFERENCES_METADATA.md).
- Los controles de política interna (`internal_policy_checks`) **permanecen en `NOT_EVALUATED`**: los umbrales no están definidos y requieren una decisión humana.

Glosario mínimo de los datos del expediente sintético:

- **RCC:** serie de seis saldos mensuales de deuda con otras entidades, dato sintético del expediente.
- **Ente jurídico:** deudor que es una persona jurídica.

## 6. Corpus normativo sintético, evidencia y abstención

- **Corpus:** 5 fuentes y 23 disposiciones **inventadas para esta demostración** (`docs/regulatory_synthetic/`, identificadores `SRC-SYN-*` y `PRV-SYN-*`, enlaces `.invalid`, emisor ficticio), de las cuales 14 son elegibles. Cada fila representa un escenario: elegible, condicionada, derogada, programada, pendiente de verificación, bloqueada, de revisión humana, solo de contexto, no aplicable o temporal. Los estados de verificación (`VERIFIED`, etc.) son **etiquetas de escenario**, no verificaciones reales. Ver [`docs/regulatory_synthetic/README.md`](docs/regulatory_synthetic/README.md).
- **Contenido:** un **resumen del registro** (`registry_summary`), texto original sin valor normativo. Nunca se presenta como cita literal.
- **Recuperación:** búsqueda de texto completo de PostgreSQL (diccionario `spanish`, índice GIN, `plainto_tsquery`). El servidor aplica en SQL el filtro de elegibilidad y vigencia a una **fecha de referencia fija (2026-12-18)** y fija el límite de resultados (5). La consulta del usuario no puede cambiarlos.
- **Recuperar no autoriza a fundamentar.** Una puerta de grounding decide, fuente por fuente, qué puede respaldar la respuesta según una clasificación versionada de aptitud de uso ([`docs/governance/SYNTHETIC_PROVISION_USE_SUITABILITY.csv`](docs/governance/SYNTHETIC_PROVISION_USE_SUITABILITY.csv)), independiente del registro de disposiciones. El contexto y los límites de aplicación se muestran aparte y rotulados **solo con al menos un fundamento válido**; sin fundamento, solo hay conteos por categoría. Lo pendiente de revisión, bloqueado o sin clasificar nunca fundamenta.
- **Citas:** solo se aceptan identificadores confirmados por el servidor contra lo recuperado en la consulta actual. Una sola cita inválida hace que toda la respuesta se abstenga.
- **Abstención:** sin fundamento válido, la respuesta es `INSUFFICIENT_EVIDENCE`, sin conclusión favorable ni desfavorable.
- **Otros regímenes:** no se extrapolan (por ejemplo, la disposición sintética de «cooperativas ficticias» es `NOT_APPLICABLE` y solo explica su límite).
- **El paquete no carga registros normativos reales**: el código solo lee los tres archivos sintéticos, rechaza identificadores que no sean `SRC-SYN-`/`PRV-SYN-` y una prueba lo comprueba.
- **Identificadores:** el esquema PostgreSQL (`schema.sql`) admite identificadores genéricos; es la aplicación la que restringe el corpus público a identificadores sintéticos. Una fila no clasificada no puede fundamentar respuestas, y una disposición ausente de la clasificación de aptitud de uso es `UNCLASSIFIED`.

## 7. Operación temporal sintética

`REGULATORY_EFFECTIVE_DATE` es una operación cerrada que el **servidor** fija en código. Devuelve la **fecha de entrada en vigor** de una disposición sintética (`PRV-SYN-TMP-01`, 2026-07-01) por búsqueda exacta de identificador, con un aviso de límites obligatorio. No se deduce de palabras de la consulta ni del texto recuperado.

- Distingue la fecha de **entrada en vigor** de la de **publicación** (en el escenario, 2026-05-15) y solo devuelve la primera.
- Si la disposición aún no está en vigor, o su intervalo de aplicación ya concluyó, se abstiene.
- No afirma vigencia actual ni aplicabilidad a ninguna entidad, y no incluye el resumen de la disposición.

## 8. Seguridad y aislamiento del contexto del analista

- El `analyst_id` lo construye el código del servidor y viaja solo en el contexto de ejecución del grafo. **Nunca** está en el estado, en la solicitud ni en los argumentos de las herramientas, y el modelo no lo recibe ni lo decide.
- Un expediente inexistente y uno asignado a otro analista devuelven el mismo `NOT_FOUND_OR_DENIED`, sin datos.
- Un fallo de infraestructura lanza una excepción (`RepositoryUnavailableError`, `RetrievalUnavailableError`). Nunca se convierte en «no encontrado» ni en «sin evidencia», y no hay fallback silencioso al repositorio en memoria.
- Los documentos recuperados son datos no confiables: sus instrucciones nunca se obedecen.
- Las herramientas validan sus argumentos y rechazan claves adicionales.
- LangSmith forma parte de la pila de dependencias de LangGraph. En esta demostración el trazado está desactivado (el grafo se niega a construirse si `LANGSMITH_TRACING` o `LANGCHAIN_TRACING_V2` están activadas). No se ha comprobado nada más allá de ese comportamiento.
- `.env` está excluido de Git y nunca se versiona. **Hoy no hay autenticación real**: el analista de la demostración lo fija el código.

## 9. Tecnologías

Python 3.12 · [uv](https://docs.astral.sh/uv/) · Pydantic · LangGraph · Docling (ingesta V2.1) · Cohere Embed 5 y Rerank 5, y pgvector (solo recuperación V2.2) · PostgreSQL 17 con `psycopg` (SQL parametrizado, sin ORM) · Docker Compose (solo para la base) · pytest · Ruff.

## 10. Estructura del repositorio

```
src/financial_ai_copilot/   código del asistente (dominio, herramientas, grafo, evidencia)
tests/
  unit/                     pruebas unitarias, incluidas test_postgres_adapters.py (dobles de conexión)
  integration/              pruebas de grafo y 11 módulos de integración con PostgreSQL
  pg_isolation.py           guarda: solo acepta una base aislada de pruebas
  pg_regulatory_support.py  utilidades de las pruebas regulatorias con PostgreSQL
  tools/run_isolated_pg_tests.sh   ejecuta la suite contra un contenedor PostgreSQL desechable
docs/
  v2_ingestion/             ingesta documental V2.1: guía y catálogo de fuentes
  v2_retrieval/             recuperación híbrida V2.2: guía y configuración
  regulatory_synthetic/     corpus normativo sintético (registros de fuentes y disposiciones)
  governance/               aptitud de uso sintética de las disposiciones
  adr/                      decisiones de arquitectura (ADR)
  experiments/              informes de evaluaciones experimentales
  REAL_REFERENCES_METADATA.md   referencia bibliográfica externa (solo metadatos, no es corpus)
  DEPENDENCY_LICENSE_INVENTORY.md   licencias declaradas de las dependencias fijadas en uv.lock
LICENSE                     licencia MIT del proyecto
compose.yaml                servicio PostgreSQL local
.env.example                plantilla de configuración (sin contraseña)
```

## 11. Ejecución

Requisitos: Python 3.12 y [uv](https://docs.astral.sh/uv/). Para la parte con PostgreSQL, además, Docker.

```bash
uv sync                    # crea el entorno con las dependencias fijadas en uv.lock
```

**Instalación editable obligatoria.** El código lee los CSV del corpus sintético y la clasificación de aptitud de uso desde `docs/`, con rutas relativas a la raíz del repositorio. `uv sync` instala el proyecto en modo editable, que es lo que el proyecto exige. Una instalación no editable (por ejemplo, un wheel instalado en otro lugar) no incluye esos archivos y falla de forma explícita al cargarlos; no está soportada.

**Sin LLM, API ni base de datos** (datos sintéticos en memoria):

```bash
uv run --no-sync python -m financial_ai_copilot.demo         # las dos herramientas
uv run --no-sync python -m financial_ai_copilot.agent_demo   # el grafo con el modelo simulado
uv run --no-sync pytest -q                                   # pruebas; los 11 módulos PostgreSQL de integración se omiten
uv run --no-sync ruff check .                                # lint
uv run --no-sync ruff format --check .                       # formato, sin modificar archivos
```

**Con PostgreSQL** (opcional):

```bash
cp .env.example .env       # y define tu propia POSTGRES_PASSWORD en .env
docker compose up -d db
uv run --no-sync --env-file .env python -m financial_ai_copilot.db_setup
uv run --no-sync --env-file .env python -m financial_ai_copilot.seed_demo
uv run --no-sync --env-file .env python -m financial_ai_copilot.postgres_agent_demo
uv run --no-sync --env-file .env python -m financial_ai_copilot.ingest_regulatory
uv run --no-sync --env-file .env python -m financial_ai_copilot.regulatory_demo
```

`.env.example` es una **plantilla**: `POSTGRES_PASSWORD` está vacío a propósito. **No compartas ni versiones `.env`**. La imagen de PostgreSQL solo usa `POSTGRES_PASSWORD` al **inicializar** un volumen vacío. `db_setup`, `seed_demo` e `ingest_regulatory` son idempotentes y **escriben en la base**: ejecútalos solo contra tu base de demostración local.

Las pruebas de integración con PostgreSQL exigen `TEST_DATABASE_URL` hacia una **base aislada y desechable** (nunca el `.env` de trabajo); una guarda (`tests/pg_isolation.py`) rechaza cualquier otro destino. Sin esa variable, los **once módulos de integración con PostgreSQL se omiten** (`test_postgres_integration.py`, `test_postgres_regulatory_retrieval.py`, `test_postgres_regulatory_ingest.py`, `test_postgres_effective_date.py`, `test_postgres_v2_ingestion.py`, `test_postgres_v2_ingestion_states.py`, `test_postgres_v2_retrieval.py`, `test_postgres_v2_boundary.py`, `test_postgres_v2_embed_billing.py`, `test_postgres_v2_ledger.py` y `test_postgres_v2_vector_integrity.py`). Las pruebas de `tests/unit/test_postgres_adapters.py` usan dobles de conexión y se ejecutan siempre.

**Ingesta documental V2.1** (Docling y PostgreSQL): procesa los ocho documentos sintéticos del [benchmark V2](evals/v2/README.md) conservando la procedencia de cada elemento. Si detecta contenido que no pudo leer, el documento queda `NEEDS_REVIEW` o `BLOCKED`. `INGESTED` significa sin pérdidas conocidas, no contenido verificado ni integridad garantizada. No hay OCR. Ver la [guía de ingesta](docs/v2_ingestion/README.md), que incluye cómo disponer de pgvector.

```bash
uv run --no-sync python -m financial_ai_copilot.ingestion validate
uv run --no-sync python -m financial_ai_copilot.ingestion convert
uv run --no-sync --env-file .env python -m financial_ai_copilot.ingestion ingest
uv run --no-sync --env-file .env python -m financial_ai_copilot.ingestion verify
```

**Recuperación híbrida V2.2** (FTS, Cohere Embed 5 con pgvector, RRF y rerank) sobre lo ingerido. Sin autorización de pago ni `COHERE_API_KEY` funciona la búsqueda léxica, y las pruebas automáticas usan proveedores simulados. Las estrategias con Cohere exigen la clave y las dos autorizaciones. Ver la [guía de recuperación](docs/v2_retrieval/README.md).

**Suite completa contra PostgreSQL aislado** (requiere Docker y la imagen `postgres:17` ya disponible en local, porque el script no la descarga):

```bash
bash tests/tools/run_isolated_pg_tests.sh
```

El script levanta **un único contenedor `postgres:17` desechable**, con los datos solo en memoria (`tmpfs`), sin volumen ni montaje, en un puerto local que asigna Docker (nunca el de trabajo, 55432) y con una contraseña aleatoria que no se imprime. Genera `TEST_DATABASE_URL` solo para el proceso de pruebas, ejecuta la suite y elimina exclusivamente ese contenedor, también ante errores o señales. No se conecta a la base de trabajo de quien lo ejecuta ni ejecuta `prune`, `down` ni borrados de volúmenes. No es un servicio persistente: existe solo mientras corren las pruebas. Por defecto usa `docker.exe` (Docker Desktop de Windows desde WSL); con Docker nativo, ejecútalo así:

```bash
DOCKER_BIN=docker bash tests/tools/run_isolated_pg_tests.sh
```

> **Estado de verificación.** Entorno: Linux (Ubuntu 24.04 sobre WSL2), Python 3.12 y uv. Datos exclusivamente sintéticos.
>
> - **Suite sin PostgreSQL:** 658 pruebas aprobadas, con los 4 módulos de integración PostgreSQL omitidos. Ruff no da avisos.
> - **Suite completa con PostgreSQL 17.12:** 795 pruebas aprobadas, sin fallos ni omisiones. Son las 658 anteriores más 137 de integración.
> - **G14.16:** dos ejecuciones completas y satisfactorias de esas mismas 795 pruebas sobre el código de `30bcb5e52ca34528aa81d79e993f79891b77fbd5`, con `tests/tools/run_isolated_pg_tests.sh`: un contenedor desechable, datos en `tmpfs` y sin volúmenes. Ver el [informe G14, §10](docs/experiments/G14-llm-evaluation.md#10-g1416-regresión-completa-con-postgresql-aislado).
>
> **Con la ingesta V2.1:** 993 pruebas aprobadas en una sola ejecución con PostgreSQL 17.12 y pgvector 1.0.0, sin omisiones. Con `postgres:17`, sin pgvector, 992 aprobadas y 1 omitida. Sin PostgreSQL, 766 aprobadas y 6 módulos omitidos. Sin los modelos de Docling en caché (como en CI), las conversiones de PDF se omiten: 967 aprobadas y 17 omisiones con pgvector, 748 y 15 sin PostgreSQL. El trabajo de PostgreSQL de CI usa la imagen de pgvector fijada por digest. Las cifras anteriores corresponden a V1.
>
> Las pruebas con PostgreSQL cubren la persistencia de expedientes, la recuperación de texto completo (diccionario `spanish`), la búsqueda por identificador, la ingesta idempotente, las restricciones SQL y el rollback, la operación temporal y el grafo sobre la base de datos.
>
> **No es una validación en producción. En esas ejecuciones no se verificaron, para el asistente principal:** concurrencia, `statement_timeout`, rendimiento ni otras versiones de PostgreSQL. Tampoco se validó contra ningún corpus normativo real, que no forma parte del proyecto.
>
> Las 709 pruebas con PostgreSQL (572 sin base de datos) corresponden a una revisión anterior, `2501705775662678c12a6b6417fd52794956403e`. En ella se comprobaron además las dos demostraciones sin base de datos y la instalación con `uv sync --frozen` en un entorno limpio; esas dos comprobaciones no se han repetido sobre el código actual.

### Evaluación V2.2 con Cohere

Cuatro estrategias sobre el [benchmark V2 congelado](evals/v2/README.md) (8 documentos sintéticos, 50 unidades). Conjunto TEST: 45 casos con evidencia relevante y 66 secciones relevantes; la latencia se mide sobre las 50 búsquedas.

| Estrategia | Recall@5 macro | Secciones halladas @5 | nDCG@5 | p95 (ms) |
|---|---:|---:|---:|---:|
| A, léxica | 0.8778 | 56/66 | 0.7744 | 33.616 |
| B, vectorial | 0.9500 | 61/66 | 0.8837 | 399.112 |
| C, híbrida | 0.9278 | 58/66 | 0.8795 | 422.552 |
| D, rerank | 0.9574 | 60/66 | 0.9182 | 1230.783 |

D tiene el Recall@5 macro y el nDCG@5 más altos en TEST, con la latencia mayor; B halla una sección más que D y responde antes. El Recall@5 macro promedia el recall de cada caso y las secciones halladas son un recuento total, así que pueden ordenar distinto. En DEV el orden por Recall@5 macro es otro. No hay un ganador general ni se hizo ninguna prueba estadística, y el resultado no se extrapola a documentos, políticas ni clientes reales. Método, resultados DEV y TEST, consumo y límites: [informe de evaluación](docs/experiments/V2.2-COHERE-RETRIEVAL-EVALUATION.md).

## 12. Limitaciones conocidas

**Lo que no existe:** LLM generativo, autenticación, API desplegada, trazas persistentes en el asistente principal (La V2.2 persiste sus ejecuciones de recuperación y determinados datos de consumo en PostgreSQL local, aunque no todas las operaciones están cubiertas por el registro de cargos ni por su reconciliación.), memoria conversacional, ruta mixta (expediente + pregunta normativa), OCR, recuperación vectorial o híbrida en el asistente V1 (la [V2.2](docs/v2_retrieval/README.md) es independiente; ver su [evaluación con Cohere](docs/experiments/V2.2-COHERE-RETRIEVAL-EVALUATION.md)), migraciones de las tablas de V1 (la ingesta V2.1 tiene las suyas) y pool de conexiones.

**Corpus sintético:** ninguna disposición, fecha, umbral o estado del corpus es una norma real. Los resultados de la ruta normativa demuestran los **controles** (elegibilidad, aptitud, citas, abstención), no el contenido de ninguna regulación. Una respuesta del asistente no puede leerse como asesoría legal ni como validación regulatoria.

**Recuperación (falsas abstenciones):** la búsqueda exige que **todos** los términos de la consulta aparezcan (semántica AND). Una consulta en lenguaje natural con palabras que no figuran en los resúmenes puede abstenerse aunque existan disposiciones relacionadas. No se ha relajado la búsqueda para evitarlo. Este paquete no incluye evaluaciones históricas de la recuperación normativa de V1, y no se afirma que puedan reejecutarse.

**Evidencia:** toda la evidencia es un resumen del registro; no hay texto literal verificado.

**Política interna:** `internal_policy_checks()` devuelve siempre `NOT_EVALUATED`. Los umbrales de la política interna **no están definidos y necesitan validación humana** antes de usarse. Los valores numéricos de la tipificación son parámetros de demostración: que coincidan numéricamente con valores públicos no los convierte en una afirmación regulatoria, y cualquier uso real exige revisión jurídica.

**Fecha de referencia:** `2026-12-18` es una fecha fija del servidor para la demostración, no «la fecha de hoy».

**Alcance del modelo:** el planificador y el clasificador son reglas fijas; no interpretan lenguaje natural general.

**Licencia y dependencias:** el proyecto se publica bajo licencia MIT (ver [`LICENSE`](LICENSE)), con copyright de Martin Atagua. Las dependencias conservan sus propias licencias: su inventario, con las que quedan `NOT_VERIFIED`, está en [`docs/DEPENDENCY_LICENSE_INVENTORY.md`](docs/DEPENDENCY_LICENSE_INVENTORY.md). El inventario no es asesoría legal ni garantiza la compatibilidad de una redistribución concreta.

**Imagen de PostgreSQL:** `compose.yaml` y el script de pruebas usan por defecto la etiqueta flotante `postgres:17`, sin pgvector; la versión verificada fue 17.12.

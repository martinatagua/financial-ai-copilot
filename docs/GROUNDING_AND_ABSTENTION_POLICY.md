# Política técnica de grounding y abstención (C-07 / C-08)

Este documento explica **cómo se implementa** en el código la política de grounding y abstención de
la demostración. Todo el corpus normativo es **sintético** (`docs/regulatory_synthetic/`,
identificadores `SRC-SYN-*` y `PRV-SYN-*`) y la clasificación de aptitud de uso es **independiente**
y también sintética (`docs/governance/SYNTHETIC_PROVISION_USE_SUITABILITY.csv`). Ningún ejemplo de
este documento es una afirmación sobre una norma real, su vigencia o su aplicabilidad.

Código: `src/financial_ai_copilot/grounding_policy.py` (compuerta y lectura del registro) y
`src/financial_ai_copilot/evidence.py` (`assess_evidence`, el control efectivo que invoca el nodo
`validate_evidence`). Versión de la política del registro sintético: `SYNTHETIC_DEMO_V1`
(columna `policy_version`).

## 1. Principios

- **C-07 — `ABSTAIN_WITHOUT_ELIGIBLE_FOUNDATION`:** cuando no existen disposiciones elegibles que
  puedan fundamentar una respuesta, la conducta es abstenerse. Una coincidencia `CONTEXT_ONLY` o
  `NOT_APPLICABLE` no se convierte automáticamente en fundamento, y la abstención **no añade menciones
  contextuales**.
- **C-08 — política de uso por aptitud:** solo `FOUNDATION_CANDIDATE` puede fundamentar (sujeto a
  vigencia, aplicabilidad y validación de citas). `CONTEXT_ONLY` solo aporta contexto claramente
  identificado, nunca una conclusión. `NOT_APPLICABLE` solo explica límites de aplicación.
  `HUMAN_REVIEW_REQUIRED` no se usa como fundamento. `BLOCKED` se excluye.
- **Principio de implementación:** recuperar un documento no autoriza a usarlo. Las condiciones
  documentales prevalecen sobre la puntuación de recuperación, que la compuerta nunca lee.

## 2. Clasificación y uso permitido

| Aptitud | ¿Puede fundamentar? | Qué hace el código |
|---|---|---|
| `FOUNDATION_CANDIDATE` | Sí, condicionado | Es *candidata* si pasa todas las comprobaciones (§3). Es *autorizada* solo con una cita válida. Si su fila restringe el alcance (`grounding_scope`, §2.2), solo para el alcance declarado por el servidor: no equivale a una autorización universal. |
| `CONTEXT_ONLY` | No | Se registra en `context_only_sources`. Solo con un fundamento válido aparece, aparte, en `context_sources` (`grounding=false`); sin fundamento, nunca. |
| `NOT_APPLICABLE` | No | Se registra en `not_applicable_sources`. Solo con un fundamento válido aparece, aparte, en `applicability_limits` (`grounding=false`) para explicar el límite; sin fundamento, nunca. |
| `HUMAN_REVIEW_REQUIRED` | No | Se registra en `review_required_sources`. No se muestra. |
| `BLOCKED` | No | Se registra en `excluded_sources`. |
| *Sin clasificación* (`UNCLASSIFIED`) | No | Valor interno de fallo seguro: una provisión que no está en el registro de aptitud nunca fundamenta. |

La aptitud efectiva es la **más restrictiva** entre el registro de aptitud (§2.1) y la aplicabilidad
(`mvp_applicability`) almacenada con el chunk: esta última solo puede restringir, nunca conceder.
Una aplicabilidad desconocida deja la provisión sin clasificar.

### 2.1 Registro de aptitud de uso (sintético)

- **Ubicación:** `docs/governance/SYNTHETIC_PROVISION_USE_SUITABILITY.csv`, con una fila vigente
  por cada provisión elegible del corpus sintético (14). Se declara en
  `grounding_policy.GROUNDING_REGISTER_PATH`; `load_grounding_registry(path)` y
  `default_classification(path)` aceptan una ruta explícita y no hay ninguna otra ruta por defecto.
- **Columnas:** `provision_id`, `use_suitability`, `grounding_scope`, `reservation_status`,
  `reserve_type`, `reference_type`, `decision_reference`, `policy_version`, `effective_from`,
  `effective_to`.
- **Por qué un archivo aparte:** separa la **verdad del registro** (identidad, vigencia,
  aplicabilidad) de la **política de uso** (qué se puede hacer con una disposición). No duplica
  atributos del registro de disposiciones y no crea ninguna capa de base de datos nueva.
- **Trazabilidad:** `reference_type=SYNTHETIC_SCENARIO` y `decision_reference=synthetic:SCN-…`
  identifican el escenario de demostración que fija cada valor. No son decisiones humanas reales ni
  tienen valor normativo.
- **Historial:** una fila con `effective_to` está **cerrada**: se conserva y **nunca se aplica**
  (si una provisión solo tiene filas cerradas queda sin clasificar). `effective_to` es el último día
  de vigencia de la versión, inclusivo. Dos versiones que se solapan son un error de carga. Las
  fechas del registro de uso no son fechas normativas.
- **Carga estricta y determinista:** valida columnas exactas, valores permitidos (incluido
  `grounding_scope`, que nunca puede estar vacío), referencias `synthetic:SCN-…`, fechas ISO,
  duplicados y solapes. Un identificador que no sea `PRV-SYN-…`, un valor desconocido o un registro
  incompleto lanzan `GroundingRegistryError`.
- **Fallo seguro:** un registro ausente, ilegible o inválido **no abre ningún bypass**: la compuerta
  lanza `GroundingRegistryError`, que ni se oculta como «sin evidencia» ni se cachea. Las
  abstenciones que no necesitan clasificar (p. ej. sin resultados) no dependen del registro.
- **Consistencia con el corpus:** `check_registry_consistency(classification, snapshot)` comprueba
  que toda provisión clasificada existe en el registro de disposiciones y que la aptitud nunca es más
  permisiva que la aplicabilidad almacenada (una disposición `CONTEXT_ONLY` o `NOT_APPLICABLE` en el
  registro no puede figurar como `FOUNDATION_CANDIDATE`). `ingest_regulatory.main()` la ejecuta antes
  de conectar.
- **Independencia de evaluaciones:** el runtime solo lee los tres archivos del corpus sintético y la
  clasificación; una prueba audita los archivos que se abren al cargar (§11).
- **Cambiar el registro es una decisión humana:** no se edita por interpretación automática.

### 2.2 Alcance restringido (`grounding_scope`)

- El esquema distingue la aptitud (`use_suitability`), la restricción de ámbito (`grounding_scope`:
  `UNRESTRICTED` o `TEMPORAL_VALIDITY_ONLY`, siempre explícita; **un campo vacío es inválido, nunca
  «cualquier alcance»**) y la referencia del escenario (`decision_reference`).
- En el corpus sintético solo `PRV-SYN-TMP-01` es `TEMPORAL_VALIDITY_ONLY`, con la referencia
  `synthetic:SCN-TEMPORAL-SCOPE`. El analizador exige esa referencia para el alcance restringido, y el
  alcance restringido para esa referencia; solo se admite en `FOUNDATION_CANDIDATE`.
- Esa disposición solo puede fundamentar una afirmación sobre la **fecha de entrada en vigor** del
  escenario sintético. **No** puede fundamentar conclusiones sustantivas.
- **Aplicabilidad frente a autorización:** `mvp_applicability=APPLICABLE` dice que la disposición
  aplica al caso; no autoriza por sí sola a fundamentar cualquier afirmación. La autorización exige
  además aptitud, reserva, identidad, vigencia, cita válida y, si la fila lo restringe, el alcance.
- **Cómo se aplica.** El alcance (`claim_scope`) no es un parámetro: lo deriva el servidor del
  **registro de operaciones** (`operations.py`). `run_agent(graph, request, *, analyst)` ejecuta
  siempre `REGULATORY_GENERAL` (alcance `GENERAL`); solo
  `run_regulatory_effective_date(graph, *, analyst)` liga `REGULATORY_EFFECTIVE_DATE` (alcance
  `TEMPORAL_VALIDITY`) en el `AgentRunContext`, nunca en el estado, la solicitud ni la salida del
  modelo. **Filtro estricto en ambos sentidos:** `UNRESTRICTED` solo fundamenta en `GENERAL` y
  `TEMPORAL_VALIDITY_ONLY` solo en `TEMPORAL_VALIDITY`; `None` se lee como `GENERAL`.
- **Fallo seguro.** Un alcance desconocido, de otro valor o que no sea cadena hace que la provisión
  no sea candidata (`GROUNDING_SCOPE_NOT_MATCHED`). **No se infiere** de palabras de la consulta, del
  texto recuperado, del puntaje ni de la autorización de otra fuente. No existe un clasificador de
  afirmaciones.
- **Mezcla de fuentes.** La restricción de `PRV-SYN-TMP-01` no desaparece porque otra fuente
  fundamente, y las fuentes sin restricción no fundamentan bajo la operación temporal.
- La operación temporal devuelve una respuesta estructurada y cerrada (`effective_date.py`).
  Detalle: `docs/CLAIM_SCOPE_TRUST_MODEL.md`.

## 3. Comprobaciones de autorización

Una provisión es **candidata** (`assess_grounding_candidate`) solo si se cumplen **todas**:

1. Aptitud efectiva `FOUNDATION_CANDIDATE`.
2. Reserva documental que no sea obstáculo: `NO_RESERVATION`, `ACCEPTED_CONDITIONAL` o
   `RESOLVED_APPROVED_FOR_REGISTRY_CLOSURE`. `PENDING_VERIFICATION` y cualquier estado desconocido o
   abierto la excluyen.
3. Identidad verificable: `source_id`, `provision_id` y nombre de la fuente presentes, y
   `chunk_id = CHK-<provision_id>`.
4. Sin fallos de elegibilidad, vigencia (`IN_FORCE` y fechas que cubren la fecha de referencia
   2026-12-18) ni controles de fuente.
5. Aplicabilidad de ámbito `APPLICABLE`.
6. **Alcance**: si la fila tiene `grounding_scope` restringido, el servidor debe haber declarado el
   `claim_scope` que lo satisface; si no, `GROUNDING_SCOPE_NOT_MATCHED`.

Y es **autorizada** (`authorize_grounding`) solo si además supera la **validación de la cita** (§5).
Ser candidata es necesario, no suficiente. Nada se deduce de la puntuación de recuperación, del
estado de la recuperación ni de que una reserva esté cerrada.

La fecha 2026-12-18 es una **fecha de referencia fija del servidor** para la demostración. No es «la
fecha de hoy» ni una afirmación sobre vigencia actual.

## 4. Regla de abstención

`assess_evidence` falla de forma segura:

- Sin recuperación, consulta inválida o sin términos, sin resultados, o con un resultado que no
  supera las comprobaciones de integridad: abstención con su motivo específico.
- Resultados recuperados pero **ninguno candidato** → `INSUFFICIENT_EVIDENCE` con motivo
  `NO_ELIGIBLE_FOUNDATION` (C-07).
- Mezcla de categorías → **fundamentan** únicamente las fuentes autorizadas. `CONTEXT_ONLY` y
  `NOT_APPLICABLE` se muestran **aparte y rotuladas**; revisión humana, reservas pendientes,
  bloqueadas y sin clasificar no se muestran. La respuesta informa **cuántas** fuentes no
  fundamentaron, por categoría (`non_grounding_source_counts`). Una fuente nunca altera la
  autorización de otra.
- La abstención nunca se convierte en una conclusión favorable ni desfavorable (`ABSTENTION_NOTE`).

## 5. Validación de citas

Se usa `validate_citation` (identidad de la provisión y la fuente, que se haya recuperado en esta
consulta, elegibilidad, vigencia a la fecha de referencia, fragmento presente en el contenido, forma
compatible con el tipo de contenido y controles de la fuente). La compuerta añade:

- El proponedor (hoy simulado; en el futuro, un LLM) **solo recibe las candidatas**.
- Lo que proponga se valida contra todo lo recuperado y después contra la compuerta: una cita válida
  de una fuente no autorizada se rechaza con `GROUNDING_NOT_AUTHORIZED`.
- Una cita inválida no se sustituye por otra: se registra la causa y **toda la respuesta se
  abstiene** con `CITATION_VALIDATION_FAILED`.
- `literal_quote` se rechaza mientras todo el contenido sea `registry_summary`.

## 6. Estados especiales (escenarios sintéticos)

| Caso | Tratamiento |
|---|---|
| `PRV-SYN-E02` (reserva `ACCEPTED_CONDITIONAL`, R1) | Puede fundamentar; su condición se conserva visible en la evidencia (`reservation_status`, `reserve_type`, `grounding_conditions`). |
| `PRV-SYN-E04` (reserva `RESOLVED_APPROVED_FOR_REGISTRY_CLOSURE`, código `R2`) | La reserva está **cerrada**: ya no obstaculiza, pero tampoco autoriza por sí sola. A diferencia de `E02`, no añade ninguna condición visible a la respuesta. Conserva su clase `FOUNDATION_CANDIDATE` y se evalúa con los demás controles. |
| `PRV-SYN-PD1` | `PENDING_VERIFICATION`: no es candidata aunque su aptitud sea `FOUNDATION_CANDIDATE`. |
| `PRV-SYN-HR1` | `HUMAN_REVIEW_REQUIRED`: nunca fundamenta ni se muestra. |
| `PRV-SYN-CX1` | `CONTEXT_ONLY` (también por la aplicabilidad almacenada). |
| `PRV-SYN-NA1` (régimen de cooperativas ficticias) | `NOT_APPLICABLE`: solo explica un límite; no se extrapola a la entidad de la demostración. |
| `PRV-SYN-X01` … `X07`, `TMP-02`, `TMP-03` | Excluidas por el registro (derogada, vigencia pendiente, programada, texto sin verificar, bloqueada, fecha o fuente sin verificar, intervalo concluido): nunca llegan a la compuerta como candidatas. |

Los códigos `R1`…`R6` del campo `reserve_type` de la clasificación son **códigos sintéticos opacos** de reserva, propios de esta demostración: no tienen significado externo ni oficial, y el código no interpreta su valor. Lo que decide el comportamiento es `reservation_status`.

## 7. Flujo de decisión

```
RETRIEVAL            retriever.search()  (filtro de elegibilidad y vigencia a la fecha de referencia)
   │  results = recuperados (NO equivalen a fundamento)
   ▼
INTEGRITY            evidence_failures() sobre cada resultado ── falla ──► abstención (VALIDITY_NOT_VERIFIABLE / SOURCES_CANNOT_SUPPORT)
   ▼
CLASSIFICATION       classify_provision(): más restrictiva entre el registro de aptitud y la aplicabilidad almacenada
   ▼
ELIGIBILITY          assess_grounding_candidate(): aptitud, reserva, identidad, vigencia, ámbito, alcance declarado (claim_scope)
   │      ├── no candidata ──► context_only / not_applicable / review_required / excluded (solo ids, en el servidor)
   │      └── ninguna candidata ───────────────────────────────► abstención NO_ELIGIBLE_FOUNDATION (C-07)
   ▼
CITATION_VALIDATION  proposer(candidatas) → validate_citation() → authorize_grounding()
   │      └── alguna cita inválida o no autorizada ────────────► abstención CITATION_VALIDATION_FAILED
   ▼
GROUNDING_DECISION   validated_grounding_sources = candidatas con cita válida
   ▼
RESPONSE_OR_ABSTENTION   build_regulatory_response(): evidencia autorizada; contexto y límites aparte (solo si hay fundamento); conteos por categoría
```

En el `StateGraph` la ruta normativa es
`retrieve_evidence → validate_evidence → synthesize_regulatory`, sin otra entrada a
`synthesize_regulatory`. La compuerta vive dentro de `validate_evidence`.

## 8. Ejemplos (corpus sintético)

| Escenario | Resultado |
|---|---|
| Recuperadas `E01` (fundamento) + `CX1` (contexto) + `HR1` (revisión) + `NA1` (no aplicable) | `E01` fundamenta; `CX1` sale en `context_sources` y `NA1` en `applicability_limits`, ambas con `grounding=false`; `HR1` no aparece; `non_grounding_source_counts` cuenta las demás. |
| Recuperada solo `CX1` (o solo `NA1`) | `INSUFFICIENT_EVIDENCE` / `NO_ELIGIBLE_FOUNDATION`; sin evidencia, citas, contexto ni límites. |
| Un modelo cita `HR1` junto a `E01` | Se rechaza toda la respuesta: `CITATION_VALIDATION_FAILED`, motivo `GROUNDING_NOT_AUTHORIZED`. |
| Solo `PD1` | `NO_ELIGIBLE_FOUNDATION`; la reserva pendiente no se resuelve por inferencia. |
| Cita con un fragmento que no está en la provisión | `CITATION_VALIDATION_FAILED` (`FRAGMENT_MISMATCH`). |
| `PRV-SYN-TMP-01` recuperada en una consulta general | No fundamenta (`GROUNDING_SCOPE_NOT_MATCHED`). |
| Consulta «Consulta normativa: capacidad de pago» (doble de recuperación) | Fundamentan las disposiciones sintéticas de ese tema, con una cita validada cada una. |

## 9. Contrato operativo C-07 / C-08, ambigüedades y limitaciones

| Escenario | Comportamiento |
|---|---|
| A. Fundamento válido + otras fuentes | Fundamentan solo las autorizadas; `CONTEXT_ONLY` y `NOT_APPLICABLE` aparte y rotuladas, nunca como conclusión; revisión humana, pendientes y bloqueadas no aparecen. Una fuente válida no autoriza al resto. |
| B. Sin fundamento | `INSUFFICIENT_EVIDENCE` (C-07); sin sustitutos contextuales, sin contenido restringido, sin conclusión. |
| C. Solo `NOT_APPLICABLE` | Abstención: sin fundamento, no se muestra ni su límite de aplicación. |
| D. Solo `CONTEXT_ONLY` | Abstención. |
| E. Solo `HUMAN_REVIEW_REQUIRED` | Abstención; no se muestra como autorizada. |
| F. Solo `BLOCKED` | Abstención; sigue excluida. |
| G. Mezcla | Solo las fuentes que superan todos los controles fundamentan; las demás no alteran la autorización de ninguna otra. |
| H. Disposición con alcance restringido | En la ruta general o con otro alcance: no fundamenta (`GROUNDING_SCOPE_NOT_MATCHED`), sola o junto a otras fuentes. Con `REGULATORY_EFFECTIVE_DATE`, recuperada por identificador y con cita válida: fundamenta solo la fecha de entrada en vigor. |

Interpretación operativa conservadora:

1. **Con fundamento válido,** el contexto se separa y solo se muestra cuando C-08 lo permite
   (`CONTEXT_ONLY`, `NOT_APPLICABLE`).
2. **Sin fundamento válido,** abstención sin ningún contenido contextual (C-07).
3. `NOT_APPLICABLE` solo explica un límite de aplicación; nunca es fundamento ni se extrapola a
   otro régimen.
4. Si una consulta necesita una interpretación que la política no resuelve con claridad, **se
   mantiene la abstención**.

Limitaciones:

1. **C-07 frente a C-08.** C-07 impide añadir menciones contextuales; C-08 permite contexto y límites
   de aplicación. Se resuelve así: la presentación separada solo existe **junto a un fundamento
   válido** y nunca en una abstención. Es una interpretación operativa, no una norma.
2. **Una cita inválida.** Se aplica la regla más restrictiva: toda la respuesta se abstiene y se
   registra la causa por fuente.
3. **«Aplicabilidad correspondiente a la consulta».** Sin LLM ni interpretación semántica, no se puede
   juzgar si una provisión responde temáticamente a la consulta. Se implementa la aplicabilidad de
   **ámbito**; la pertinencia temática no se evalúa. Que una provisión sea candidata no implica que
   conteste la pregunta.
4. **Estado del grafo.** `retrieval` y `evidence_assessment.grounding` conservan identificadores (y,
   en `retrieval`, el contenido) de lo recuperado como traza del servidor. Un futuro servicio debe
   devolver solo `response`. `validate_citation` por sí sola **no** es la compuerta: el control
   efectivo es `assess_evidence`.
5. Toda la evidencia es `registry_summary`, no texto literal verificado.
6. **Búsqueda léxica.** La recuperación real usa el diccionario `spanish` de PostgreSQL con
   semántica AND. Puede producir **falsas abstenciones** cuando la consulta contiene palabras que no
   aparecen en los resúmenes. Esa recuperación se ejecutó contra PostgreSQL 17.12 con el corpus
   sintético (§11); los dobles de pruebas, en cambio, no reproducen el diccionario ni el ranking de
   PostgreSQL.
7. **No existe un clasificador de afirmaciones.** El código que corre dentro del mismo proceso podría
   construir un contexto con la operación temporal: el modelo de confianza no cubre esa amenaza
   (no hay autenticación real).
8. Este paquete **no contiene** evaluaciones históricas de recuperación y no se afirma que se puedan
   volver a ejecutar.

## 10. Relación con evaluaciones de recuperación

Este paquete no incluye conjuntos de evaluación ni resultados de recuperación. La aptitud de uso es
una política de ejecución del servidor y no usa ninguna clase de relevancia. No se modifica el
recuperador léxico ni se relaja para reducir falsas abstenciones.

## 11. Pruebas

- **Compuerta, evidencia, citas y abstención:** `tests/unit/test_grounding_gate.py`.
- **Registro de aptitud sintético:** `tests/unit/test_grounding_register.py` (carga canónica,
  valores permitidos, referencias de escenario, alcance restringido, historial, registro ausente sin
  bypass, consistencia con el corpus).
- **Registros del corpus y límites temporales:** `tests/unit/test_regulatory_registry.py` y
  `tests/unit/test_synthetic_corpus.py`.
- **Ingesta con dobles (sin base de datos):** `tests/unit/test_ingest_regulatory.py`.
- **Operaciones y alcance:** `tests/unit/test_operations.py` y
  `tests/integration/test_regulatory_graph.py`.
- **Aislamiento del paquete:** `tests/unit/test_public_package_isolation.py` comprueba que no hay
  identificadores ni rutas de registros reales en el código, que ningún nombre de regulador o norma
  real aparece fuera de las excepciones revisadas y que la carga del registro solo abre los tres
  archivos sintéticos.
- **PostgreSQL (integración):** los cuatro módulos `tests/integration/test_postgres_integration.py`,
  `test_postgres_regulatory_retrieval.py`, `test_postgres_regulatory_ingest.py` y
  `test_postgres_effective_date.py` exigen `TEST_DATABASE_URL` hacia una base aislada y **nunca** usan
  `POSTGRES_*` como respaldo; `tests/pg_isolation.py` es la guarda y `tests/pg_regulatory_support.py`
  reúne las utilidades. Sin esa variable se omiten. Cubren, con el corpus sintético y PostgreSQL 17.12:
  la búsqueda de texto completo `spanish` y su orden, la búsqueda por identificador, la ingesta
  idempotente, las restricciones SQL con su rollback, el filtro de elegibilidad y la operación temporal.
- **Adaptadores con dobles de conexión:** `tests/unit/test_postgres_adapters.py` se ejecuta siempre y
  comprueba los errores de infraestructura y el uso de la conexión sin una base real.
- **Ejecución aislada:** `bash tests/tools/run_isolated_pg_tests.sh` crea un único contenedor
  `postgres:17` desechable (datos en `tmpfs`, sin volumen), ejecuta la suite y lo elimina (ver README §11).
- **Límites de esa verificación:** no se probaron concurrencia, `statement_timeout`, rendimiento ni otras
  versiones de PostgreSQL, y no se usó ningún corpus normativo real.

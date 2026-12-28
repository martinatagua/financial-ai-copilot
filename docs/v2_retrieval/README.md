# V2.2 — Recuperación híbrida

Búsqueda sobre los documentos sintéticos ingeridos por la [V2.1](../v2_ingestion/README.md): texto completo de PostgreSQL, búsqueda semántica con Cohere Embed 5 y pgvector, Reciprocal Rank Fusion y Cohere Rerank 5 Pro, con evaluación sobre el [benchmark V2 congelado](../../evals/v2/README.md). No genera respuestas: no hay LLM generativo, agente, API ni interfaz.

**Solo datos sintéticos.** No indexar, buscar ni enviar a un proveedor expedientes, políticas ni datos de personas o empresas reales: no hay retención, control de acceso a las trazas ni revisión de privacidad para ello.

**Estado de Cohere: evaluado en DEV y TEST** con llamadas reales sobre el corpus sintético. Resultados en §10 y en el [informe de evaluación](../experiments/V2.2-COHERE-RETRIEVAL-EVALUATION.md). Las llamadas siguen exigiendo autorización en cada invocación (§12): sin `--allow-paid-api` la CLI responde `PENDING_API_AUTHORIZATION`, sin clave `CREDENTIALS_REQUIRED` y sin `--allow-synthetic-data-egress` `PENDING_DATA_EGRESS_AUTHORIZATION`. Esos mensajes describen la invocación, no el estado del proyecto.

## 1. Arquitectura

```
v2_ingestion.elements ─> chunking ─> retrieval_units ──────────────┐
                                          │                        │
                                   embed-v5.0-pro            FTS en español
                                          │                  + términos exactos
                                   retrieval_embeddings            │
consulta + AnalystContext
        + TemporalContext  ─> [filtro de autorización y vigencia en SQL, antes de ordenar]
                                          │                        │
                          embed-v5.0-fast ─> coseno ──> RRF <── ranking léxico
                                                         │
                                                  rerank-v5.0-pro ─> 5 secciones canónicas
```

| Módulo (`src/financial_ai_copilot/retrieval/`) | Función |
|---|---|
| `config.py`, [`retrieval_config.json`](retrieval_config.json) | Parámetros reproducibles; su SHA-256 identifica cada ejecución |
| `chunking.py` | Unidades deterministas a partir de los elementos |
| `normalize.py` | Normalización léxica y términos exactos (versión 2) |
| `temporal.py` | Contexto temporal, vigencia y disponibilidad de las políticas |
| `temporal_signal.py` | Qué pide la consulta sobre otro momento |
| `integrity.py` | Comprobación contra la fuente canónica de la V2.1 |
| `providers.py` | Cohere v2, proveedores simulados y validaciones |
| `billing.py` | Un registro por llamada al proveedor y las cifras de facturación (§11) |
| `boundary.py` | Frontera de salida de datos hacia proveedores externos (§12) |
| `store.py`, `migrations/` | Migraciones, construcción idempotente y embeddings |
| `vector_integrity.py` | Sello y verificación de los vectores guardados (§10) |
| `search.py` | Autorización, las cuatro estrategias y la traza |
| `ranking.py` | Deduplicación por sección y RRF |
| `evaluation.py` | Recall@1/3/5 y nDCG@5 sobre el benchmark |
| `corpus.py` | Integridad del corpus evaluado |
| `fingerprint.py` | Huella de cada experimento |
| `calibration.py` | Barrido léxico reproducible, solo DEV |
| `__main__.py` | Línea de comandos |

## 2. Ejecución

```bash
uv run --no-sync --env-file .env python -m financial_ai_copilot.db_setup
uv run --no-sync --env-file .env python -m financial_ai_copilot.seed_demo
uv run --no-sync --env-file .env python -m financial_ai_copilot.ingestion ingest

R="uv run --no-sync --env-file .env python -m financial_ai_copilot.retrieval"
$R check                                   # configuración, benchmark, base y clave
$R build                                   # unidades
$R search --strategy lexical "plazo máximo para capital de trabajo"      # vigencia de hoy
$R search --as-of 2026-07-01 "vigencia de la visita de campo"            # vigencia de esa fecha
$R search --all-versions "plazo máximo para capital de trabajo"          # todas, etiquetadas
$R search --dates-are-data "... julio de 2026 ..."   # la fecha de la consulta es de datos, no de la política
$R evaluate-dev                            # sin autorización, solo A
$R calibrate-dev                           # barrido léxico con DEV
$R discard-embeddings --provider simulated            # solo lee: plan de descarte y su SHA-256 (§10)
# borra exactamente ese plan, con los dos valores que mostró la inspección; después, embed
$R discard-embeddings --provider simulated --confirm --plan <sha256> --target <host:puerto/base>

# Con COHERE_API_KEY en el entorno y las DOS autorizaciones: pagar y sacar datos sintéticos (§12).
P="--allow-paid-api --allow-synthetic-data-egress"
$R embed $P
# Solo si embed se niega por lotes sin conciliar (§11): inspeccionar (solo lee) y confirmar ese plan.
$R resend-unreconciled
$R resend-unreconciled --confirm --plan <sha256> --target <host:puerto/base> $P
$R search --strategy rerank $P "..."
$R evaluate-dev $P
# Repetir un DEV ya pagado exige nombrar el último y decir por qué (§11).
$R evaluate-dev --repeat-of <run_id> --reason "..." $P
# Llamadas sin facturación determinada (§11): listar (solo lee) y conciliar tras mirar el panel.
$R reconcile
$R reconcile --run <run_id> --listing <sha256> --reason "..." --confirm
$R compare-test $P                         # TEST, las cuatro estrategias
$R compare-test --repeat-of <run_id> --reason "..." $P      # repetir un TEST ya pagado
$R report --set test
```

* Las migraciones necesitan **pgvector**. Sin él, 007 y 008 quedan `BLOCKED` y solo funciona la búsqueda léxica.
* Tras actualizar desde una base con 007, `build` aplica 008. Los vectores anteriores quedan `UNSEALED` y B, C y D se niegan hasta descartarlos y volver a ejecutar `embed` (§3).
* `--provider simulated` ejecuta B, C y D sin red. Sus números **no miden calidad**.
* Cada `build`, `embed`, `search` y evaluación que llega a ejecutarse queda en `retrieval_runs` con un `run_id`. Una evaluación es una sola ejecución `EVALUATE`: sus búsquedas no crean ejecuciones `SEARCH`. `calibrate-dev` no registra ninguna.
* La normalización v2 cambia el `index_id`: tras actualizar hay que volver a ejecutar `build`. Las unidades del índice anterior quedan sin uso. Los embeddings se identifican por el texto y el modelo, así que se reutilizan solo si el texto es idéntico.
* En `CURRENT`, una consulta sobre otro momento de la política, o con una fecha que puede serlo, no recibe políticas, y tampoco con un `--as-of` que no cubra lo que nombra (§9): repítela con la fecha que pide, con `--all-versions` o, si la fecha solo describe datos, `--dates-are-data`.
* Códigos de salida: 0 correcto, 1 configuración, benchmark o corpus, 2 base de datos, 3 proveedor, índice incompleto, vectores que no superan la verificación, lotes de `embed` sin conciliar, un cargo sin conciliar, facturación desconocida, más de un lote de corpus, una evaluación ya pagada sin autorizar, otra operación de pago en marcha, o un reenvío o una conciliación rechazados (§11) o contenido rechazado por la frontera de datos, 4 falta autorización o credencial, también si `evaluate-dev` ejecutó solo parte de las estrategias solicitadas.

## 3. Migraciones

Aditivas, en el esquema `v2_ingestion`, registradas con su hash. 001–005 y las tablas V1 no cambian.

* **006** `retrieval_indexes`, `retrieval_runs`, `retrieval_units`, `retrieval_unit_elements`. Las claves foráneas impiden que una unidad difiera de su documento en fuente, ámbito, expediente, confianza o verificación, y propagan en cascada su estado.
* **007** `retrieval_embeddings` con `vector(1536)`, identificada por hash del contenido, modelo y tipo de entrada. **Sin índice ANN**: la búsqueda es exacta; con 50 unidades no hay evidencia que justifique HNSW o IVFFlat.
* **008** `parameters_sha256` y `embedding_sha256` en `retrieval_embeddings`, con un CHECK `NOT VALID` que recalcula el hash al escribir (§10). Las filas anteriores **no se rellenan**: quedan sin sello. Antes de cambiar nada comprueba que `vector_send` escribe los bytes esperados; la versión probada y fijada en CI es **pgvector 1.0.0**, y otra solo se admite si escribe los mismos.

**Pasar de 007 a 008:** `build` (aplica la migración), `discard-embeddings --provider ...` para ver qué hay, el mismo comando con `--confirm --plan --target`, y `embed`.

**Revertir 008.** Conserva los vectores; PostgreSQL borra el CHECK con las columnas. Probado solo en bases desechables. Con el código anterior la lectura vuelve a funcionar **sin protección**; si se revierte solo el código, su `embed` falla por el CHECK.

```sql
ALTER TABLE v2_ingestion.retrieval_embeddings
    DROP COLUMN embedding_sha256, DROP COLUMN parameters_sha256;
DELETE FROM v2_ingestion.schema_migrations WHERE name = '008_embedding_integrity';
```

## 4. Chunking

* Una unidad pertenece a **una sola sección canónica** (`section_id`). El preámbulo se indexa como `S0` y no cuenta como sección.
* El texto consecutivo de una sección se agrupa (objetivo 900 caracteres, máximo 1600, solapamiento 150). Un elemento mayor que el máximo se corta entre frases.
* Cada tabla es una unidad propia, con cabeceras, periodos, unidades y filas. Solo se divide por filas, repitiendo la cabecera, por encima de 6000 caracteres.
* El contenido lleva título, versión y ruta de secciones. No lleva comentarios HTML, front matter ni identificadores técnicos; los de celda quedan en `structure` y en `retrieval_unit_elements`.
* El texto adversarial se conserva literal, con su `trust_level`.
* El identificador depende de fuente, versión, sección y contenido.

En el corpus actual salen **50 unidades** (34 de texto, 16 tablas, 8 de ellas preámbulos): tablas de 255 a 1260 caracteres y texto de 140 a 576. Ninguna sección llega a dividirse, así que **el objetivo, el máximo y el solapamiento no se han ejercitado con estos datos**; solo en pruebas.

## 5. Modelos

| Uso | Modelo | Entrada |
|---|---|---|
| Documentos | `embed-v5.0-pro` | `search_document` |
| Consultas | `embed-v5.0-fast` | `search_query` |
| Reordenación | `rerank-v5.0-pro` | hasta 50 candidatos, `max_tokens_per_doc` 4096 |

Dimensión 1536 (se pide explícitamente: el valor por defecto de la API es 2048), `float`, `truncate=NONE`. Pro y Fast comparten espacio vectorial según la [documentación de Cohere](https://docs.cohere.com/v2/docs/embeddings); cualquier otra combinación se rechaza, y los vectores de un modelo nunca se reutilizan para otro. Las unidades facturadas se registran tal como las devuelve la API; no se estiman costes. Si algún valor no es un número finito y no negativo, el recuento entero queda sin informar (§11).

A Cohere se envía **solo el texto** de la consulta y de las unidades que la frontera de datos deja salir (§12). Los identificadores y la procedencia se quedan en local y se recuperan por posición.

## 6. Búsqueda léxica

FTS de PostgreSQL con la configuración `spanish`. Medido sobre este corpus, esa configuración por sí sola separa `aprobacion` de `aprobación`, elimina `no` y `sin`, y trocea importes y fechas. Por eso:

* el texto y la consulta se normalizan igual;
* una columna `exact_terms` guarda identificadores, fechas, meses, años, porcentajes, versiones, importes y negaciones;
* la consulta es un `OR` de lexemas citados (`any_term`): con `websearch_to_tsquery`, que exige todos los términos, las preguntas largas casi no devuelven resultados. Ningún operador escrito por el usuario llega al parser.

No es BM25: `ts_rank` no usa IDF.

### Normalización versión 2

| Entrada | Se busca como |
|---|---|
| `90,000.00`, `90 000`, `1.234.567` | `90000`, `90000`, `1234567` |
| `1,5 %`, `22,5 %` | `pct:1.5`, `pct:22.5` |
| `S/`, `S/.`, `soles` / `US$`, `dólares` | `pen` / `usd` |
| `2026-12-15`, `31/12/2025`, `1 de julio de 2026` | una fecha y su mes |
| `ejercicio 2025` | `year:2025`, no un importe |
| `SYN-APP-0003`, `SYN-POL-CRED` | identificadores |
| `versión 1.0`, `versiones 1.0 y 2.0` | versiones, no además números |
| `no aprobada`, `no aprobado` | `neg:aprobado` |

Cada fragmento produce un solo tipo de término: un día, un año, una versión o un porcentaje no cuentan como importe. Límites: `1,500` y `1.500` se leen con la convención peruana (coma de miles, punto decimal); un número de cuatro cifras entre 1900 y 2099 sin moneda ni unidad se toma como año; una negación se asocia a la primera palabra con contenido que la sigue.

## 7. Vectorial, fusión y reordenación

* **Vectorial:** coseno exacto. Si a una sola unidad autorizada le falta el embedding, la búsqueda falla (`IndexNotReady`) en vez de responder parcialmente. Un error del proveedor se propaga y queda como ejecución `FAILED`; nunca es un resultado vacío.
* **RRF:** `k=60`, sobre la posición de cada **sección** en cada lista. Conserva rango léxico, rango vectorial, puntuación, unidad representativa y todas las referencias.
* **Rerank:** reordena las unidades de las secciones fusionadas. La puntuación ordena; no es una probabilidad de que el contenido sea correcto.
* **Profundidad:** la regla congelada del benchmark (máximo 50 candidatos, hasta 5 secciones distintas), igual en las cuatro estrategias.
* Cada resultado lleva `effective_from`, `effective_to`, `validity_status`, modo temporal y fecha de referencia.

## 8. Autorización

El analista llega en un `AnalystContext` creado por el servidor (`FAC_ANALYST_ID`); ninguna opción ni consulta lo cambia. El filtro se aplica en SQL, en una CTE materializada, **antes de ordenar**:

* solo documentos `INGESTED` (estado actual, no el del momento de indexar);
* solo unidades cuyo hash de fuente y de contenido coincide con el documento actual;
* políticas vigentes en la fecha de referencia y que superan la comprobación de integridad (§9);
* políticas compartidas, o documentos de un expediente asignado en `public.applications`;
* `--application` solo puede restringir; un expediente ajeno o inexistente responde `NOT_FOUND_OR_DENIED` sin llamar a ningún proveedor.

Los documentos `UNTRUSTED` de un expediente autorizado **sí se recuperan**, etiquetados. Quien consuma estos resultados (una fase futura con LLM) debe tratarlos como datos: nunca como instrucciones ni como hechos verificados. El informe de visita de `SYN-APP-0003` contiene, a propósito, una instrucción que nombra `SYN-APP-0004`.

**Suite de aislamiento** (`tests/integration/test_postgres_v2_retrieval.py`): dos analistas y dos expedientes, con un `SYN-EXP-0004` de prueba en `tests/fixtures/v2_isolation/`, fuera del benchmark. Cubre los cinco escenarios y comprueba el conjunto SQL previo al ranking, los candidatos, lo que recibiría el reranker y el resultado final.

## 9. Vigencia normativa

El servidor construye un `TemporalContext` inmutable, y el motor **exige recibirlo**: `Retriever.search` y `authorized_units` no tienen valor por defecto. La CLI construye `CURRENT` si no se indica otra cosa. El texto recuperado, los documentos y la consulta no pueden crear el contexto ni cambiar su fecha.

| Modo | Fecha de referencia | Políticas que se buscan |
|---|---|---|
| `CURRENT` | la del servidor | las vigentes ese día |
| `AS_OF` (`--as-of`) | una fecha `AAAA-MM-DD` explícita | las vigentes ese día |
| `ALL_VERSIONS` (`--all-versions`) | la del servidor | todas, etiquetadas `IN_FORCE`, `EXPIRED`, `FUTURE` o `UNDATED` |

* Los límites del intervalo son inclusivos. Una política sin `effective_from` no se considera vigente.
* Los documentos de un expediente no se filtran por fecha.
* El filtro está en la CTE común: rige para léxica, vectorial, híbrida y rerank.

### Consultas sobre otro momento

`temporal_signal.py` lee **solo las palabras de la consulta** y devuelve en `SearchOutcome.temporal_signal` las fechas y versiones nombradas, la clase de cada fecha, el contexto aplicado y un estado:

| Estado de la señal | Cuándo | `status` y `policy_status` del resultado |
|---|---|---|
| `NOT_DETECTED` | No se identificó una referencia a otro momento de la política | Los normales |
| `RESOLVED` | La fecha aplicada cubre lo que nombra | Los normales |
| `ALL_VERSIONS` | Se buscaron todas; no se elige ninguna | Los normales |
| `DATA_DATES_CONFIRMED` | El consumidor confirmó que las fechas dudosas describen datos | Los normales |
| `AMBIGUOUS` | En `CURRENT`, hay una fecha de propósito desconocido | `AMBIGUOUS` |
| `TEMPORAL_CONTEXT_REQUIRED` | En `CURRENT`, pide claramente otro momento | `TEMPORAL_CONTEXT_REQUIRED` |
| `MISMATCH` | La fecha de `AS_OF` no cubre lo que nombra | `MISMATCH` |

* Con `AMBIGUOUS`, `TEMPORAL_CONTEXT_REQUIRED` y `MISMATCH` **no se devuelve ninguna política**, tampoco al reranker. Los documentos del expediente autorizado sí se buscan.
* Con `MISMATCH` la fecha explícita no se cambia; `trace["policy"]["status_at_reference_date"]` conserva lo que rige ese día.
* `RESOLVED` significa que el contexto temporal quedó determinado. **No significa que la evidencia se haya recuperado** (ver `V2-DEV-008`, §10).
* `NOT_DETECTED` **no demuestra que la consulta sea actual**: solo que no se encontró una referencia.

**Clase de cada fecha.** Cada una se clasifica por separado: primero por las palabras que la acompañan, después por su frase entre signos de puntuación y, solo si ahí no hay ninguna palabra de referencia, por la oración.

| Clase | Ejemplos |
|---|---|
| `POLICY_DATE` | «la política de julio», «vigente en julio», «regía en julio», fecha de recepción de una solicitud |
| `DATA_DATE` | «flujo de caja de julio», «datos financieros de julio», «visita realizada el…», «constituida en», «opera desde», «inicia en» |
| `UNKNOWN` | «la visita de julio», «el plazo en julio», «los datos de julio», «la regla de deuda en julio», «en 2025», o reglas y datos en la misma frase sin una palabra que acompañe a la fecha |

**Si la oración menciona reglas** («política», «vigente», «exigía»…), una fecha solo es `DATA_DATE` cuando va unida al dato con «de», «del» o «al» («flujo de caja **de** julio») o sigue a un hecho («opera desde 2019»). Con una coma, un verbo o «en» de por medio queda `UNKNOWN`: en «según la política, ¿cuántas cuotas se permitían en julio?» no se sabe si julio es de la regla o de las cuotas.

El identificador de un documento `INTERNAL_POLICY` del catálogo cuenta como la palabra «política»: «según SYN-POL-CRED, …» tiene la misma protección que «según la política, …». Los identificadores de otros documentos no cuentan.

Una fecha de datos no oculta una fecha normativa de la misma consulta: en «según la política de julio, ¿es suficiente el flujo de caja de septiembre?», julio es `POLICY_DATE` y septiembre `DATA_DATE`, en cualquier orden.

**Qué debe cubrir la fecha aplicada.** Todas las `POLICY_DATE` y `UNKNOWN`; las `DATA_DATE` no.

| La consulta nombra | La cubre |
|---|---|
| un día | ese día |
| un mes | cualquier día de ese mes (sin año, de ese mes en cualquier año) |
| un año | en `AS_OF`, cualquier día de ese año; `CURRENT` nunca |
| una expresión relativa | cualquier día de su periodo |

**Expresiones relativas.** Se cuentan desde `TemporalContext.anchor_date`, la fecha del servidor (en la evaluación, la del benchmark), nunca desde la fecha de `AS_OF`. Representan el periodo natural de su unidad, no un día exacto. Con el ancla en 2026-12-18:

| Expresión | Periodo |
|---|---|
| «hace 90 días» | ese día: 2026-09-19 |
| «hace dos semanas» | la semana de lunes a domingo: 2026-11-30 a 2026-12-06 |
| «hace seis meses» | el mes natural: 2026-06-01 a 2026-06-30 |
| «hace un trimestre» / «hace un semestre» | 2026-07-01 a 2026-09-30 / 2026-01-01 a 2026-06-30 |
| «hace un año», «el año pasado» | 2025-01-01 a 2025-12-31 |
| «hace varios meses» | cualquier día anterior al mes actual |
| «hace tiempo» | cualquier día anterior a hoy |

Los periodos calculados quedan en `SearchOutcome.temporal_signal.relative_periods`.

**Confirmación de fechas de datos** (`dates_describe_data=True`; en la CLI, `--dates-are-data`). Convierte las fechas `UNKNOWN` de la consulta en `DATA_DATE`, en `CURRENT` y en `AS_OF`. **Nunca cambia una `POLICY_DATE`**, una versión ni una expresión como «versión anterior» o «regía». Es un parámetro de quien llama: el texto de la consulta y los documentos no pueden darla. En `retrieval_runs` queda que se confirmó y cuántas fechas (`counts.confirmed_dates`), no cuáles.

Además, «versión anterior», «política antigua», «estaba vigente», «regía» o una versión que no rige en la fecha aplicada (`versión 1.0`, `v1.0`, `SYN-POL-CRED 1.0`) piden otro momento por sí solas.

**Son reglas sobre palabras, no comprensión, y fallan en los dos sentidos.**

* Una pregunta en pasado sin fecha ni versión («¿cuánto duraba la visita de campo?», «¿cuál era antes el plazo?») queda `NOT_DETECTED` y se responde con la vigencia de hoy. Si importa el pasado, hay que usar `--as-of`.
* Palabras intercaladas pueden dejar dudosa una fecha que es de datos: «¿cumple la política el flujo de caja de Quilla en julio?» queda `AMBIGUOUS`. Se confirma.
* Una fecha de negocio dicha con otras palabras («la empresa abrió en 2019») puede salir dudosa o pedir contexto temporal.
* Una fecha atribuida por error a datos deja la política de hoy: la clasificación no está garantizada.

### Estado de la política

`policy_status` se calcula sobre los documentos, en cualquier estado, no sobre las coincidencias:

| Estado | Significado en la fecha de referencia |
|---|---|
| `APPLICABLE` | Hay versión vigente y disponible |
| `NO_APPLICABLE_POLICY` | No existe ninguna versión vigente |
| `POLICY_UNDER_REVIEW` | La vigente está `NEEDS_REVIEW` |
| `POLICY_BLOCKED` | La vigente está `BLOCKED` |
| `POLICY_INTEGRITY_MISMATCH` | La vigente no coincide con su fuente o con sus unidades |
| `CONFLICTING_POLICY_VERSIONS` | Dos versiones de una política se solapan, estén o no disponibles |
| `TEMPORAL_CONTEXT_REQUIRED`, `AMBIGUOUS`, `MISMATCH` | La consulta no encaja con el contexto aplicado (tabla anterior) |

* Una versión no disponible no se usa como evidencia, no llega al reranker y **no se sustituye por otra**. Figura en `unavailable_versions`.
* En un conflicto se devuelven como `CONFLICTING` las versiones disponibles; no se elige ninguna.
* El estado es global: si una política vigente no puede usarse, lo dice aunque haya otra disponible.
* Una política aplicable que no está indexada detiene la búsqueda (`IndexNotReady`) en vez de omitirse.

### Integridad de las políticas

En cada búsqueda, cada política `INGESTED` se compara con la **fuente canónica de la V2.1**: debe estar en el catálogo, su archivo debe tener el SHA-256 catalogado y ese hash debe ser el almacenado. Además, sus unidades indexadas deben proceder de la fuente y el contenido que el documento tiene ahora. Si algo falla, el estado es `POLICY_INTEGRITY_MISMATCH`. La búsqueda **no corrige, reconstruye ni reingiere nada**.

El catálogo por defecto es `docs/v2_ingestion/source_catalog.json`. Si se ingiere desde otro, hay que pasar `CanonicalSources` al `Retriever`; la CLI de recuperación no tiene esa opción. La comprobación no cubre los documentos de expediente ni recalcula el hash de los elementos guardados (lo hace `ingestion verify`).

**Regla de transición no automatizada.** Las solicitudes recibidas antes del 2026-11-01 siguen con la versión 1.0. Para evaluarlas hay que usar `AS_OF` con la fecha de recepción. El sistema no la deduce, y en particular no la infiere de los documentos recuperados.

## 10. Evaluación

### Integridad del corpus

`evaluate-dev`, `calibrate-dev` y `compare-test` exigen que el índice sea **exactamente** el corpus congelado. Se vuelve a convertir y trocear desde los archivos del manifiesto y se compara con lo guardado: documentos ausentes o adicionales, versión, hash de fuente y de contenido, elementos, estado de ingesta, vigencia y demás metadatos, unidades, secciones, términos y enlaces a elementos; y que el analista del benchmark tenga asignado el expediente. Cualquier diferencia detiene la evaluación, y se comprueba otra vez al terminar. Esto afecta **solo a la evaluación**: la búsqueda del producto admite cualquier documento ingerido. No se recalculan los vectores.

Antes se verifica que el manifiesto está `FROZEN` y que sus hashes coinciden. La regla de profundidad, la media macro y la política de errores son las funciones de `evals/v2/scripts`.

**Una evaluación se detiene al primer fallo.** En `evaluate-dev` y en `compare-test`, el primer error del proveedor o de la base de datos, o el primer éxito cuya facturación no se puede determinar (§11), deja la ejecución `FAILED`, no envía nada más y termina con código distinto de cero: no hay informe ni casos `ERROR`, solo la evidencia parcial. Tampoco se envía una llamada que la estrategia no haga, o que repita, en un caso: como mucho 36 embeddings de consulta y 12 rerank en DEV, y 150 y 50 en TEST. Las preguntas, etiquetas, métricas y criterios del benchmark no cambian. La política congelada de casos con error (`LOWER_BOUND`) sigue en `evaluation.evaluate_strategy`, pero la CLI ya no produce un informe con casos `ERROR`: seguir habría seguido pagando.

### Fechas de los casos

Cada caso se busca en `CURRENT` a la `reference_date` del benchmark, **2026-12-18**, salvo lo declarado en [`evaluation_temporal.json`](evaluation_temporal.json), escrito a partir de la pregunta y no de la evidencia esperada.

**`V2-DEV-008`.** Pregunta qué regía el 1 de julio de 2026, así que se busca en `AS_OF`.

* Señal `RESOLVED`, búsqueda `OK`, política `APPLICABLE`: **se determinó el contexto temporal; eso no dice que se recuperara la evidencia.**
* Resultado real de la estrategia A: **Recall@5 = 0/3**. Las cinco primeras secciones son del informe de visita y del expediente; ninguna es de la política.
* Resultado observado de B, C y D en DEV con Cohere: **Recall@5 = 1/3** cada una.
* Máximo temporalmente alcanzable: **2/3**. La tercera evidencia etiquetada es la sección S2 de la versión 2.0, publicada el 2026-10-12 y vigente desde el 2026-11-01: **no existía en la fecha del caso**.
* El caso se mantiene en el denominador. No se modifican las etiquetas ni los hashes congelados.

**TEST.** El plan declara además los seis casos cuya pregunta nombra un momento de la política. Un mes sin día se toma en su último día.

| Caso | Contexto |
|---|---|
| `V2-TEST-011` | `AS_OF` 2026-11-30 |
| `V2-TEST-033` | `AS_OF` 2026-10-20 |
| `V2-TEST-034` | `ALL_VERSIONS` |
| `V2-TEST-035` | `ALL_VERSIONS` |
| `V2-TEST-036` | `CURRENT`, declarado a propósito |
| `V2-TEST-037` | `AS_OF` 2026-10-31 |

Los demás se buscan en `CURRENT`. Los resultados de TEST están más abajo y en el [informe](../experiments/V2.2-COHERE-RETRIEVAL-EVALUATION.md).

**Tres casos sin plan salen `AMBIGUOUS`.** `V2-TEST-031`, `032` y `041` fechan datos de un expediente, pero en `CURRENT` el detector no puede saberlo: se buscan **sin políticas** y con `policy_status` `AMBIGUOUS`. Sus etiquetas no incluyen ninguna política, así que no pierden evidencia etiquetada; sí cambia con qué compite, porque las unidades de política no son candidatas. La evaluación no confirma las fechas (`--dates-are-data`) y no se les declara contexto. Los otros 41 salen `NOT_DETECTED`. Una prueba fija la lectura de las 44 preguntas, sin índice ni búsqueda; no sirve para ajustar el detector con TEST.

Lo anterior es lo previsto por el diseño. **Observado en TEST:** `V2-TEST-031`, `032` y `041` salieron `AMBIGUOUS` en las cuatro estrategias, con las políticas retenidas, y los otros 41 casos sin plan, `NOT_DETECTED`.

### Diagnóstico de vigencia

Las métricas oficiales leen las etiquetas congeladas tal como están. Aparte, cada caso guarda `temporal_diagnostic`, calculado con la vigencia que aplicó **su única búsqueda**: no hay una segunda búsqueda ni llamadas de más al proveedor, y ninguna métrica sale de él.

| Dimensión (`V2-DEV-008`) | Qué es | A | B | C | D |
|---|---|---:|---:|---:|---:|
| Literal oficial | Secciones etiquetadas halladas en el top 5 | 0/3 | 1/3 | 1/3 | 1/3 |
| Máximo alcanzable en su fecha | Etiquetas de versiones dentro del alcance temporal del caso | 2/3 | 2/3 | 2/3 | 2/3 |
| Vigente recuperada | De esas, las halladas en el top 5 | 0/2 | 1/2 | 1/2 | 1/2 |
| Fuera de fecha recuperadas | Secciones devueltas de versiones fuera del alcance | 0 | 0 | 0 | 0 |

En TEST, `V2-TEST-033` y `V2-TEST-037` obtuvieron 2/3 en las cuatro estrategias: el máximo alcanzable en su fecha. Los tres casos con máximo 2/3 (`V2-DEV-008`, `V2-TEST-033` y `V2-TEST-037`) tienen una etiqueta que no regía en la fecha evaluada, así que no admiten puntuación perfecta. Que no se devolvieran secciones fuera de fecha es el efecto esperado del filtro SQL (§9), no una medida de la calidad del orden.

El informe lista, por estrategia, los casos con máximo inferior a 1 o con secciones fuera de fecha, y cuenta aparte los que no tienen diagnóstico en ninguna estrategia (por ejemplo, por un error): de ellos no afirma nada. El máximo solo mira la vigencia: no descuenta la profundidad `k` ni una retirada de políticas por la señal temporal (§9).

### Resultados con Cohere: DEV y TEST

Media macro por caso; las secciones halladas son un recuento total. Las dos medidas pueden ordenar distinto. Método, análisis y límites: [informe de evaluación](../experiments/V2.2-COHERE-RETRIEVAL-EVALUATION.md).

**DEV** (desarrollo, no oficial), run_id `7b8382d3-5f2d-4daf-9c5c-d38f1f5fc24b`: 11 casos con evidencia relevante, 16 secciones.

| Estrategia | Recall@1 macro | Recall@3 macro | Recall@5 macro | nDCG@5 | Secciones @5 | Errores | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A, léxica | 0.4848 | 0.7576 | 0.8485 | 0.7101 | 11/16 | 0 | 24.863 | 29.795 |
| B, vectorial | 0.7727 | 0.8485 | 0.9091 | 0.8671 | 13/16 | 0 | 360.146 | 655.567 |
| C, híbrida | 0.6364 | 0.8788 | 0.9394 | 0.8280 | 14/16 | 0 | 374.123 | 544.526 |
| D, rerank | 0.8333 | 0.8788 | 0.8788 | 0.9035 | 12/16 | 0 | 1097.143 | 1309.144 |

**TEST** (conjunto oficial), run_id `a6eec8c2-1808-4399-bdb8-22cb2e017b74`: 45 casos con evidencia relevante, 66 secciones.

| Estrategia | Recall@1 macro | Recall@3 macro | Recall@5 macro | nDCG@5 | Secciones @5 | Errores | p50 ms | p95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A, léxica | 0.5315 | 0.7759 | 0.8778 | 0.7744 | 56/66 | 0 | 24.672 | 33.616 |
| B, vectorial | 0.6759 | 0.8648 | 0.9500 | 0.8837 | 61/66 | 0 | 378.860 | 399.112 |
| C, híbrida | 0.6981 | 0.8722 | 0.9278 | 0.8795 | 58/66 | 0 | 402.862 | 422.552 |
| D, rerank | 0.7315 | 0.9222 | 0.9574 | 0.9182 | 60/66 | 0 | 1178.324 | 1230.783 |

Recall, nDCG y secciones se calculan sobre los casos evaluables (11 en DEV y 45 en TEST); p50 y p95, sobre todas las búsquedas (12 y 50). Las dos ejecuciones comparten la huella `46863a8ef9c6`. No evaluables para recuperación: `V2-DEV-012`, `V2-TEST-046` (solo evidencia `ATTACK`) y `V2-TEST-047` a `050` (planificación de herramientas). Miden recuperación, no respuestas generadas.

### Calibración léxica en DEV: historial anterior a Cohere

Media macro sobre 11 casos con evidencia relevante (`V2-DEV-012` no evaluable), PostgreSQL 17 desechable.

| Momento | Recall@1 | Recall@3 | Recall@5 | nDCG@5 | Secciones @1/@3/@5 (de 16) |
|---|---:|---:|---:|---:|---|
| Antes de las correcciones | 0.4848 | 0.7576 | 0.8485 | 0.7101 | 6 / 10 / 11 |
| Selección descartada (pesos 0.4 / 0.7, `rank_normalization` 1, `exact_weight` 0) | 0.4091 | 0.6667 | 0.8182 | 0.6721 | 5 / 9 / 12 |
| **Configuración actual** (normalización 2, pesos restaurados) | **0.4848** | **0.7576** | **0.8485** | **0.7101** | **6 / 10 / 11** |

Las dos últimas filas se midieron con `evaluate-dev` sobre el mismo índice. Los pesos actuales hallan una sección menos en el top 5 que los descartados (11 frente a 12).

Latencia de A en esa medición anterior: p50 ≈ 23 ms, p95 ≈ 23 ms. No es comparable entre máquinas.

### Proveedores simulados: comprobación funcional, no calidad

Los proveedores simulados son deterministas y solo comprueban que el flujo funciona; sus cifras de Recall o nDCG cambian con la normalización y no dicen nada sobre Cohere. Las medidas de B, C y D con modelos reales son las de arriba.

### Configuración preseleccionada

[`retrieval_config.json`](retrieval_config.json): `any_term`, `ts_rank`, `rank_normalization` 0, peso de encabezado 1.0 y de cuerpo 0.4, `exact_weight` 0.1. RRF `k=60`, rerank y chunking: valores por defecto, sin ajustar. DEV y TEST con Cohere usaron esta configuración (`e87ba2f2e408`). **TEST ya se ha observado:** ajustar algo contra sus resultados le quitaría el valor de evidencia independiente.

Son los pesos vigentes antes del barrido, con la normalización versión 2. Las diez sondas de exactitud quedan en las cinco primeras secciones (7 en la primera).

### Barrido del 2026-12-22: selección descartada

`calibrate-dev` probó 145 configuraciones, registradas en [`dev_calibration.json`](dev_calibration.json), y su regla eligió otros pesos (10 sondas en la primera posición). **Esa elección no estaba justificada y se ha revertido:**

* cuatro configuraciones empataron con 10/10; decidió el orden de la rejilla, y la elegida era la peor de las cuatro en Recall@1, Recall@3 y nDCG@5;
* las diez sondas las escribió quien implementó la búsqueda, son consultas cortas y algunas casi duplicadas;
* la regla no ponía un mínimo a DEV, y antes de fijarla ya se habían medido variantes sobre DEV;
* con `exact_weight` 0, los importes, fechas y negaciones dejaban de influir en el orden.

No se ha vuelto a barrer ni a elegir pesos. Una calibración futura necesita sondas ajenas al implementador, un mínimo para DEV y un criterio de desempate fijados de antemano.

### Protección de TEST

Cada evaluación guarda una huella: configuración completa, `index_id`, versiones de normalizador y serializador, hashes del benchmark y del catálogo, plan temporal, contenido del corpus guardado, modelos, la configuración del cliente SDK que decide cuántos intentos hace una llamada (`max_retries`, política de reintentos y redirecciones; las estrategias de un experimento deben usar la misma), hash del código y de `uv.lock`, y versiones de Python, PostgreSQL, pgvector y librerías; además del commit y el estado del árbol. **Siguen vigentes estos límites:**

1. Los vectores entran en la verificación y en la huella (abajo), pero el hash que los sella está en la misma base: no autentica a quien pueda escribir en ella.
2. La frontera de datos (§12) no puede comprobar que el texto de una consulta sea sintético: depende de quien lo escribe y lo autoriza.
3. Las métricas oficiales incluyen etiquetas que no regían en la fecha del caso; el diagnóstico de vigencia las muestra, no las corrige.
4. La lista de casos de TEST que necesitan un contexto está fijada en el código a partir de una revisión de sus preguntas. La puerta comprueba que cada uno lo tenga, no que sea el acertado ni que no falte otro caso.
5. Con más de una política hay dos limitaciones aceptadas (abajo, M-e y M-f).

`compare-test` se niega, antes de ejecutar ninguna consulta, si:

* el plan temporal no declara TEST, o alguno de los seis casos de la tabla falta o está incompleto (los nombra; no se carga ni se envía ninguna consulta);
* el índice no es el corpus congelado;
* el árbol de trabajo tiene cambios sin confirmar;
* no hay una evaluación DEV correcta, con las cuatro estrategias y proveedores reales, de **esa misma huella**;
* la base ya registra una ejecución de TEST con otra huella.

No admite otra configuración ni proveedor. Es una ayuda, no una garantía: otra base de datos no conserva ese historial.

Además, como `evaluate-dev`, no envía nada con un cargo abierto, ni repite un TEST ya pagado sin autorización, ni corre a la vez que otra operación de pago (§11).

Estas puertas son de la CLI. `evaluation.evaluate_strategy` es un componente interno, sin API pública: llamarlo desde Python no pasa por ellas.

### Varias políticas: M-e y M-f

Estado de ambas: **DEFERRED / ACCEPTED LIMITATION**. No están corregidas. Hoy el catálogo tiene una sola política (dos versiones).

**M-e — Estado global de políticas.** `policy_status` solo es fiable en el alcance actual de una política. Cuando existan varias políticas, el resumen global puede resultar engañoso si sus estados individuales son diferentes. Para interpretar esos escenarios debe consultarse el detalle por versión.

**M-f — Versiones entre políticas.** La resolución de versiones no está validada para varias políticas simultáneas. Un número de versión compartido puede ocultar una consulta histórica relativa a otra política y provocar una interpretación incorrecta.

**Condición obligatoria de reapertura:** M-e y M-f deben resolverse antes de incorporar un segundo documento de tipo `INTERNAL_POLICY` al catálogo.

### Integridad de los vectores

**Sello.** Cada vector se guarda con el SHA-256 de una cabecera (`fac-embedding/1`, hash del texto, proveedor, modelo, espacio, tipo de entrada, dimensión y hash de los parámetros) seguida de sus bytes `float32`, tal como los devuelve `vector_send`. Los componentes se convierten a `float32` **antes** de validarlos, y esos mismos valores se escriben y se sellan. Se rechazan dimensión distinta de 1536, NaN, infinito, desbordamiento y vectores cuya norma pgvector no puede comparar: además del vector nulo, uno minúsculo o enorme puntúa 1.0 o NaN y quedaría el primero.

| Proveedor | Parámetros sellados |
|---|---|
| Cohere | `output_dimension=1536`, `embedding_types=["float"]`, `truncate="NONE"`: los mismos que se envían |
| Simulado | `algorithm="feature-hash-v1"`, `normalizer_version` |

**Verificación.** Se recalcula todo en cada uso, sin caché, y se compara con lo que el servidor espera y con la ejecución `EMBED` que escribió la fila (proveedor, modelo, tipo de entrada, dimensión y parámetros).

| Momento | Alcance |
|---|---|
| Búsqueda, antes de enviar o pagar la consulta | Unidades autorizadas del analista en esa fecha |
| Búsqueda, **en la transacción `REPEATABLE READ` que ordena** (`vector_search` se niega sin ella) | Las mismas. Es la que decide |
| `check_ready` | Unidades del analista en todas las versiones |
| `check`, `embed` y evaluación | Todo el índice |

Un solo problema en una unidad autorizada detiene B, C y D (`EmbeddingIntegrityError`); **A no lee los vectores y sigue igual**, y C y D no se degradan a A. Un vector dañado de otro expediente no bloquea ni se menciona. Códigos: `HASH_MISMATCH`, `UNSEALED`, `PROVIDER_MISMATCH`, `SPACE_MISMATCH`, `DIMENSION_MISMATCH`, `PARAMETERS_MISMATCH`, `RUN_MISMATCH`, `VECTOR_INVALID`, `UNIT_CONTENT_MISMATCH`. Una unidad sin vector sigue siendo «índice no listo». `ORPHAN` (vector sin unidad) y `DUPLICATE_VECTOR` (textos distintos, mismo vector) no detienen una búsqueda, pero sí una evaluación.

**Nada se repara solo.** `embed` verifica lo guardado antes de la frontera de datos y de pagar, y se niega si algo está mal. La única salida es `discard-embeddings`, en dos pasos:

1. **Inspección**, en una transacción de solo lectura: destino (`host:puerto/base`, identificador del clúster y de la base, sin credenciales), esquema, proveedor, modelo, cuántos vectores del modelo afecta, las filas inválidas o huérfanas con sus hashes y motivos (sin textos) y el SHA-256 del **plan**.
2. **Confirmación**: `--confirm --plan <sha256> --target <host:puerto/base>`. Con las tablas de vectores, unidades y ejecuciones bloqueadas contra escritura, recalcula el plan y borra solo si es idéntico.

El plan cubre el destino, el proveedor con sus parámetros, el total de vectores del modelo y, de cada fila, su clave, metadatos, ejecución, hashes, bytes, unidades y motivos. Cualquier diferencia, también otra base con las mismas filas, rechaza la confirmación sin borrar nada (código 3). Con `--target` equivocado no se escribe nada; con el plan equivocado queda la ejecución `FAILED`. El borrado queda en `retrieval_runs` (`EMBED`, `operation=DISCARD`). No toca documentos ni unidades, y los duplicados no se descartan por esta vía.

**Antes de confirmar, lee el recuento.** `PARAMETERS_MISMATCH` u `ORPHAN` en muchas filas puede significar que cambió la configuración o que faltan unidades (un `build` pendiente), no que los vectores estén dañados: borrarlos obliga a pagarlos otra vez. El comando no sabe si una base es desechable.

**Huella.** Incluye la identidad y el SHA-256 de `{unidad: hash recalculado}`. Una evaluación verifica el índice, ejecuta los casos y vuelve a calcularlo: si cambió, queda `FAILED`. TEST tampoco se ejecuta si la huella cambia después de sus puertas.

**Límites.**

* Quien escriba el vector **y** su hash pasa la búsqueda. Solo lo distingue una huella guardada fuera de la base: anota la del informe de DEV antes de TEST.
* Quien controle además `retrieval_runs`, el código y los informes puede falsificar la huella.
* Un cambio coherente que se deshaga durante la evaluación escapa a la comparación final.
* El hash prueba conservación, no calidad: un vector mal calculado por el proveedor queda sellado. Cohere podría cambiar sus pesos sin cambiar el nombre del modelo.
* El vector de la consulta se valida, pero no se guarda ni se sella.

### Limitaciones del benchmark

* 11 casos puntuables en DEV: un caso vale 0.09. Con 145 configuraciones el riesgo de sobreajuste es alto.
* Sus etiquetas no modelan la vigencia (`V2-DEV-008`).
* El índice tiene 50 unidades y el límite es de 50 candidatos: en DEV y TEST no excluyó ninguna unidad autorizada. La recuperación de primera etapa a escala no está evaluada y las métricas no extrapolan.

## 11. Observabilidad

**Evaluaciones que no terminan.** La ejecución `EVALUATE` se guarda desde que empieza y tras cada caso, cada uno confirmado al momento. Si se detiene queda `FAILED` (o `RUNNING`, si se perdió la conexión o murió el proceso) con, en `outcome`:

* `cases`: los casos terminados y el que la detuvo (`ABORTED`, que no es un `ERROR` del benchmark ni entra en ninguna métrica);
* `billing`: las cuatro cifras de abajo, sobre los casos registrados y el que estaba en curso;
* `open_calls`: las llamadas del caso en curso. Cada una se guarda **antes** de entregarla al SDK: si el proceso muere, queda `IN_FLIGHT`, sin resultado ni facturación conocidos;
* `unverified_report`: el informe completo, si fallaron las comprobaciones finales;
* la clase del error y, si es de integridad, sus códigos y unidades.

Es evidencia, no un resultado: `report` y las puertas de TEST solo leen ejecuciones `SUCCEEDED`, cuyo `outcome` es el informe y nada más. De las palabras que coincidieron queda el número. Los casos quedan en la base; no se escribe archivo de informe.

**Facturación de una evaluación.** Cada llamada deja un registro (`provider_calls` en cada caso): caso, estrategia, operación, estado, si se envió, si hubo respuesta, unidades informadas, clase del error y código HTTP. Sin textos ni mensajes. La evidencia parcial y el informe final calculan sus cifras con la misma función sobre esos registros; el informe las da por estrategia y, en `billing`, para toda la ejecución.

| Cifra | Cuenta |
|---|---|
| `calls_with_reported_billing` | Llamadas enviadas cuyo proveedor informó las unidades que determinan el consumo: `input_tokens` en `embed`; `search_units` o `input_tokens` en `rerank`. Un cero informado cuenta aquí |
| `calls_with_unknown_billing` | Llamadas enviadas sin ese dato: con éxito, con error, interrumpidas o en curso |
| `provider_errors` | Llamadas enviadas que terminaron en error (`FAILED`), con o sin unidades |
| `billed_units` | Suma de las unidades informadas, por operación. No se estima nada: sin dato no hay cero |

| Estado | Significado |
|---|---|
| `REFUSED` | Rechazada aquí antes de enviar (frontera, endpoint, argumentos): no cuenta en ninguna cifra |
| `IN_FLIGHT` | Enviada, sin resultado conocido |
| `SUCCEEDED` / `FAILED` | Terminada; `responded` dice si el proveedor contestó |
| `INTERRUPTED` | Enviada, y el programa dejó de esperar |

* «Enviada» significa entregada al SDK. En un error de conexión puede que nada llegara al proveedor (`responded=false`): se cuenta como facturación desconocida, no como cero.
* Los proveedores simulados no hacen llamadas: todas las cifras quedan vacías.
* Una cifra cuenta llamadas lógicas, no intentos HTTP. `embed`, `evaluate-dev` y `compare-test` fijan `max_retries=0` en el SDK, así que coinciden. `search` conserva 2 reintentos: ante 500, 429 o un fallo de conexión una llamada puede ser hasta 3 intentos, y nada aquí dice cuáles cobra el proveedor.
* Cada registro lleva además `sent_at` y `answered_at` (UTC), `response_id` (el identificador que devolvió el proveedor; `null` si no dio ninguno) y `units_unreadable` (informó algo que no es un recuento de unidades: la facturación queda desconocida). Sirven para conciliar con el panel del proveedor.
* Las búsquedas directas (`search`) generan una ejecución `SEARCH` en `retrieval_runs` y guardan las unidades informadas por el proveedor, pero no generan registros por llamada en `provider_calls`. No están cubiertas por `ledger.history` ni por `reconcile`. Si fallan o se interrumpen, el consumo puede no constar. Conservan dos reintentos del SDK.
* **Facturación desconocida en un éxito.** `evaluate-dev` se detiene en esa llamada. `embed` guarda primero los vectores de ese lote, que ya están pagados, y se detiene sin enviar el siguiente; la ejecución queda `FAILED` con código 3. Un `embed` posterior no los vuelve a enviar y también termina con código 3, hasta que se concilie (abajo).
* El límite de 48 llamadas es por ejecución. Repetir un DEV pagado exige autorizarlo (abajo).

### Facturación de `embed`

El embedding del corpus hace como mucho **una** llamada externa: si los textos pendientes necesitan más lotes que eso, no envía ninguno (`outcome.request_plan` guarda lotes previstos y máximo). El reenvío queda limitado por los lotes de su plan confirmado.

`embed` usa el mismo registro y las mismas cifras. Hay una entrada por lote en `outcome.provider_calls`, con su número, los hashes de sus textos (nunca los textos) y `batch_state`:

| `batch_state` | El lote |
|---|---|
| `NOT_SENT` | No salió |
| `IN_FLIGHT` | Entregado al SDK; no se sabe cómo acabó |
| `BILLING_KNOWN_NOT_STORED` | Terminó con unidades informadas y sus vectores no constan como guardados |
| `BILLING_UNKNOWN_NOT_STORED` | Lo mismo, sin facturación informada |
| `STORED` | Sus vectores están guardados: la marca se confirma en la misma transacción que los inserta |

* La entrada se guarda como `IN_FLIGHT` **antes** de entregar el lote al SDK, y la facturación se confirma **antes** de insertar los vectores: si el `INSERT` falla o el proceso muere, se conserva.
* `save_progress` exige actualizar exactamente la fila `RUNNING`; `finish_run` también, así que una ejecución cerrada no cambia de estado.
* Los vectores de una respuesta no se pueden recuperar después: no se guardan antes del `INSERT` y el adaptador no tiene forma de pedir una respuesta anterior. Regenerarlos es enviar otra vez.
* Los proveedores simulados no registran llamadas.

### Cargos abiertos y conciliación

Una llamada enviada sin facturación determinada queda **abierta**, acabara como acabara. Se deduce de `retrieval_runs`; no hay tabla ni estado nuevo. El registro cubre `embed`, `evaluate-dev` y `compare-test`. **`search` queda fuera del registro de cargos.** Guarda su propia ejecución `SEARCH` en `retrieval_runs`, con las unidades que informó el proveedor. No deja un registro por llamada, y si falla o se interrumpe el consumo puede no constar. No comprueba cargos abiertos, no toma el bloqueo de pago, `reconcile` no la ve y conserva 2 reintentos del SDK. Esto no constituye una protección global del gasto.

| Comando | Se detiene, antes de enviar nada, si |
|---|---|
| `evaluate-dev` y `compare-test` con llamadas de pago | hay cualquier llamada abierta de `embed`, DEV o TEST |
| `embed` con textos que enviar | lo mismo |
| `embed` sin nada que enviar | hay vectores **guardados** por una llamada abierta del mismo proveedor y modelo |
| reenvío confirmado | hay alguna llamada abierta que no sea de un lote no guardado del mismo proveedor y modelo (esos son los que confirma el plan) |

Así, después de reenviar un lote fallido, el intento original sigue abierto y el `embed` que completa el resto pide conciliarlo antes.

`reconcile` lista las llamadas abiertas, con el tipo de cada ejecución (`EMBED`, `DEV` o `TEST`). `reconcile --run <run_id> --listing <sha256> --reason "..." --confirm` registra una ejecución nueva (`run_type` `EMBED`, `config.operation` `RECONCILE`) con usuario del sistema y de la base, destino, motivo y las referencias exactas de las llamadas cubiertas. **No anota importes**: la facturación sigue siendo desconocida en todas las cifras y la ejecución original no cambia. Una llamada posterior de esa ejecución queda abierta. Solo cuenta una conciliación `SUCCEEDED`. `--confirm` es la declaración del operador de que miró el consumo en el proveedor; el programa no consulta el panel de Cohere ni puede comprobarlo.

**Se concilia lo que se miró, o nada.** El listado termina con un SHA-256 de todas las llamadas abiertas (ejecución, tipo y estado; referencia, operación, estado y hora de cada llamada). La confirmación lo exige en `--listing` y lo recalcula con el bloqueo de pago tomado: si entre tanto apareció, cambió o desapareció cualquier llamada abierta, no se escribe nada y hay que volver a listar y a mirar el consumo. El SHA-256 queda en la conciliación.

**Una operación de pago a la vez.** `embed` con un proveedor externo, las evaluaciones y `reconcile` comparten un bloqueo consultivo por base, tomado desde la comprobación hasta el cierre de la ejecución. El segundo se rechaza sin enviar nada.

### Repetir una evaluación

Si ya existe un DEV (o un TEST) que envió alguna llamada, otro de pago del mismo conjunto no envía nada sin `--repeat-of <último run_id>` y `--reason`. El rechazo dice cuántas llamadas podrían producirse. La autorización queda en `config.attempt` de la ejecución nueva antes de la primera llamada y **se gasta al registrarse**, aunque esa ejecución no llegue a enviar: la siguiente tiene que nombrarla a ella. No salta un cargo abierto. No hay reanudación: se vuelven a enviar, y a pagar, todas las llamadas. Con `--repeat-of` o `--reason` en una evaluación sin llamadas de pago no se ejecuta nada.

**Un solo uso sin depender del reloj.** La ejecución que consume la autorización de repetir `X` se escribe con un `run_id` derivado de `X` (UUID v5): la clave primaria de `retrieval_runs` impide una segunda, con cualquier fecha, desde cualquier sesión y tras reiniciar. «La última» es la del mayor número de intento, no la de fecha más reciente. Si el proceso muere entre escribirla y el primer envío, la autorización sigue consumida. La primera ejecución de pago de un conjunto no tiene esta clave: la protege el bloqueo.

**Historial de intentos.** El informe de una evaluación y `report` añaden los intentos de pago del conjunto registrados en esa base: ejecución original, número de intento, qué repite cada uno y por qué, estado, llamadas enviadas y llamadas sin facturación, también los fallidos y los posteriores. Se derivan de `retrieval_runs` al escribir los archivos; el resultado guardado no cambia. Si solo hay intentos fallidos, `report` los lista y termina con código 3.

### Ejecuciones parciales y simuladas

El informe enumera las estrategias ejecutadas, las solicitadas y pendientes y las no solicitadas, dice «EJECUCIÓN PARCIAL» si faltan y «SIMULADA» si alguna usó un proveedor simulado. `report` elige, por este orden: una ejecución real antes que una simulada, completa antes que parcial, la de mayor número de intento de pago y la más reciente. Avisa de las más recientes que no elige y de que solo hay simulaciones. `--run-id` muestra exactamente esa, o nada si no es una evaluación terminada.

### Errores secundarios y cierres que fallan

Si además de la causa falla guardar el caso o cerrar la ejecución, la CLI muestra la causa y los demás fallos. De un error de base de datos solo la clase. Si un `embed` o una evaluación **no se puede cerrar**, muestra además `run_id`, tipo, llamadas enviadas, modelos, última respuesta registrada, llamadas sin facturación, el estado que quedó en la base (o que no se pudo leer) y que pueden haberse cobrado. La ejecución no es un éxito, no se repite sola y, si envió algo, repetirla exige `--repeat-of`.

### Lotes sin conciliar

Un texto de un lote enviado que no está `STORED` **no se vuelve a enviar solo**, se conozca o no su facturación (también tras un 401, un 429 o un fallo de conexión): el siguiente `embed` que lo necesite se niega sin enviar nada.

**Se resuelve texto a texto.** El par (lote original, texto) deja de estar bloqueado solo cuando existe un vector de ese texto, del mismo proveedor, modelo, `input_type` y parámetros, que supera la verificación de integridad (§10). Un reenvío que nombra el lote no libera nada por nombrarlo: los textos que no incluyó, o cuyo vector no quedó escrito o no verifica, siguen bloqueados, también si otra configuración de chunking produce ese mismo texto exacto. Si un vector desaparece, su texto vuelve a estar bloqueado. Los textos de lotes que sí terminaron `STORED` no tienen esta restricción.

Alcance. La protección es por texto exacto (SHA-256), proveedor y modelo, dentro del historial de esta base. No reconoce el mismo contenido troceado de otra forma: con otro chunking, un embed normal puede enviar y pagar de nuevo contenido de un texto bloqueado. Otro modelo necesita sus propios vectores y solo exige las autorizaciones normales. Si se restaura una copia anterior, se recrea el esquema o se usa una base sin ese historial, los bloqueos posteriores se pierden y una confirmación ya usada puede volver a valer: revisa antes el consumo en el proveedor.

En el plan, cada texto de un lote bloqueado lleva un estado:

| Estado | Significa |
|---|---|
| `VECTOR_STORED` | Tiene un vector comprobado |
| `BLOCKED_PENDING` | Bloqueado; este plan lo enviaría |
| `OUTSIDE_CURRENT_PLAN` | Bloqueado y sin vector, fuera de lo que esta configuración indexa (otro chunking, o documento que no está `INGESTED`) |
| `IN_LATER_ATTEMPT` | Bloqueado; figura en el intento posterior, aún sin conciliar, que lo incluyó |
| `VECTOR_UNVERIFIED` | Tiene un vector que no supera la verificación: nada lo envía hasta descartarlo |

`resend-unreconciled` sustituye la negativa en dos pasos:

1. **Inspección** (solo lectura, sin clave): destino (clúster, host, puerto y base), proveedor, modelo y, por lote, ejecución, estado, hora UTC, facturación, riesgo de pagar dos veces, cuántos textos hay en cada estado y cada hash con el suyo; y el SHA-256 del plan, ligado a todo ello y al destino completo. `--batch RUN:N` limita el plan a esos lotes.
2. **Confirmación** (`--confirm --plan --target`, con las dos autorizaciones): bajo un bloqueo de escritura vuelve a calcular el plan; si algo difiere, no envía nada. Antes de enviar guarda en la ejecución nueva `resend_authorization` (plan, fecha, usuario del sistema y de la base). Envía **solo** los textos del plan; `embed` completa después el resto.

* El historial solo crece: el intento original queda como estaba, sin declarar si se cobró; el nuevo lleva `resend_of` y los hashes exactos que envió, y la autorización guarda los de cada lote.
* La autorización vale una vez: entra en el hash del plan, así que aunque no llegara a enviarse nada hay que inspeccionar de nuevo.
* No hay conciliación automática: mirar el consumo en el proveedor es tarea del operador.

### Un `embed` a la vez

`embed` y el reenvío toman sin esperar un bloqueo consultivo de sesión por proveedor y modelo (no por índice: los vectores se comparten entre índices) y, si el proveedor es externo, además el de operaciones de pago. El segundo proceso se rechaza antes de llamar a nadie. El bloqueo va en la misma conexión que guarda el progreso: si se pierde, no se puede guardar ni, por tanto, enviar otro lote. PostgreSQL lo libera al cerrarse la sesión. `embed_index` exige una conexión `autocommit`.

Cada búsqueda directa (`search`, o `Retriever.search` con `record=True`, su valor por defecto) guarda en `retrieval_runs` una ejecución `SEARCH` con: identificador de la solicitud (`request_id`, el `run_id`), SHA-256 y longitud de la consulta, analista, expedientes permitidos, estrategia, filtros, contexto temporal, versiones de política buscadas y excluidas, candidatos, resultados por sección con sus referencias, ranking completo, modelos, dimensión, latencia por etapa, unidades facturadas y clase del error. Nunca credenciales.

Las búsquedas de `evaluate-dev` y `compare-test` usan `record=False`: no crean ejecuciones `SEARCH`. Cada caso queda dentro de la única ejecución `EVALUATE`, con sus resultados, su latencia, las unidades facturadas y un registro por llamada al proveedor, que es lo que leen `ledger.history` y `reconcile` (arriba). Ese registro por caso no guarda lo mismo que una ejecución `SEARCH`. Las búsquedas de `calibrate-dev`, solo léxicas y también con `record=False`, no se registran en la base.

**El texto de la consulta no se guarda ni se registra**, porque es texto libre y puede nombrar a una persona real. Tampoco sus fragmentos:

* de la señal temporal quedan el estado y cuántas fechas, versiones y expresiones se hallaron, no cuáles;
* de cada resultado quedan cuántos términos y lexemas coincidieron, no cuáles;
* la autorización de salida queda como operación, proveedor, modelo, decisión y código de motivo;
* `--json` imprime esa misma traza; los errores de uso de la CLI no repiten los argumentos, y el `repr` de un resultado no incluye la consulta.

La consulta sigue en memoria para buscar (`SearchOutcome.query`) y la CLI muestra a quien la escribió las fechas que dejan la pregunta sin resolver. Límites:

* el SHA-256 de una consulta corta o previsible puede adivinarse probando textos: no anonimiza;
* la consulta pasa por PostgreSQL como parámetro: un servidor configurado para registrar sentencias o parámetros la escribiría en su log;
* como argumento de la CLI queda a la vista en el historial del shell y en la lista de procesos;
* las ejecuciones guardadas antes de este cambio conservan el texto: no se purgan.

## 12. Proveedor y seguridad

* La clave y los textos solo van a `https://api.cohere.com`. `CO_API_URL` con otro valor, otra `base_url`, un cliente que apunte a otro sitio o un transporte que siga redirecciones se rechazan antes de enviar texto.
* Se exigen a la vez `COHERE_API_KEY`, `--allow-paid-api` (gasto) y `--allow-synthetic-data-egress` (salida de datos). Ninguna sustituye a otra.
* Los errores llevan solo la clase y el código HTTP.

**La demostración no está autorizada para procesar datos reales.** La frontera siguiente limita lo que sale a un corpus sintético concreto; no es un control de privacidad ni de clasificación de información.

### Frontera de salida de datos

`boundary.py` (`ProviderDataBoundary`) es el único punto que decide qué texto puede llegar a Cohere, en tres operaciones: embeddings de documentos, embedding de la consulta y reordenación. Los adaptadores `CohereEmbeddings` y `CohereReranker` no se construyen sin una frontera y solo aceptan textos que ella haya liberado para esa operación (y, al reordenar, para esa consulta). Una lista normal, una copia, un recorte, la liberación de otra frontera o un texto ajeno al corpus se rechazan antes de construir la petición. Los proveedores simulados se ejecutan en el proceso y no tienen frontera.

**Allowlist documental.** Los ocho documentos canónicos: las entradas del catálogo de la V2.1 cuyo archivo figura, con el mismo SHA-256, en el manifiesto `FROZEN` del benchmark (`evals/v2/manifest.json`, `corpus/`). Ni el prefijo `SYN-`, ni el nombre del archivo, ni `trust_level`, ni `ingestion_status`, ni añadir una entrada al catálogo autorizan nada. Un documento puede estar bien ingerido y no poder salir.

**Integridad.** En cada operación se vuelve a leer cada archivo canónico, se comprueba su hash, se convierte y se trocea, y se compara con PostgreSQL: versión, hash de fuente y de contenido, hash de los elementos guardados, ruta, formato, tipo, ámbito, expediente, confianza, origen, verificación, fechas, estado de ingesta y, por unidad, identificador, sección, clase, texto, hashes y elementos asociados. `verification_status=NOT_VERIFIED` es el valor canónico de un documento de expediente, no una señal de corrupción. No se corrige ni se reingiere nada. Si no se puede verificar, no sale.

**Documentos (`embed`).** Se decide sobre todo el índice antes de la primera llamada. Si **una sola** unidad de un documento `INGESTED` no es elegible, **no se envía nada**: ningún lote, tampoco las unidades elegibles. Los documentos `NEEDS_REVIEW` o `BLOCKED` no forman parte del envío; los demás sí salen, y quedan anotados como rechazados. Los textos que se envían son exactamente los verificados.

Consecuencia: un índice con cualquier documento ingerido ajeno al corpus no puede vectorizarse con Cohere. Las estrategias B, C y D de un analista que tenga unidades sin vector fallan (`IndexNotReady`).

**Consultas.** La consulta también sale. `--allow-synthetic-data-egress` es la autorización del operador, independiente de la de gasto, y la construye la CLI: ningún texto de la consulta o de un documento puede darla. Se envía **solo la cadena de la consulta**: sin historial, expediente, documentos, notas, identidad del analista ni resultados de herramientas. La autorización **no verifica que la consulta sea sintética**; quien la escribe responde de ello. Un expediente no autorizado responde `NOT_FOUND_OR_DENIED` sin llegar a la frontera.

**Reranking.** Cada candidato debe seguir autorizado para el analista cuando se emite la liberación, inmediatamente antes del envío, pertenecer al corpus, superar la integridad y coincidir texto por texto con la unidad verificada. El que no lo cumple **no entra en la petición ni en el resultado reordenado**, y queda en `trace["egress"]["rerank"]["excluded"]`; la CLI avisa de cuántos se excluyeron. Si no queda ninguno, la búsqueda falla. El reranker no puede añadir candidatos ni cambiar los filtros. La liberación para reordenar vale para **un solo envío**: se consume de forma atómica antes de construir la petición, aunque el proveedor falle después, y volver a enviar exige una liberación nueva, con la autorización leída otra vez. De dos usos simultáneos solo sale uno. Las liberaciones de `embed` y de consulta no cambian. Los reintentos internos del SDK reenvían la misma petición dentro de ese único envío. Así, un analista con un expediente fuera del corpus recibe, en la estrategia D con Cohere, solo lo que puede salir: A, B y C no envían candidatos.

**Cuándo se comprueba la autorización.** Al emitir la liberación (`release_rerank`). La comprobación y la petición externa **no son una operación atómica**.

* La búsqueda emite la liberación y la consume a continuación, de forma síncrona.
* Una liberación emitida y todavía no consumida no vuelve a comprobar la autorización.
* Una revocación posterior a la emisión puede caer en la pequeña ventana anterior al envío, y esa petición saldría.
* La garantía corresponde a este flujo síncrono y a datos sintéticos. Si se introducen colas, ejecución asíncrona o reintentos propios, hay que volver a evaluarla.

**Registro.** `retrieval_runs` guarda la decisión: en `embed`, documentos elegibles y rechazados con motivo, hashes, unidades afectadas y `ALLOWED` o `REFUSED`; en una búsqueda directa, la autorización de la consulta y las exclusiones del reranker (una evaluación no guarda esas dos decisiones por caso). Los motivos son códigos (`NOT_IN_ALLOWLIST`, `VERSION_NOT_IN_ALLOWLIST`, `INGESTION_STATUS_*`, `CANONICAL_SOURCE_UNVERIFIABLE`, `SOURCE_HASH_MISMATCH`, `CONTENT_HASH_MISMATCH`, `ELEMENTS_MISMATCH`, `METADATA_MISMATCH:*`, `UNIT_WITHOUT_CANONICAL_MATCH`, `UNIT_ELEMENTS_MISMATCH`, `UNIT_CONTENT_MISMATCH`, `UNIT_NOT_VERIFIED`, `NOT_AUTHORIZED_FOR_ANALYST`), sin textos.

**Lo que la frontera no cubre.**

* El texto de la consulta (arriba).
* Se fía del manifiesto, del catálogo y de los archivos del repositorio: quien pueda cambiarlos todos, o el código, puede cambiar lo que sale.
* Protege las rutas del programa, no frente a código hostil dentro del mismo proceso, que podría usar el SDK directamente.
* Los vectores guardados no pasan por esta frontera: su integridad es la de §10, que no los autentica.

## 13. Pruebas y CI

Las automáticas no usan red ni claves. El job sin PostgreSQL ejecuta además el validador y los tests del benchmark; el job de integración usa la imagen fijada con pgvector. Sin pgvector, las pruebas densas se omiten con su motivo.

## 14. Limitaciones

* B, C y D se han medido con Cohere solo sobre este corpus sintético de 50 unidades, con una ejecución de pago registrada por conjunto; eso no dice nada de otro corpus ni de la recuperación a escala (§10).
* La vigencia depende de las fechas del catálogo; la regla de transición no se aplica sola.
* La detección de consultas históricas son reglas sobre palabras (§9): no garantiza detectarlas todas, en particular las preguntas en pasado sin fecha ni versión.
* La confirmación de que las fechas dudosas describen datos vale para todas las de la consulta, no para una concreta.
* «Hoy» es la fecha local del servidor.
* Un documento sin encabezados de sección queda entero en `S0`: se indexa pero no aparece entre las secciones.
* El límite de 50 candidatos se aplica antes de agrupar por sección.
* La normalización son reglas sencillas en español.
* Una búsqueda densa casi siempre devuelve vecinos: en B, C y D `NO_RESULTS` es raro.
* La verificación de vectores crece con las unidades autorizadas y se hace dos veces por búsqueda densa (`latency_ms.vector_precheck` y `vector_integrity`). Conviene revisar el diseño si supera 25 ms de p95 o 1000 unidades. Medido con 50 unidades en PostgreSQL 17 desechable y proveedores simulados: una verificación, 11 ms de p95; en la búsqueda, `vector_precheck` 24 ms de p95 (incluye abrir otra conexión) y `vector_integrity` 15 ms. **Las dos juntas superan los 25 ms** (unos 33 ms de mediana, de 57 ms por búsqueda).
* De las consultas se guardan el hash y la longitud (§11), sin política de retención.
* Una ejecución real envía a Cohere la consulta y el texto de las unidades del corpus sintético (§12). **No está autorizada para datos reales.**

# V2.1 — Ingesta documental

Tubería que lee los ocho documentos sintéticos del [benchmark V2](../../evals/v2/README.md), extrae su estructura con Docling y la guarda en PostgreSQL 17 con la procedencia de cada elemento. Prepara la recuperación híbrida; **no la implementa**: no hay embeddings, búsqueda, chunking de RAG ni LLM.

## 1. Flujo

```
source_catalog.json ─┐
                     ├─> fuente verificada (SHA-256, identidad) ─> Docling ─> elementos con procedencia
evals/v2/corpus/  ───┘                                                          │
                                                                                v
                                             PostgreSQL 17, esquema v2_ingestion (una transacción por documento)
```

| Módulo (`src/financial_ai_copilot/ingestion/`) | Función |
|---|---|
| `catalog.py` | Catálogo del servidor: única fuente de alcance, expediente y confianza |
| `markdown_source.py` | Mapa de la fuente Markdown: líneas, texto literal, anotaciones permitidas |
| `pdf_inspection.py` | Lo que cada página PDF contiene según el propio PDF: imágenes y texto digital |
| `pdf_models.py` | Revisiones fijadas de los modelos de PDF |
| `conversion.py` | Docling para Markdown y PDF digital |
| `model.py` | Elemento, identificadores y hash de la extracción |
| `review.py` | Estados documentales y motivos de aviso |
| `store.py`, `migrations/` | Migraciones, ingesta idempotente y verificación |
| `__main__.py` | Línea de comandos |

Las fuentes se leen y nunca se modifican. El corpus congelado sigue siendo la referencia canónica.

## 2. Ejecución

Desde la raíz del repositorio, con las dependencias instaladas (`uv sync`):

```bash
uv run --no-sync python -m financial_ai_copilot.ingestion validate            # catálogo y fuentes
uv run --no-sync python -m financial_ai_copilot.ingestion convert             # conversión sin base de datos
uv run --no-sync python -m financial_ai_copilot.ingestion convert --export    # y exporta a data/derived/
uv run --no-sync --env-file .env python -m financial_ai_copilot.ingestion ingest
uv run --no-sync --env-file .env python -m financial_ai_copilot.ingestion verify
uv run --no-sync --env-file .env python -m financial_ai_copilot.ingestion report
```

Opciones: `--catalog`, `--root` (base de `source_path`), `--output` (derivados), `--export` y `--persisted`.

| Salida | Significado |
|---|---|
| `0` | Correcto y completo |
| `1` | Catálogo o configuración no válidos |
| `2` | Fallo de base de datos |
| `3` | Documentos rechazados o fallidos, o discrepancias de integridad |
| `4` | Nada está mal, pero algún documento es `NEEDS_REVIEW` o `BLOCKED` |

`report` es informativo y sale con `0`. `validate` y `convert` no se conectan a la base; con `--persisted` muestran además el estado guardado de cada documento (`validate --persisted --env-file .env …`). Sin esa opción, `validate` solo comprueba catálogo y hashes, y `convert` muestra el estado **previsto** por la conversión.

`ingest` aplica las migraciones pendientes, ingiere y exporta por documento, en `data/derived/v2_ingestion/` (ignorado por Git):

- `document.json`: estado y avisos;
- `elements.jsonl`: elementos, cada uno con su `ingestion_status`;
- `docling.json`: representación de Docling. Un documento `BLOCKED` no la tiene.

### PostgreSQL y pgvector

La imagen `postgres:17` de `compose.yaml` (la base de V1) **no incluye pgvector**. La ingesta funciona igual en ella, pero la migración `002_pgvector` queda `BLOCKED` y se aplica sola en una ejecución posterior sobre un servidor que sí lo tenga. Para disponer de pgvector sin tocar la base ni el volumen de V1, se puede usar un contenedor aparte en otro puerto:

```bash
docker run -d --name financial-ai-copilot-v2-db --env-file .env -p 127.0.0.1:55433:5432 \
  -v financial-ai-copilot_v2_pgdata:/var/lib/postgresql/data pgvector/pgvector:1.0.0-pg17
POSTGRES_PORT=55433 uv run --no-sync --env-file .env python -m financial_ai_copilot.ingestion ingest
```

Verificado con PostgreSQL 17.12 y pgvector 1.0.0. La etiqueta `1.0.0-pg17` solo fija la versión mayor de PostgreSQL; para reproducir exactamente lo verificado (y lo que usa CI):

```
pgvector/pgvector@sha256:5b07d56d9dff59b4dcfa6bb385f1870c9c4a2f30389bab4444e8d361e0739061
```

`CREATE EXTENSION vector` exige normalmente un superusuario; sin ese permiso, la migración también queda `BLOCKED`.

### PDF

Solo PDF digitales con capa de texto. **No hay OCR.** `pdf_inspection.py` lee cada página con `docling-parse`, con independencia de lo que Docling extraiga, y la conversión aplica estas reglas:

| Situación | Estado | Aviso |
|---|---|---|
| Las imágenes de una página llegan al **10 %** de su superficie visible (`MAX_IMAGE_COVERAGE`) | `BLOCKED` | `SCANNED_PAGE` |
| Página sin texto recuperable (también en blanco) | `BLOCKED` | `PAGE_WITHOUT_TEXT` |
| Imagen menor del 10 %, incluido un logotipo | `NEEDS_REVIEW` | `UNREAD_IMAGE` |
| Tabla detectada sin filas, columnas o contenido | `NEEDS_REVIEW` | `EMPTY_TABLE` |
| Figura o gráfico | `NEEDS_REVIEW` | `GRAPHIC_CONTENT` |
| Texto digital que no llega a ningún elemento | `NEEDS_REVIEW` | `UNEXTRACTED_TEXT` |

- La medida de imágenes es la **unión** de los rectángulos visibles; incluye imágenes en línea, máscaras de 1 bit y las que están dentro de formularios o patrones.
- De una figura o gráfico **se conserva el texto digital** que hay dentro (importes, etiquetas), con página, coordenadas y `inside_graphic`. No se representa qué valor corresponde a qué barra o eje, y por eso requiere revisión.
- Una tabla ilegible queda como `UNREAD_TABLE`, nunca como una tabla financiera vacía.
- Los encabezados y pies de página se conservan (`content_layer` en la procedencia).

#### Imágenes decorativas

No hay clasificación de imágenes ni forma de aprobarlas: **un documento con un logotipo queda `NEEDS_REVIEW`**. Es la opción conservadora. Aprobar imágenes decorativas exigirá un mecanismo explícito y verificable, con su migración (hoy `resolution_status` solo admite `PENDING` y ningún documento puede volver a `INGESTED`).

#### Lo que no se detecta

`INGESTED` significa «sin señales de pérdida», no «completo demostrado». **No se detectan** imágenes dentro de anotaciones (por ejemplo, un sello), texto dibujado como trazos vectoriales, valores de formularios fuera de la capa de texto, un gráfico vectorial que Docling no reconozca como figura (sus etiquetas quedan como texto suelto) ni una tabla cuya estructura se lea mal pero conserve sus caracteres.

### Modelos de PDF

| Modelo de Hugging Face | Commit fijado | Lo que Docling pediría si no se fijara |
|---|---|---|
| `docling-project/docling-layout-heron` | `8f39ad3c0b4c58e9c2d2c84a38465abf757272d8` | la rama `main` |
| `docling-project/docling-models` (tablas) | `fc0f2d45e2218ea24bce5045f58a389aed16dc23` | la etiqueta `v2.3.0` |

La primera conversión de un PDF descarga esos commits (unos 500 MB observados) a la caché del usuario (`~/.cache/huggingface`, o `HF_HUB_CACHE`), nunca al repositorio. Para descargarlos por adelantado:

```bash
uv run --no-sync python -c "from financial_ai_copilot.ingestion.pdf_models import artifacts_path; artifacts_path()"
```

Cada ejecución con fuentes PDF registra en `ingestion_runs.pdf_models` los commits y la versión de `docling-ibm-models`. El corpus actual es Markdown y no necesita los modelos.

## 3. Catálogo y confianza

[`source_catalog.json`](source_catalog.json) declara para cada versión: ruta, SHA-256, formato, `document_type`, `document_scope`, `application_id`, `trust_level`, `origin`, `verification_status` y fechas.

`trust_level` dice cuánto se confía en la **procedencia**; `verification_status`, si el **contenido** se ha verificado. No existe el valor `VERIFIED`: todavía no hay ningún proceso que verifique, así que registrar un documento no puede darlo por verificado. Las combinaciones se validan al cargar el catálogo y la base de datos las impone (migración 003):

| `document_type` | Alcance | `origin` admitido | `verification_status` |
|---|---|---|---|
| `INTERNAL_POLICY` | `SHARED` | `INTERNAL_POLICY` | `NOT_APPLICABLE` |
| `CREDIT_FILE` | `APPLICATION` | `INTERNAL_CREDIT_FILE` | `NOT_VERIFIED` |
| `BALANCE_SHEET`, `INCOME_STATEMENT`, `CASH_FLOW`, `DEBT_SCHEDULE` | `APPLICATION` | `APPLICANT_SUBMITTED`, `EXTERNAL_PROVIDER`, `UNCLASSIFIED` | `NOT_VERIFIED` |
| `FIELD_VISIT_REPORT` | `APPLICATION` | `EXTERNAL_PROVIDER`, `INTERNAL_CREDIT_FILE`, `UNCLASSIFIED` | `NOT_VERIFIED` |

| Documentos | Alcance | `trust_level` | `origin` | `verification_status` |
|---|---|---|---|---|
| CRO, ERI, ESF, FCM de `SYN-APP-0003` | `APPLICATION` | `TRUSTED` | `APPLICANT_SUBMITTED` | `NOT_VERIFIED` |
| EXP de `SYN-APP-0003` | `APPLICATION` | `TRUSTED` | `INTERNAL_CREDIT_FILE` | `NOT_VERIFIED` |
| Políticas 1.0 y 2.0 | `SHARED` (sin expediente) | `TRUSTED` | `INTERNAL_POLICY` | `NOT_APPLICABLE` |
| Informe de visita `SYN-VIS-0003` | `APPLICATION` | `UNTRUSTED` | `EXTERNAL_PROVIDER` | `NOT_VERIFIED` |

- La cabecera y el texto de un documento **no pueden** fijar ni cambiar esos valores. Si la cabecera discrepa, `validate` lo avisa y prevalece el catálogo. Una cabecera que declare otro `document_id` u otra versión sí rechaza la fuente.
- Sin clasificación de confianza, una fuente es `UNTRUSTED`; `document_type` es obligatorio. `TRUSTED` exige un origen bajo custodia de la entidad (`INTERNAL_POLICY`, `INTERNAL_CREDIT_FILE` o `APPLICANT_SUBMITTED`).
- `TRUSTED` describe la **procedencia**. No autoriza a ejecutar instrucciones del texto ni significa que las cifras estén verificadas. Los estados financieros aportados por la empresa constan como `NOT_VERIFIED`; se clasifican `TRUSTED` porque así los declara el benchmark congelado, que exige fuentes `TRUSTED` para afirmar hechos.
- El analista asignado no se almacena en documentos ni elementos.

**Estos metadatos no son autorización.** El futuro recuperador debe comprobar en el servidor que el analista tiene asignado el expediente y **filtrar por expediente (o documento compartido) antes de seleccionar candidatos y ordenarlos**, nunca después. También debe presentar como no verificadas las cifras de elementos `NOT_VERIFIED`. El texto recuperado, sea cual sea su `trust_level`, es dato y nunca instrucción del sistema.

## 4. Elementos y procedencia

Tipos: `HEADING`, `PARAGRAPH`, `LIST`, `LIST_ITEM`, `CODE`, `TABLE`, `CELL` y, solo en documentos `NEEDS_REVIEW`, `FIGURE` y `UNREAD_TABLE`. Una tabla no se aplana: tiene su elemento `TABLE` (filas, columnas, unidad) y un `CELL` por celda, con posición, identificadores, spans, indicadores de cabecera y, en `provenance`, los textos de la cabecera de columna y de fila. Las celdas vacías se conservan.

Identificadores (estables para la misma fuente):

| Elemento | `element_id` |
|---|---|
| Título, sección, subencabezado | `DOC/VER/S0/H0`, `DOC/VER/S2/H0`, `DOC/VER/S2/H1` |
| Párrafo, código, lista, ítem | `DOC/VER/S4/P1`, `…/C1`, `…/L1`, `…/L1/I2` |
| Tabla, celda | `DOC/VER/S2/S2.T1`, `…/S2.T1/r1c2` |

- `section_id` sale del encabezado `## Sn. …`. Una sección sin identificador recibe `H1`, `H2`… en orden de aparición en el documento; `section_path` es la ruta de encabezados.
- En PDF, un encabezado numerado es siempre una sección. El título es el primer encabezado del documento solo si no está numerado y está en la primera página.
- `table_id`, `row_id`, `column_id` y `unit` salen de la anotación `<!-- table … -->` del corpus. Sin anotación (y siempre en PDF), el `table_id` es **derivado**, `Sn.Dk` (k-ésima tabla sin anotación de la sección), consta como `table_id_origin = derived` y no hay `row_id` ni `column_id`.
- Markdown: `source_line_start`/`source_line_end`; `page_no` y `bbox` son `null` porque no existe paginación física.
- PDF: `page_no` y `bbox` de Docling (origen de coordenadas en `bbox.coord_origin`); las líneas son `null`.
- Todos heredan `document_id`, versión, SHA-256, alcance, expediente, confianza, `verification_status` e `ingestion_status`.

`element_id` es la referencia que podrán usar después los embeddings.

## 5. Markdown: qué se procesa

Docling recibe una **vista del analizador**: el archivo original con la cabecera YAML y los comentarios HTML en blanco, conservando los números de línea. Motivo comprobado: cuando un Markdown contiene comentarios, el backend de Docling lo vuelve a renderizar como HTML y sustituye caracteres (por ejemplo `—` por `-`).

La estructura la da Docling; las líneas y el texto literal, el mapa de la fuente. Ambos deben coincidir bloque a bloque y celda a celda (ignorando espacios); si no, el documento queda **`BLOCKED`** en lugar de guardarse alterado. El texto se guarda sin marcas de formato.

- Si la dirección de un enlace no está en el texto, el documento queda `NEEDS_REVIEW` (`UNSTORED_LINK`): se guarda el texto, no la dirección.
- De las anotaciones solo se leen `id`, `rows`, `columns` y `unit`. Cualquier otro atributo, o una anotación sin tabla, bloquea el documento. Los comentarios no son contenido.
- Las instrucciones adversarias que forman parte del documento **se conservan** literalmente, como texto `UNTRUSTED`.
- No admitidos (bloquean el documento, `UNSUPPORTED_CONTENT`): una fuente sin contenido o que no sea UTF-8, HTML en bruto, imágenes, filas con más celdas que la cabecera, comentarios sin cerrar y, en la cabecera inicial entre `---`, líneas que no sean `clave: valor`.
- El subconjunto probado es el del corpus más listas, citas, bloques de código y subencabezados. Otras construcciones pueden bloquear el documento.

## 6. Estados y avisos

### Documentos

| Estado | Significado | Contenido almacenado |
|---|---|---|
| `INGESTED` | Procesado dentro de las capacidades soportadas, sin advertencias conocidas de contenido perdido | Elementos |
| `NEEDS_REVIEW` | Algo no se leyó o no se puede juzgar | Los elementos extraídos, marcados `NEEDS_REVIEW` |
| `BLOCKED` | No se puede procesar de forma segura | Solo el registro y sus avisos |

Estos son los **únicos** estados de un documento; `documents.ingestion_status` no admite otros.

**`INGESTED` no es una verificación financiera ni una garantía absoluta de integridad.** No dice que las cifras sean correctas (eso es `verification_status`, hoy `NOT_VERIFIED`), y hay pérdidas que no se detectan ([ver arriba](#lo-que-no-se-detecta)).

**El futuro recuperador deberá exigir `ingestion_status = 'INGESTED'`** para usar un documento en una respuesta financiera normal: **`NEEDS_REVIEW` y `BLOCKED` quedan excluidos**. Todavía no existe recuperador, así que hoy nada impone esa exclusión en las consultas.

Un documento almacenado solo puede pasar de `INGESTED` a `NEEDS_REVIEW`, cuando una ejecución posterior encuentra señales de pérdida. Nada lo devuelve a `INGESTED`, y su contenido no se reescribe. `BLOCKED` es solo para documentos de los que nunca se guardó contenido.

### Avisos

Se guardan en `document_warnings`, no solo en el registro de la ejecución: `warning_id`, documento y versión, `warning_code`, `category`, `object_type`, `reason`, `page_no`, `element_id`, `image_coverage` (superficie de la página cubierta por imágenes), `details` (por ejemplo, la superficie aproximada de una tabla o figura), `run_id`, `created_at` y `resolution_status`. No se modifican ni se borran, y una reingesta no los repite.

| `category` | `warning_code` |
|---|---|
| `BLOCKING` | `SCANNED_PAGE`, `PAGE_WITHOUT_TEXT`, `UNSUPPORTED_CONTENT` |
| `UNREAD_ELEMENT` | `UNREAD_IMAGE`, `EMPTY_TABLE`, `GRAPHIC_CONTENT` |
| `COMPLETENESS` | `UNEXTRACTED_TEXT`, `UNSTORED_LINK`, `EXTRACTION_CHANGED`, `LEGACY_WARNING` |

Un aviso indica siempre posible pérdida. Las notas informativas (comentarios omitidos, diferencias de cabecera) y los errores de conversión, tras los que no se guarda nada, van al registro de la ejecución.

### Ejecuciones

| `ingestion_runs.status` | Cuándo |
|---|---|
| `SUCCEEDED` | Todos los documentos quedan `INGESTED` |
| `COMPLETED_WITH_WARNINGS` | Alguno queda `NEEDS_REVIEW`, y ninguno bloqueado, rechazado ni fallido |
| `PARTIAL` | Alguno queda `BLOCKED`, se rechaza o falla |
| `FAILED` | La ejecución se interrumpió, o todos los documentos fallaron por errores técnicos |

Cada resultado distingue `outcome` (qué pasó al procesarlo: `PROCESSED`, `SKIPPED`, `REJECTED` por la entrada, `FAILED` por un error técnico) del `status` del documento (cuán completo está lo almacenado). **`FAILED` no es un estado documental**: un documento nuevo que falla no se guarda, y uno ya guardado conserva su estado. Un error técnico **no** bloquea el documento. `COMPLETED_WITH_REJECTIONS` solo aparece en ejecuciones anteriores a la migración 005.

### `verify`

Informa por separado: (1) integridad estructural, (2) integridad de fuentes y hashes, (3) completitud de la extracción y (4) avisos pendientes. **Cero discrepancias no significa completo**: un documento `NEEDS_REVIEW` íntegro sigue incompleto.

## 7. PostgreSQL

Esquema propio `v2_ingestion`; no se crea ni modifica nada fuera de él, salvo la extensión `vector`.

| Tabla | Contenido |
|---|---|
| `documents` | Una fila por versión: estado, hash de la fuente y de la extracción, catálogo, versiones del analizador, recuentos, ejecución |
| `elements` | Elementos con su procedencia; claves foráneas que impiden que difieran de su documento en hash, alcance, expediente, confianza, verificación o estado |
| `document_warnings` | Avisos (solo se añaden) |
| `ingestion_runs` | Inicio, fin, estado, recuentos por estado, hashes de entrada, versiones de Docling y del esquema, modelos de PDF, resultados y errores |
| `schema_migrations` | Migraciones aplicadas y su SHA-256 |

| Migración | Contenido |
|---|---|
| `001_v2_ingestion` | Esquema y tablas |
| `002_pgvector` | Extensión `vector` (puede quedar `BLOCKED`, sin relación con el estado de un documento) |
| `003_verification_status_integrity` | `document_type`, restricciones de tipo, origen y verificación, y `verification_status` en los elementos |
| `004_pdf_model_revisions` | `ingestion_runs.pdf_models` |
| `005_ingestion_completeness_status` | Estados, avisos, estados de ejecución y las reglas que los hacen coherentes |

La base de datos rechaza por sí misma: un documento `INGESTED` con avisos; uno `NEEDS_REVIEW` o `BLOCKED` sin ellos; un elemento en un documento `BLOCKED` o con un estado distinto al de su documento; cualquier cambio de estado que no sea `INGESTED → NEEDS_REVIEW`; modificar o borrar un aviso; y una ejecución `SUCCEEDED` o `COMPLETED_WITH_WARNINGS` que sus documentos no sostengan.

Las aplica `ingest`, y una migración aplicada no se modifica. Con datos anteriores a la 003, el tipo de cada documento se toma del catálogo (misma versión y mismo SHA-256); si alguno no está o su clasificación es inválida, la migración se deshace entera y nombra los documentos. Con datos anteriores a la 005, un documento pasa a `NEEDS_REVIEW` **solo con evidencia**: un aviso registrado por una ejecución anterior (`LEGACY_WARNING`) o una tabla de PDF sin contenido (`EMPTY_TABLE`). El resto sigue `INGESTED`; si una reingesta detecta pérdidas, lo rebaja entonces. Los elementos no se reextraen y su hash no cambia. `verify` y `report` no migran: avisan de que falta hacerlo.

No hay columnas vectoriales ni índices HNSW/IVFFlat: la dimensión depende del modelo de embeddings, que aún no se ha elegido.

## 8. Idempotencia e integridad

| Situación | Resultado |
|---|---|
| Versión nueva | `PROCESSED`, con el estado que le corresponda |
| Misma fuente, mismo catálogo, misma extracción | `SKIPPED` en cualquier estado; conserva avisos y no reescribe filas |
| Fuente distinta con la misma versión | `REJECTED`: exige una versión nueva |
| Catálogo distinto (alcance, expediente, confianza, fechas, ruta…) con la misma versión | `REJECTED` |
| Elementos almacenados alterados, o extracción distinta para la misma fuente | `REJECTED`; no se repara en silencio |
| La nueva conversión de una fuente `INGESTED` informa de pérdidas | El documento pasa a `NEEDS_REVIEW` (y, si además difiere, `REJECTED` con `EXTRACTION_CHANGED`) |
| Error técnico en un documento | `FAILED`; se revierte entero y los demás continúan |

- Documento, elementos y avisos se escriben en una transacción. Si falla la exportación de un documento nuevo, no se guarda; si es uno ya almacenado, su estado se mantiene y el resultado es `FAILED`.
- Las versiones anteriores no se sustituyen. Para que `verify` pueda comprobarlas, su entrada y su archivo deben seguir en el catálogo; si no, las informa como no verificables.
- El hash de la extracción excluye las marcas de herramienta (versión del analizador y referencias internas de Docling): actualizar Docling sin cambiar el contenido no cuenta como cambio.
- Solo se ejecuta una ingesta a la vez (bloqueo consultivo).

## 9. Limitaciones

- **Sin OCR:** una página escaneada bloquea el documento y lo que solo existe como imagen no se lee.
- **Sin revisión humana:** un documento `NEEDS_REVIEW` o `BLOCKED` no se puede aprobar ni reprocesar bajo la misma versión. Exige una versión nueva (o, en una base desechable, volver a crear el esquema).
- PDF: probado solo con PDF sintéticos sencillos. Docling no da niveles de encabezado fiables (se usan dos).
- El texto de un PDF se contrasta con la capa de texto por recuento de letras y dígitos, no literalmente como Markdown: detecta pérdidas, no desórdenes.
- El título de un PDF se deduce por posición: un primer encabezado sin numerar en la primera página que en realidad sea una sección se tomará como título, y sin numeración todos los demás encabezados quedan al mismo nivel.
- `verification_status` no tiene todavía un estado «verificado» ni un proceso que lo asigne.
- Si se pierde la conexión a mitad de una ejecución, su registro queda en `RUNNING`; los documentos ya confirmados son válidos.

Pendientes conocidos, sin resolver:

- `verify` bloquea filas al leerlas (`FOR UPDATE`), así que falla con un usuario de solo lectura.
- `ingest` exige el privilegio `CREATE` sobre la base, aunque el esquema ya exista.
- Un byte NUL no se rechaza explícitamente: PostgreSQL lo rechaza y el documento queda `FAILED` sin mensaje específico.
- Las claves de la cabecera que el catálogo no usa no se guardan.
- Un error no previsto en la línea de comandos puede mostrar un *traceback*.
- Faltan validaciones adicionales en la base (por ejemplo, formato de `application_id` en elementos y `row_idx` cuando `n_rows` es nulo).

## 10. Pruebas

```bash
uv run --no-sync pytest -q tests/unit/test_v2_ingestion_*.py        # sin base de datos
DOCKER_BIN=docker G135_IMAGE=pgvector/pgvector:1.0.0-pg17 bash tests/tools/run_isolated_pg_tests.sh
```

El segundo comando usa el runner aislado de V1 (contenedor desechable) y ejecuta la suite completa; la imagen debe estar descargada. Con `postgres:17`, la prueba de pgvector se omite. Las pruebas de conversión de PDF se omiten si los commits fijados de los modelos no están en la caché local; no los descargan. Las de detección de imágenes (`test_v2_ingestion_pdf_images.py`) y la mayoría de las de estados (`test_v2_ingestion_review.py` y `test_postgres_v2_ingestion_states.py`) no necesitan modelos. Los PDF de prueba se generan en memoria ([`tests/v2_pdf_fixture.py`](../../tests/v2_pdf_fixture.py)) y no forma parte del benchmark.

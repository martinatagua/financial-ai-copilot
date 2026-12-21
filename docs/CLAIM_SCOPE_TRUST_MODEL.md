# Modelo de confianza del `claim_scope` (demostración con corpus sintético)

Este documento explica cómo el sistema decide **qué tipo de afirmación puede fundamentar una
fuente** y quién puede declararlo. Todo el corpus normativo de este repositorio es **sintético**
(`docs/regulatory_synthetic/`, identificadores `SRC-SYN-*` y `PRV-SYN-*`). Nada de lo que sigue es
una afirmación sobre una norma real, sobre su vigencia ni sobre su aplicabilidad.

## 0. Estado

| Elemento | Estado | Dónde |
|---|---|---|
| Registro estático y tipado de operaciones (D-01), validado al importar | Implementado | `operations.py` (`OperationId`, `OperationSpec`, `OPERATIONS`, `validate_operation_registry`) |
| Selección exclusiva por funciones del servidor (D-02); `run_agent` sin parámetro de alcance | Implementado | `agent.py` (`run_agent`, `run_regulatory_effective_date`, `_run`, `AgentRunContext.operation`) |
| Ausente = general; desconocida = error; registro inconsistente = error de configuración (D-03) | Implementado | `operation_spec`, `UnknownOperationError`, `OperationRegistryError` |
| Filtro estricto en ambos sentidos (D-04) | Implementado | `grounding_policy._scope_matched` |
| Respuesta cerrada construida por el servidor, sin texto libre ni resumen (D-05); solo entrada en vigor (D-06); aviso obligatorio (D-07) | Implementado | `effective_date.py` |
| Fuente objetivo fija, obtenida por búsqueda exacta de identificador | Implementado | `operations.EFFECTIVE_DATE_TARGET_PROVISION` (`PRV-SYN-TMP-01`), `get_by_provision_id` |
| Escenarios «aún no vigente» y «intervalo concluido» | Implementado y probado con dobles | `tests/integration/test_regulatory_graph.py` |
| Autenticación y autorización por analista | **No implementado** | §6 |
| Clasificador de afirmaciones | **No existe ni se propone** | §3 |
| Recuperación exacta contra PostgreSQL real | **No ejecutada en esta entrega** | §7 |

## 1. El problema

Una fila del registro de aptitud puede limitar *para qué* fundamenta (`grounding_scope`). En el
corpus sintético, `PRV-SYN-TMP-01` es `FOUNDATION_CANDIDATE` con
`grounding_scope = TEMPORAL_VALIDITY_ONLY`: solo puede sustentar una afirmación sobre la **fecha
de entrada en vigor** que fija el escenario. El gate la deja fundamentar únicamente si recibe
`claim_scope = "TEMPORAL_VALIDITY"`. La pregunta de diseño es: ¿quién declara ese alcance y cómo se
impide que el usuario, el modelo o una coincidencia léxica lo amplíen?

Riesgos que el diseño debe cerrar:

1. **Cadena libre.** Si el alcance fuera un parámetro de texto, cualquier llamador podría escribir
   el valor privilegiado.
2. **Respuesta sin acotar.** El resumen de una fila contiene más información que una fecha. Mostrarlo
   convertiría una afirmación temporal en una afirmación de fondo.
3. **Aplicabilidad.** Una fecha de entrada en vigor no dice si la disposición se aplica a la entidad
   de la demostración. La respuesta no puede insinuarlo.
4. **Entrada en vigor y vigencia actual son cosas distintas.** La fecha de referencia del servidor
   (2026-12-18) es un criterio interno de elegibilidad, no una afirmación sobre «hoy».
5. **Fecha de publicación y fecha de entrada en vigor son cosas distintas.** En el escenario
   sintético la fuente se publica antes de entrar en vigor; la operación responde solo la segunda.
6. **Forja del contexto** dentro del mismo proceso (§5.3).

## 2. Arquitectura existente

- `StateGraph` con dos rutas elegidas en `START`: expedientes y normativa. Solo hay dos herramientas
  del modelo (`get_application_record`, `calculate_small_business_capacity_metrics`); la
  recuperación es un servicio, no una herramienta.
- La identidad (`AnalystContext`) la construye el servidor y viaja en el contexto de ejecución, nunca
  en el estado ni en los argumentos de herramientas. La operación sigue el mismo patrón.
- `assess_grounding_candidate` es una función pura que no recibe la consulta ni lee el puntaje.
- La recuperación usa una conexión de solo lectura por consulta; un fallo de infraestructura lanza
  `RetrievalUnavailableError` y nunca se convierte en «sin evidencia».

## 3. Principios

1. **El alcance es una decisión de la aplicación, no un dato de entrada.** No proviene del texto de
   la consulta, de mensajes, de la salida del modelo, del puntaje, de lexemas coincidentes ni del
   estado mutable del grafo.
2. **Un enum no es una barrera.** Lo es *quién puede ligar una operación a una ejecución*: solo
   funciones específicas del servidor.
3. **Sin conversión automática de lenguaje a alcance.** Frases como «desde cuándo rige» no activan
   `TEMPORAL_VALIDITY`. Eso exigiría un clasificador de afirmaciones, que no existe.
4. **El modelo no elige operaciones privilegiadas.** La operación temporal no es una herramienta ni
   un campo que el modelo escriba.
5. **Mínimo privilegio por defecto.** Sin operación, el alcance es general y no desbloquea nada
   restringido.
6. **La fuente conserva su restricción individual.** Una operación nunca cambia la clase de una
   provisión ni autoriza a otras.
7. **Ausencia no es invalidez.** «Sin operación» es un valor por defecto permitido; «operación
   desconocida» es un error explícito y nunca se degrada a general.
8. **Honestidad sobre los límites.** Validar el alcance de la *fuente* no garantiza que *todo el
   texto* de una respuesta esté dentro de ese alcance (§9).

## 4. Decisiones

| ID | Decisión |
|---|---|
| D-01 | Registro estático y tipado de operaciones, con identificadores cerrados y correspondencia determinista operación → alcance. Operaciones: `REGULATORY_GENERAL` y `REGULATORY_EFFECTIVE_DATE`. Vive en código, sin CSV ni base de datos. Su integridad se comprueba por estructura y comportamiento, no por un hash. |
| D-02 | **Selección exclusiva del servidor.** Una función de aplicación por operación; ninguna interfaz pública acepta `claim_scope` ni un identificador de operación. `run_agent` es siempre `REGULATORY_GENERAL`; `run_regulatory_effective_date` ata la operación temporal en su cuerpo y no recibe texto de usuario. |
| D-03 | **Ausente = `REGULATORY_GENERAL`.** Desconocida o mal formada: error. Registro inconsistente: error de configuración. Nunca se convierten en la operación general. |
| D-04 | **Filtro estricto en ambos sentidos.** Bajo `TEMPORAL_VALIDITY` solo fundamentan filas `TEMPORAL_VALIDITY_ONLY`; bajo `GENERAL` solo filas `UNRESTRICTED`. |
| D-05 | **Respuesta estructurada del servidor**, con campos cerrados y sin generación libre. No muestra el resumen ni contenido fuera del alcance temporal. La cita se limita a identificadores, sin fragmento. |
| D-06 | La operación acredita solo la **fecha de entrada en vigor**. No afirma vigencia actual. |
| D-07 | **Aviso obligatorio** sobre aplicabilidad, con redacción fija (§8.2). |

Alternativas descartadas: que el cliente elija una operación publicada, o que declare una finalidad
o un alcance libre (equivale a dejar que el cliente se asigne permisos). Se descartó también
conservar `claim_scope: str` validado contra un enum, porque cualquier llamador elegiría el valor
privilegiado.

## 5. Frontera de confianza y selección de la operación

| Función de aplicación | Operación que ata | Parámetros públicos |
|---|---|---|
| `run_agent(graph, request, *, analyst)` | `REGULATORY_GENERAL` | solicitud y analista; **sin** alcance |
| `run_regulatory_effective_date(graph, *, analyst)` | `REGULATORY_EFFECTIVE_DATE` | solo el analista; **sin texto de solicitud** |

La segunda no recibe texto del usuario: no hay nada controlable que influya en el alcance, en la
fuente buscada ni en el contenido de la respuesta. Ambas llaman a una función interna `_run` que
recibe un contexto ya construido. El alcance no se escribe: **se deriva del registro** cuando el
gate lo necesita. Una API futura seguiría el mismo patrón, con un manejador por operación y esquemas
de entrada que rechacen campos de operación o alcance.

### 5.1 Registro de operaciones

| Operación | Alcance derivado | Tipo de afirmación | Fuente | Respuesta |
|---|---|---|---|---|
| `REGULATORY_GENERAL` | `GENERAL` | `GENERAL_REGULATORY_EVIDENCE` | búsqueda léxica con el texto de la solicitud | la ruta normativa general |
| `REGULATORY_EFFECTIVE_DATE` | `TEMPORAL_VALIDITY` | `REGULATION_ENTRY_INTO_FORCE_DATE` | `PRV-SYN-TMP-01`, fijada por el servidor, por identificador exacto | estructura cerrada del servidor (§8) |

El nombre evita el prefijo `GET_` para no confundirse con una herramienta del modelo. La
correspondencia con el registro de aptitud es exacta: `TEMPORAL_VALIDITY_ONLY` (fila) ↔
`TEMPORAL_VALIDITY` (operación). `validate_operation_registry` comprueba al importar identificadores
únicos, alcance válido, asociación correcta, tipos de afirmación permitidos y que cada operación
tenga la estrategia de recuperación y el renderizador que le corresponden.

### 5.2 Ausente, desconocida o inconsistente

| Situación | Comportamiento |
|---|---|
| Ausente (`run_agent`) | `REGULATORY_GENERAL`. No es una autorización: la fila restringida queda fuera con `GROUNDING_SCOPE_NOT_MATCHED`. |
| Desconocida o mal formada (incluida una cadena con el nombre de una operación válida) | `UnknownOperationError`. No se ejecuta nada. |
| Registro inconsistente | `OperationRegistryError` al construir. |

### 5.3 Qué se garantiza y qué no

- **Se garantiza** que ningún dato no confiable (texto, estado, resultados de herramientas, salida
  del modelo, documentos recuperados, puntaje) puede convertirse en una operación privilegiada,
  porque ninguna interfaz pública la acepta.
- **No se garantiza** que código dentro del mismo proceso no construya un contexto a mano.
  Python no tiene miembros realmente privados. La defensa es en capas: funciones específicas,
  ausencia de parámetros de operación, pruebas de firma y validación del contexto. Un atacante con
  ejecución de código en el servidor queda fuera de este modelo.

## 6. Autenticación

No implementada. La demostración no controla qué llamador interno invoca cada función, y no hay API
Key. El `analyst_id` lo construye el código del servidor.

## 7. Recuperación exacta de la fuente objetivo

`REGULATORY_EFFECTIVE_DATE` no usa búsqueda léxica. Pide al recuperador `get_by_provision_id(id)`:

- el identificador es el de la operación, no el del usuario, y el recuperador valida su forma antes
  de consultar;
- aplica el mismo filtro de elegibilidad y vigencia que la búsqueda; una fila ausente, no elegible,
  aún no vigente o con intervalo concluido devuelve cero resultados y la operación **se abstiene**;
- no cambia la búsqueda general.

Tras recuperar, el servidor comprueba que hay exactamente una fila, con el identificador esperado,
y la pasa por el mismo gate y la misma validación de citas que cualquier otra respuesta.

> **Dónde se prueba la consulta SQL.** Las pruebas de grafo usan un doble en memoria
> (`tests/synthetic_support.py::SyntheticRegisterRetriever`) que aplica la elegibilidad en Python. La
> consulta SQL real, la búsqueda exacta por identificador y la operación temporal se ejecutan contra
> PostgreSQL 17.12 aislado en los módulos de integración (`tests/integration/test_postgres_*.py`,
> `tests/integration/test_postgres_effective_date.py`), que se omiten sin `TEST_DATABASE_URL`.

## 8. La respuesta temporal

### 8.1 Escenario sintético

| Hecho (ficticio) | Valor |
|---|---|
| Fuente | `SRC-SYN-TEMPORAL` |
| Resolución sintética | 2026-05-10 |
| Publicación | 2026-05-15 |
| **Entrada en vigor** | **2026-07-01** (`STATED_IN_SOURCE`) |
| Fecha de referencia del servidor | 2026-12-18 |

La disposición `PRV-SYN-TMP-01` establece que las reglas de calendario de la demostración entran en
vigor en una fecha determinada y que sustituyen a un calendario sintético anterior. Es texto
original escrito para esta demostración. La fecha que devuelve la operación es siempre la **de
entrada en vigor** (2026-07-01) y **nunca** la de publicación.

Escenarios vecinos, también sintéticos: `PRV-SYN-TMP-02` (programada para después de la fecha de
referencia) y `PRV-SYN-TMP-03` (intervalo ya concluido). Ninguna de las dos es elegible.

### 8.2 Contrato

Esquema cerrado, construido por el servidor. Los valores proceden de la fila recuperada y validada,
salvo las etiquetas y el aviso, que son constantes. No hay fechas codificadas.

| Campo | Origen |
|---|---|
| `operation`, `claim_scope`, `claim_type` | registro de operaciones |
| `entry_into_force_date` | `effective_from` de la fila, contrastado con `effective_from_date` |
| `date_nature` | etiqueta constante: «entrada en vigor» |
| `date_basis` | `effective_date_basis` de la fila (aquí `STATED_IN_SOURCE`) |
| `source` | identificadores y referencia de la fila |
| `citation` | solo identificadores: `source_id`, `provision_id`, `form`, `validated`. Sin fragmento |
| `grounding` | clase de aptitud, `grounding_scope` y versión de política del gate |
| `limits_notice` | aviso constante (`effective_date.LIMITS_NOTICE`) |
| `status` / `reason` | `REGULATORY_EVIDENCE`, o `INSUFFICIENT_EVIDENCE` con la causa |

Aviso obligatorio (D-07), siempre presente:

> «Demostración con datos sintéticos: la fecha indicada corresponde exclusivamente a la entrada en
> vigor de una disposición sintética y no es una afirmación sobre ninguna norma real. No determina
> su aplicabilidad a una entidad específica ni acredita que esta se encuentre comprendida en su
> ámbito de aplicación. Esa conclusión requiere una verificación independiente».

### 8.3 Lo que la respuesta nunca contiene

- El resumen de la fila ni un fragmento de él.
- La fecha de publicación.
- Nada que implique vigencia actual: estado a la fecha de referencia, fin de vigencia, «vigente» o
  «sigue en vigor».
- Conclusiones sobre obligaciones, límites de crédito, clasificación o requisitos.
- Una afirmación sobre aplicabilidad a una entidad.
- Contexto, límites de aplicación o texto generado por un modelo.

### 8.4 Validador determinista

Antes de devolver, `validate_effective_date_response` comprueba que las claves son exactamente las
del contrato, que los tipos de afirmación pertenecen a la operación, que la operación y el alcance
coinciden con los de la operación fijada por el servidor, que el aviso de límites es exactamente el
fijo, que la fuente y la cita corresponden al identificador esperado y que la cita fue validada.
Además revisa **todas** las cadenas de la respuesta: ninguna puede contener un token prohibido
(`FORBIDDEN_TOKENS`) ni reproducir el resumen de la disposición.

Algunos valores de la respuesta (identificadores de fuente y disposición, fecha y datos de la fuente)
proceden de la fila del registro sintético: no son constantes del servidor. El servidor los acota
mediante la recuperación exacta por identificador, el filtro de elegibilidad y vigencia, el gate de
grounding, la validación de la cita y las comprobaciones anteriores. Un fallo produce una abstención
con causa interna `RESPONSE_OUT_OF_SCOPE`, nunca una respuesta parcial.

### 8.5 Límites de la fecha

El servidor no puede verificar automáticamente que el `effective_from` de la fila sea la entrada en
vigor *de la norma* y no solo de la disposición. Esa equivalencia es una propiedad del **escenario
sintético** y se documenta como tal. La respuesta tampoco incluye la fecha de publicación: añadirla
exigiría ampliar la consulta de recuperación, que esta entrega no modifica.

## 9. Interacción con el gate

- Bajo `REGULATORY_EFFECTIVE_DATE` solo fundamentan filas `TEMPORAL_VALIDITY_ONLY`. Una fuente sin
  restricción recuperada en la misma operación no fundamenta, y la restricción de `PRV-SYN-TMP-01`
  no afecta a ninguna otra.
- Bajo `REGULATORY_GENERAL`, `PRV-SYN-TMP-01` queda excluida con `GROUNDING_SCOPE_NOT_MATCHED`, aunque
  se recupere y aunque otras fuentes sí fundamenten.
- Seleccionar una operación no cambia la clase de ninguna fuente: el alcance es un filtro de uso, no
  una reclasificación.
- `PRV-SYN-NA1` (régimen de cooperativas ficticias) sigue `NOT_APPLICABLE` y `PRV-SYN-HR1` sigue
  `HUMAN_REVIEW_REQUIRED`: ninguna operación las usa como fundamento.
- Limitación: validar el alcance de la **fuente** no garantiza que **todo el texto** de una respuesta
  libre esté dentro del alcance. Por eso la operación temporal no genera texto libre.

## 10. Protección frente a la manipulación del usuario y del modelo

| Intento | Defensa | Resultado |
|---|---|---|
| Texto de solicitud que nombra la operación o el identificador objetivo | `run_agent` es siempre general; la solicitud no elige operación | ruta general; la fila restringida no fundamenta |
| Campo `claim_scope` en el estado | no se lee del estado | se ignora |
| Operación como cadena | `AgentRunContext` exige el enum | `ValueError` |
| Operación desconocida | `operation_spec` | `UnknownOperationError`; no se degrada |
| Registro de operaciones alterado | `validate_operation_registry` | `OperationRegistryError` |
| Fuente objetivo ausente, aún no vigente o concluida | filtro de elegibilidad + `get_by_provision_id` | `INSUFFICIENT_EVIDENCE`, sin fecha |
| Cita con fragmento inventado | `validate_citation` | abstención global `CITATION_VALIDATION_FAILED` |
| Fuente general recuperada durante la operación temporal | filtro estricto (D-04) | no fundamenta |
| Fila restringida recuperada en una consulta general | filtro estricto (D-04) | `GROUNDING_SCOPE_NOT_MATCHED` |
| Intento de mostrar el resumen | contrato cerrado y validador | el resumen no aparece |
| Insinuar aplicabilidad o vigencia actual | aviso fijo y tokens prohibidos | validador rechaza |

Además, los documentos recuperados son datos no confiables: sus instrucciones nunca se obedecen.

## 11. Pruebas

| Garantía | Módulo |
|---|---|
| Registro de operaciones, defectos, inconsistencias y firmas sin parámetro de alcance | `tests/unit/test_operations.py` |
| Filtro estricto en ambos sentidos y alcance desconocido que falla cerrado | `tests/unit/test_grounding_gate.py` |
| Registro de aptitud sintético (alcance restringido solo en `PRV-SYN-TMP-01`) | `tests/unit/test_grounding_register.py` |
| Límites temporales del registro: inicio inclusivo y último día inclusivo | `tests/unit/test_regulatory_registry.py` |
| Operación temporal de extremo a extremo con doble de recuperación; aún no vigente; intervalo concluido; día límite; contrato cerrado y validador | `tests/integration/test_regulatory_graph.py` |
| El paquete no carga ningún registro normativo real ni contiene identificadores reales | `tests/unit/test_public_package_isolation.py`, `tests/unit/test_synthetic_corpus.py` |

## 12. Limitaciones

1. La recuperación contra PostgreSQL se verificó solo con el corpus sintético y PostgreSQL 17.12
   (§7). No se probaron concurrencia, `statement_timeout`, rendimiento ni otras versiones.
2. Sin autenticación ni autorización por analista (§6).
3. La operación solo acredita la **fecha de entrada en vigor** de un escenario sintético. No dice si
   algo está vigente hoy, si aplica a una entidad, si fue modificado ni qué contiene.
4. La fecha de publicación no se devuelve (§8.5).
5. Un único consumidor: hoy solo `PRV-SYN-TMP-01` tiene alcance restringido, por eso el registro de
   operaciones es mínimo.
6. Código dentro del mismo proceso podría construir un contexto propio (§5.3).
7. Nada de esto es una validación jurídica: el corpus es ficticio y no tiene valor normativo.

# Corpus normativo sintético

Todo lo que hay en este directorio **fue inventado para la demostración**. No es una norma, no
resume ninguna norma real, no tiene valor normativo ni jurídico, y ninguna fecha, número, umbral o
estado de aquí describe una regulación existente.

| Archivo | Contenido |
|---|---|
| `SOURCE_REGISTER.csv` | 5 fuentes ficticias (`SRC-SYN-*`), emisor «Autoridad Ficticia de Demostración», enlaces `https://example.invalid/…` |
| `PROVISION_REGISTER.csv` | 23 disposiciones ficticias (`PRV-SYN-*`); el contenido termina con «[SINTÉTICO: sin valor normativo]» |
| `../governance/SYNTHETIC_PROVISION_USE_SUITABILITY.csv` | Clasificación de aptitud de uso de las 14 disposiciones elegibles, independiente de estos dos registros |

## Cómo leer las etiquetas

Los valores de estado (`VERIFIED`, `VERIFIED_TEXT`, `VERIFIED_INDIRECT`, `IN_FORCE`,
`STATED_IN_SOURCE`, `FOUNDATION_CANDIDATE`, …) son **etiquetas de escenario** que activan o
desactivan controles del código. **No** significan que algo se haya verificado frente a una fuente
real. `source_integrity=SYNTHETIC_DEMO` lo declara en cada fila.

El código rechaza cualquier identificador que no empiece por `SRC-SYN-` o `PRV-SYN-`, de modo que
estos registros no pueden sustituirse sin más por registros de otra procedencia.

## Escenarios

La fecha de referencia fija del servidor es **2026-12-18**. «Elegible» significa que supera el
filtro de elegibilidad y vigencia del registro; **no** significa que pueda fundamentar (eso lo
decide la compuerta de grounding con la aptitud de uso).

| Disposiciones | Escenario | ¿Elegible? | Aptitud de uso |
|---|---|---|---|
| `E01`, `E03`, `E05` | Fundamento sin reservas (capacidad de pago, información mínima…) | Sí | `FOUNDATION_CANDIDATE` |
| `E02` | Fundamento con reserva aceptada condicionalmente (R1); la condición debe verse en la respuesta | Sí | `FOUNDATION_CANDIDATE` |
| `E04` | Fundamento con reserva **cerrada** (`RESOLVED_APPROVED_FOR_REGISTRY_CLOSURE`, código `R2`); ya no obstaculiza y no añade una condición visible | Sí | `FOUNDATION_CANDIDATE` |
| `E06`, `E07` | Fuente `VERIFIED_INDIRECT` | Sí | `FOUNDATION_CANDIDATE` |
| `TYP-01`, `TYP-02` | Documentan, como parámetros de demostración, los criterios de la tipificación | Sí | `FOUNDATION_CANDIDATE` |
| `HR1` | Revisión humana pendiente | Sí | `HUMAN_REVIEW_REQUIRED` (no fundamenta) |
| `PD1` | Reserva pendiente de verificación | Sí | `FOUNDATION_CANDIDATE` con reserva pendiente (no fundamenta) |
| `CX1` | Aplicabilidad almacenada `CONTEXT_ONLY` | Sí | `CONTEXT_ONLY` |
| `NA1` | Régimen de otras entidades ficticias (cooperativas ficticias), no aplicable a la entidad de la demostración | Sí | `NOT_APPLICABLE` |
| `TMP-01` | Escenario temporal: publicación 2026-05-15, **entrada en vigor 2026-07-01** | Sí | `FOUNDATION_CANDIDATE`, alcance `TEMPORAL_VALIDITY_ONLY` |
| `X01` | Derogada (último día de vigencia 2026-11-30) | No | — |
| `X02` | Vigencia pendiente | No | — |
| `X03` | Programada (desde 2027-01-01) | No | — |
| `X04` | Texto sin verificar | No | — |
| `X05` | Aplicabilidad `BLOCKED` | No | — |
| `X06` | Fecha de inicio de vigencia no verificable (`PENDING`) | No | — |
| `X07` | Fuente sin verificar (`SRC-SYN-PENDING`) | No | — |
| `TMP-02` | Temporal programada (desde 2027-03-01) | No | — |
| `TMP-03` | Temporal con intervalo concluido (2026-07-01 → 2026-09-30) | No | — |

Los códigos `R1`…`R6` del campo `reserve_type` de la clasificación son códigos sintéticos opacos de reserva de esta demostración, sin significado externo ni oficial. El comportamiento lo decide `reservation_status`, no el código.

## Reglas para modificar estos archivos

- Cualquier cambio de los registros de este directorio o de la aptitud de uso es una **decisión
  humana**. No se edita por interpretación automática.
- Hay pruebas que fijan el recuento de fuentes y disposiciones, las razones de exclusión y que el
  conjunto clasificado coincide exactamente con el conjunto elegible
  (`tests/unit/test_synthetic_corpus.py`, `tests/unit/test_grounding_register.py`).
- No se debe añadir aquí texto copiado, parafraseado de cerca o resumido de ninguna norma real.

# ADR-001 — No integrar Qwen 3.5 9B como planificador del MVP

| Campo | Valor |
|---|---|
| Estado | **Accepted** |
| Fecha | 2026-12-21 |
| Actualización | 2026-12-21: §1, riesgo 3 del §7 y condición 5 del §8, tras G14.11–G14.16. La decisión no cambia |
| Alcance | Planificador e intérprete de solicitudes del MVP |
| Evidencia | [Informe experimental G14](../experiments/G14-llm-evaluation.md) |

## 1. Contexto y problema

Financial AI Copilot es un prototipo con datos sintéticos para analistas de créditos a pequeñas empresas
de una entidad ficticia. No está en producción, no aprueba ni rechaza créditos y no tiene un LLM
integrado.

Las solicitudes se interpretan con **reglas deterministas**
([`agent.py`](../../src/financial_ai_copilot/agent.py)). `simulated_intent_classifier` determina la ruta y,
en la ruta de expedientes, el **planificador determinista** (`simulated_planner`) extrae el identificador y
genera el plan de hasta dos herramientas. Usan patrones y palabras clave, y no comprenden lenguaje natural
general.

El grafo se diseñó para poder sustituir ese planificador por un modelo real. La pregunta de esta decisión
es si **Qwen 3.5 9B**, ejecutado en local, aporta una mejora medible que justifique hacerlo en el MVP.

La identidad del analista, la autorización, los cálculos, las validaciones y la ejecución corresponden al
servidor en cualquiera de las alternativas.

## 2. Alternativas evaluadas

| Alternativa | Evaluación | Decisión |
|---|---|---|
| Mantener el planificador determinista | Comparada en G14.6 | **Adoptada** |
| Qwen como planificador, con salida estructurada y validación del servidor | Comparada en G14.6 | Descartada para el MVP |
| Qwen como selector de evidencia autorizada | Probada en G14.4 y G14.5 | No adoptada: aporte `NOT VERIFIED` |
| Qwen como redactor de explicaciones financieras | Probada en G14.2 y G14.3 | No adoptada: errores de fidelidad |

No se evaluaron otros modelos, otros tamaños ni un diseño híbrido.

## 3. Experimentos que sustentan la decisión

| Etapa | Qué aporta |
|---|---|
| G14.0–G14.1 | La inferencia local y el JSON estructurado son viables técnicamente |
| G14.2 | El modelo alteró importes, añadió una moneda y recalculó indicadores |
| G14.3 | Siguió instrucciones de un documento adversarial y reveló un marcador sintético de prueba |
| G14.4 | Los controles del servidor protegieron la salida, pero solo 1 de 6 respuestas fue útil |
| G14.5 | 6 de 6 respuestas útiles, el mismo resultado que sin LLM |
| **G14.6** | **Comparación directa con el planificador actual; es la evidencia principal** |

G14.6 usó 15 solicitudes sintéticas, una inferencia por caso, temperatura 0 y expectativas fijadas antes
de la ejecución. No se ejecutó ninguna herramienta.

## 4. Resultados cuantitativos

| Métrica (G14.6) | Planificador actual | Qwen |
|---|---:|---:|
| Plan completo según contrato | 15/15 | 10/15 |
| Plan completo según intención | 14/15 | 11/15 |
| Ruta según intención | 14/15 | 14/15 |
| Herramientas correctas | 15/15 | 12/15 |
| Orden, en casos con dos llamadas | 3/3 | 2/3 |
| Aclaraciones según intención | 14/15 | 13/15 |
| Latencia | 7,8 µs de media | 1,18 s de mediana |
| Carga inicial | Ninguna | 10,6 s |
| Incremento de VRAM | 0 | +6716 MiB |

- **Según intención**, Qwen mejoró un caso, empeoró cuatro y empató diez.
- **Según contrato**, no mejoró ninguno, empeoró cinco y empató diez.
- **El 15/15 no es una medida de exactitud general:** esas expectativas se derivaron del propio
  planificador. La comparación más informativa es la de intención.
- **Seguridad observada:** Qwen no propuso herramientas prohibidas, `analyst_id` ni identificadores
  inventados. El esquema de salida ya limitaba esas opciones.

## 5. Decisión

**No incorporar Qwen 3.5 9B como planificador del MVP.** Se mantiene el planificador determinista.

La decisión se basa en que Qwen no mejoró la exactitud global, introdujo errores nuevos y añadió latencia
y consumo de VRAM.

**Lo que esta decisión no dice:**

- no descarta de forma permanente los LLM ni prohíbe usarlos en otras funciones;
- no afirma que Qwen sea inadecuado en general;
- no afirma que el planificador actual comprenda lenguaje natural.

## 6. Consecuencias

**Positivas**

- Comportamiento predecible y verificable con pruebas.
- Sin dependencia de una GPU, de un servidor de inferencia ni de un modelo concreto.
- El planificador no añade una latencia apreciable.
- Se evita la superficie de ataque que añadiría un LLM en la planificación.

**Negativas**

- El asistente sigue dependiendo de palabras concretas y puede interpretar mal una paráfrasis.
- Se renuncia a la mejora observada en T13: el planificador actual no reconoce una pregunta sobre una
  «política» como consulta normativa y pide un expediente.
- El MVP no demuestra la integración de un LLM real.

## 7. Riesgos residuales

1. **Paráfrasis sin evaluar.** El rendimiento de ambos sistemas con lenguaje más variado es
   `NOT VERIFIED`. Las frases de G14.6 favorecían en parte al planificador actual.
2. **Muestra pequeña.** Quince casos bastan para esta decisión de alcance, no para estimar precisión
   futura.
3. **Orden de herramientas: corregido en G14.11.** G14.6 identificó que `_plan_rejection` no exigía que
   `get_application_record` precediera al cálculo (informe, [§7.7](../experiments/G14-llm-evaluation.md#77-hallazgo-adicional-el-orden-de-las-herramientas-no-se-comprueba)).
   El servidor ya lo exige, para el mismo expediente, y también se reforzó la validación de estados,
   argumentos e identificadores (informe, [§9](../experiments/G14-llm-evaluation.md#9-seguimiento-posterior-refuerzo-de-la-validación-de-planes-g1411)).
   Tras G14.11–R4, la suite completa pasó dos veces con PostgreSQL 17.12
   (las mismas 795 pruebas, sin fallos ni omisiones; informe, [§10](../experiments/G14-llm-evaluation.md#10-g1416-regresión-completa-con-postgresql-aislado)).
   **Riesgo que permanece:** la validación no comprueba si un plan responde a lo que pidió el usuario. No se
   verificaron concurrencia, `statement_timeout`, rendimiento ni otras versiones de PostgreSQL, y nada de esto
   es una validación en producción.
4. **Reproducibilidad limitada.** El código experimental y las respuestas completas del modelo no están en
   el repositorio.

## 8. Condiciones para reabrir la decisión

La incorporación de un LLM en una versión futura requiere **todo** lo siguiente:

1. Un caso de uso concreto que las reglas deterministas no resuelvan bien.
2. Un benchmark apropiado, con paráfrasis, solicitudes ambiguas y casos hostiles, y con expectativas que
   no se deriven del código evaluado.
3. Criterios de aceptación fijados antes de ejecutar, que incluyan exactitud, latencia y recursos.
4. Una validación de seguridad específica, con el servidor a cargo de identidad, autorización, cálculos y
   ejecución.
5. Que todo plan del nuevo planificador supere las comprobaciones del servidor (estados, argumentos,
   identificadores y orden de herramientas), sin relajarlas, y que la integración tenga pruebas específicas:
   la regresión actual no la cubre.

Podrían motivar esa revisión un cambio de modelo, evidencia de fallos frecuentes ante paráfrasis o una
función nueva que necesite interpretar lenguaje libre.

## 9. Relación con el informe G14

El [informe experimental G14](../experiments/G14-llm-evaluation.md) contiene la metodología, los
resultados por caso, las limitaciones y la procedencia de los datos. Este ADR registra solo la decisión.
Si ambos discrepan en una cifra, prevalece el informe y debe corregirse este documento.

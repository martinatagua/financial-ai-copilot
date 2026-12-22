# Inventario de licencias de dependencias

**Fecha de consulta:** 2026-12-21. Este documento recoge la evidencia disponible; **no es asesoría legal** ni una conclusión jurídica definitiva sobre compatibilidad o redistribución.

## Dos cuestiones distintas

- **Licencia del proyecto.** Financial AI Copilot se publica bajo licencia MIT, con titular Martin Atagua ([`LICENSE`](../LICENSE)).
- **Licencias de las dependencias.** Son licencias independientes: la licencia MIT del repositorio **no las sustituye ni las modifica**. Este repositorio no incluye ruedas binarias ni vendoriza dependencias: cada persona las instala desde PyPI con `uv sync`. Declarar la licencia de un paquete no equivale a redistribuirlo; las obligaciones de redistribución solo aplicarían a quien redistribuya (por ejemplo, una imagen de contenedor o un artefacto empaquetado).

## Alcance y recuento reconciliado

Reconciliado contra el `uv.lock` actual (versión de formato 1, revisión 3):

| Concepto | Cantidad |
|---|---|
| Entradas de paquetes en `uv.lock` | **112** |
| Paquete del propio proyecto (`financial-ai-copilot`, editable) | 1 |
| **Dependencias de terceros** (desde `https://pypi.org/simple`, salvo las ruedas CPU de `torch` y `torchvision`, desde `https://download.pytorch.org/whl/cpu`) | **109** |
| Directas (`cohere`, `langgraph`, `psycopg` y su extra `binary`, `pydantic`, `pyyaml`, `docling-slim`, `torch`, `torchvision`, `opencv-python-headless`; en desarrollo, `pytest`, `pyyaml` y `ruff`) | 12 |
| Transitivas | 97 |

48 de ellas figuran en el [inventario por dependencia](#inventario-por-dependencia) y las 58 añadidas por la ingesta documental en [su propia sección](#dependencias-añadidas-por-la-ingesta-documental-v21), con la misma versión que `uv.lock`. Las 3 añadidas por la recuperación V2.2 están en [su sección](#dependencias-añadidas-por-la-recuperación-v22). Las secciones «Cómo se verificó» y siguientes se refieren a las primeras 48 salvo que digan otra cosa.

## Cómo se verificó

Para cada paquete y **la versión exacta fijada**:

1. **PyPI** (`https://pypi.org/pypi/<paquete>/<versión>/json`): licencia declarada en la metadata de esa versión y lista de archivos del release. Los hashes SHA-256 de `uv.lock` de cada paquete figuran entre los archivos de ese release (en las 48 dependencias), lo que confirma que el lockfile apunta a artefactos publicados en PyPI.
2. **Repositorio oficial** enlazado desde PyPI, **en el tag de esa versión**: texto de licencia (`LICENSE`, `COPYING`, etc.), comprobado con las frases características de cada licencia y contrastado con la licencia declarada.
3. No se descargó ni se instaló ninguna dependencia, no se ejecutó código de paquetes ni se leyeron ruedas: solo páginas y metadata públicas, y archivos de licencia del repositorio.

**Límite:** que el texto de licencia del tag sea el mismo que lleva el artefacto concreto no se comprobó byte a byte; la identidad del artefacto se acredita solo por los hashes del release.

## Estados de verificación

| Estado | Significado |
|---|---|
| `VERIFIED_OFFICIAL` | Hashes del lockfile presentes en el release de PyPI de esa versión, licencia declarada por PyPI y texto de licencia del repositorio oficial en el tag de esa versión, coherentes entre sí. |
| `VERIFIED_IN_DISTRIBUTION` | Solo texto de licencia de la distribución local, sin verificación oficial independiente. Solo las tres añadidas por la recuperación V2.2. |
| `NOT_VERIFIED` | Información insuficiente o artefacto no contrastable. |
| `MANUAL_REVIEW` | Obligación o componente que requiere revisión adicional. |

## Resumen

- `VERIFIED_OFFICIAL`: 46 · `VERIFIED_IN_DISTRIBUTION`: 3 · `MANUAL_REVIEW`: 1 · `NOT_VERIFIED`: 59 (total 109; 58 de estas últimas son las de la ingesta documental).
- No se encontró ninguna licencia GPL ni AGPL en las licencias declaradas por los paquetes. Algunas ruedas nuevas **incluyen** bibliotecas nativas GPL con excepción de ejecución o LGPL (ver más abajo).
- Copyleft limitado, relevante solo si algún día se redistribuyen o modifican esos paquetes: `psycopg` y `psycopg-binary` (LGPL-3.0-only), `certifi` (MPL-2.0), `tqdm` (`MPL-2.0 AND MIT`) y `meteorjson` (`MPL-2.0 AND (Apache-2.0 OR MIT)`).
- Pendiente: `httpx2-jsfetch` (`NOT_VERIFIED`) y las bibliotecas nativas de `psycopg-binary` (`MANUAL_REVIEW`).
- `colorama` y `tzdata` (solo Windows) y `httpx2-jsfetch` (solo Emscripten) no se instalan en Linux, pero sí se verificaron en la fuente oficial de su versión fijada, salvo el último.
- **Incertidumbre documental, no incompatibilidad:** no se detectó ninguna licencia incompatible con la publicación de este repositorio. Esto **no** permite afirmar que cualquier redistribución futura de la pila completa sea compatible.

## Bibliotecas nativas de `psycopg-binary`

La licencia del paquete (LGPL-3.0-only) **no cubre por sí sola** lo que las ruedas de `psycopg-binary` incluyen. Según la documentación oficial de Psycopg, el paquete binario es «autocontenido, con todas las bibliotecas necesarias». El tag `3.3.10` del repositorio oficial (`tools/ci/build_libpq.sh`, `.github/workflows/packages-bin.yml`) construye e incluye:

| Componente | Versión en la configuración de construcción | Licencia y fuente oficial consultada | Estado |
|---|---|---|---|
| libpq (PostgreSQL) | 18.7 | PostgreSQL License: [`COPYRIGHT`, tag `REL_18_7`](https://github.com/postgres/postgres/blob/REL_18_7/COPYRIGHT) | Licencia verificada; contenido de la rueda sin contrastar |
| OpenSSL | 3.5.10 | Apache-2.0: [`LICENSE.txt`, tag `openssl-3.5.10`](https://github.com/openssl/openssl/blob/openssl-3.5.10/LICENSE.txt) | Licencia verificada; contenido de la rueda sin contrastar |
| MIT Kerberos (krb5) | 1.22.2 | Aviso de copyright y licencia del proyecto: [`NOTICE`, tag `krb5-1.22.2-final`](https://github.com/krb5/krb5/blob/krb5-1.22.2-final/NOTICE) | Licencia verificada (archivo extenso con avisos de terceros); contenido de la rueda sin contrastar |
| OpenLDAP (libldap) | 2.6.16 | OpenLDAP Public License: [`LICENSE`, tag `OPENLDAP_REL_ENG_2_6_16`](https://github.com/openldap/openldap/blob/OPENLDAP_REL_ENG_2_6_16/LICENSE) | Licencia verificada; contenido de la rueda sin contrastar |
| Otras bibliotecas que `auditwheel repair` copie desde la imagen de construcción (Linux), y las de las ruedas de macOS y Windows (esta última, vía vcpkg) | No consta | No identificadas | `NOT_VERIFIED` |

Qué falta exactamente para cerrar este punto: (1) el manifiesto del contenido real de la rueda instalada en cada plataforma, que la fuente oficial consultada no publica (las versiones anteriores son lo que configura el CI, no un inventario del artefacto); (2) las licencias de las bibliotecas copiadas de la imagen de construcción, que no se enumeran en la fuente oficial; y (3) cualquier componente de las ruedas de macOS y Windows. Hasta entonces, el conjunto se conserva como `MANUAL_REVIEW`: **no se declara compatible por usar MIT en el proyecto**.

Riesgo práctico: bajo para este repositorio, que no redistribuye ruedas. Pasaría a ser una obligación real si se publicara una imagen de contenedor, un wheelhouse o cualquier artefacto que incluya `psycopg-binary` (en ese caso, avisos de las licencias anteriores y, para la LGPL, permitir sustituir la biblioteca). La alternativa documentada por Psycopg es instalar el paquete sin el extra `binary` y usar la libpq del sistema.

## Paquetes revisados con atención

- `httpx2`, `httpcore2`: BSD-3-Clause, con texto de licencia oficial en el tag `v2.18.1` del repositorio `pydantic/httpx2`. Dependencias transitivas de `langsmith` (vía `httpx2`).
- `httpx2-jsfetch`: PyPI declara BSD-3-Clause y un `LICENSE.md` en la rueda, pero el proyecto no declara repositorio y el texto no pudo contrastarse: `NOT_VERIFIED`. Solo se requiere en Emscripten.
- `meteorjson`: `MPL-2.0 AND (Apache-2.0 OR MIT)`, con los tres textos en el tag `v3.13.0`. Dependencia transitiva de `langsmith` y `langgraph-sdk`.
- `langsmith`: MIT, texto en el tag `v0.18.0`.
- `colorama` (BSD-3-Clause, tag `0.4.6`) y `tzdata` (Apache-2.0, tag `2026.6`): verificados en su fuente oficial aunque solo se instalan en Windows.

## Inventario por dependencia

| Paquete | Versión fijada | Tipo | Licencia declarada (PyPI) | Fuente oficial | Estado | Observaciones |
|---|---|---|---|---|---|---|
| `annotated-types` | 0.8.0 | transitiva | `MIT` (License-Expression) | [PyPI](https://pypi.org/project/annotated-types/0.8.0/) · [licencia](https://github.com/annotated-types/annotated-types/blob/v0.8.0/LICENSE) | `VERIFIED_OFFICIAL` | — |
| `anyio` | 4.16.0 | transitiva | `MIT` (License-Expression) | [PyPI](https://pypi.org/project/anyio/4.16.0/) · [licencia](https://github.com/agronholm/anyio/blob/4.16.0/LICENSE) | `VERIFIED_OFFICIAL` | — |
| `certifi` | 2026.11.20 | transitiva | `MPL-2.0` (License) | [PyPI](https://pypi.org/project/certifi/2026.11.20/) · [licencia](https://github.com/certifi/python-certifi/blob/2026.11.20/LICENSE) | `VERIFIED_OFFICIAL` | MPL-2.0: copyleft por archivo, solo si se modifican sus archivos. |
| `charset-normalizer` | 3.5.3 | transitiva | `MIT` (License) | [PyPI](https://pypi.org/project/charset-normalizer/3.5.3/) · [licencia](https://github.com/jawah/charset_normalizer/blob/3.5.3/LICENSE) | `VERIFIED_OFFICIAL` | — |
| `colorama` | 0.4.6 | transitiva | `BSD License` (Classifier) | [PyPI](https://pypi.org/project/colorama/0.4.6/) · [licencia](https://github.com/tartley/colorama/blob/0.4.6/LICENSE.txt) | `VERIFIED_OFFICIAL` | Marcador de plataforma: `sys_platform == 'win32'` (vía pytest); no se instala en Linux. |
| `distro` | 1.9.0 | transitiva | `Apache License, Version 2.0` (License) | [PyPI](https://pypi.org/project/distro/1.9.0/) · [licencia](https://github.com/python-distro/distro/blob/v1.9.0/LICENSE) | `VERIFIED_OFFICIAL` | — |
| `h11` | 0.16.0 | transitiva | `MIT` (License) | [PyPI](https://pypi.org/project/h11/0.16.0/) · [licencia](https://github.com/python-hyper/h11/blob/v0.16.0/LICENSE.txt) | `VERIFIED_OFFICIAL` | — |
| `httpcore` | 1.0.9 | transitiva | `BSD-3-Clause` (License-Expression) | [PyPI](https://pypi.org/project/httpcore/1.0.9/) · [licencia](https://github.com/encode/httpcore/blob/1.0.9/LICENSE.md) | `VERIFIED_OFFICIAL` | — |
| `httpcore2` | 2.18.1 | transitiva | `BSD-3-Clause` (License-Expression) | [PyPI](https://pypi.org/project/httpcore2/2.18.1/) · [licencia](https://github.com/pydantic/httpx2/blob/v2.18.1/LICENSE.md) | `VERIFIED_OFFICIAL` | Dependencia transitiva de `langsmith`; el nombre inusual no es un indicio por sí solo: se comprobó licencia y repositorio. |
| `httpx` | 0.29.0 | transitiva | `BSD-3-Clause` (License-Expression) | [PyPI](https://pypi.org/project/httpx/0.29.0/) · [licencia](https://github.com/encode/httpx/blob/0.29.0/LICENSE.md) | `VERIFIED_OFFICIAL` | — |
| `httpx2` | 2.18.1 | transitiva | `BSD-3-Clause` (License-Expression) | [PyPI](https://pypi.org/project/httpx2/2.18.1/) · [licencia](https://github.com/pydantic/httpx2/blob/v2.18.1/LICENSE.md) | `VERIFIED_OFFICIAL` | Dependencia transitiva de `langsmith`; el nombre inusual no es un indicio por sí solo: se comprobó licencia y repositorio. |
| `httpx2-jsfetch` | 1.0 | transitiva | `BSD-3-Clause` (License-Expression) | [PyPI](https://pypi.org/project/httpx2-jsfetch/1.0/) · sin texto oficial contrastado | `NOT_VERIFIED` | Marcador de plataforma: `sys_platform == 'emscripten'` (vía httpx2); no se instala en Linux. PyPI declara `BSD-3-Clause` y `License-File: LICENSE.md` para esta versión y el hash coincide con `uv.lock`, pero el proyecto no declara repositorio y no se pudo contrastar el texto de la licencia en una fuente oficial. Solo se requiere en Emscripten. |
| `idna` | 3.22 | transitiva | `BSD-3-Clause` (License-Expression) | [PyPI](https://pypi.org/project/idna/3.22/) · [licencia](https://github.com/kjd/idna/blob/v3.22/LICENSE.md) | `VERIFIED_OFFICIAL` | — |
| `iniconfig` | 2.3.1 | transitiva | `MIT` (License-Expression) | [PyPI](https://pypi.org/project/iniconfig/2.3.1/) · [licencia](https://github.com/pytest-dev/iniconfig/blob/v2.3.1/LICENSE) | `VERIFIED_OFFICIAL` | — |
| `jsonpatch` | 1.49 | transitiva | `BSD-3-Clause` (License-Expression) | [PyPI](https://pypi.org/project/jsonpatch/1.49/) · [licencia](https://github.com/stefankoegl/python-json-patch/blob/v1.49/LICENSE) | `VERIFIED_OFFICIAL` | — |
| `jsonpointer` | 3.12 | transitiva | `BSD-3-Clause` (License-Expression) | [PyPI](https://pypi.org/project/jsonpointer/3.12/) · [licencia](https://github.com/stefankoegl/python-json-pointer/blob/v3.12/LICENSE.txt) | `VERIFIED_OFFICIAL` | — |
| `langchain-core` | 1.9.5 | transitiva | `MIT` (License) | [PyPI](https://pypi.org/project/langchain-core/1.9.5/) · [licencia](https://github.com/langchain-ai/langchain/blob/langchain-core%3D%3D1.9.5/libs/core/LICENSE) | `VERIFIED_OFFICIAL` | — |
| `langchain-protocol` | 0.0.22 | transitiva | `MIT` (License) | [PyPI](https://pypi.org/project/langchain-protocol/0.0.22/) · [licencia](https://github.com/langchain-ai/agent-protocol/blob/langchain-protocol%3D%3D0.0.22/LICENSE) | `VERIFIED_OFFICIAL` | — |
| `langgraph` | 1.3.5 | directa (ejecución) | `MIT` (License-Expression) | [PyPI](https://pypi.org/project/langgraph/1.3.5/) · [licencia](https://github.com/langchain-ai/langgraph/blob/1.3.5/libs/langgraph/LICENSE) | `VERIFIED_OFFICIAL` | — |
| `langgraph-checkpoint` | 4.4.1 | transitiva | `MIT` (License-Expression) | [PyPI](https://pypi.org/project/langgraph-checkpoint/4.4.1/) · [licencia](https://github.com/langchain-ai/langgraph/blob/checkpoint%3D%3D4.4.1/libs/checkpoint/LICENSE) | `VERIFIED_OFFICIAL` | — |
| `langgraph-prebuilt` | 1.2.0 | transitiva | `MIT` (License-Expression) | [PyPI](https://pypi.org/project/langgraph-prebuilt/1.2.0/) · [licencia](https://github.com/langchain-ai/langgraph/blob/1.2.0/libs/prebuilt/LICENSE) | `VERIFIED_OFFICIAL` | — |
| `langgraph-sdk` | 0.4.17 | transitiva | `MIT` (License-Expression) | [PyPI](https://pypi.org/project/langgraph-sdk/0.4.17/) · [licencia](https://github.com/langchain-ai/langgraph/blob/sdk%3D%3D0.4.17/libs/sdk-py/LICENSE) | `VERIFIED_OFFICIAL` | — |
| `langsmith` | 0.18.0 | transitiva | `MIT` (License-Expression) | [PyPI](https://pypi.org/project/langsmith/0.18.0/) · [licencia](https://github.com/langchain-ai/langsmith-python/blob/v0.18.0/LICENSE) | `VERIFIED_OFFICIAL` | Parte de la pila de LangGraph; el trazado está desactivado en esta demo (no afecta a la licencia). |
| `meteorjson` | 3.13.0 | transitiva | `MPL-2.0 AND (Apache-2.0 OR MIT)` (License-Expression) | [PyPI](https://pypi.org/project/meteorjson/3.13.0/) · [licencia](https://github.com/trailofbits/meteorjson/blob/v3.13.0/LICENSE-APACHE) | `VERIFIED_OFFICIAL` | Expresión compuesta: aplican la MPL-2.0 (copyleft por archivo) y una de las dos licencias permisivas. |
| `ormsgpack` | 1.13.1 | transitiva | `Apache-2.0 OR MIT` (License-Expression) | [PyPI](https://pypi.org/project/ormsgpack/1.13.1/) · [licencia](https://github.com/ormsgpack/ormsgpack/blob/1.13.1/LICENSE-APACHE) | `VERIFIED_OFFICIAL` | — |
| `packaging` | 26.4 | transitiva | `Apache-2.0 OR BSD-2-Clause` (License-Expression) | [PyPI](https://pypi.org/project/packaging/26.4/) · [licencia](https://github.com/pypa/packaging/blob/26.4/LICENSE) | `VERIFIED_OFFICIAL` | — |
| `pluggy` | 1.7.0 | transitiva | `MIT` (License) | [PyPI](https://pypi.org/project/pluggy/1.7.0/) · [licencia](https://github.com/pytest-dev/pluggy/blob/1.7.0/LICENSE) | `VERIFIED_OFFICIAL` | — |
| `psycopg` | 3.3.10 | directa (ejecución) | `LGPL-3.0-only` (License-Expression) | [PyPI](https://pypi.org/project/psycopg/3.3.10/) · [licencia](https://github.com/psycopg/psycopg/blob/3.3.10/LICENSE.txt) | `VERIFIED_OFFICIAL` | LGPL-3.0-only: usarla como dependencia no impone copyleft al código propio; redistribuirla exige permitir su sustitución y entregar su licencia. |
| `psycopg-binary` | 3.3.10 | directa (extra `binary`) | `LGPL-3.0-only` (License-Expression) | [PyPI](https://pypi.org/project/psycopg-binary/3.3.10/) · [licencia](https://github.com/psycopg/psycopg/blob/3.3.10/LICENSE.txt) | `MANUAL_REVIEW` | Licencia del paquete verificada (LGPL-3.0-only, texto en el tag `3.3.10`). Las ruedas incluyen bibliotecas nativas: ver la sección «Bibliotecas nativas de `psycopg-binary`». |
| `pydantic` | 2.14.4 | directa (ejecución) | `MIT` (License-Expression) | [PyPI](https://pypi.org/project/pydantic/2.14.4/) · [licencia](https://github.com/pydantic/pydantic/blob/v2.14.4/LICENSE) | `VERIFIED_OFFICIAL` | — |
| `pydantic-core` | 2.50.5 | transitiva | `MIT` (License-Expression) | [PyPI](https://pypi.org/project/pydantic-core/2.50.5/) · [licencia](https://github.com/pydantic/pydantic/blob/v2.14.4/pydantic-core/LICENSE) | `VERIFIED_OFFICIAL` | Fuente en el monorepo `pydantic/pydantic` (según PyPI); se usó el tag `v2.14.4`, porque `pydantic==2.14.4` exige `pydantic-core==2.50.5`. No hay tag propio de pydantic-core en la fuente consultada. |
| `pygments` | 2.21.0 | transitiva | `BSD-2-Clause` (License-Expression) | [PyPI](https://pypi.org/project/pygments/2.21.0/) · [licencia](https://github.com/pygments/pygments/blob/2.21.0/LICENSE) | `VERIFIED_OFFICIAL` | — |
| `pytest` | 9.2.0 | directa (desarrollo) | `MIT` (License-Expression) | [PyPI](https://pypi.org/project/pytest/9.2.0/) · [licencia](https://github.com/pytest-dev/pytest/blob/9.2.0/LICENSE) | `VERIFIED_OFFICIAL` | — |
| `pyyaml` | 6.0.5 | directa (desarrollo) | `MIT` (License) | [PyPI](https://pypi.org/project/pyyaml/6.0.5/) · [licencia](https://github.com/yaml/pyyaml/blob/6.0.5/LICENSE) | `VERIFIED_OFFICIAL` | — |
| `requests` | 2.34.2 | transitiva | `Apache-2.0` (License) | [PyPI](https://pypi.org/project/requests/2.34.2/) · [licencia](https://github.com/psf/requests/blob/v2.34.2/LICENSE) | `VERIFIED_OFFICIAL` | — |
| `requests-toolbelt` | 1.0.0 | transitiva | `Apache 2.0` (License) | [PyPI](https://pypi.org/project/requests-toolbelt/1.0.0/) · [licencia](https://github.com/requests/toolbelt/blob/1.0.0/LICENSE) | `VERIFIED_OFFICIAL` | — |
| `ruff` | 0.17.8 | directa (desarrollo) | `MIT` (License-Expression) | [PyPI](https://pypi.org/project/ruff/0.17.8/) · [licencia](https://github.com/astral-sh/ruff/blob/0.17.8/LICENSE) | `VERIFIED_OFFICIAL` | — |
| `sniffio` | 1.3.1 | transitiva | `MIT OR Apache-2.0` (License) | [PyPI](https://pypi.org/project/sniffio/1.3.1/) · [licencia](https://github.com/python-trio/sniffio/blob/v1.3.1/LICENSE) | `VERIFIED_OFFICIAL` | — |
| `tenacity` | 9.2.1 | transitiva | `Apache-2.0` (License-Expression) | [PyPI](https://pypi.org/project/tenacity/9.2.1/) · [licencia](https://github.com/jd/tenacity/blob/9.2.1/LICENSE) | `VERIFIED_OFFICIAL` | — |
| `truststore` | 0.10.5 | transitiva | `MIT` (License-Expression) | [PyPI](https://pypi.org/project/truststore/0.10.5/) · [licencia](https://github.com/sethmlarson/truststore/blob/v0.10.5/LICENSE) | `VERIFIED_OFFICIAL` | — |
| `typing-extensions` | 4.16.0 | transitiva | `PSF-2.0` (License-Expression) | [PyPI](https://pypi.org/project/typing-extensions/4.16.0/) · [licencia](https://github.com/python/typing_extensions/blob/4.16.0/LICENSE) | `VERIFIED_OFFICIAL` | — |
| `typing-inspection` | 0.4.5 | transitiva | `MIT` (License-Expression) | [PyPI](https://pypi.org/project/typing-inspection/0.4.5/) · [licencia](https://github.com/pydantic/typing-inspection/blob/v0.4.5/LICENSE) | `VERIFIED_OFFICIAL` | — |
| `tzdata` | 2026.6 | transitiva | `Apache-2.0` (License) | [PyPI](https://pypi.org/project/tzdata/2026.6/) · [licencia](https://github.com/python/tzdata/blob/2026.6/LICENSE) | `VERIFIED_OFFICIAL` | Marcador de plataforma: `sys_platform == 'win32'` (vía psycopg); no se instala en Linux. Se verificó la licencia del paquete (Apache-2.0); no se revisó el estatus de los datos de zona horaria que contiene. |
| `urllib3` | 2.8.1 | transitiva | `MIT` (License-Expression) | [PyPI](https://pypi.org/project/urllib3/2.8.1/) · [licencia](https://github.com/urllib3/urllib3/blob/2.8.1/LICENSE.txt) | `VERIFIED_OFFICIAL` | — |
| `uuid-utils` | 1.3.0 | transitiva | `BSD-3-Clause` (License-Expression) | [PyPI](https://pypi.org/project/uuid-utils/1.3.0/) · [licencia](https://github.com/aminalaee/uuid-utils/blob/1.3.0/LICENSE.md) | `VERIFIED_OFFICIAL` | — |
| `websockets` | 17.4 | transitiva | `BSD-3-Clause` (License-Expression) | [PyPI](https://pypi.org/project/websockets/17.4/) · [licencia](https://github.com/python-websockets/websockets/blob/17.4/LICENSE) | `VERIFIED_OFFICIAL` | — |
| `xxhash` | 4.1.0 | transitiva | `BSD-2-Clause` (License) | [PyPI](https://pypi.org/project/xxhash/4.1.0/) · [licencia](https://github.com/ifduyue/python-xxhash/blob/v4.1.0/LICENSE) | `VERIFIED_OFFICIAL` | — |
| `zstandard` | 0.26.0 | transitiva | `BSD-3-Clause` (License-Expression) | [PyPI](https://pypi.org/project/zstandard/0.26.0/) · [licencia](https://github.com/indygreg/python-zstandard/blob/0.26.0/LICENSE) | `VERIFIED_OFFICIAL` | — |

## Dependencias añadidas por la ingesta documental (V2.1)

Docling (`docling-slim`, la distribución modular oficial) y sus modelos de PDF añaden **58 paquetes** (60 entradas de `uv.lock`, porque `torch` y `torchvision` se fijan por plataforma). Ninguna versión previa del lockfile cambió.

**Límite:** a diferencia del resto del inventario, estas filas **no** se contrastaron con PyPI ni con los repositorios oficiales. Recogen la licencia que declara la metadata de la distribución instalada en Linux, por lo que todas quedan en `NOT_VERIFIED`.

| Paquete | Versión | Relación | Licencia declarada | Estado | Observaciones |
|---|---|---|---|---|---|
| `accelerate` | 1.16.0 | transitiva | `Apache` (License) | `NOT_VERIFIED` | — |
| `annotated-doc` | 0.0.7 | transitiva | `MIT` (License-Expression) | `NOT_VERIFIED` | — |
| `attrs` | 26.1.0 | transitiva | `MIT` (License-Expression) | `NOT_VERIFIED` | — |
| `beautifulsoup4` | 4.15.0 | transitiva | `MIT License` (License) | `NOT_VERIFIED` | — |
| `click` | 8.5.1 | transitiva | `BSD-3-Clause` (License-Expression) | `NOT_VERIFIED` | — |
| `defusedxml` | 0.7.1 | transitiva | `PSFL` (License) | `NOT_VERIFIED` | — |
| `doclang` | 0.11.0 | transitiva | `Apache-2.0` (License-Expression) | `NOT_VERIFIED` | — |
| `docling-core` | 2.110.0 | transitiva | `MIT` (License-Expression) | `NOT_VERIFIED` | — |
| `docling-ibm-models` | 4.0.6 | transitiva | `MIT` (License-Expression) | `NOT_VERIFIED` | — |
| `docling-parse` | 7.29.1 | transitiva | `MIT` (License-Expression) | `NOT_VERIFIED` | — |
| `docling-slim` | 2.159.1 | directa | `MIT` (License-Expression) | `NOT_VERIFIED` | — |
| `filelock` | 4.7.0 | transitiva | `MIT` (License-Expression) | `NOT_VERIFIED` | — |
| `filetype` | 1.2.0 | transitiva | `MIT` (License) | `NOT_VERIFIED` | — |
| `fsspec` | 2026.9.0 | transitiva | `BSD-3-Clause` (License-Expression) | `NOT_VERIFIED` | — |
| `hf-xet` | 1.8.2 | transitiva | `Apache-2.0` (License-Expression) | `NOT_VERIFIED` | — |
| `huggingface-hub` | 2.8.0 | transitiva | `Apache-2.0` (License) | `NOT_VERIFIED` | — |
| `jinja2` | 3.1.6 | transitiva | `BSD License` (classifier) | `NOT_VERIFIED` | — |
| `jsonref` | 1.1.0 | transitiva | `MIT` (License) | `NOT_VERIFIED` | — |
| `jsonschema` | 4.26.0 | transitiva | `MIT` (License-Expression) | `NOT_VERIFIED` | — |
| `jsonschema-specifications` | 2025.9.1 | transitiva | `MIT` (License-Expression) | `NOT_VERIFIED` | — |
| `kernels` | 0.19.3 | transitiva | `Apache-2.0` (License) | `NOT_VERIFIED` | — |
| `langcodes` | 3.5.1 | transitiva | `MIT License` (classifier) | `NOT_VERIFIED` | — |
| `latex2mathml` | 3.81.1 | transitiva | `MIT` (License) | `NOT_VERIFIED` | — |
| `lxml` | 6.2.1 | transitiva | `BSD-3-Clause` (License) | `NOT_VERIFIED` | — |
| `markdown-it-py` | 4.4.0 | transitiva | `MIT License` (classifier) | `NOT_VERIFIED` | — |
| `marko` | 2.2.6 | transitiva | `MIT` (License) | `NOT_VERIFIED` | — |
| `markupsafe` | 3.0.4 | transitiva | `BSD-3-Clause` (License-Expression) | `NOT_VERIFIED` | — |
| `mdurl` | 0.1.2 | transitiva | `MIT License` (classifier) | `NOT_VERIFIED` | — |
| `mpmath` | 1.3.0 | transitiva | `BSD` (License) | `NOT_VERIFIED` | — |
| `networkx` | 3.7 | transitiva | `BSD-3-Clause` (License-Expression) | `NOT_VERIFIED` | — |
| `numpy` | 2.5.5 | transitiva | `BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0` (License-Expression) | `NOT_VERIFIED` | La rueda incluye OpenBLAS. `MANUAL_REVIEW` antes de redistribuir. |
| `opencv-python-headless` | 5.1.0.95 | directa | `Apache 2.0` (License) | `NOT_VERIFIED` | La rueda incluye FFmpeg y otras bibliotecas (ver `LICENSE-3RD-PARTY.txt`). `MANUAL_REVIEW` antes de redistribuir. |
| `pandas` | 3.1.2 | transitiva | `BSD-3-Clause` (License-Expression) | `NOT_VERIFIED` | — |
| `pillow` | 13.0.0 | transitiva | `MIT-CMU` (License-Expression) | `NOT_VERIFIED` | La rueda incluye bibliotecas de imagen y tipografía. |
| `psutil` | 7.2.2 | transitiva | `BSD-3-Clause` (License) | `NOT_VERIFIED` | — |
| `pydantic-settings` | 2.16.4 | transitiva | `MIT` (License-Expression) | `NOT_VERIFIED` | — |
| `python-dateutil` | 4.0.0 | transitiva | `BSD-3-Clause` (License-Expression) | `NOT_VERIFIED` | — |
| `python-dotenv` | 1.2.4 | transitiva | `BSD-3-Clause` (License) | `NOT_VERIFIED` | — |
| `pywin32` | 312 | transitiva | sin consultar | `NOT_VERIFIED` | Marcador de plataforma (Windows); no se instala en Linux ni se leyó su metadata. |
| `referencing` | 0.37.0 | transitiva | `MIT` (License-Expression) | `NOT_VERIFIED` | — |
| `regex` | 2026.12.19 | transitiva | `Apache-2.0 AND CNRI-Python` (License-Expression) | `NOT_VERIFIED` | — |
| `rich` | 15.0.0 | transitiva | `MIT` (License) | `NOT_VERIFIED` | — |
| `rpds-py` | 2026.9.1 | transitiva | `MIT` (License-Expression) | `NOT_VERIFIED` | — |
| `rtree` | 1.4.1 | transitiva | `MIT` (License-Expression) | `NOT_VERIFIED` | — |
| `safetensors` | 0.8.0 | transitiva | `Apache Software License` (classifier) | `NOT_VERIFIED` | — |
| `scipy` | 1.18.1 | transitiva | `BSD License` (classifier) | `NOT_VERIFIED` | La rueda incluye OpenBLAS, `libgfortran` y `libquadmath`. `MANUAL_REVIEW` antes de redistribuir. |
| `setuptools` | 84.2.1 | transitiva | `MIT` (License-Expression) | `NOT_VERIFIED` | — |
| `shellingham` | 1.5.4 | transitiva | `ISC License` (License) | `NOT_VERIFIED` | — |
| `soupsieve` | 4.1.6 | transitiva | `MIT` (License-Expression) | `NOT_VERIFIED` | — |
| `sympy` | 1.14.0 | transitiva | `BSD` (License) | `NOT_VERIFIED` | — |
| `tabulate` | 0.10.0 | transitiva | `MIT` (License-Expression) | `NOT_VERIFIED` | — |
| `tokenizers` | 0.23.3 | transitiva | `Apache Software License` (classifier) | `NOT_VERIFIED` | — |
| `tomlkit` | 0.15.3 | transitiva | `MIT` (License-Expression) | `NOT_VERIFIED` | — |
| `torch` | 2.16.0 y 2.16.0+cpu | directa | `Apache-2.0 AND Apache-2.0 WITH LLVM-exception AND BSD-2-Clause AND BSD-3-Clause AND BSL-1.0 AND ISC AND MIT AND Zlib` (License-Expression) | `NOT_VERIFIED` | Rueda CPU desde el índice de PyTorch en Linux (`+cpu`); la rueda incluye `libgomp` y `libgfortran`. `MANUAL_REVIEW` antes de redistribuir. |
| `torchvision` | 0.29.2 y 0.29.2+cpu | directa | `BSD` (License) | `NOT_VERIFIED` | Rueda CPU en Linux; incluye bibliotecas de imagen. |
| `tqdm` | 4.70.2 | transitiva | `MPL-2.0 AND MIT` (License) | `NOT_VERIFIED` | Copyleft limitado (MPL-2.0). |
| `transformers` | 5.27.1 | transitiva | `Apache 2.0 License` (License) | `NOT_VERIFIED` | — |
| `typer` | 0.27.3 | transitiva | `MIT` (License-Expression) | `NOT_VERIFIED` | — |

### Bibliotecas nativas incluidas en las ruedas nuevas

La licencia declarada por un paquete no cubre necesariamente las bibliotecas que su rueda incluye. En la instalación Linux se observaron, entre otras: FFmpeg (LGPL según los avisos de `opencv-python-headless`), `libgfortran` y `libgomp` (GPL-3.0 con la excepción de la biblioteca de ejecución de GCC), `libquadmath` (LGPL) y OpenBLAS. No afecta a este repositorio, que no redistribuye ruedas; **una imagen de contenedor o un artefacto empaquetado sí las redistribuiría** y exige revisión previa (`MANUAL_REVIEW`).

### Modelos descargados para PDF

No forman parte del repositorio. Docling los descarga a la caché de Hugging Face de cada usuario en la primera conversión de un PDF. La licencia indicada es la que declara la ficha de cada modelo (`NOT_VERIFIED`):

| Modelo | Revisión observada | Licencia declarada |
|---|---|---|
| `docling-project/docling-layout-heron` | `8f39ad3c0b4c58e9c2d2c84a38465abf757272d8` | `apache-2.0` |
| `docling-project/docling-models` (TableFormer) | `fc0f2d45e2218ea24bce5045f58a389aed16dc23` | `cdla-permissive-2.0` |

## Dependencias añadidas por la recuperación (V2.2)

**Fecha:** 2026-12-22. Leídas de la distribución instalada desde `uv.lock`; **no** contrastadas con PyPI ni con el repositorio oficial. `pyyaml`, ya inventariada, pasa además a ser dependencia de ejecución.

| Paquete | Versión | Relación | Licencia declarada | Texto en la distribución | Estado |
|---|---|---|---|---|---|
| `cohere` | 7.4.0 | directa | MIT | `LICENSE` | `VERIFIED_IN_DISTRIBUTION` |
| `fastavro` | 1.14.0 | transitiva (`cohere`) | MIT | `LICENSE`, `NOTICE.txt` | `VERIFIED_IN_DISTRIBUTION` |
| `types-requests` | 2.33.0.20261030 | transitiva (`cohere`) | Apache-2.0 | `LICENSE` | `VERIFIED_IN_DISTRIBUTION` |

# Bitácora de decisiones de diseño — meshcol

Este documento registra las decisiones importantes del proyecto y el *por qué*
detrás de cada una. La idea es poder mirar atrás dentro de seis meses y entender
no solo *qué* hicimos, sino *por qué* lo hicimos así.

---

## 2026-06-22 — Setup inicial + VLE

### Decisiones

1. **Gestor de entorno: `uv`.**
   - *Por qué:* es muchísimo más rápido que pip/venv/poetry (está escrito en Rust),
     resuelve y fija dependencias con un `uv.lock` reproducible, y maneja la versión
     de Python por nosotros. Un solo comando (`uv sync`) deja el entorno listo.
   - *Alternativas consideradas:* `pip + venv` (manual, sin lockfile robusto) y
     `poetry` (más lento, históricamente conflictivo con paquetes científicos).

2. **Nombre del paquete: `meshcol`.**
   - *Por qué:* "mesh" (malla/discretización de etapas de la columna) + "col" (column).
     Corto, disponible, y describe la idea de discretizar la columna en etapas.

3. **Repositorio público.**
   - *Por qué:* es un proyecto educativo; tenerlo público sirve de portfolio y obliga
     a mantener el código y la documentación prolijos. Licencia MIT (permisiva).

4. **"src layout" (`src/meshcol/`).**
   - *Por qué:* evita el clásico bug de "importa desde el directorio en vez de desde
     el paquete instalado". Al estar el código bajo `src/`, los tests corren contra el
     paquete realmente instalado en el entorno, no contra los archivos sueltos.

5. **Termodinámica con `thermo` + `ugropy`.**
   - *Por qué `thermo`:* trae bases de datos de propiedades (Antoine, críticas, Cp...) y
     algoritmos de equilibrio (flash, burbuja, rocío) ya implementados y validados.
     No queremos reescribir la termodinámica desde cero en el Bloque 1.
   - *Por qué `ugropy`:* para mezclas no ideales (etanol-agua) necesitamos un modelo de
     coeficientes de actividad. Usamos UNIFAC, que es *predictivo*: estima la no-idealidad
     a partir de los grupos funcionales de cada molécula. `ugropy` asigna esos grupos
     automáticamente a partir del nombre del compuesto, y se los pasamos a `thermo`.

### Resultado esperado

- `meshcol/vle.py` con: presión de vapor (Antoine), punto de burbuja de binaria,
  y generación de datos para diagramas T-x-y e y-x.
- Ejemplo que reproduce:
  - benceno-tolueno @ 1 atm (casi ideal, la curva y-x **no** cruza la diagonal).
  - etanol-agua @ 1 atm (no ideal, la curva y-x **cruza** la diagonal cerca de x ≈ 0.894:
    el azeótropo).

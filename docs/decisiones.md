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

### Decisiones tecnicas del Bloque 1 (implementacion)

Estas tres decisiones surgieron al implementar `vle.py`. Quedan documentadas
para entender por que el codigo usa estos modelos y no otros.

6. **Presion de vapor: forzamos el metodo `ANTOINE_POLING`.**
   - *Que decidimos:* en vez de dejar que `thermo` elija su metodo "mas preciso"
     por defecto (que para varios compuestos es Wagner o `HEOS_FIT`), pedimos
     explicitamente el metodo `ANTOINE_POLING` al calcular la presion de vapor.
   - *Por que:* Antoine es el modelo que se ve en el curso, asi que forzarlo da
     trazabilidad (sabemos exactamente que ecuacion y que parametros se usaron).
     De todos modos, los metodos mas precisos (Wagner, `HEOS_FIT`) siguen
     disponibles en `thermo` por si en algun momento los necesitamos.

7. **Modelo de actividad: UNIFAC clasico (`version=0`).**
   - *Que decidimos:* para los coeficientes de actividad de la fase liquida usamos
     UNIFAC clasico (la variante VLE original, `version=0` en `thermo`).
   - *Por que:* es un modelo *predictivo*, no necesita parametros binarios ajustados
     a datos experimentales (a diferencia de NRTL, Wilson o UNIQUAC). Ademas, la
     numeracion de subgrupos que devuelve `ugropy` (`subgroups_num`) coincide con la
     que espera `thermo`, asi que encajan directo, sin tabla de traduccion.

8. **Fase vapor: gas ideal (`IdealGas`).**
   - *Que decidimos:* modelamos el vapor como gas ideal.
   - *Por que:* es valido a presion baja o moderada (~1 atm), que es nuestro caso de
     estudio. Asi el equilibrio queda como un planteo gamma-phi simplificado (gamma
     por UNIFAC en el liquido, vapor ideal). Si en el futuro trabajamos a presion
     alta, habria que reemplazarlo por una ecuacion de estado cubica
     (Peng-Robinson o SRK).

---

## 2026-06-24 - Bloque 2: ThermoPackage N-componente

### Decisiones

9. **Refactor BinaryVLE -> ThermoPackage (N componentes).**
   - *Que:* se generalizo el motor de 2 a N componentes en pasos chicos (constructor,
     luego bubble_point con vector xs), dejando BinaryVLE intacta como red de seguridad.
   - *Por que:* el solver de columna necesita manejar mezclas de cualquier numero de
     componentes. Hacerlo por pasos verificados evita romper lo que ya andaba.

10. **K_values via coeficientes de fugacidad (phi_L / phi_V).**
    - *Que:* K_i se calcula como el cociente de los coeficientes de fugacidad de cada
      fase reevaluando las fases con .to(T,P,zs), en vez de armar K_i = gamma*Psat/P a mano.
    - *Por que:* usa la maquinaria de thermo de forma rigurosa y queda valido si despues
      cambiamos el modelo de fase (p. ej. vapor no ideal). Se verifico que da identico a y/x.

11. **Visualizador: figura matplotlib estatica (no sliders ni HTML).**
    - *Que:* el diagrama y-x multicomponente es una funcion que arma una figura y la
      devuelve (con opcion de guardar PNG), no una ventana interactiva con sliders.
    - *Por que:* es lo mas simple y robusto. Funciona sin entorno grafico (se testea
      guardando un PNG en headless/CI), no agrega dependencias (matplotlib ya estaba) y
      se invoca con una sola llamada. La eleccion del componente activo y la proporcion
      de los demas se pasan como argumentos (mas reproducible que arrastrar sliders).
      Una capa interactiva se puede agregar encima mas adelante si hace falta.

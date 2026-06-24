# meshcol

Simulador de columnas de destilación en Python, desarrollado como proyecto
educativo de Ingeniería Química. El objetivo no es solo que "funcione", sino
entender cada paso: termodinámica (VLE), método de etapas, hidráulica, etc.

## Estado

🚧 En construcción. Bloque actual: **termodinámica de equilibrio líquido-vapor (VLE)**.

## Stack

- **[uv](https://docs.astral.sh/uv/)** — gestor de entorno y dependencias.
- **[thermo](https://thermo.readthedocs.io/)** — propiedades termodinámicas y cálculos de equilibrio (flash, burbuja, rocío).
- **[ugropy](https://ugropy.readthedocs.io/)** — asignación automática de grupos de contribución (UNIFAC) a partir del nombre/estructura.
- **numpy / scipy** — cálculo numérico.
- **matplotlib** — gráficos (diagramas T-x-y, y-x).
- **pytest** — testing.

## Instalación (desarrollo)

```bash
# 1. Instalar uv (si no lo tenés):
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. Crear el entorno e instalar todo (incluye dependencias de desarrollo):
uv sync

# 3. Correr los tests:
uv run pytest
```

## Estructura

```
meshcol/
├── src/meshcol/        # el paquete
│   ├── __init__.py
│   └── vle.py          # equilibrio líquido-vapor (presión de vapor, burbuja, T-x-y, y-x)
├── examples/           # scripts de ejemplo que generan figuras
├── tests/              # tests con pytest
├── docs/
│   └── decisiones.md   # bitácora de decisiones de diseño
├── pyproject.toml      # configuración del proyecto y dependencias (uv)
└── uv.lock             # versiones fijadas (reproducibilidad)
```

## Interfaz (app web)

meshcol incluye una interfaz tipo simulador de procesos (Streamlit): se elige el
sistema y las condiciones de la columna, se aprieta **Simular** y se ven los
perfiles de temperatura, composicion y caudales, una tabla por etapa, el esquema
de la columna con la animacion de convergencia, y los diagramas de equilibrio.

Con `uv` (recomendado):

```bash
uv run --group app streamlit run app.py
```

O con `pip` (entorno propio, sin uv):

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

Se abre en el navegador (por defecto http://localhost:8501). El caso por defecto
(etanol-agua, 4 etapas) converge sin problemas.

## Ejemplos (scripts)

```bash
uv run python examples/vle_diagrams.py     # diagramas de equilibrio
uv run python examples/solve_column.py     # resuelve una columna por consola
```

## Licencia

MIT — ver [LICENSE](LICENSE).

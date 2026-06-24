"""
meshcol — UI web del simulador de VLE (Streamlit).

Esta app es una "cáscara" interactiva alrededor de `meshcol.vle`: NO reimplementa
nada de termodinámica, solo le pone perillas (sliders, selectores) y dibuja los
resultados en el browser. Toda la física vive en `src/meshcol/vle.py`.

Correr en local:
    uv run --group app streamlit run app/streamlit_app.py

Bloques de esta app:
    1) Configuración de la página y datos de los sistemas.
    2) Construcción CACHEADA del motor VLE (es caro armarlo).
    3) Barra lateral: el usuario elige sistema, presión y resolución.
    4) Diagramas T-x-y e y-x.
    5) Calculadora interactiva de punto de burbuja.
"""

import warnings

import matplotlib.pyplot as plt
import streamlit as st

from meshcol.vle import BinaryVLE

warnings.filterwarnings("ignore")  # silencia los DeprecationWarning de pubchempy/ugropy

# =============================================================================
# 1) Configuración de la página y catálogo de sistemas
# =============================================================================
st.set_page_config(page_title="meshcol · VLE", page_icon="⚗️", layout="wide")

# Sistemas precargados. Guardamos el SMILES de cada componente para que ugropy
# arme la molécula LOCALMENTE (con RDKit) y no tenga que consultar PubChem por
# internet. Así la app funciona offline para estos sistemas.
PRESETS = {
    "Benceno – Tolueno (casi ideal)": {
        "components": ("benzene", "toluene"),
        "smiles": ("c1ccccc1", "Cc1ccccc1"),
    },
    "Etanol – Agua (azeótropo ~0.894)": {
        "components": ("ethanol", "water"),
        "smiles": ("CCO", "O"),
    },
    "Metanol – Agua (no ideal, sin azeótropo)": {
        "components": ("methanol", "water"),
        "smiles": ("CO", "O"),
    },
}

ATM = 101325.0  # 1 atm en Pascal (unidades internas de thermo).


# =============================================================================
# 2) Motor VLE cacheado
# =============================================================================
# Construir un BinaryVLE arma todo el flasher de thermo: es relativamente caro.
# `@st.cache_resource` hace que, para un mismo sistema, se construya UNA sola vez
# y se reutilice entre interacciones (cada vez que movés un slider, Streamlit
# re-ejecuta TODO el script, así que sin cache reconstruiríamos el motor siempre).
@st.cache_resource(show_spinner="Armando el motor termodinámico…")
def get_vle(components: tuple[str, str], smiles: tuple[str, str]) -> BinaryVLE:
    return BinaryVLE(components, identifiers=smiles, identifier_type="smiles")


# Los datos de los diagramas dependen solo de (sistema, presión, n): los cacheamos
# con `@st.cache_data` para no recalcular el barrido completo en cada rerun.
@st.cache_data(show_spinner="Calculando el equilibrio…")
def get_txy(preset_name: str, P: float, n: int) -> dict:
    p = PRESETS[preset_name]
    vle = get_vle(p["components"], p["smiles"])
    data = vle.txy(P, n=n)
    # Convertimos arrays de numpy a listas para que el cache los serialice bien.
    return {
        "x1": data["x1"].tolist(),
        "y1": data["y1"].tolist(),
        "T_C": data["T_C"].tolist(),
        "azeotrope": vle.azeotrope(P),
    }


# =============================================================================
# 3) Barra lateral: controles
# =============================================================================
st.title("⚗️ meshcol — Equilibrio líquido-vapor")
st.caption(
    "Diagramas T-x-y e y-x de mezclas binarias. Modelo de actividad UNIFAC "
    "(predictivo) + presión de vapor de Antoine, vía `thermo` y `ugropy`."
)

with st.sidebar:
    st.header("Parámetros")
    preset_name = st.selectbox("Sistema", list(PRESETS.keys()))
    P_atm = st.slider("Presión [atm]", 0.2, 5.0, 1.0, step=0.1)
    n = st.slider("Puntos del barrido", 11, 101, 51, step=10)
    P = P_atm * ATM

comp = PRESETS[preset_name]["components"]
name1, name2 = comp
data = get_txy(preset_name, P, n)
az = data["azeotrope"]

# =============================================================================
# 4) Diagramas T-x-y e y-x
# =============================================================================
col_txy, col_yx = st.columns(2)

with col_txy:
    fig1, ax = plt.subplots(figsize=(5, 4.2))
    ax.plot(data["x1"], data["T_C"], color="tab:blue", label="líquido (burbuja)")
    ax.plot(data["y1"], data["T_C"], color="tab:red", label="vapor (rocío)")
    ax.set_xlabel(f"x, y  (fracción molar de {name1})")
    ax.set_ylabel("Temperatura [°C]")
    ax.set_title(f"T-x-y · {name1}-{name2}")
    ax.set_xlim(0, 1)
    ax.grid(True, alpha=0.3)
    ax.legend()
    st.pyplot(fig1)

with col_yx:
    fig2, ax = plt.subplots(figsize=(5, 4.2))
    ax.plot(data["x1"], data["y1"], color="tab:green", label="y-x")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.6, label="diagonal y = x")
    if az is not None:
        ax.plot(az, az, "o", color="black", markersize=7)
    ax.set_xlabel(f"x  (líquido, {name1})")
    ax.set_ylabel(f"y  (vapor, {name1})")
    ax.set_title(f"y-x · {name1}-{name2}")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")
    st.pyplot(fig2)

# Mensaje sobre el azeótropo.
if az is not None:
    st.success(
        f"**Azeótropo detectado** en x({name1}) ≈ **{az:.3f}** "
        f"@ {P_atm:.1f} atm — la curva y-x cruza la diagonal: por destilación "
        "simple no se puede superar esa composición."
    )
else:
    st.info(
        f"Sin azeótropo @ {P_atm:.1f} atm: la curva y-x no cruza la diagonal, "
        "así que (en teoría) la destilación puede separar los componentes puros."
    )

# =============================================================================
# 5) Calculadora interactiva de punto de burbuja
# =============================================================================
st.divider()
st.subheader("Punto de burbuja")
st.caption(
    "Elegí la composición del líquido y obtené la temperatura a la que aparece la "
    "primera burbuja y la composición de ese vapor."
)

x1 = st.slider(f"x({name1}) en el líquido", 0.0, 1.0, 0.5, step=0.01)
vle = get_vle(comp, PRESETS[preset_name]["smiles"])
bp = vle.bubble_point(x1=x1, P=P)

m1, m2, m3 = st.columns(3)
m1.metric("Temperatura de burbuja", f"{bp.T_celsius:.2f} °C")
m2.metric(f"y({name1}) en el vapor", f"{bp.y1:.3f}")
m3.metric("Enriquecimiento (y − x)", f"{bp.y1 - x1:+.3f}")

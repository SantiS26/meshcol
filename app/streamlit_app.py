"""
meshcol -- UI web del simulador de VLE (Streamlit).

Esta app es una "cascara" interactiva alrededor de meshcol.vle / meshcol.viz: NO
reimplementa termodinamica, solo le pone perillas (selectores, sliders) y dibuja
los resultados en el browser. Toda la fisica vive en src/meshcol/.

Correr en local:
    uv run --group app streamlit run app/streamlit_app.py

Tiene DOS modos (se elige en la barra lateral):
    - Binario:        diagramas T-x-y e y-x clasicos (2 componentes) + calculadora
                      de punto de burbuja. Usa BinaryVLE.
    - Multicomponente: diagrama y-x para N componentes, eligiendo el componente
                      activo (el de los ejes) y la proporcion de los demas. Usa
                      ThermoPackage + meshcol.viz.
"""

import warnings

import matplotlib.pyplot as plt
import streamlit as st

from meshcol.vle import BinaryVLE, ThermoPackage
from meshcol.viz import yx_multicomponent_data

warnings.filterwarnings("ignore")  # silencia DeprecationWarning de pubchempy/ugropy

ATM = 101325.0  # 1 atm en Pascal (unidades internas de thermo)

# =============================================================================
# 1) Catalogos de componentes / sistemas
# =============================================================================
# Guardamos el SMILES de cada componente para que ugropy arme la molecula en
# LOCAL (con RDKit) sin consultar PubChem por internet -> la app corre offline.
st.set_page_config(
    page_title="meshcol VLE", layout="wide", initial_sidebar_state="expanded"
)

# Sistemas binarios precargados (modo Binario).
PRESETS = {
    "Benceno - Tolueno (casi ideal)": {
        "components": ("benzene", "toluene"),
        "smiles": ("c1ccccc1", "Cc1ccccc1"),
    },
    "Etanol - Agua (azeotropo ~0.894)": {
        "components": ("ethanol", "water"),
        "smiles": ("CCO", "O"),
    },
    "Metanol - Agua (no ideal, sin azeotropo)": {
        "components": ("methanol", "water"),
        "smiles": ("CO", "O"),
    },
}

# Componentes disponibles para el modo Multicomponente (nombre -> SMILES).
KNOWN_COMPONENTS = {
    "ethanol": "CCO",
    "water": "O",
    "methanol": "CO",
    "benzene": "c1ccccc1",
    "toluene": "Cc1ccccc1",
    "acetone": "CC(=O)C",
    "n-hexane": "CCCCCC",
    "1-propanol": "CCCO",
    "2-propanol": "CC(C)O",
    "chloroform": "C(Cl)(Cl)Cl",
}


# =============================================================================
# 2) Motores cacheados
# =============================================================================
# Construir un motor arma todo el flasher de thermo: es caro. Con cache_resource
# se construye UNA vez por sistema y se reutiliza entre interacciones (cada slider
# re-ejecuta el script entero, asi que sin cache reconstruiriamos siempre).
@st.cache_resource(show_spinner="Armando el motor termodinamico...")
def get_vle(components: tuple, smiles: tuple) -> BinaryVLE:
    return BinaryVLE(components, identifiers=smiles, identifier_type="smiles")


@st.cache_resource(show_spinner="Armando el motor termodinamico...")
def get_package(names: tuple) -> ThermoPackage:
    smiles = [KNOWN_COMPONENTS[n] for n in names]
    return ThermoPackage(list(names), identifiers=smiles, identifier_type="smiles")


# Los datos de los diagramas dependen solo de los parametros (todos hashables):
# los cacheamos con cache_data para no rehacer el barrido en cada rerun.
@st.cache_data(show_spinner="Calculando el equilibrio...")
def get_txy(preset_name: str, P: float, n: int) -> dict:
    p = PRESETS[preset_name]
    vle = get_vle(p["components"], p["smiles"])
    data = vle.txy(P, n=n)
    return {
        "x1": data["x1"].tolist(),
        "y1": data["y1"].tolist(),
        "T_C": data["T_C"].tolist(),
        "azeotrope": vle.azeotrope(P),
    }


@st.cache_data(show_spinner="Calculando el equilibrio...")
def get_mc_data(names: tuple, active: str, P: float, others_ratio: tuple, n: int) -> dict:
    pkg = get_package(names)
    d = yx_multicomponent_data(pkg, active, P, list(others_ratio), n)
    return {"x": d["x"].tolist(), "y": d["y"].tolist()}


# =============================================================================
# 3) Encabezado + selector de modo
# =============================================================================
st.title("meshcol -- Equilibrio liquido-vapor")
st.caption(
    "Modelo de actividad UNIFAC (predictivo) + presion de vapor de Antoine, "
    "via thermo y ugropy."
)

# El modo es la decision principal: va en el cuerpo (siempre visible), no en la
# sidebar (que se colapsa en pantallas/viewports angostos).
mode = st.radio("Modo", ["Binario", "Multicomponente"], horizontal=True)

with st.sidebar:
    st.header("Parametros")
    P_atm = st.slider("Presion [atm]", 0.2, 5.0, 1.0, step=0.1)
    n = st.slider("Puntos del barrido", 11, 101, 51, step=10)
P = P_atm * ATM


# =============================================================================
# 4) MODO BINARIO: T-x-y, y-x y punto de burbuja
# =============================================================================
def render_binary():
    with st.sidebar:
        preset_name = st.selectbox("Sistema", list(PRESETS.keys()))

    comp = PRESETS[preset_name]["components"]
    name1, name2 = comp
    data = get_txy(preset_name, P, n)
    az = data["azeotrope"]

    col_txy, col_yx = st.columns(2)
    with col_txy:
        fig1, ax = plt.subplots(figsize=(5, 4.2))
        ax.plot(data["x1"], data["T_C"], color="tab:blue", label="liquido (burbuja)")
        ax.plot(data["y1"], data["T_C"], color="tab:red", label="vapor (rocio)")
        ax.set_xlabel(f"x, y  (fraccion molar de {name1})")
        ax.set_ylabel("Temperatura [C]")
        ax.set_title(f"T-x-y - {name1}-{name2}")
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
        ax.set_xlabel(f"x  (liquido, {name1})")
        ax.set_ylabel(f"y  (vapor, {name1})")
        ax.set_title(f"y-x - {name1}-{name2}")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right")
        st.pyplot(fig2)

    if az is not None:
        st.success(
            f"Azeotropo detectado en x({name1}) ~ {az:.3f} @ {P_atm:.1f} atm: la "
            "curva y-x cruza la diagonal, asi que por destilacion simple no se "
            "puede superar esa composicion."
        )
    else:
        st.info(
            f"Sin azeotropo @ {P_atm:.1f} atm: la curva y-x no cruza la diagonal, "
            "asi que (en teoria) la destilacion puede separar los puros."
        )

    st.divider()
    st.subheader("Punto de burbuja")
    x1 = st.slider(f"x({name1}) en el liquido", 0.0, 1.0, 0.5, step=0.01)
    vle = get_vle(comp, PRESETS[preset_name]["smiles"])
    bp = vle.bubble_point(x1=x1, P=P)
    m1, m2, m3 = st.columns(3)
    m1.metric("Temperatura de burbuja", f"{bp.T_celsius:.2f} C")
    m2.metric(f"y({name1}) en el vapor", f"{bp.y1:.3f}")
    m3.metric("Enriquecimiento (y - x)", f"{bp.y1 - x1:+.3f}")


# =============================================================================
# 5) MODO MULTICOMPONENTE: diagrama y-x para N componentes
# =============================================================================
def render_multicomponent():
    with st.sidebar:
        selected = st.multiselect(
            "Componentes (elegi 2 o mas)",
            list(KNOWN_COMPONENTS.keys()),
            default=["ethanol", "water", "methanol"],
        )

    st.subheader("Diagrama y-x multicomponente")
    st.caption(
        "En una mezcla de N componentes no se puede dibujar y vs x sin fijar grados "
        "de libertad. Elegimos UN componente activo (el de los ejes) y una proporcion "
        "fija entre los demas; barremos x_activo de 0 a 1 y los otros se reparten el "
        "resto (1 - x_activo). En cada punto se calcula el punto de burbuja real."
    )

    if len(selected) < 2:
        st.warning("Elegi al menos 2 componentes en la barra lateral.")
        return

    active = st.selectbox("Componente activo (va en los ejes)", selected)
    others = [c for c in selected if c != active]

    st.markdown("**Proporcion relativa de los demas componentes**")
    cols = st.columns(len(others))
    ratios = []
    for c, col in zip(others, cols):
        ratios.append(col.slider(f"peso {c}", 0.1, 5.0, 1.0, step=0.1))

    # 'others' esta en el mismo orden que los componentes del paquete (excluyendo
    # el activo), asi que 'ratios' ya queda alineado a lo que espera el visualizador.
    data = get_mc_data(tuple(selected), active, P, tuple(ratios), n)

    col_plot, col_info = st.columns([3, 2])
    with col_plot:
        fig, ax = plt.subplots(figsize=(5.5, 5.5))
        ax.plot(data["x"], data["y"], color="tab:green", label=f"y-x ({active})")
        ax.plot([0, 1], [0, 1], "k--", alpha=0.6, label="diagonal y = x")
        ax.set_xlabel(f"x  (liquido, {active})")
        ax.set_ylabel(f"y  (vapor, {active})")
        otros = ", ".join(others)
        ax.set_title(f"y-x de {active}\n(resto: {otros}) @ {P_atm:.2f} atm")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="lower right")
        st.pyplot(fig)

    with col_info:
        st.markdown("**Composicion en cada punto del barrido**")
        st.caption(
            "Para cada x del componente activo, el resto (1 - x) se reparte entre "
            "los demas segun los pesos de arriba (suma 1)."
        )
        wsum = sum(ratios)
        rows = []
        for c, w in zip(others, ratios):
            rows.append({"componente": c, "fraccion del resto": f"{w / wsum:.3f}"})
        st.table(rows)


# =============================================================================
# 6) Despacho segun el modo elegido
# =============================================================================
if mode == "Binario":
    render_binary()
else:
    render_multicomponent()

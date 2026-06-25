"""
meshcol -- interfaz de simulacion de columnas de destilacion (Streamlit).

Esta app es SOLO interfaz: importa la logica de meshcol (Column, ThermoPackage)
y se encarga de la presentacion (inputs, graficos, tablas). NO resuelve nada por
su cuenta: el solver es Column.solve().

Correr en local:
    pip install -r requirements.txt
    streamlit run app.py

Organizacion del archivo:
    1) Constantes y catalogo de componentes.
    2) Estilo (tema claro tecnico + un poco de CSS para el header).
    3) Motores cacheados (construir/resolver es caro: se guarda).
    4) Graficos: perfiles (plotly) y esquema de la columna (matplotlib).
    5) Barra lateral con los inputs por seccion.
    6) Cuerpo: resumen + pestañas (Resultados / Tabla / Columna / Equilibrio).
"""

import os
import sys
import warnings

# meshcol vive en src/ (src-layout). Para poder correr "streamlit run app.py" sin
# instalar el paquete, agregamos src/ al path ANTES de importar meshcol. Asi el
# flujo "pip install -r requirements.txt; streamlit run app.py" funciona directo.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch
from plotly.subplots import make_subplots

from meshcol.column import Column
from meshcol.vle import ThermoPackage

warnings.filterwarnings("ignore")  # silencia DeprecationWarning de pubchempy/ugropy

# =============================================================================
# 1) Constantes y catalogo
# =============================================================================
ATM = 101325.0

# Componentes con su SMILES, para que ugropy arme la molecula en local (offline).
# Todos verificados: thermo tiene datos y ugropy les asigna grupos UNIFAC.
# ("2-butanone" es la MEK, metil etil cetona.)
KNOWN_COMPONENTS = {
    "methanol": "CO",
    "ethanol": "CCO",
    "1-propanol": "CCCO",
    "2-propanol": "CC(C)O",
    "1-butanol": "CCCCO",
    "water": "O",
    "pentane": "CCCCC",
    "hexane": "CCCCCC",
    "heptane": "CCCCCCC",
    "octane": "CCCCCCCC",
    "benzene": "c1ccccc1",
    "toluene": "Cc1ccccc1",
    "cyclohexane": "C1CCCCC1",
    "acetone": "CC(=O)C",
    "2-butanone": "CCC(=O)C",
    "ethyl acetate": "CCOC(=O)C",
    "chloroform": "ClC(Cl)Cl",
    "acetonitrile": "CC#N",
    "acetic acid": "CC(=O)O",
}

# Paleta sobria (azul tecnico + acentos apagados) para componentes y corrientes.
ACCENT = "#1f4e79"
COMP_COLORS = ["#1f4e79", "#b5651d", "#3f7d3f", "#7a4f9c", "#8a6d3b"]
COLOR_L = "#1f6f6f"   # liquido (teal)
COLOR_V = "#b5651d"   # vapor (ocre)

st.set_page_config(page_title="meshcol", page_icon="⚗", layout="wide")

# =============================================================================
# 2) Estilo: header sobrio y algunos retoques de espaciado
# =============================================================================
st.markdown(
    """
    <style>
      .block-container { padding-top: 2.2rem; padding-bottom: 2rem; }
      [data-testid="stMetricValue"] { font-size: 1.4rem; }
      h2, h3 { color: #1f2d3d; }
    </style>
    """,
    unsafe_allow_html=True,
)


def header():
    st.markdown(
        """
        <div style="border-bottom: 2px solid #1f4e79; padding-bottom: 0.4rem;
                    margin-bottom: 1.1rem;">
          <span style="font-size: 1.9rem; font-weight: 700; color: #1f4e79;">
            meshcol</span>
          <span style="color: #5a6573; font-size: 0.95rem; margin-left: 0.6rem;">
            simulador de columnas de destilacion &middot; metodo Wang-Henke
            (VLE / UNIFAC)</span>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =============================================================================
# 3) Motores cacheados
# =============================================================================
@st.cache_resource(show_spinner=False)
def get_package(names):
    smiles = [KNOWN_COMPONENTS[n] for n in names]
    return ThermoPackage(list(names), identifiers=smiles, identifier_type="smiles")


@st.cache_data(show_spinner=False)
def run_solver(names, N, feed_stage, F, z, P, R, D, q):
    # Construye la columna y la resuelve guardando el historial de iteraciones.
    # z es ahora el vector COMPLETO de fracciones (una por componente).
    smiles = [KNOWN_COMPONENTS[n] for n in names]
    col = Column(
        list(names),
        n_stages=N,
        feed_stage=feed_stage,
        F=F,
        z=list(z),
        P=P,
        specs={"R": R, "D": D},
        q=q,
        identifiers=smiles,
        identifier_type="smiles",
    )
    return col.solve(record_history=True)


@st.cache_data(show_spinner=False)
def equilibrio_data(names, P):
    # Datos del diagrama de equilibrio binario (reusa ThermoPackage.txy).
    pkg = get_package(names)
    d = pkg.txy(P, n=41)
    return {"x1": d["x1"].tolist(), "y1": d["y1"].tolist(), "T_C": d["T_C"].tolist()}


# =============================================================================
# 4) Graficos
# =============================================================================
def fig_perfiles(names, state):
    """Tres perfiles cientificos (T, composicion, caudales) vs etapa.

    Convencion de ingenieria: la etapa 1 (condensador) va ARRIBA, asi que el eje
    de etapas (vertical) esta invertido. Comparten ese eje para leerlos juntos.
    """
    N = len(state.T)
    stages = list(range(1, N + 1))
    T_C = [t - 273.15 for t in state.T]

    fig = make_subplots(
        rows=1, cols=3, shared_yaxes=True, horizontal_spacing=0.05,
        subplot_titles=("Temperatura", "Composicion del liquido", "Caudales"),
    )

    # Temperatura
    fig.add_trace(
        go.Scatter(x=T_C, y=stages, mode="lines+markers", name="T",
                   line=dict(color=ACCENT, width=2), showlegend=False),
        row=1, col=1,
    )
    # Composicion (una curva por componente)
    for i, nm in enumerate(names):
        xi = [state.X[j][i] for j in range(N)]
        fig.add_trace(
            go.Scatter(x=xi, y=stages, mode="lines+markers", name=nm,
                       line=dict(color=COMP_COLORS[i % len(COMP_COLORS)], width=2)),
            row=1, col=2,
        )
    # Caudales L y V
    fig.add_trace(
        go.Scatter(x=state.L, y=stages, mode="lines+markers", name="L (liquido)",
                   line=dict(color=COLOR_L, width=2)),
        row=1, col=3,
    )
    fig.add_trace(
        go.Scatter(x=state.V, y=stages, mode="lines+markers", name="V (vapor)",
                   line=dict(color=COLOR_V, width=2)),
        row=1, col=3,
    )

    fig.update_xaxes(title_text="T [C]", row=1, col=1)
    fig.update_xaxes(title_text="fraccion molar", row=1, col=2)
    fig.update_xaxes(title_text="caudal [mol/h]", row=1, col=3)
    fig.update_yaxes(autorange="reversed", title_text="Etapa", row=1, col=1)
    if N <= 20:
        fig.update_yaxes(dtick=1)
    fig.update_xaxes(showgrid=True, gridcolor="#ececec", zeroline=False)
    fig.update_yaxes(showgrid=True, gridcolor="#ececec", zeroline=False)
    fig.update_layout(
        template="simple_white", height=540,
        legend=dict(orientation="h", yanchor="bottom", y=1.10,
                    xanchor="center", x=0.5),
        margin=dict(l=60, r=20, t=80, b=50),
    )
    return fig


def fig_equilibrio(names, eq):
    """Diagrama de equilibrio binario: T-x-y (izq) e y-x (der)."""
    fig = make_subplots(
        rows=1, cols=2, horizontal_spacing=0.10,
        subplot_titles=("Diagrama T-x-y", "Diagrama y-x"),
    )
    fig.add_trace(go.Scatter(x=eq["x1"], y=eq["T_C"], mode="lines", name="liquido",
                  line=dict(color=ACCENT, width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=eq["y1"], y=eq["T_C"], mode="lines", name="vapor",
                  line=dict(color=COLOR_V, width=2)), row=1, col=1)
    fig.add_trace(go.Scatter(x=eq["x1"], y=eq["y1"], mode="lines", name="y-x",
                  line=dict(color="#3f7d3f", width=2), showlegend=False), row=1, col=2)
    fig.add_trace(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="y = x",
                  line=dict(color="#888", width=1, dash="dash"), showlegend=False),
                  row=1, col=2)
    fig.update_xaxes(title_text=f"x, y ({names[0]})", row=1, col=1)
    fig.update_yaxes(title_text="T [C]", row=1, col=1)
    fig.update_xaxes(title_text=f"x ({names[0]})", row=1, col=2)
    fig.update_yaxes(title_text=f"y ({names[0]})", row=1, col=2)
    fig.update_xaxes(showgrid=True, gridcolor="#ececec")
    fig.update_yaxes(showgrid=True, gridcolor="#ececec")
    fig.update_layout(template="simple_white", height=440,
                      margin=dict(l=60, r=20, t=70, b=50),
                      legend=dict(orientation="h", y=1.12, x=0.25))
    return fig


def fig_columna(names, state, feed_stage, meta, t_lims):
    """Esquema de la columna real, pintada por dentro con el perfil de T."""
    N = len(state.T)
    T_C = [t - 273.15 for t in state.T]
    vmin, vmax = t_lims

    fig, ax = plt.subplots(figsize=(6.4, 7.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 13)
    ax.axis("off")
    ax.set_aspect("equal")

    bx0, bx1 = 4.1, 5.9
    by0, by1 = 2.2, 10.6
    perfil = np.array(T_C).reshape(N, 1)
    im = ax.imshow(perfil, extent=[bx0, bx1, by0, by1], origin="upper",
                   aspect="auto", cmap="coolwarm", vmin=vmin, vmax=vmax, zorder=1)
    for cy in (by0, by1):
        ax.add_patch(Ellipse((5, cy), bx1 - bx0, 0.7, facecolor="#d4dce5",
                             edgecolor="#37506b", lw=1.6, zorder=2))
    ax.plot([bx0, bx0], [by0, by1], color="#37506b", lw=1.6, zorder=3)
    ax.plot([bx1, bx1], [by0, by1], color="#37506b", lw=1.6, zorder=3)
    if N <= 30:
        for s in range(1, N):
            y = by1 - s * (by1 - by0) / N
            ax.plot([bx0, bx1], [y, y], color="#37506b", lw=0.5, alpha=0.5, zorder=2)

    def y_stage(s):
        return by1 - (s - 0.5) * (by1 - by0) / N

    arrow = dict(arrowstyle="-|>", lw=2, color="#333", mutation_scale=16)

    ax.add_patch(Circle((5, 11.7), 0.55, facecolor="#eef1f5",
                        edgecolor="#37506b", lw=1.6, zorder=4))
    ax.text(5, 11.7, "Cond", ha="center", va="center", fontsize=8, zorder=5)
    ax.add_patch(FancyArrowPatch((5, by1 + 0.3), (5, 11.15), **arrow))
    ax.add_patch(FancyArrowPatch((5.55, 11.7), (7.4, 11.7), **arrow))
    ax.text(7.5, 11.7, f"Destilado\nD={meta['D']:.0f}\nx={state.X[0][0]:.3f}",
            ha="left", va="center", fontsize=8, color="#9c4d1f")
    ax.add_patch(FancyArrowPatch((4.45, 11.2), (4.45, by1 + 0.05), **arrow))
    ax.text(4.3, 11.35, f"Reflujo R={meta['R']:.1f}", ha="right", va="center", fontsize=8)

    ax.add_patch(Circle((5, 1.0), 0.55, facecolor="#eef1f5",
                        edgecolor="#37506b", lw=1.6, zorder=4))
    ax.text(5, 1.0, "Reb", ha="center", va="center", fontsize=8, zorder=5)
    ax.add_patch(FancyArrowPatch((5, 1.55), (5, by0 - 0.3), **arrow))
    ax.add_patch(FancyArrowPatch((5.55, 1.0), (7.4, 1.0), **arrow))
    ax.text(7.5, 1.0, f"Fondo\nB={meta['B']:.0f}\nx={state.X[-1][0]:.3f}",
            ha="left", va="center", fontsize=8, color="#147a52")

    yf = y_stage(feed_stage)
    ax.add_patch(FancyArrowPatch((2.2, yf), (bx0, yf),
                 arrowstyle="-|>", lw=2.5, color="#b4232a", mutation_scale=18))
    ax.text(2.1, yf, f"Feed\nF={meta['F']:.0f}\nz={meta['z'][0]:.2f}",
            ha="right", va="center", fontsize=8, color="#b4232a")
    ax.text(5, yf, f"etapa {feed_stage}", ha="center", va="center", fontsize=7,
            zorder=5, bbox=dict(boxstyle="round,pad=0.15", fc="white",
                                ec="#b4232a", alpha=0.85))

    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("Temperatura [C]")
    fig.tight_layout()
    return fig


# =============================================================================
# 5) Barra lateral: inputs por seccion
# =============================================================================
def sidebar_inputs():
    # Todos los numeros son CAMPOS DE TEXTO (st.number_input), no sliders: asi el
    # usuario puede escribir cualquier valor dentro de rangos amplios. Despues se
    # validan a mano y, si algo no cierra, se muestra un mensaje claro.
    with st.sidebar:
        st.markdown("### Configuracion")

        st.markdown("**Sistema**")
        selected = st.multiselect(
            "Componentes (elegi 2 o mas)",
            list(KNOWN_COMPONENTS.keys()),
            default=["ethanol", "water"],
        )

        st.markdown("**Geometria**")
        N = int(st.number_input("Numero de etapas N", min_value=2, max_value=200,
                                value=4, step=1))
        feed_stage = int(st.number_input("Etapa de alimentacion", min_value=1,
                                         max_value=200, value=min(3, N), step=1))

        st.markdown("**Alimentacion**")
        F = st.number_input("Caudal F [mol/h]", min_value=0.001, value=100.0,
                            step=10.0)
        st.caption("Fracciones molares del feed (deben sumar 1):")
        n = len(selected)
        z = []
        for comp in selected:
            zi = st.number_input(
                f"z  {comp}", min_value=0.0, max_value=1.0,
                value=round(1.0 / n, 4) if n else 0.0,
                step=0.01, format="%.4f", key=f"z_{comp}",
            )
            z.append(zi)
        st.selectbox("Estado termico", ["Liquido saturado (q = 1)"], index=0)
        q = 1.0  # el modelo actual asume alimentacion liquida saturada

        st.markdown("**Operacion**")
        P_atm = st.number_input("Presion [atm]", min_value=0.01, max_value=100.0,
                                value=1.0, step=0.1)
        R = st.number_input("Relacion de reflujo R", min_value=0.0, max_value=1000.0,
                            value=2.0, step=0.5)
        D = st.number_input("Destilado D [mol/h]", min_value=0.0, value=40.0,
                            step=5.0)

        st.divider()
        simular = st.button("Simular", type="primary", use_container_width=True)

    # --- Validaciones de sensatez, con mensajes claros -----------------------
    errores = []
    if len(selected) < 2:
        errores.append("Elegi al menos 2 componentes.")
    if len(selected) >= 2 and abs(sum(z) - 1.0) > 1e-6:
        errores.append(f"Las fracciones z deben sumar 1 (ahora suman {sum(z):.4f}).")
    if not 1 <= feed_stage <= N:
        errores.append(f"La etapa de alimentacion debe estar entre 1 y N = {N}.")
    if not 0.0 < D < F:
        errores.append(f"El destilado D debe estar entre 0 y F = {F:.4g}.")
    for e in errores:
        st.sidebar.error(e)

    # Devolvemos los parametros solo si se apreto Simular y todo es valido.
    if simular and not errores:
        return (tuple(selected), N, feed_stage, F, tuple(z), P_atm * ATM, R, D, q)
    return None


# =============================================================================
# 6) Cuerpo
# =============================================================================
def render_resumen(res, meta, names):
    c = st.columns(5)
    c[0].metric("Convergencia", "Si" if res.converged else "No")
    c[1].metric("Iteraciones", res.iterations)
    c[2].metric(f"Destilado x({names[0]})", f"{res.distillate[0]:.4f}")
    c[3].metric(f"Fondo x({names[0]})", f"{res.bottoms[0]:.4f}")
    # Balance global: residuo maximo entre componentes de  F*z - (D*x_D + B*x_B).
    resid = 0.0
    for i in range(len(names)):
        entra = meta["F"] * meta["z"][i]
        sale = meta["D"] * res.distillate[i] + meta["B"] * res.bottoms[i]
        resid = max(resid, abs(entra - sale))
    c[4].metric("Balance (residuo max)", f"{resid:.2e}")


def render_tabla(res, names):
    filas = []
    for j in range(len(res.T)):
        fila = {"Etapa": j + 1, "T [C]": round(res.T[j] - 273.15, 2)}
        for i, nm in enumerate(names):
            fila[f"x_{nm}"] = round(res.X[j][i], 4)
        for i, nm in enumerate(names):
            fila[f"y_{nm}"] = round(res.Y[j][i], 4)
        fila["L [mol/h]"] = round(res.L[j], 2)
        fila["V [mol/h]"] = round(res.V[j], 2)
        filas.append(fila)
    df = pd.DataFrame(filas)
    st.dataframe(df, hide_index=True, use_container_width=True)


def render_columna(res, names, feed_stage, meta):
    n_fotos = len(res.history)
    st.caption(
        "Animacion de convergencia: move el slider para ver como el solver itera "
        "desde la conjetura inicial hasta la solucion."
    )
    k = st.slider("Iteracion", 0, n_fotos - 1, n_fotos - 1)
    etiqueta = "conjetura inicial" if k == 0 else f"iteracion {k}"
    st.caption(f"Mostrando: {etiqueta} (de {n_fotos - 1} iteraciones)")

    todas_T = [t - 273.15 for foto in res.history for t in foto.T]
    t_lims = (min(todas_T), max(todas_T))
    if t_lims[0] == t_lims[1]:
        t_lims = (t_lims[0] - 1.0, t_lims[1] + 1.0)

    izq, der = st.columns([3, 2])
    with izq:
        st.pyplot(fig_columna(names, res.history[k], feed_stage, meta, t_lims))
    with der:
        st.markdown("**Productos en esta iteracion**")
        st.metric(f"Destilado x({names[0]})", f"{res.history[k].X[0][0]:.4f}")
        st.metric(f"Fondo x({names[0]})", f"{res.history[k].X[-1][0]:.4f}")


def main():
    header()
    params = sidebar_inputs()

    # Recordamos la ultima simulacion VALIDA pedida, para que el slider de
    # iteracion no obligue a re-simular en cada rerun. Si los inputs no son
    # validos, params es None y se mantiene la ultima simulacion buena.
    if params is not None:
        st.session_state["params"] = params
    if "params" not in st.session_state:
        st.info(
            "Configura el sistema en la barra lateral y aprieta **Simular**. "
            "El caso por defecto (etanol-agua) converge sin problemas."
        )
        return

    p = st.session_state["params"]
    names = p[0]
    feed_stage = p[2]
    meta = {"R": p[6], "D": p[7], "B": p[3] - p[7], "F": p[3], "z": list(p[4])}

    # --- 1) Los componentes son soportados? (grupos UNIFAC + datos) ----------
    try:
        get_package(names)
    except Exception as exc:
        st.error(
            "Uno o mas componentes no son soportados por el modelo (faltan grupos "
            "UNIFAC o datos en thermo/ugropy). Proba con otra combinacion."
        )
        with st.expander("Detalles tecnicos"):
            st.code(f"{type(exc).__name__}: {exc}")
        return

    # --- 2) Resolver, con manejo de errores elegante -------------------------
    try:
        res = run_solver(*p)
    except Exception as exc:
        st.error(
            "No se pudo simular este sistema. Causa probable: **inmiscibilidad "
            "liquido-liquido** (dos fases liquidas) o una condicion fuera del "
            "alcance del modelo VLE actual. Proba un sistema miscible como "
            "etanol-agua, o ajusta N / R / D / P."
        )
        with st.expander("Detalles tecnicos"):
            st.code(f"{type(exc).__name__}: {exc}")
        return

    if not res.converged:
        st.warning(
            f"El solver NO convergio en {res.iterations} iteraciones. Los "
            "resultados de abajo son el ultimo iterado (no confiables). El solver "
            "robusto (damping) es trabajo futuro."
        )

    render_resumen(res, meta, names)
    st.markdown("")

    tab_res, tab_tab, tab_col, tab_eq = st.tabs(
        ["Resultados", "Tabla", "Columna", "Equilibrio"]
    )
    with tab_res:
        st.plotly_chart(fig_perfiles(names, res), use_container_width=True)
    with tab_tab:
        render_tabla(res, names)
    with tab_col:
        render_columna(res, names, feed_stage, meta)
    with tab_eq:
        if len(names) == 2:
            try:
                eq = equilibrio_data(names, p[5])
                st.plotly_chart(fig_equilibrio(names, eq), use_container_width=True)
            except Exception:
                st.info("Diagrama de equilibrio no disponible para este sistema.")
        else:
            st.info(
                "Los diagramas T-x-y / y-x son para sistemas binarios. Elegi "
                "exactamente 2 componentes para verlos."
            )


main()

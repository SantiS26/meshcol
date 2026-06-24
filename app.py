"""
meshcol -- interfaz visual (Streamlit).

Esta app es SOLO interfaz: importa la logica de meshcol (Column, ThermoPackage,
viz) y le pone perillas y dibujos. NO calcula termodinamica ni resuelve columnas
por su cuenta: para eso llama a meshcol.

Correr:
    uv run --group app streamlit run app.py

Tiene dos modos (se eligen arriba):
    A) Graficos de destilacion  -> reusa los diagramas de equilibrio (meshcol.viz).
    B) Modelar una columna       -> arma una Column, corre solve() y ANIMA como
                                    el solver converge, iteracion por iteracion.
"""

import warnings

import matplotlib.pyplot as plt
import numpy as np
import streamlit as st
from matplotlib.patches import Circle, Ellipse, FancyArrowPatch

from meshcol.column import Column
from meshcol.vle import ThermoPackage
from meshcol.viz import yx_multicomponent_data

warnings.filterwarnings("ignore")  # silencia DeprecationWarning de pubchempy/ugropy

ATM = 101325.0

# Catalogo de componentes (nombre -> SMILES). El SMILES deja que ugropy arme la
# molecula en local (con RDKit), sin PubChem -> la app corre offline.
KNOWN_COMPONENTS = {
    "ethanol": "CCO",
    "water": "O",
    "methanol": "CO",
    "benzene": "c1ccccc1",
    "toluene": "Cc1ccccc1",
    "acetone": "CC(=O)C",
    "n-hexane": "CCCCCC",
    "1-propanol": "CCCO",
}

st.set_page_config(page_title="meshcol", layout="wide", initial_sidebar_state="expanded")


# =============================================================================
# Motores cacheados (construir un ThermoPackage / resolver es caro: lo guardamos
# para no rehacerlo en cada interaccion).
# =============================================================================
@st.cache_resource(show_spinner="Armando el motor termodinamico...")
def get_package(names):
    smiles = [KNOWN_COMPONENTS[n] for n in names]
    return ThermoPackage(list(names), identifiers=smiles, identifier_type="smiles")


@st.cache_data(show_spinner="Resolviendo la columna...")
def run_solver(names, N, feed_stage, F, z1, P, R, D):
    # Construye la columna y la resuelve guardando el historial de iteraciones.
    smiles = [KNOWN_COMPONENTS[n] for n in names]
    col = Column(
        list(names),
        n_stages=N,
        feed_stage=feed_stage,
        F=F,
        z=[z1, 1.0 - z1],
        P=P,
        specs={"R": R, "D": D},
        identifiers=smiles,
        identifier_type="smiles",
    )
    return col.solve(record_history=True)


# =============================================================================
# MODO A: graficos de equilibrio (reusa meshcol.viz / ThermoPackage)
# =============================================================================
def modo_graficos():
    st.subheader("Graficos de equilibrio")
    with st.sidebar:
        selected = st.multiselect(
            "Componentes (2 o mas)",
            list(KNOWN_COMPONENTS.keys()),
            default=["ethanol", "water"],
        )
        P_atm = st.slider("Presion [atm]", 0.2, 3.0, 1.0, step=0.1)
    P = P_atm * ATM

    if len(selected) < 2:
        st.warning("Elegi al menos 2 componentes en la barra lateral.")
        return

    pkg = get_package(tuple(selected))

    if len(selected) == 2:
        # Binario: diagrama T-x-y y diagrama y-x (los calcula ThermoPackage).
        data = pkg.txy(P, n=41)
        c1, c2 = st.columns(2)
        with c1:
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.plot(data["x1"], data["T_C"], color="tab:blue", label="liquido")
            ax.plot(data["y1"], data["T_C"], color="tab:red", label="vapor")
            ax.set_xlabel(f"x, y ({selected[0]})")
            ax.set_ylabel("T [C]")
            ax.set_title("Diagrama T-x-y")
            ax.legend()
            ax.grid(alpha=0.3)
            st.pyplot(fig)
        with c2:
            fig, ax = plt.subplots(figsize=(5, 4))
            ax.plot(data["x1"], data["y1"], color="tab:green", label="y-x")
            ax.plot([0, 1], [0, 1], "k--", alpha=0.6)
            ax.set_xlabel(f"x ({selected[0]})")
            ax.set_ylabel(f"y ({selected[0]})")
            ax.set_title("Diagrama y-x")
            ax.set_aspect("equal", adjustable="box")
            ax.grid(alpha=0.3)
            st.pyplot(fig)
    else:
        # Mas de 2: el visualizador y-x multicomponente.
        active = st.selectbox("Componente activo (ejes)", selected)
        d = yx_multicomponent_data(pkg, active, P, n=41)
        fig, ax = plt.subplots(figsize=(5.5, 5.5))
        ax.plot(d["x"], d["y"], color="tab:green", label=f"y-x ({active})")
        ax.plot([0, 1], [0, 1], "k--", alpha=0.6, label="y = x")
        ax.set_xlabel(f"x ({active})")
        ax.set_ylabel(f"y ({active})")
        ax.set_aspect("equal", adjustable="box")
        ax.grid(alpha=0.3)
        ax.legend()
        st.pyplot(fig)


# =============================================================================
# MODO B: modelar una columna + animacion de convergencia
# =============================================================================
def dibujar_columna(names, state, feed_stage, meta, t_lims):
    """Dibuja una columna de destilacion realista para UN estado (una iteracion).

    Es un recipiente vertical con sus platos, pintado por dentro con el perfil de
    TEMPERATURA (azul = frio arriba, rojo = caliente abajo). Alrededor, los
    equipos y corrientes: condensador y destilado/reflujo arriba, rehervidor y
    fondo/vapor abajo, y la alimentacion entrando por el costado en su etapa.
    El degrade de color escala bien aunque haya muchos platos (hasta N=100).
    """
    N = len(state.T)
    T_C = [t - 273.15 for t in state.T]
    vmin, vmax = t_lims

    fig, ax = plt.subplots(figsize=(7.2, 8.2))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 13)
    ax.axis("off")
    ax.set_aspect("equal")

    # --- Cuerpo del recipiente: perfil de T como un degrade vertical ---------
    bx0, bx1 = 4.1, 5.9      # bordes izquierdo y derecho del cuerpo
    by0, by1 = 2.2, 10.6     # base y tope de la parte cilindrica
    perfil = np.array(T_C).reshape(N, 1)   # fila 0 = etapa 1 (tope)
    im = ax.imshow(perfil, extent=[bx0, bx1, by0, by1], origin="upper",
                   aspect="auto", cmap="coolwarm", vmin=vmin, vmax=vmax, zorder=1)
    # tapas elipticas y contorno del cuerpo
    for cy in (by0, by1):
        ax.add_patch(Ellipse((5, cy), bx1 - bx0, 0.7, facecolor="#c9d4e0",
                             edgecolor="#37506b", lw=1.6, zorder=2))
    ax.plot([bx0, bx0], [by0, by1], color="#37506b", lw=1.6, zorder=3)
    ax.plot([bx1, bx1], [by0, by1], color="#37506b", lw=1.6, zorder=3)
    # platos (lineas) solo si son pocos; con muchos el degrade ya alcanza
    if N <= 30:
        for s in range(1, N):
            y = by1 - s * (by1 - by0) / N
            ax.plot([bx0, bx1], [y, y], color="#37506b", lw=0.5, alpha=0.5, zorder=2)

    def y_stage(s):  # centro vertical de la etapa s (1 = tope)
        return by1 - (s - 0.5) * (by1 - by0) / N

    arrow = dict(arrowstyle="-|>", lw=2, color="#333", mutation_scale=16)

    # --- Condensador (arriba): vapor entra, salen destilado y reflujo --------
    ax.add_patch(Circle((5, 11.7), 0.55, facecolor="#eaf0f6", edgecolor="#37506b",
                        lw=1.6, zorder=4))
    ax.text(5, 11.7, "Cond", ha="center", va="center", fontsize=8, zorder=5)
    ax.add_patch(FancyArrowPatch((5, by1 + 0.3), (5, 11.15), **arrow))   # vapor al cond.
    ax.add_patch(FancyArrowPatch((5.55, 11.7), (7.4, 11.7), **arrow))    # destilado
    ax.text(7.5, 11.7, f"Destilado\nD={meta['D']:.0f}\nx={state.X[0][0]:.3f}",
            ha="left", va="center", fontsize=8, color="#9c4d1f")
    ax.add_patch(FancyArrowPatch((4.45, 11.2), (4.45, by1 + 0.05), **arrow))  # reflujo
    ax.text(4.3, 11.35, f"Reflujo R={meta['R']:.1f}", ha="right", va="center", fontsize=8)

    # --- Rehervidor (abajo): liquido baja, sube vapor y sale el fondo --------
    ax.add_patch(Circle((5, 1.0), 0.55, facecolor="#eaf0f6", edgecolor="#37506b",
                        lw=1.6, zorder=4))
    ax.text(5, 1.0, "Reb", ha="center", va="center", fontsize=8, zorder=5)
    ax.add_patch(FancyArrowPatch((5, 1.55), (5, by0 - 0.3), **arrow))    # vapor que sube
    ax.add_patch(FancyArrowPatch((5.55, 1.0), (7.4, 1.0), **arrow))      # fondo
    ax.text(7.5, 1.0, f"Fondo\nB={meta['B']:.0f}\nx={state.X[-1][0]:.3f}",
            ha="left", va="center", fontsize=8, color="#147a52")

    # --- Alimentacion (por la izquierda, en su etapa) ------------------------
    yf = y_stage(feed_stage)
    ax.add_patch(FancyArrowPatch((2.2, yf), (bx0, yf),
                 arrowstyle="-|>", lw=2.5, color="#b4232a", mutation_scale=18))
    ax.text(2.1, yf, f"Feed\nF={meta['F']:.0f}\nz={meta['z1']:.2f}",
            ha="right", va="center", fontsize=8, color="#b4232a")
    ax.text(5, yf, f"etapa {feed_stage}", ha="center", va="center", fontsize=7,
            zorder=5, bbox=dict(boxstyle="round,pad=0.15", fc="white",
                                ec="#b4232a", alpha=0.85))

    cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("Temperatura [C]")
    ax.text(5, 12.6, "Columna de destilacion", ha="center", fontsize=12, weight="bold")
    fig.tight_layout()
    return fig


def modo_columna():
    st.subheader("Modelar una columna de destilacion")

    # --- Controles (barra lateral) --------------------------------------------
    with st.sidebar:
        st.markdown("**Componentes**")
        c1 = st.selectbox("Componente 1 (volatil)", list(KNOWN_COMPONENTS), index=0)
        c2 = st.selectbox("Componente 2", list(KNOWN_COMPONENTS), index=1)
        st.markdown("**Columna**")
        N = st.slider("Numero de platos (N)", 2, 100, 4)
        feed_stage = st.slider("Etapa de alimentacion", 1, N, min(3, N))
        st.markdown("**Operacion**")
        F = st.number_input("Caudal F", 1.0, 1000.0, 100.0, step=10.0)
        z1 = st.slider(f"z ({c1}) en el feed", 0.05, 0.95, 0.40, step=0.05)
        D = st.slider("Destilado D", 1.0, float(F) - 1.0, min(40.0, float(F) - 1.0))
        R = st.slider("Reflujo R", 0.2, 10.0, 2.0, step=0.1)
        P_atm = st.slider("Presion [atm]", 0.5, 3.0, 1.0, step=0.1)
        st.caption(
            "Nota: el solver es simple (Bloque 4). Con N grande o casos dificiles "
            "puede no converger; el solver robusto es el Bloque 5."
        )

    if c1 == c2:
        st.warning("Elegi dos componentes DISTINTOS.")
        return

    # Boton: solo al apretarlo guardamos los parametros y resolvemos.
    if st.button("Resolver columna", type="primary"):
        st.session_state["params"] = (
            (c1, c2), N, feed_stage, F, z1, P_atm * ATM, R, D
        )

    if "params" not in st.session_state:
        st.info("Elegi los parametros y apreta 'Resolver columna'.")
        return

    # Resolvemos (cacheado: si los parametros no cambian, no recalcula).
    try:
        res = run_solver(*st.session_state["params"])
    except Exception as e:
        st.error(f"No se pudo resolver: {e}")
        return

    names = st.session_state["params"][0]
    feed_stage = st.session_state["params"][2]

    # --- Estado de convergencia ----------------------------------------------
    if res.converged:
        st.success(f"Convergio en {res.iterations} iteraciones.")
    else:
        st.error(f"NO convergio tras {res.iterations} iteraciones.")

    # --- Animacion: slider de iteracion --------------------------------------
    n_fotos = len(res.history)
    st.markdown("**Animacion de convergencia** (move el slider para ver iterar al solver)")
    k = st.slider(
        "Iteracion", 0, n_fotos - 1, n_fotos - 1,
        help="0 = conjetura inicial; el final = solucion convergida.",
    )
    etiqueta = "conjetura inicial" if k == 0 else f"iteracion {k}"
    st.caption(f"Mostrando: {etiqueta}  (de {n_fotos - 1} iteraciones)")

    state = res.history[k]

    # Datos para el dibujo: caudales/etiquetas y rango de T (fijo en toda la
    # animacion, asi los colores son comparables entre iteraciones).
    p = st.session_state["params"]
    meta = {"R": p[6], "D": p[7], "B": p[3] - p[7], "F": p[3], "z1": p[4]}
    todas_T = [t - 273.15 for foto in res.history for t in foto.T]
    t_lims = (min(todas_T), max(todas_T))
    if t_lims[0] == t_lims[1]:           # evita un rango nulo en el colorbar
        t_lims = (t_lims[0] - 1.0, t_lims[1] + 1.0)

    col_dib, col_num = st.columns([3, 2])
    with col_dib:
        st.pyplot(dibujar_columna(names, state, feed_stage, meta, t_lims))
    with col_num:
        st.markdown("**Productos (en esta iteracion)**")
        st.metric(f"Destilado x_{names[0]}", f"{state.X[0][0]:.4f}")
        st.metric(f"Fondo x_{names[0]}", f"{state.X[-1][0]:.4f}")
        st.markdown("**Perfil por etapa**")
        filas = []
        for j in range(len(state.T)):
            filas.append(
                {
                    "etapa": j + 1,
                    "T[C]": round(state.T[j] - 273.15, 2),
                    f"x_{names[0]}": round(state.X[j][0], 4),
                    "L": round(state.L[j], 1),
                    "V": round(state.V[j], 1),
                }
            )
        st.dataframe(filas, hide_index=True)


# =============================================================================
# Encabezado + selector de modo
# =============================================================================
st.title("meshcol")
modo = st.radio(
    "Modo", ["Graficos de destilacion", "Modelar una columna"], horizontal=True
)

if modo == "Graficos de destilacion":
    modo_graficos()
else:
    modo_columna()

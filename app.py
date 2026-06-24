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
import streamlit as st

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
def dibujar_columna(names, state, feed_stage):
    """Dibuja el esquema vertical de la columna para UN estado (una iteracion).

    Muestra las etapas apiladas (condensador arriba, rehervidor abajo), y sobre
    cada una su T, su composicion y los caudales L (baja) y V (sube).
    """
    N = len(state.T)
    fig, ax = plt.subplots(figsize=(6.5, 0.95 * N + 1.6))
    ax.set_xlim(0, 10)
    ax.set_ylim(-0.4, N + 1.0)
    ax.axis("off")
    box_l, box_r = 3.4, 6.6

    for s in range(1, N + 1):  # s = numero de etapa (1 = tope)
        yc = N - s + 0.5       # la etapa 1 va arriba del todo

        rotulo = "CONDENSADOR" if s == 1 else ("REHERVIDOR" if s == N else f"Etapa {s}")
        color = "#dfeaf7" if s not in (1, N) else "#f7e6cf"
        ax.add_patch(
            plt.Rectangle(
                (box_l, yc - 0.38), box_r - box_l, 0.76,
                facecolor=color, edgecolor="#34557a",
            )
        )
        T_C = state.T[s - 1] - 273.15
        x0 = state.X[s - 1][0]
        ax.text(
            (box_l + box_r) / 2, yc,
            f"{rotulo}\n{T_C:5.1f} C   x={x0:.3f}",
            ha="center", va="center", fontsize=8,
        )

        # Liquido L que baja (a la izquierda, flecha hacia abajo).
        ax.annotate(
            "", xy=(box_l - 0.7, yc - 0.55), xytext=(box_l - 0.7, yc + 0.55),
            arrowprops=dict(arrowstyle="-|>", color="#1a9e6a"),
        )
        ax.text(box_l - 0.85, yc, f"L={state.L[s - 1]:.0f}",
                ha="right", va="center", fontsize=7, color="#147a52")

        # Vapor V que sube (a la derecha, flecha hacia arriba).
        ax.annotate(
            "", xy=(box_r + 0.7, yc + 0.55), xytext=(box_r + 0.7, yc - 0.55),
            arrowprops=dict(arrowstyle="-|>", color="#c0622a"),
        )
        ax.text(box_r + 0.85, yc, f"V={state.V[s - 1]:.0f}",
                ha="left", va="center", fontsize=7, color="#9c4d1f")

        # Flecha de la alimentacion en la etapa de feed.
        if s == feed_stage:
            ax.annotate(
                "", xy=(box_l, yc), xytext=(box_l - 2.6, yc),
                arrowprops=dict(arrowstyle="-|>", color="#333", lw=2),
            )
            ax.text(box_l - 2.6, yc + 0.28, "Feed", fontsize=8, color="#333")

    # Productos: destilado (arriba) y fondo (abajo).
    ax.text(box_r + 0.85, N + 0.5, f">> Destilado\n   x={state.X[0][0]:.3f}",
            fontsize=8, color="#9c4d1f", va="center")
    ax.text(box_r + 0.85, -0.25, f">> Fondo\n   x={state.X[-1][0]:.3f}",
            fontsize=8, color="#147a52", va="center")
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
        N = st.slider("Numero de platos (N)", 2, 10, 4)
        feed_stage = st.slider("Etapa de alimentacion", 1, N, min(3, N))
        st.markdown("**Operacion**")
        F = st.number_input("Caudal F", 1.0, 1000.0, 100.0, step=10.0)
        z1 = st.slider(f"z ({c1}) en el feed", 0.05, 0.95, 0.40, step=0.05)
        D = st.slider("Destilado D", 1.0, float(F) - 1.0, min(40.0, float(F) - 1.0))
        R = st.slider("Reflujo R", 0.2, 10.0, 2.0, step=0.1)
        P_atm = st.slider("Presion [atm]", 0.5, 3.0, 1.0, step=0.1)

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

    col_dib, col_num = st.columns([3, 2])
    with col_dib:
        st.pyplot(dibujar_columna(names, state, feed_stage))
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

"""
Tests de las piezas MESH sueltas (Bloque 3): Thomas, balance de masa,
actualizacion de temperaturas, normalizacion y balance de energia.

Cada pieza se prueba por separado (todavia NO hay loop ni solver: eso es Bloque 4).
SMILES como identificadores para correr offline: etanol = CCO, agua = O.
"""

import warnings

import pytest

from meshcol.column import Column
from meshcol.numerics import thomas

warnings.filterwarnings("ignore")

P_ATM = 101325.0

# Caso que el alumno resolvio a mano (etanol-agua, 4 etapas, feed en la 3).
K_ETH = [1.709, 2.124, 2.499, 2.933]
L = [80.0, 80.0, 180.0, 180.0]
V = [120.0, 120.0, 120.0, 120.0]
X_TARGET = [0.854, 0.402, 0.221, 0.097]


def make_column(**overrides):
    kwargs = dict(
        components=["ethanol", "water"],
        identifiers=["CCO", "O"],
        identifier_type="smiles",
        n_stages=4,
        feed_stage=3,
        F=100.0,
        z=[0.40, 0.60],
        P=P_ATM,
        specs={"R": 2.0, "D": 40.0},
    )
    kwargs.update(overrides)
    return Column(**kwargs)


# --- 1) Thomas (no necesita columna) -----------------------------------------
def test_thomas_resuelve_tridiagonal_conocido():
    # [ 2 -1  0][x0]   [1]
    # [-1  2 -1][x1] = [0]   -> solucion x = [1, 1, 1]
    # [ 0 -1  2][x2]   [1]
    a = [0.0, -1.0, -1.0]
    b = [2.0, 2.0, 2.0]
    c = [-1.0, -1.0, 0.0]
    d = [1.0, 0.0, 1.0]
    assert thomas(a, b, c, d) == pytest.approx([1.0, 1.0, 1.0])


# --- 2) Balance de masa: reproduce el caso resuelto a mano -------------------
def test_balance_de_masa_etanol_coincide_con_la_mano():
    col = make_column()
    x = col.solve_component(K_ETH, L, V, z_i=0.40)
    assert x == pytest.approx(X_TARGET, abs=2e-3)


def test_mass_balance_system_estructura():
    col = make_column()
    a, b, c, d = col.mass_balance_system(K_ETH, L, V, 0.40)
    assert len(a) == len(b) == len(c) == len(d) == 4
    assert a[0] == 0.0 and c[3] == 0.0          # esquinas vacias
    assert d[2] == pytest.approx(-40.0)         # feed en etapa 3: -F*z
    assert b[0] == pytest.approx(-(L[0] + col.D))  # condensador: -(L1 + D)


# --- 3) Actualizacion de temperaturas ---------------------------------------
def test_actualizacion_de_temperaturas():
    col = make_column()
    X = [[xe, 1.0 - xe] for xe in X_TARGET]
    T = col.update_temperatures(X)
    assert len(T) == 4
    # entre el pto de ebullicion del etanol (~351 K) y del agua (~373 K)
    assert all(349.0 < t < 374.0 for t in T)
    # mas etanol (etapa 1) hierve mas frio que mas agua (etapa 4)
    assert T[0] < T[3]


# --- 4) Normalizacion -------------------------------------------------------
def test_normalizacion_suma_uno():
    col = make_column()
    X = col.normalize([[2.0, 2.0], [1.0, 3.0]])
    assert X[0] == pytest.approx([0.5, 0.5])
    assert all(abs(sum(x) - 1.0) < 1e-12 for x in X)


# --- 5) Balance de energia: caudales L y V ----------------------------------
def test_balance_de_energia_caudales():
    col = make_column()
    X = [[xe, 1.0 - xe] for xe in X_TARGET]
    T = col.update_temperatures(X)
    L_new, V_new = col.update_flows(T, X)
    assert len(L_new) == 4 and len(V_new) == 4
    # condiciones de borde que el balance tiene que respetar:
    assert V_new[1] == pytest.approx((col.R + 1.0) * col.D)  # 120
    assert L_new[0] == pytest.approx(col.R * col.D)          # reflujo = 80
    assert L_new[3] == pytest.approx(col.B)                  # fondo = 60
    # caudales fisicamente posibles (no negativos)
    assert all(v >= 0.0 for v in V_new)
    assert all(l >= 0.0 for l in L_new)
    # con alimentacion liquida saturada, el vapor queda casi constante (~120)
    assert 100.0 < V_new[2] < 130.0

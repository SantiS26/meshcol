"""
Tests del modulo meshcol.vle (ThermoPackage) y del visualizador meshcol.viz.

Usamos SMILES como identificadores para que ugropy arme las moleculas con RDKit
en local (sin consultar PubChem por internet) -> los tests corren offline:
    benceno = c1ccccc1   tolueno = Cc1ccccc1
    etanol  = CCO        agua    = O        metanol = CO

Construir un ThermoPackage es caro (arma todo el flasher), asi que cacheamos cada
sistema con un fixture de alcance "module".
"""

import warnings

import matplotlib

# Backend sin pantalla: necesario para graficar en un test (hay que fijarlo ANTES
# de que meshcol.viz importe pyplot).
matplotlib.use("Agg")

import numpy as np
import pytest

from meshcol.vle import ThermoPackage, vapor_pressure
from meshcol.viz import plot_yx_multicomponent, yx_multicomponent_data

warnings.filterwarnings("ignore")

P_ATM = 101325.0


@pytest.fixture(scope="module")
def benzene_toluene():
    return ThermoPackage(
        ["benzene", "toluene"],
        identifiers=["c1ccccc1", "Cc1ccccc1"],
        identifier_type="smiles",
    )


@pytest.fixture(scope="module")
def ethanol_water():
    return ThermoPackage(
        ["ethanol", "water"],
        identifiers=["CCO", "O"],
        identifier_type="smiles",
    )


@pytest.fixture(scope="module")
def ternary():
    # etanol - agua - metanol
    return ThermoPackage(
        ["ethanol", "water", "methanol"],
        identifiers=["CCO", "O", "CO"],
        identifier_type="smiles",
    )


# ---------------------------------------------------------------------------
# Presion de vapor del componente puro (Antoine)
# ---------------------------------------------------------------------------
def test_vapor_pressure_benzene_at_normal_bp():
    # A 353.2 K (punto de ebullicion normal del benceno) Psat ~ 1 atm.
    Psat = vapor_pressure("benzene", 353.15)
    assert 9.5e4 < Psat < 1.07e5


def test_vapor_pressure_increases_with_T():
    assert vapor_pressure("water", 350.0) < vapor_pressure("water", 373.15)


# ---------------------------------------------------------------------------
# Diagramas binarios (txy / yx / azeotrope)
# ---------------------------------------------------------------------------
def test_benzene_toluene_has_no_azeotrope(benzene_toluene):
    assert benzene_toluene.azeotrope(P_ATM) is None


def test_benzene_toluene_vapor_richer_in_light(benzene_toluene):
    # El componente mas volatil (benceno) se enriquece en el vapor: y1 > x1 en
    # todo el interior. La curva y-x queda por encima de la diagonal.
    data = benzene_toluene.yx(P_ATM, n=11)
    for x1, y1 in zip(data["x1"][1:-1], data["y1"][1:-1]):
        assert y1 > x1


def test_pure_benzene_bubble_temperature(benzene_toluene):
    # Liquido de benceno puro hierve a ~80 C a 1 atm.
    bp = benzene_toluene.bubble_point([1.0, 0.0], P_ATM)
    assert 79.0 < bp.T_celsius < 81.5


def test_ethanol_water_has_azeotrope(ethanol_water):
    az = ethanol_water.azeotrope(P_ATM)
    assert az is not None
    # El azeotropo experimental esta cerca de x_etanol ~ 0.894.
    assert 0.85 < az < 0.93


def test_ethanol_water_crosses_diagonal(ethanol_water):
    # Antes del azeotropo y1 > x1; despues y1 < x1 (la curva cruza la diagonal).
    az = ethanol_water.azeotrope(P_ATM)
    before = az - 0.1
    after = az + 0.05
    bp_before = ethanol_water.bubble_point([before, 1.0 - before], P_ATM)
    bp_after = ethanol_water.bubble_point([after, 1.0 - after], P_ATM)
    assert bp_before.ys[0] > before
    assert bp_after.ys[0] < after


# ---------------------------------------------------------------------------
# K_values
# ---------------------------------------------------------------------------
def test_k_values_length_and_volatility(ethanol_water):
    xs = [0.5, 0.5]
    bp = ethanol_water.bubble_point(xs, P_ATM)
    K = ethanol_water.K_values(bp.T, P_ATM, xs)
    assert len(K) == 2
    # etanol es el volatil (hierve a ~78 C) -> K > 1; agua el pesado -> K < 1.
    assert K[0] > 1.0
    assert K[1] < 1.0


def test_k_values_consistent_with_bubble(ethanol_water):
    # En el punto de burbuja, por definicion K_i = y_i / x_i.
    xs = [0.4, 0.6]
    bp = ethanol_water.bubble_point(xs, P_ATM)
    K = ethanol_water.K_values(bp.T, P_ATM, xs)
    for i in range(2):
        assert K[i] == pytest.approx(bp.ys[i] / xs[i], rel=1e-3)


def test_k_values_ternary_length(ternary):
    xs = [0.3, 0.4, 0.3]
    bp = ternary.bubble_point(xs, P_ATM)
    K = ternary.K_values(bp.T, P_ATM, xs)
    assert len(K) == 3
    # el agua es el mas pesado de los tres -> K_agua < 1.
    assert K[1] < 1.0


# ---------------------------------------------------------------------------
# enthalpies
# ---------------------------------------------------------------------------
def test_enthalpy_vapor_greater_than_liquid(ethanol_water):
    xs = [0.5, 0.5]
    bp = ethanol_water.bubble_point(xs, P_ATM)
    H = ethanol_water.enthalpies(bp.T, P_ATM, xs)
    # A igual T y composicion el vapor tiene mas entalpia (calor latente).
    assert H.vapor > H.liquid


# ---------------------------------------------------------------------------
# Visualizador y-x multicomponente (ternaria)
# ---------------------------------------------------------------------------
def test_yx_multicomponent_data_ternary_runs(ternary):
    data = yx_multicomponent_data(ternary, "ethanol", P_ATM, n=11)
    assert len(data["x"]) == 11
    assert len(data["y"]) == 11
    # Las fracciones de vapor del componente activo deben estar en [0, 1].
    assert np.all(data["y"] >= -1e-9)
    assert np.all(data["y"] <= 1.0 + 1e-9)


def test_plot_yx_multicomponent_ternary_returns_figure(ternary, tmp_path):
    out = tmp_path / "yx_ternary.png"
    fig, ax = plot_yx_multicomponent(
        ternary, "ethanol", P_ATM, n=11, savepath=str(out)
    )
    assert fig is not None
    assert out.exists()

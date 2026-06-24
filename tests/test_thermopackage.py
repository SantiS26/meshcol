"""
Tests de ThermoPackage (motor N-componente) y del visualizador y-x.

Igual que en test_vle.py usamos SMILES como identificadores para que ugropy arme
las moleculas con RDKit en local (sin consultar PubChem por internet):
    etanol = CCO    agua = O    metanol = CO
"""

import warnings

import matplotlib

# Backend sin pantalla: necesario para graficar dentro de un test (sin GUI).
# Hay que fijarlo ANTES de que viz importe pyplot.
matplotlib.use("Agg")

import numpy as np
import pytest

from meshcol.viz import plot_yx_multicomponent, yx_multicomponent_data
from meshcol.vle import ThermoPackage

warnings.filterwarnings("ignore")

P_ATM = 101325.0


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

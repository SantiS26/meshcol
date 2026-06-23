"""
Tests del módulo meshcol.vle.

Notas de diseño de los tests
----------------------------
- Usamos SMILES como identificadores para `ugropy` (``identifier_type="smiles"``)
  en lugar de nombres. Así RDKit arma la molécula localmente y NO hace falta
  consultar PubChem por internet -> los tests corren offline y son reproducibles.
      benceno  = c1ccccc1     tolueno = Cc1ccccc1
      etanol   = CCO          agua    = O
- Construir un `BinaryVLE` es relativamente caro (arma todo el flasher), así que
  lo cacheamos por sistema con un fixture de alcance "module".
"""

import warnings

import pytest

from meshcol.vle import BinaryVLE, vapor_pressure

# Silenciamos los DeprecationWarning ruidosos de pubchempy/ugropy.
warnings.filterwarnings("ignore")

P_ATM = 101325.0


@pytest.fixture(scope="module")
def benzene_toluene():
    return BinaryVLE(
        ("benzene", "toluene"),
        identifiers=("c1ccccc1", "Cc1ccccc1"),
        identifier_type="smiles",
    )


@pytest.fixture(scope="module")
def ethanol_water():
    return BinaryVLE(
        ("ethanol", "water"),
        identifiers=("CCO", "O"),
        identifier_type="smiles",
    )


# ---------------------------------------------------------------------------
# Presión de vapor del componente puro (Antoine)
# ---------------------------------------------------------------------------
def test_vapor_pressure_benzene_at_normal_bp():
    """A 353.2 K (punto de ebullición normal del benceno) Psat ≈ 1 atm."""
    Psat = vapor_pressure("benzene", 353.15)
    # Tolerancia amplia: distintas correlaciones difieren en algunos cientos de Pa.
    assert 9.5e4 < Psat < 1.07e5


def test_vapor_pressure_increases_with_T():
    """La presión de vapor SIEMPRE crece con la temperatura."""
    assert vapor_pressure("water", 350.0) < vapor_pressure("water", 373.15)


# ---------------------------------------------------------------------------
# Benceno-tolueno: casi ideal, SIN azeótropo
# ---------------------------------------------------------------------------
def test_benzene_toluene_has_no_azeotrope(benzene_toluene):
    assert benzene_toluene.azeotrope(P_ATM) is None


def test_benzene_toluene_vapor_richer_in_light(benzene_toluene):
    """El componente más volátil (benceno) se enriquece en el vapor: y1 > x1
    en todo el interior. La curva y-x queda por encima de la diagonal."""
    data = benzene_toluene.yx(P_ATM, n=11)
    for x1, y1 in zip(data["x1"][1:-1], data["y1"][1:-1]):
        assert y1 > x1


def test_pure_benzene_bubble_temperature(benzene_toluene):
    """Líquido de benceno puro hierve a ~80 °C a 1 atm."""
    bp = benzene_toluene.bubble_point(x1=1.0, P=P_ATM)
    assert 79.0 < bp.T_celsius < 81.5


# ---------------------------------------------------------------------------
# Etanol-agua: no ideal, CON azeótropo cerca de x ≈ 0.894
# ---------------------------------------------------------------------------
def test_ethanol_water_has_azeotrope(ethanol_water):
    az = ethanol_water.azeotrope(P_ATM)
    assert az is not None
    # El azeótropo experimental está cerca de x_etanol ≈ 0.894.
    assert 0.85 < az < 0.93


def test_ethanol_water_crosses_diagonal(ethanol_water):
    """Antes del azeótropo y1 > x1; después y1 < x1 (la curva cruza la diagonal)."""
    az = ethanol_water.azeotrope(P_ATM)
    bp_before = ethanol_water.bubble_point(x1=az - 0.1, P=P_ATM)
    bp_after = ethanol_water.bubble_point(x1=az + 0.05, P=P_ATM)
    assert bp_before.y1 > (az - 0.1)
    assert bp_after.y1 < (az + 0.05)

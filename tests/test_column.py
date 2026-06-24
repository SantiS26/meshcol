"""
Tests de la estructura de Column (Bloque 3, sin solver todavia).

Usamos SMILES como identificadores para que ugropy arme las moleculas en local
(sin PubChem): etanol = CCO, agua = O.
"""

import warnings

import pytest

from meshcol.column import Column

warnings.filterwarnings("ignore")

P_ATM = 101325.0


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


# --- Caso del enunciado ------------------------------------------------------
def test_column_builds_and_balance():
    col = make_column()
    # El balance global F = D + B debe dar B = 100 - 40 = 60.
    assert col.D == pytest.approx(40.0)
    assert col.B == pytest.approx(60.0)
    assert col.R == pytest.approx(2.0)
    # El motor termodinamico quedo creado y listo.
    assert col.thermo.n_components == 2


def test_spec_R_plus_B_resolves_D():
    col = make_column(specs={"R": 1.5, "B": 70.0})
    assert col.B == pytest.approx(70.0)
    assert col.D == pytest.approx(30.0)


# --- Validaciones (deben fallar ANTES de construir el ThermoPackage) ---------
def test_feed_stage_out_of_range():
    with pytest.raises(ValueError):
        make_column(feed_stage=5)  # solo hay 4 etapas


def test_z_must_sum_one():
    with pytest.raises(ValueError):
        make_column(z=[0.3, 0.6])  # suma 0.9


def test_need_exactly_two_specs():
    with pytest.raises(ValueError):
        make_column(specs={"R": 2.0})  # falta una


def test_D_and_B_together_rejected():
    # D y B fijan el mismo grado de libertad (F = D + B): no alcanza.
    with pytest.raises(ValueError):
        make_column(specs={"D": 40.0, "B": 60.0})


def test_too_few_stages():
    with pytest.raises(ValueError):
        make_column(n_stages=1)

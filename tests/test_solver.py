"""
Test del solver Wang-Henke (Column.solve, Bloque 4).

Caso facil de validacion: etanol-agua, 4 etapas, feed en la 3.
SMILES para correr offline: etanol = CCO, agua = O.
"""

import warnings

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


def test_solver_converge_y_es_razonable():
    col = make_column()
    res = col.solve()

    # Go/No-Go: tiene que converger.
    assert res.converged
    assert 1 <= res.iterations <= 50

    # El destilado se enriquece en el volatil (etanol) y el fondo se empobrece.
    assert res.distillate[0] > 0.40
    assert res.bottoms[0] < 0.40

    # El balance global F*z = D*x_D + B*x_B tiene que cerrar.
    for i in range(col.n_components):
        entra = col.F * col.z[i]
        sale = col.D * res.distillate[i] + col.B * res.bottoms[i]
        assert abs(entra - sale) < 0.05

    # Perfiles del largo correcto y temperaturas crecientes hacia el fondo.
    assert len(res.T) == col.n_stages
    assert res.T[0] < res.T[-1]

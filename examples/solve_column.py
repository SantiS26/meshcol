"""
Ejemplo: resuelve una columna con Column.solve() e imprime el resultado.

Correr:
    uv run python examples/solve_column.py

Editá los parametros de abajo a mano si querES probar otro caso.
"""

import warnings

from meshcol.column import Column

warnings.filterwarnings("ignore")

# === Caso a resolver (editable) =============================================
COMPONENTS = ["ethanol", "water"]
SMILES = ["CCO", "O"]      # para que ugropy trabaje offline (sin PubChem)
N_STAGES = 4
FEED_STAGE = 3
F = 100.0
Z = [0.40, 0.60]
P = 101325.0
R = 2.0
D = 40.0
# ============================================================================


def main():
    col = Column(
        COMPONENTS,
        n_stages=N_STAGES,
        feed_stage=FEED_STAGE,
        F=F,
        z=Z,
        P=P,
        specs={"R": R, "D": D},
        identifiers=SMILES,
        identifier_type="smiles",
    )
    res = col.solve()
    names = col.components

    print("=" * 64)
    print(" RESULTADO DE LA COLUMNA  (meshcol - solver Wang-Henke)")
    print("=" * 64)
    print(f" Sistema   : {names[0]} / {names[1]}")
    print(f" Etapas    : {col.n_stages}   Alimentacion en etapa: {col.feed_stage}")
    print(f" F = {col.F:.1f}   z = {col.z}   P = {col.P:.0f} Pa")
    print(f" R = {col.R}   D = {col.D:.1f}   B = {col.B:.1f}")
    print("-" * 64)
    if res.converged:
        print(f" CONVERGIO en {res.iterations} iteraciones.")
    else:
        print(f" NO CONVERGIO tras {res.iterations} iteraciones (tope de iteraciones).")
    print("-" * 64)

    # --- Tabla por etapa ----------------------------------------------------
    print(" Perfil por etapa:")
    print(
        f" {'Et':>3} | {'T[C]':>7} | {('x_' + names[0]):>10} | "
        f"{('x_' + names[1]):>10} | {'L':>8} | {'V':>8}"
    )
    print(" " + "-" * 60)
    for j in range(col.n_stages):
        T_C = res.T[j] - 273.15
        print(
            f" {j + 1:>3} | {T_C:>7.2f} | {res.X[j][0]:>10.4f} | "
            f"{res.X[j][1]:>10.4f} | {res.L[j]:>8.2f} | {res.V[j]:>8.2f}"
        )

    # --- Productos (resaltados) ---------------------------------------------
    print("-" * 64)
    print(" >>> DESTILADO (tope, liquido etapa 1):")
    print(f"       x_{names[0]} = {res.distillate[0]:.4f}   "
          f"x_{names[1]} = {res.distillate[1]:.4f}")
    print(" >>> FONDO (liquido ultima etapa):")
    print(f"       x_{names[0]} = {res.bottoms[0]:.4f}   "
          f"x_{names[1]} = {res.bottoms[1]:.4f}")

    # --- Chequeo del balance global  F*z = D*x_D + B*x_B ---------------------
    print("-" * 64)
    print(" Balance global por componente   F*z = D*x_D + B*x_B :")
    for i in range(col.n_components):
        entra = col.F * col.z[i]
        sale = col.D * res.distillate[i] + col.B * res.bottoms[i]
        print(
            f"   {names[i]:>8}:  entra {entra:8.3f}   "
            f"sale {sale:8.3f}   dif {entra - sale:+.3e}"
        )
    print("=" * 64)


if __name__ == "__main__":
    main()

"""
Ejemplo: diagramas T-x-y e y-x de dos mezclas binarias clásicas.

    1) benceno-tolueno @ 1 atm  -> mezcla CASI IDEAL.
       La curva y-x queda por ENCIMA de la diagonal en todo el rango: no la cruza,
       así que NO hay azeótropo. La destilación puede llevar (en teoría) a los dos
       componentes puros.

    2) etanol-agua @ 1 atm      -> mezcla NO IDEAL.
       La curva y-x CRUZA la diagonal cerca de x ≈ 0.894: ahí hay un AZEÓTROPO de
       mínimo punto de ebullición. Por destilación simple no se puede pasar de esa
       composición (de ahí que el alcohol "de farmacia" llegue a ~96%).

Correlo con:
    uv run python examples/vle_diagrams.py
"""

import warnings

import matplotlib.pyplot as plt

from meshcol.vle import ThermoPackage

# `ugropy` (vía pubchempy) tira DeprecationWarnings ruidosos al resolver nombres.
# No afectan el resultado, así que los silenciamos para que la salida quede limpia.
warnings.filterwarnings("ignore")

P_ATM = 101325.0  # 1 atmósfera, en Pascal (las unidades internas de thermo son SI).


def plot_system(components, P, axes, title):
    """Dibuja el T-x-y (izquierda) y el y-x (derecha) de una binaria en `axes`."""
    name1, name2 = components
    vle = ThermoPackage(list(components))

    # Generamos los datos una sola vez (txy ya trae x1, y1 y T).
    data = vle.txy(P, n=51)
    x1, y1, T_C = data["x1"], data["y1"], data["T_C"]

    # --- Diagrama T-x-y -----------------------------------------------------
    ax_txy = axes[0]
    ax_txy.plot(x1, T_C, label="líquido (burbuja)", color="tab:blue")
    ax_txy.plot(y1, T_C, label="vapor (rocío)", color="tab:red")
    ax_txy.set_xlabel(f"x, y  (fracción molar de {name1})")
    ax_txy.set_ylabel("Temperatura [°C]")
    ax_txy.set_title(f"T-x-y · {title}")
    ax_txy.set_xlim(0, 1)
    ax_txy.legend()
    ax_txy.grid(True, alpha=0.3)

    # --- Diagrama y-x -------------------------------------------------------
    ax_yx = axes[1]
    ax_yx.plot(x1, y1, color="tab:green", label="y-x")
    ax_yx.plot([0, 1], [0, 1], "k--", alpha=0.6, label="diagonal y = x")
    ax_yx.set_xlabel(f"x  (fracción molar de {name1} en líquido)")
    ax_yx.set_ylabel(f"y  (fracción molar de {name1} en vapor)")
    ax_yx.set_title(f"y-x · {title}")
    ax_yx.set_xlim(0, 1)
    ax_yx.set_ylim(0, 1)
    ax_yx.set_aspect("equal", adjustable="box")

    # Si hay azeótropo, lo marcamos con un punto sobre la diagonal.
    az = vle.azeotrope(P)
    if az is not None:
        ax_yx.plot(az, az, "o", color="black", markersize=7)
        ax_yx.annotate(
            f"azeótropo\nx ≈ {az:.3f}",
            xy=(az, az),
            xytext=(az - 0.45, az - 0.1),
            arrowprops=dict(arrowstyle="->"),
        )
    ax_yx.legend(loc="lower right")
    ax_yx.grid(True, alpha=0.3)

    return az


def main():
    systems = [
        (("benzene", "toluene"), "benceno-tolueno (1 atm)"),
        (("ethanol", "water"), "etanol-agua (1 atm)"),
    ]

    # Una fila por sistema, dos columnas (T-x-y y y-x).
    fig, axs = plt.subplots(len(systems), 2, figsize=(11, 9))

    for row, (components, title) in enumerate(systems):
        az = plot_system(components, P_ATM, axs[row], title)
        if az is None:
            print(f"{title}: sin azeótropo (la curva y-x no cruza la diagonal).")
        else:
            print(f"{title}: AZEÓTROPO en x ≈ {az:.3f}.")

    fig.tight_layout()
    out = "vle_diagrams.png"
    fig.savefig(out, dpi=130)
    print(f"\nFiguras guardadas en: {out}")
    plt.show()


if __name__ == "__main__":
    main()

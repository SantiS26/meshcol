"""
meshcol.viz -- visualizadores de equilibrio.

Por ahora trae un solo grafico: el diagrama y-x "multicomponente". Es el y-x
clasico (composicion en el vapor vs composicion en el liquido) pero pensado para
mezclas de N componentes, no solo binarias.

Idea del grafico
----------------
En una mezcla de N componentes no se puede dibujar "y vs x" sin elegir DE QUE
componente hablamos y QUE pasa con los demas. Asi que fijamos dos cosas:

  1. Un "componente activo": es el que va en los ejes (x_activo, y_activo).
  2. Una proporcion relativa fija entre los OTROS componentes.

Despues barremos x_activo de 0 a 1. En cada punto, los demas componentes se
reparten el resto (1 - x_activo) manteniendo su proporcion relativa, de modo que
la composicion del liquido siempre suma 1. Para cada composicion calculamos el
punto de burbuja REAL con el ThermoPackage (datos de thermo, sin aproximar) y
nos quedamos con y_activo. El resultado es una curva y_activo vs x_activo,
comparable contra la diagonal y = x igual que en el binario.

Por que una figura matplotlib estatica (y no sliders ni HTML): ver el resumen
del modulo en el README/decisiones. En una linea: es lo mas simple y robusto,
funciona sin entorno grafico (se puede guardar a PNG en un test), no agrega
dependencias y se invoca con una sola llamada.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np


def _resolve_active_index(package, active: int | str) -> int:
    # Acepta el componente activo por nombre ("ethanol") o por indice (0).
    if isinstance(active, str):
        if active not in package.components:
            raise ValueError(
                f"'{active}' no esta en los componentes {package.components}."
            )
        return package.components.index(active)
    idx = int(active)
    if not 0 <= idx < package.n_components:
        raise ValueError(f"indice de componente activo fuera de rango: {idx}.")
    return idx


def yx_multicomponent_data(
    package,
    active: int | str,
    P: float,
    others_ratio: list[float] | None = None,
    n: int = 51,
) -> dict[str, np.ndarray]:
    """Calcula los datos del diagrama y-x multicomponente (sin graficar).

    Parameters
    ----------
    package : ThermoPackage
        El motor de VLE ya construido (con sus N componentes).
    active : int | str
        Componente que va en los ejes, por indice o por nombre.
    P : float
        Presion total en Pascal.
    others_ratio : list[float] | None
        Pesos relativos de los OTROS componentes (los que no son el activo), en
        el orden en que aparecen en package.components. Si es None, se reparten
        en partes iguales. Solo importa la proporcion: [1, 1] == [3, 3].
    n : int
        Cantidad de puntos del barrido de x_activo entre 0 y 1.

    Returns
    -------
    dict con "x" (x_activo) e "y" (y_activo), arrays de numpy de largo n.
    """
    active_idx = _resolve_active_index(package, active)
    others_idx = [j for j in range(package.n_components) if j != active_idx]

    # Pesos de los "otros". Por defecto, equitativos.
    if others_ratio is None:
        others_ratio = [1.0] * len(others_idx)
    if len(others_ratio) != len(others_idx):
        raise ValueError(
            f"others_ratio debe tener {len(others_idx)} pesos "
            f"(uno por cada componente no-activo)."
        )
    weight_sum = float(sum(others_ratio))
    if weight_sum <= 0.0:
        raise ValueError("others_ratio debe tener al menos un peso positivo.")

    x_active = np.linspace(0.0, 1.0, n)
    y_active = np.empty(n)

    for i, xa in enumerate(x_active):
        # Armamos el vector de composicion completo (largo N) que suma 1:
        #   - el activo vale xa
        #   - cada "otro" toma una fraccion del resto (1 - xa) segun su peso
        xs = [0.0] * package.n_components
        xs[active_idx] = float(xa)
        for j, w in zip(others_idx, others_ratio):
            xs[j] = (1.0 - float(xa)) * (w / weight_sum)

        # Punto de burbuja real: nos da el vapor en equilibrio con ese liquido.
        bp = package.bubble_point(xs, P)
        y_active[i] = bp.ys[active_idx]

    return {"x": x_active, "y": y_active}


def plot_yx_multicomponent(
    package,
    active: int | str,
    P: float,
    others_ratio: list[float] | None = None,
    n: int = 51,
    ax: plt.Axes | None = None,
    savepath: str | None = None,
):
    """Dibuja el diagrama y-x multicomponente y devuelve (figura, ejes).

    Es la version "con grafico" de yx_multicomponent_data. Si se pasa `ax`,
    dibuja ahi; si no, crea una figura nueva. Si se pasa `savepath`, guarda el
    PNG (util para correr sin pantalla). No llama a plt.show(): lo decide quien
    invoca.
    """
    active_idx = _resolve_active_index(package, active)
    data = yx_multicomponent_data(package, active, P, others_ratio, n)

    name = package.components[active_idx]
    P_atm = P / 101325.0

    created = ax is None
    if created:
        _, ax = plt.subplots(figsize=(5.5, 5.5))
    fig = ax.figure

    ax.plot(data["x"], data["y"], color="tab:green", label=f"y-x ({name})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.6, label="diagonal y = x")
    ax.set_xlabel(f"x  (liquido, {name})")
    ax.set_ylabel(f"y  (vapor, {name})")
    others = ", ".join(c for j, c in enumerate(package.components) if j != active_idx)
    ax.set_title(f"y-x de {name}\n(resto: {others}) @ {P_atm:.2f} atm")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="lower right")

    if savepath is not None:
        fig.savefig(savepath, dpi=130, bbox_inches="tight")

    return fig, ax

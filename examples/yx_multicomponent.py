"""
Ejemplo: diagrama y-x multicomponente de la ternaria etanol-agua-metanol.

Correr:
    uv run python examples/yx_multicomponent.py

Genera el PNG 'yx_etanol_ternaria.png' en el directorio actual.
Muestra como invocar el visualizador desde el codigo en 3 lineas.
"""

import warnings

from meshcol.viz import plot_yx_multicomponent
from meshcol.vle import ThermoPackage

warnings.filterwarnings("ignore")

P_ATM = 101325.0

# 1) Armamos el paquete termodinamico de la ternaria.
package = ThermoPackage(
    ["ethanol", "water", "methanol"],
    identifiers=["CCO", "O", "CO"],
    identifier_type="smiles",
)

# 2) Elegimos 'ethanol' como componente activo (va en los ejes). Los otros dos
#    (agua y metanol) se mantienen en proporcion 1:1 entre ellos.
fig, ax = plot_yx_multicomponent(
    package,
    active="ethanol",
    P=P_ATM,
    others_ratio=[1.0, 1.0],  # agua : metanol
    n=51,
    savepath="yx_etanol_ternaria.png",
)

print("Listo: yx_etanol_ternaria.png")



from dataclasses import dataclass

import numpy as np

from thermo import ChemicalConstantsPackage, FlashVL, GibbsExcessLiquid, IdealGas
from thermo.unifac import UNIFAC
from ugropy import Groups


def vapor_pressure(component, T, method="ANTOINE_POLING"):
    """Presion de vapor (en Pascal) del componente PURO a la temperatura T.

    Por defecto usa la ecuacion de Antoine (thermo tiene otras mas precisas).
    """
    _constants, correlations = ChemicalConstantsPackage.from_IDs([component])
    return correlations.VaporPressures[0].calculate(T, method)


@dataclass
class MixtureBubblePoint:
    """Resultado de un punto de burbuja."""

    T: float      # temperatura a la que hierve, en Kelvin
    xs: list      # composicion del liquido (fracciones que suman 1)
    ys: list      # composicion del vapor en equilibrio

    @property
    def T_celsius(self):
        return self.T - 273.15


@dataclass
class MolarEnthalpies:
    """Entalpia molar (J/mol) de cada fase. El vapor da mas alto: la diferencia
    es (aprox.) el calor latente de vaporizacion."""

    liquid: float
    vapor: float


class ThermoPackage:
    """Motor de equilibrio liquido-vapor para una mezcla de N componentes (N >= 2).

    Modelo: el liquido se describe con UNIFAC sobre la presion de vapor (mide la
    "no idealidad") y el vapor como gas ideal. Un binario es solo el caso N = 2.
    """

    def __init__(self, components, identifiers=None, identifier_type="name"):
        if len(components) < 2:
            raise ValueError("Hacen falta al menos 2 componentes.")
        self.components = tuple(components)
        self.n_components = len(self.components)

        # Con que buscamos cada molecula: por nombre o por su formula SMILES.
        ids = list(identifiers) if identifiers is not None else list(components)

        # 1) Datos de cada componente (presion de vapor, capacidad calorifica...).
        constants, correlations = ChemicalConstantsPackage.from_IDs(list(components))

        # 2) Grupos UNIFAC de cada molecula (los reconoce ugropy). Con ellos
        #    UNIFAC estima los coeficientes de actividad (la no idealidad).
        chemgroups = [
            Groups(i, identifier_type=identifier_type).unifac.subgroups_num
            for i in ids
        ]
        activity_model = UNIFAC.from_subgroups(
            T=298.15,
            xs=[1.0 / self.n_components] * self.n_components,  # arranque equimolar
            chemgroups=chemgroups,
            version=0,
        )

        # 3) Las dos fases: liquido (UNIFAC + presion de vapor) y vapor (gas ideal).
        self._liquid = GibbsExcessLiquid(
            VaporPressures=correlations.VaporPressures,
            HeatCapacityGases=correlations.HeatCapacityGases,
            VolumeLiquids=correlations.VolumeLiquids,
            GibbsExcessModel=activity_model,
            equilibrium_basis="Psat",
            caloric_basis="Psat",
        )
        self._gas = IdealGas(HeatCapacityGases=correlations.HeatCapacityGases)

        # 4) El "flasher" es lo que resuelve el equilibrio entre las dos fases.
        self._flasher = FlashVL(
            constants, correlations, liquid=self._liquid, gas=self._gas
        )

    def _check(self, xs):
        # Las composiciones tienen que ser una por componente y sumar 1.
        if len(xs) != self.n_components:
            raise ValueError(f"xs debe tener {self.n_components} fracciones.")
        if any(xi < 0.0 or xi > 1.0 for xi in xs):
            raise ValueError("cada fraccion debe estar entre 0 y 1.")
        if abs(sum(xs) - 1.0) > 1e-6:
            raise ValueError("las fracciones de xs deben sumar 1.")

    def bubble_point(self, xs, P):
        """Dada la composicion del liquido (xs) y la presion (P), devuelve la
        temperatura de burbuja y la composicion del vapor en equilibrio."""
        self._check(xs)
        # VF=0 significa "recien empieza a hervir" = linea de burbuja.
        result = self._flasher.flash(P=P, VF=0.0, zs=list(xs))
        return MixtureBubblePoint(T=result.T, xs=list(xs), ys=list(result.gas.zs))

    def K_values(self, T, P, xs):
        """K_i = y_i / x_i de cada componente (cuanto se concentra en el vapor).
        K > 1: componente volatil; K < 1: pesado. Lo calcula como el cociente de
        los coeficientes de fugacidad de cada fase."""
        self._check(xs)
        liquid = self._liquid.to(T=T, P=P, zs=list(xs))
        gas = self._gas.to(T=T, P=P, zs=list(xs))
        return [a / b for a, b in zip(liquid.phis(), gas.phis())]

    def enthalpies(self, T, P, xs):
        """Entalpia molar del liquido y del vapor en la condicion (T, P, xs)."""
        self._check(xs)
        liquid = self._liquid.to(T=T, P=P, zs=list(xs))
        gas = self._gas.to(T=T, P=P, zs=list(xs))
        return MolarEnthalpies(liquid=liquid.H(), vapor=gas.H())

    # --- Diagramas: SOLO para mezclas binarias (un T-x-y es de 2 componentes).
    #     Para N > 2 esta el diagrama y-x en meshcol.viz. ----------------------
    def txy(self, P, n=51):
        """Datos del diagrama T-x-y: recorre x del componente 1 de 0 a 1 y para
        cada valor calcula el punto de burbuja."""
        if self.n_components != 2:
            raise ValueError("txy/yx/azeotrope son solo para binarias (2 componentes).")
        x1 = np.linspace(0.0, 1.0, n)
        y1 = np.empty(n)
        T_C = np.empty(n)
        for i, x in enumerate(x1):
            bp = self.bubble_point([x, 1.0 - x], P)
            y1[i] = bp.ys[0]
            T_C[i] = bp.T_celsius
        return {"x1": x1, "y1": y1, "T_C": T_C}

    def yx(self, P, n=51):
        """Datos del diagrama y-x (vapor vs liquido del componente 1)."""
        d = self.txy(P, n)
        return {"x1": d["x1"], "y1": d["y1"]}

    def azeotrope(self, P, n=201):
        """Busca un azeotropo: el punto donde la curva y-x cruza la diagonal
        (y = x). Devuelve esa composicion, o None si no hay."""
        d = self.txy(P, n)
        x = d["x1"]
        diff = d["y1"] - d["x1"]  # diff = y - x
        # Donde (y - x) cambia de signo, la curva cruza la diagonal -> azeotropo.
        for i in range(1, n - 1):
            if diff[i] == 0.0:
                return float(x[i])
            if diff[i] * diff[i + 1] < 0.0:
                # interpolacion lineal para ubicar el cruce entre i e i+1
                x0, x1c = x[i], x[i + 1]
                d0, d1 = diff[i], diff[i + 1]
                return float(x0 - d0 * (x1c - x0) / (d1 - d0))
        return None

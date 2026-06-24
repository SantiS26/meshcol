from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from thermo import ChemicalConstantsPackage, FlashVL, GibbsExcessLiquid, IdealGas
from thermo.unifac import UNIFAC
from ugropy import Groups


# =============================================================================
# 1) Presion de vapor de un componente PURO (Antoine)
# =============================================================================
def vapor_pressure(component: str, T: float, method: str = "ANTOINE_POLING") -> float:
    # Presion de vapor del componente puro a la temperatura T. Por defecto usamos
    # la correlacion de Antoine (ANTOINE_POLING); thermo tiene otras mas precisas.
    _constants, correlations = ChemicalConstantsPackage.from_IDs([component])
    psat_correlation = correlations.VaporPressures[0]
    return psat_correlation.calculate(T, method)


# =============================================================================
# 2) Helper: grupos UNIFAC de cada componente (via ugropy)
# =============================================================================
def _unifac_chemgroups(identifiers: list[str], identifier_type: str) -> list[dict]:
    # Convierte cada identificador (nombre o SMILES) en su dict de subgrupos
    # UNIFAC, con los IDs numericos que espera thermo.
    chemgroups = []
    for ident in identifiers:
        groups = Groups(ident, identifier_type=identifier_type)
        chemgroups.append(groups.unifac.subgroups_num)
    return chemgroups


# =============================================================================
# 3) Resultados (dataclasses)
# =============================================================================
@dataclass
class MixtureBubblePoint:
    """Resultado de un punto de burbuja de N componentes.

    Guarda los VECTORES de composicion del liquido (xs) y del vapor incipiente
    (ys), ambos de largo N y en el mismo orden que package.components.
    """

    T: float
    xs: list[float]
    ys: list[float]

    @property
    def T_celsius(self) -> float:
        return self.T - 273.15


@dataclass
class MolarEnthalpies:
    """Entalpia molar de cada fase, en J/mol.

    Los valores son relativos al estado de referencia de thermo (no son
    absolutos), pero su DIFERENCIA vapor - liquido si es fisica: a igual T y
    composicion equivale (aprox.) al calor latente de vaporizacion de la mezcla.
    """

    liquid: float
    vapor: float


# =============================================================================
# 4) Motor de VLE para una mezcla de N componentes
# =============================================================================
class ThermoPackage:
    """Motor de equilibrio liquido-vapor para una mezcla de N componentes (N >= 2).

    Modelo: liquido con coeficientes de actividad UNIFAC sobre la presion de vapor
    (gamma-Psat) y vapor como gas ideal; el equilibrio lo resuelve el flasher de
    thermo. Un sistema binario es simplemente el caso N = 2.
    """

    def __init__(
        self,
        components: list[str],
        identifiers: list[str] | None = None,
        identifier_type: str = "name",
    ):
        if len(components) < 2:
            raise ValueError("ThermoPackage necesita al menos 2 componentes.")
        self.components = tuple(components)
        self.n_components = len(self.components)

        # (a) Propiedades de los componentes (constantes y correlaciones).
        constants, correlations = ChemicalConstantsPackage.from_IDs(list(components))
        self._constants = constants
        self._correlations = correlations

        # (b) Grupos UNIFAC de cada molecula (lista de N dicts de subgrupos).
        ids = list(identifiers) if identifiers is not None else list(components)
        chemgroups = _unifac_chemgroups(ids, identifier_type)
        self._chemgroups = chemgroups

        # (c) Modelo de actividad UNIFAC. Necesita una composicion inicial
        # (semilla) de largo N; usamos equimolar 1/N. Es solo el punto de
        # arranque: el flasher la sobrescribe en cada calculo.
        xs_init = [1.0 / self.n_components] * self.n_components
        gibbs_excess_model = UNIFAC.from_subgroups(
            T=298.15,
            xs=xs_init,
            chemgroups=chemgroups,
            version=0,
        )

        # (d) Fase liquida: Psat (Antoine/etc.) + gamma de UNIFAC.
        liquid = GibbsExcessLiquid(
            VaporPressures=correlations.VaporPressures,
            HeatCapacityGases=correlations.HeatCapacityGases,
            VolumeLiquids=correlations.VolumeLiquids,
            GibbsExcessModel=gibbs_excess_model,
            equilibrium_basis="Psat",
            caloric_basis="Psat",
        )

        # (e) Fase vapor: gas ideal (valido a presion baja o moderada).
        gas = IdealGas(HeatCapacityGases=correlations.HeatCapacityGases)

        # (f) Flasher: resuelve el equilibrio L-V iterando hasta converger.
        self._flasher = FlashVL(constants, correlations, liquid=liquid, gas=gas)

        # Fases "plantilla": con .to(T,P,zs) las reevaluamos en cualquier
        # condicion para sacar K y entalpias sin resolver un flash completo.
        self._liquid = liquid
        self._gas = gas

    # -------------------------------------------------------------------------
    def bubble_point(self, xs: list[float], P: float) -> MixtureBubblePoint:
        # Recibe el vector de fracciones del liquido (largo N) y devuelve la T de
        # burbuja y el vector de composicion del vapor en equilibrio.
        if len(xs) != self.n_components:
            raise ValueError(
                f"xs debe tener {self.n_components} fracciones (una por componente)."
            )
        if any(not 0.0 <= xi <= 1.0 for xi in xs):
            raise ValueError("cada fraccion de xs debe estar entre 0 y 1.")
        if abs(sum(xs) - 1.0) > 1e-6:
            raise ValueError("las fracciones de xs deben sumar 1.")

        # VF=0  ->  fraccion vaporizada nula = linea de burbuja.
        result = self._flasher.flash(P=P, VF=0.0, zs=list(xs))
        ys = list(result.gas.zs)
        return MixtureBubblePoint(T=result.T, xs=list(xs), ys=ys)

    # -------------------------------------------------------------------------
    def K_values(self, T: float, P: float, xs: list[float]) -> list[float]:
        # Constante de equilibrio K_i = y_i / x_i de cada componente, en forma
        # rigurosa K_i = phi_i^L / phi_i^V (cociente de coef. de fugacidad). Para
        # nuestro modelo (liquido gamma-Psat, vapor ideal) eso es gamma_i*Psat_i/P.
        # Depende de T, P y xs: hay que pasar la T a la que se evalua.
        if len(xs) != self.n_components:
            raise ValueError(
                f"xs debe tener {self.n_components} fracciones (una por componente)."
            )

        liquid = self._liquid.to(T=T, P=P, zs=list(xs))
        gas = self._gas.to(T=T, P=P, zs=list(xs))
        return [pl / pg for pl, pg in zip(liquid.phis(), gas.phis())]

    # -------------------------------------------------------------------------
    def enthalpies(self, T: float, P: float, xs: list[float]) -> MolarEnthalpies:
        # Entalpia molar del liquido y del vapor a (T, P, xs), para el balance de
        # energia del solver de columna.
        if len(xs) != self.n_components:
            raise ValueError(
                f"xs debe tener {self.n_components} fracciones (una por componente)."
            )

        liquid = self._liquid.to(T=T, P=P, zs=list(xs))
        gas = self._gas.to(T=T, P=P, zs=list(xs))
        return MolarEnthalpies(liquid=liquid.H(), vapor=gas.H())

    # -------------------------------------------------------------------------
    # Diagramas T-x-y / y-x: SOLO tienen sentido para mezclas binarias (un T-x-y
    # es un grafico de 2 componentes). Para N > 2 ver meshcol.viz.
    # -------------------------------------------------------------------------
    def txy(self, P: float, n: int = 51) -> dict[str, np.ndarray]:
        if self.n_components != 2:
            raise ValueError(
                "txy/yx/azeotrope son diagramas binarios: necesitan 2 componentes. "
                "Para N > 2 usa meshcol.viz."
            )
        x1_grid = np.linspace(0.0, 1.0, n)
        y1 = np.empty(n)
        T_C = np.empty(n)

        for i, x1 in enumerate(x1_grid):
            bp = self.bubble_point([float(x1), 1.0 - float(x1)], P)
            y1[i] = bp.ys[0]
            T_C[i] = bp.T_celsius

        return {"x1": x1_grid, "y1": y1, "T_C": T_C}

    # -------------------------------------------------------------------------
    def yx(self, P: float, n: int = 51) -> dict[str, np.ndarray]:
        data = self.txy(P, n)
        return {"x1": data["x1"], "y1": data["y1"]}

    # -------------------------------------------------------------------------
    def azeotrope(self, P: float, n: int = 201) -> float | None:
        data = self.txy(P, n)
        x = data["x1"]
        diff = data["y1"] - data["x1"]  # = (y1 - x1)

        # Buscamos un cambio de signo en el interior (ignoramos los extremos
        # puros x=0 y x=1, donde y-x=0 trivialmente).
        for i in range(1, n - 1):
            if diff[i] == 0.0:
                return float(x[i])
            if diff[i] * diff[i + 1] < 0.0:
                # Interpolacion lineal del cruce diff=0 entre i e i+1.
                x0, x1 = x[i], x[i + 1]
                d0, d1 = diff[i], diff[i + 1]
                return float(x0 - d0 * (x1 - x0) / (d1 - d0))
        return None

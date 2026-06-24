
from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

from thermo import ChemicalConstantsPackage, FlashVL, GibbsExcessLiquid, IdealGas
from thermo.unifac import UNIFAC
from ugropy import Groups


# =============================================================================
# 1) Presión de vapor de un componente PURO (Antoine Esta funcion llama las constantes y correlaciones con T y me calcula Pvapor a una T
# =============================================================================
def vapor_pressure(component: str, T: float, method: str = "ANTOINE_POLING") -> float:

    _constants, correlations = ChemicalConstantsPackage.from_IDs([component])
    psat_correlation = correlations.VaporPressures[0]
    return psat_correlation.calculate(T, method)


# =============================================================================
# 2) Helper: grupos UNIFAC de cada componente (vía ugropy) Esta funcion convierte string compuesto a UNIFAC
# =============================================================================
def _unifac_chemgroups(identifiers: list[str], identifier_type: str) -> list[dict]:
  
    chemgroups = []
    for ident in identifiers:
        groups = Groups(ident, identifier_type=identifier_type)
        chemgroups.append(groups.unifac.subgroups_num)
    return chemgroups


# =============================================================================
# 3) Resultado de un punto de burbuja Autoeplicativo
# =============================================================================
@dataclass
class BubblePoint:

    T: float
    x1: float
    y1: float

    @property
    def T_celsius(self) -> float:
        return self.T - 273.15


# =============================================================================
# 3b) Resultado de un punto de burbuja de N componentes
# =============================================================================
@dataclass
class MixtureBubblePoint:
    """Version N-componente de BubblePoint.

    En vez de los escalares x1/y1 (que solo sirven para 2 componentes), guarda
    los VECTORES de composicion del liquido (xs) y del vapor incipiente (ys),
    ambos de largo N y en el mismo orden que self.components.
    """

    T: float
    xs: list[float]
    ys: list[float]

    @property
    def T_celsius(self) -> float:
        return self.T - 273.15


# =============================================================================
# 3c) Entalpias molares de las dos fases (para el balance de energia)
# =============================================================================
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
# 4) Motor de VLE para una mezcla binaria
# =============================================================================
class BinaryVLE:


    def __init__(
        self,
        components: tuple[str, str],
        identifiers: tuple[str, str] | None = None,
        identifier_type: str = "name",
    ):
        if len(components) != 2:
            raise ValueError("BinaryVLE solo maneja mezclas de DOS componentes.")
        self.components = tuple(components)

        # --- (a) Propiedades de los componentes -----------------------------
      # Me trae las constantes
        constants, correlations = ChemicalConstantsPackage.from_IDs(list(components))
        self._constants = constants
        self._correlations = correlations

        # --- (b) Grupos UNIFAC de cada molécula -----------------------------
        ids = list(identifiers) if identifiers is not None else list(components)
        chemgroups = _unifac_chemgroups(ids, identifier_type)
        self._chemgroups = chemgroups

        # --- (c) Modelo de coeficientes de actividad (UNIFAC) ----------------
        #  En esencia f lo invoca y le calcula los gamma
        gibbs_excess_model = UNIFAC.from_subgroups(
            T=298.15,
            xs=[0.5, 0.5],
            chemgroups=chemgroups,
            version=0,
        )

        # --- (d) Fase líquida: Psat (Antoine/etc.) + γ de UNIFAC -------------
        # Me calcula las fugacidades de la fase liquida
        liquid = GibbsExcessLiquid(
            VaporPressures=correlations.VaporPressures,
            HeatCapacityGases=correlations.HeatCapacityGases,
            VolumeLiquids=correlations.VolumeLiquids,
            GibbsExcessModel=gibbs_excess_model,
            equilibrium_basis="Psat",
            caloric_basis="Psat",
        )

        # --- (e) Fase vapor: gas ideal --------------------------------------
        # Choto, modificar a futuro
        gas = IdealGas(HeatCapacityGases=correlations.HeatCapacityGases)

        # --- (f) El "flasher": resuelve el equilibrio L-V -------------------
        # En esencia es una herramienta que itera hasta llegar al equilibrio
        self._flasher = FlashVL(constants, correlations, liquid=liquid, gas=gas)

    # -------------------------------------------------------------------------
    def bubble_point(self, x1: float, P: float) -> BubblePoint:
  

        if not 0.0 <= x1 <= 1.0:
            raise ValueError("x1 debe estar entre 0 y 1.")

        zs = [x1, 1.0 - x1]
        # VF=0  ->  fracción vaporizada nula = línea de burbuja.
        result = self._flasher.flash(P=P, VF=0.0, zs=zs)

        # `result.gas.zs` es la composición de la fase vapor incipiente.
        y1 = result.gas.zs[0]
        return BubblePoint(T=result.T, x1=x1, y1=y1)

    # -------------------------------------------------------------------------
    def txy(self, P: float, n: int = 51) -> dict[str, np.ndarray]:
        """Genera los datos de un diagrama T-x-y a presión constante.

        Recorre x1 de 0 a 1 y, para cada valor, calcula el punto de burbuja.
        Devuelve tres arrays alineados: la composición del líquido (x1), la del
        vapor en equilibrio (y1) y la temperatura de burbuja (en °C).

        Para dibujar el T-x-y clásico:
            - curva de BURBUJA (líquido):  T vs x1
            - curva de ROCÍO   (vapor):    T vs y1

        Parameters
        ----------
        P : float
            Presión total en Pascal.
        n : int
            Cantidad de puntos entre x1=0 y x1=1.

        Returns
        -------
        dict
            Con claves ``"x1"``, ``"y1"`` y ``"T_C"`` (arrays de numpy).
        """
        x1_grid = np.linspace(0.0, 1.0, n)
        y1 = np.empty(n)
        T_C = np.empty(n)

        for i, x1 in enumerate(x1_grid):
            bp = self.bubble_point(float(x1), P)
            y1[i] = bp.y1
            T_C[i] = bp.T_celsius

        return {"x1": x1_grid, "y1": y1, "T_C": T_C}

    # -------------------------------------------------------------------------
    def yx(self, P: float, n: int = 51) -> dict[str, np.ndarray]:
  # Me grafica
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
                # Interpolación lineal del cruce diff=0 entre i e i+1.
                x0, x1 = x[i], x[i + 1]
                d0, d1 = diff[i], diff[i + 1]
                return float(x0 - d0 * (x1 - x0) / (d1 - d0))
        return None


# =============================================================================
# 5) Motor de VLE generalizado a N componentes (ThermoPackage)
# =============================================================================
class ThermoPackage:
    """Motor de equilibrio liquido-vapor para una mezcla de N componentes (N >= 2).

    Es la version generalizada de BinaryVLE. En este paso del refactor SOLO el
    constructor esta generalizado a N componentes. Los metodos de diagramas
    (bubble_point, txy, yx, azeotrope) son todavia identicos a los de la version
    binaria y siguen asumiendo 2 componentes; se generalizan en pasos siguientes.
    """

    def __init__(
        self,
        components: list[str],
        identifiers: list[str] | None = None,
        identifier_type: str = "name",
    ):
        # GUARDIA: antes se exigia EXACTAMENTE 2 (len != 2). Ahora pedimos N >= 2,
        # porque un equilibrio liquido-vapor de mezcla necesita al menos 2 especies.
        if len(components) < 2:
            raise ValueError("ThermoPackage necesita al menos 2 componentes.")
        self.components = tuple(components)
        # Guardamos N: lo usamos abajo para armar la composicion semilla.
        self.n_components = len(self.components)

        # --- (a) Propiedades de los componentes -----------------------------
        # from_IDs ya acepta una lista de cualquier largo: no asumia 2.
        constants, correlations = ChemicalConstantsPackage.from_IDs(list(components))
        self._constants = constants
        self._correlations = correlations

        # --- (b) Grupos UNIFAC de cada molecula -----------------------------
        # _unifac_chemgroups recorre los identificadores con un for: ya sirve
        # para N sin cambios. Devuelve una lista de N dicts de subgrupos.
        ids = list(identifiers) if identifiers is not None else list(components)
        chemgroups = _unifac_chemgroups(ids, identifier_type)
        self._chemgroups = chemgroups

        # --- (c) Modelo de coeficientes de actividad (UNIFAC) ----------------
        # AQUI estaba el supuesto binario mas escondido: xs=[0.5, 0.5] era una
        # composicion equimolar HARDCODEADA para 2 componentes. Es solo una
        # semilla (los valores iniciales de T y xs que el flasher sobrescribe en
        # cada calculo), pero su LARGO tiene que ser N. La generamos equimolar
        # para N componentes: una fraccion 1/N en cada uno (suma 1).
        xs_init = [1.0 / self.n_components] * self.n_components
        gibbs_excess_model = UNIFAC.from_subgroups(
            T=298.15,
            xs=xs_init,
            chemgroups=chemgroups,
            version=0,
        )

        # --- (d) Fase liquida: Psat (Antoine/etc.) + gamma de UNIFAC ---------
        # Recibe las correlaciones de TODOS los componentes (listas de largo N):
        # no asumia 2, asi que no cambia.
        liquid = GibbsExcessLiquid(
            VaporPressures=correlations.VaporPressures,
            HeatCapacityGases=correlations.HeatCapacityGases,
            VolumeLiquids=correlations.VolumeLiquids,
            GibbsExcessModel=gibbs_excess_model,
            equilibrium_basis="Psat",
            caloric_basis="Psat",
        )

        # --- (e) Fase vapor: gas ideal --------------------------------------
        gas = IdealGas(HeatCapacityGases=correlations.HeatCapacityGases)

        # --- (f) El "flasher": resuelve el equilibrio L-V -------------------
        self._flasher = FlashVL(constants, correlations, liquid=liquid, gas=gas)

        # Guardamos las fases liquida y vapor "plantilla": con .to(T,P,zs) las
        # reevaluamos en cualquier condicion para sacar K y entalpias sin tener
        # que resolver un flash completo.
        self._liquid = liquid
        self._gas = gas

    # -------------------------------------------------------------------------
    # bubble_point YA esta generalizado a N componentes (recibe el vector xs).
    # txy/yx/azeotrope siguen siendo helpers de diagrama BINARIO (un T-x-y es de
    # 2 componentes) y consumen bubble_point pasandole un vector [x1, 1-x1].
    # -------------------------------------------------------------------------
    def bubble_point(self, xs: list[float], P: float) -> MixtureBubblePoint:
        # Antes recibia un escalar x1 y armaba zs=[x1, 1-x1] (binario hardcodeado).
        # Ahora recibe el VECTOR completo de fracciones del liquido, de largo N.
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

        # result.gas.zs es el VECTOR de composicion de la fase vapor incipiente.
        ys = list(result.gas.zs)
        return MixtureBubblePoint(T=result.T, xs=list(xs), ys=ys)

    # -------------------------------------------------------------------------
    def K_values(self, T: float, P: float, xs: list[float]) -> list[float]:
        # Constante de equilibrio K_i = y_i / x_i de cada componente. La forma
        # rigurosa es K_i = phi_i^L / phi_i^V, el cociente de los coeficientes de
        # fugacidad de cada fase. Para nuestro modelo (liquido gamma-Psat, vapor
        # gas ideal) eso equivale a K_i = gamma_i * Psat_i / P.
        #
        # OJO: K depende de T, P y xs; hay que pasarle la T a la que se evalua
        # (en la columna sera la T de cada etapa). El solver lo pide directo.
        if len(xs) != self.n_components:
            raise ValueError(
                f"xs debe tener {self.n_components} fracciones (una por componente)."
            )

        # .to(T,P,zs) reevalua cada fase "plantilla" en la condicion pedida.
        liquid = self._liquid.to(T=T, P=P, zs=list(xs))
        gas = self._gas.to(T=T, P=P, zs=list(xs))

        phis_liquid = liquid.phis()  # coef. de fugacidad en el liquido
        phis_gas = gas.phis()        # en el vapor (= 1 para gas ideal)
        return [pl / pg for pl, pg in zip(phis_liquid, phis_gas)]

    # -------------------------------------------------------------------------
    def enthalpies(self, T: float, P: float, xs: list[float]) -> MolarEnthalpies:
        # Entalpia molar del liquido y del vapor a (T, P, xs). Las dos las
        # calcula thermo a partir de las capacidades calorificas y los calores
        # de vaporizacion ya cargados en las correlaciones. Las usaremos en el
        # balance de energia del solver de columna.
        if len(xs) != self.n_components:
            raise ValueError(
                f"xs debe tener {self.n_components} fracciones (una por componente)."
            )

        liquid = self._liquid.to(T=T, P=P, zs=list(xs))
        gas = self._gas.to(T=T, P=P, zs=list(xs))
        return MolarEnthalpies(liquid=liquid.H(), vapor=gas.H())

    # -------------------------------------------------------------------------
    def txy(self, P: float, n: int = 51) -> dict[str, np.ndarray]:
        # Genera los datos de un diagrama T-x-y a presion constante: recorre x1
        # de 0 a 1 y calcula el punto de burbuja en cada valor.
        x1_grid = np.linspace(0.0, 1.0, n)
        y1 = np.empty(n)
        T_C = np.empty(n)

        for i, x1 in enumerate(x1_grid):
            # Diagrama BINARIO: armamos el vector [x1, 1-x1] y leemos y1 = ys[0].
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

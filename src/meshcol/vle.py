"""
meshcol.vle — Equilibrio líquido-vapor (VLE) de mezclas binarias.

Este módulo es el "motor termodinámico" de meshcol. Para simular una columna de
destilación necesitamos, en cada etapa, saber qué composición tiene el vapor que
está en equilibrio con un líquido dado. Eso es exactamente el problema del
*equilibrio líquido-vapor*.

----------------------------------------------------------------------------
Idea física (repaso de IQ)
----------------------------------------------------------------------------
En equilibrio, cada componente tiene la misma "fugacidad" (≈ tendencia a escapar)
en el líquido y en el vapor. Para presiones moderadas eso se reduce a la
ecuación gamma-phi simplificada (ley de Raoult modificada):

        y_i · P  =  x_i · γ_i(T, x) · Psat_i(T)

donde
    x_i        = fracción molar del componente i en el LÍQUIDO
    y_i        = fracción molar del componente i en el VAPOR
    P          = presión total
    Psat_i(T)  = presión de vapor del componente PURO i a la temperatura T (Antoine)
    γ_i        = coeficiente de actividad (mide la NO-idealidad del líquido)

Si la mezcla es ideal, γ_i = 1 y queda la ley de Raoult clásica. La no-idealidad
(γ_i ≠ 1) es la que produce fenómenos como los azeótropos.

----------------------------------------------------------------------------
Cómo lo resolvemos acá
----------------------------------------------------------------------------
- Psat_i(T): la sacamos de `thermo` (correlación de Antoine).
- γ_i(T, x): la estimamos con UNIFAC, un modelo PREDICTIVO de coeficientes de
  actividad. UNIFAC arma el γ a partir de los grupos funcionales de cada
  molécula (CH3, CH2, OH, H2O...). Los grupos se los pedimos a `ugropy`.
- El cálculo de equilibrio en sí (resolver el sistema no lineal para hallar T e
  y dados x y P) lo hace el "flasher" de `thermo`.

Toda la maquinaria queda encapsulada en la clase `BinaryVLE`.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np

# `thermo` y `ugropy` son las dos piezas pesadas. Las importamos a nivel de
# módulo porque se usan en casi todas las funciones.
from thermo import ChemicalConstantsPackage, FlashVL, GibbsExcessLiquid, IdealGas
from thermo.unifac import UNIFAC
from ugropy import Groups


# =============================================================================
# 1) Presión de vapor de un componente PURO (Antoine)
# =============================================================================
def vapor_pressure(component: str, T: float, method: str = "ANTOINE_POLING") -> float:
    """Presión de vapor de un componente puro a la temperatura `T`.

    Parameters
    ----------
    component : str
        Nombre o identificador del compuesto (ej. ``"benzene"``, ``"ethanol"``,
        ``"water"``). `thermo` lo resuelve contra su base de datos interna.
    T : float
        Temperatura en KELVIN.
    method : str
        Correlación a usar. Por defecto ``"ANTOINE_POLING"`` (los coeficientes de
        Antoine tabulados en Poling, *The Properties of Gases and Liquids*).

        OJO: `thermo` conoce VARIAS correlaciones de presión de vapor (Wagner,
        ajustes con la ecuación de Helmholtz, etc.) y por defecto elige la "mejor"
        disponible, que NO siempre es Antoine. Acá forzamos Antoine explícitamente
        porque es el modelo que estudiamos en el curso y el que la consigna pide.

    Returns
    -------
    float
        Presión de vapor en PASCAL.

    Notes
    -----
    La ecuación de Antoine tiene la forma ``log10(Psat) = A - B / (C + T)``.
    `thermo` guarda los coeficientes (A, B, C) y el rango de validez de T por
    compuesto, y se encarga de evaluarla.
    """
    # `from_IDs` devuelve dos "paquetes": constantes (Tc, Pc, ...) y correlaciones
    # dependientes de T (Psat, Cp, densidad...). Acá solo nos interesa Psat.
    _constants, correlations = ChemicalConstantsPackage.from_IDs([component])
    psat_correlation = correlations.VaporPressures[0]

    # `calculate(T, method)` evalúa una correlación concreta sin cambiar el método
    # "activo" del objeto. Si el método no existe para este compuesto, thermo
    # levanta una excepción que dejamos propagar (es un error real de datos).
    return psat_correlation.calculate(T, method)


# =============================================================================
# 2) Helper: grupos UNIFAC de cada componente (vía ugropy)
# =============================================================================
def _unifac_chemgroups(identifiers: list[str], identifier_type: str) -> list[dict]:
    """Devuelve, para cada componente, su descomposición en subgrupos UNIFAC.

    El formato es el que espera `thermo`: una lista con un dict por componente,
    donde cada dict mapea ``id_de_subgrupo -> cantidad``. Por ejemplo, el etanol
    (CH3-CH2-OH) es ``{1: 1, 2: 1, 14: 1}`` = un CH3 (id 1), un CH2 (id 2) y un
    OH (id 14).

    `ugropy` ya numera los subgrupos con los MISMOS ids que usa `thermo` para el
    UNIFAC clásico (VLE), así que no hay que traducir nada: `subgroups_num` calza
    directo.
    """
    chemgroups = []
    for ident in identifiers:
        groups = Groups(ident, identifier_type=identifier_type)
        chemgroups.append(groups.unifac.subgroups_num)
    return chemgroups


# =============================================================================
# 3) Resultado de un punto de burbuja
# =============================================================================
@dataclass
class BubblePoint:
    """Resultado de un cálculo de punto de burbuja de una binaria.

    Attributes
    ----------
    T : float
        Temperatura de burbuja, en Kelvin.
    x1 : float
        Fracción molar del componente 1 en el líquido (dato de entrada).
    y1 : float
        Fracción molar del componente 1 en el vapor en equilibrio (resultado).
    """

    T: float
    x1: float
    y1: float

    @property
    def T_celsius(self) -> float:
        """La misma temperatura, pero en grados Celsius (más cómodo para graficar)."""
        return self.T - 273.15


# =============================================================================
# 4) Motor de VLE para una mezcla binaria
# =============================================================================
class BinaryVLE:
    """Equilibrio líquido-vapor de una mezcla BINARIA con modelo UNIFAC.

    Construir un objeto de esta clase arma, una sola vez, todo el "flasher" de
    `thermo` (presiones de vapor + modelo de actividad UNIFAC + fase gas ideal).
    Después se lo reutiliza para todos los cálculos (burbuja, T-x-y, y-x), que es
    mucho más eficiente que reconstruirlo en cada llamada.

    Parameters
    ----------
    components : tuple[str, str]
        Los dos componentes, en orden. El componente 1 (el primero) es, por
        convención, el más volátil (el que querríamos concentrar en el destilado).
    identifiers : tuple[str, str], optional
        Identificadores a pasarle a `ugropy` para obtener los grupos UNIFAC. Por
        defecto se usan los mismos nombres de `components`. Si pasás SMILES,
        acordate de setear `identifier_type="smiles"`.
    identifier_type : str
        Tipo de identificador para `ugropy`: ``"name"`` (por defecto) o
        ``"smiles"``. Usar SMILES evita que `ugropy` tenga que consultar PubChem
        por internet para resolver el nombre.

    Examples
    --------
    >>> vle = BinaryVLE(("benzene", "toluene"))
    >>> bp = vle.bubble_point(x1=0.5, P=101325.0)
    >>> round(bp.T_celsius, 1)
    92.4
    """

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
        # `from_IDs` busca cada compuesto en la base de datos de thermo y arma:
        #   - constants: propiedades que NO dependen de T (Tc, Pc, omega, ...)
        #   - correlations: propiedades que SÍ dependen de T (Psat, Cp gas, ...)
        constants, correlations = ChemicalConstantsPackage.from_IDs(list(components))
        self._constants = constants
        self._correlations = correlations

        # --- (b) Grupos UNIFAC de cada molécula -----------------------------
        ids = list(identifiers) if identifiers is not None else list(components)
        chemgroups = _unifac_chemgroups(ids, identifier_type)
        self._chemgroups = chemgroups

        # --- (c) Modelo de coeficientes de actividad (UNIFAC) ----------------
        # `from_subgroups` arma el modelo a partir de los grupos. T y xs son solo
        # valores INICIALES; el flasher los va actualizando en cada cálculo.
        # `version=0` = UNIFAC clásico (el de VLE), que es el que matchea la
        # numeración de subgrupos que nos da ugropy.
        gibbs_excess_model = UNIFAC.from_subgroups(
            T=298.15,
            xs=[0.5, 0.5],
            chemgroups=chemgroups,
            version=0,
        )

        # --- (d) Fase líquida: Psat (Antoine/etc.) + γ de UNIFAC -------------
        # `GibbsExcessLiquid` es la fase líquida "gamma": calcula fugacidades como
        # x_i · γ_i · Psat_i. Le pasamos las presiones de vapor, el modelo de
        # actividad y le decimos que el equilibrio se basa en Psat (`'Psat'`).
        liquid = GibbsExcessLiquid(
            VaporPressures=correlations.VaporPressures,
            HeatCapacityGases=correlations.HeatCapacityGases,
            VolumeLiquids=correlations.VolumeLiquids,
            GibbsExcessModel=gibbs_excess_model,
            equilibrium_basis="Psat",
            caloric_basis="Psat",
        )

        # --- (e) Fase vapor: gas ideal --------------------------------------
        # A 1 atm el vapor se comporta casi ideal, así que usamos `IdealGas`
        # (phi_i = 1). Para presiones altas se cambiaría por una EoS cúbica.
        gas = IdealGas(HeatCapacityGases=correlations.HeatCapacityGases)

        # --- (f) El "flasher": resuelve el equilibrio L-V -------------------
        self._flasher = FlashVL(constants, correlations, liquid=liquid, gas=gas)

    # -------------------------------------------------------------------------
    def bubble_point(self, x1: float, P: float) -> BubblePoint:
        """Punto de burbuja: dada la composición del líquido y la presión, halla
        la temperatura a la que aparece la primera burbuja de vapor y la
        composición de ESE vapor.

        Parameters
        ----------
        x1 : float
            Fracción molar del componente 1 en el líquido (0 ≤ x1 ≤ 1).
        P : float
            Presión total, en PASCAL (1 atm = 101325 Pa).

        Returns
        -------
        BubblePoint
            Con la temperatura de burbuja y la composición del vapor (y1).

        Notes
        -----
        Internamente le pedimos a thermo un flash a presión `P` y fracción
        vaporizada VF = 0 (justo el punto en que empieza a evaporarse). thermo
        resuelve iterativamente T (y la composición del vapor) hasta cumplir el
        equilibrio en TODOS los componentes a la vez.
        """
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
        """Genera los datos de un diagrama y-x (McCabe-Thiele) a presión constante.

        Es un subconjunto de `txy`: solo nos quedamos con x1 (líquido) e y1
        (vapor). Este diagrama es el que se usa para el método de McCabe-Thiele.
        Si la curva y-x cruza la diagonal y=x, hay un AZEÓTROPO.

        Returns
        -------
        dict
            Con claves ``"x1"`` e ``"y1"`` (arrays de numpy).
        """
        data = self.txy(P, n)
        return {"x1": data["x1"], "y1": data["y1"]}

    # -------------------------------------------------------------------------
    def azeotrope(self, P: float, n: int = 201) -> float | None:
        """Busca un azeótropo: el x1 donde la curva y-x cruza la diagonal (y1 = x1).

        Hace un barrido fino y detecta el cambio de signo de ``(y1 - x1)``; si lo
        encuentra, interpola linealmente para estimar la composición azeotrópica.
        Devuelve ``None`` si no hay cruce (mezcla sin azeótropo, como
        benceno-tolueno).

        Returns
        -------
        float or None
            Fracción molar x1 del azeótropo, o None si no existe.
        """
        data = self.yx(P, n)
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

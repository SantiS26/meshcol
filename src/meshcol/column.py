"""
meshcol.column -- representacion de una columna de destilacion.

BLOQUE 3, paso 1: SOLO la ESTRUCTURA. Todavia no hay ecuaciones MESH ni solver.
La clase Column es por ahora un "contenedor inteligente": recibe los datos del
problema, los valida, resuelve las dos especificaciones en (D, B, R) usando el
balance global, y arma por dentro el motor termodinamico (ThermoPackage) que
los metodos futuros (el solver) van a usar.

Convencion de etapas: las numeramos de 1 a n_stages de ARRIBA (condensador) hacia
ABAJO (rehervidor). feed_stage es el numero de etapa donde entra la alimentacion.
"""

from dataclasses import dataclass, field

from meshcol.numerics import thomas
from meshcol.vle import ThermoPackage


@dataclass
class IterationState:
    """Foto de la columna en UNA iteracion del solver (para animar la convergencia)."""

    T: list  # temperatura por etapa (Kelvin)
    X: list  # composicion del liquido por etapa
    L: list  # caudal de liquido por etapa
    V: list  # caudal de vapor por etapa


@dataclass
class ColumnResult:
    """Resultado de resolver la columna (perfiles finales por etapa)."""

    converged: bool   # llego a la tolerancia?
    iterations: int   # cuantas iteraciones uso
    T: list           # temperatura por etapa (Kelvin)
    X: list           # composicion del LIQUIDO por etapa
    Y: list           # composicion del VAPOR por etapa
    L: list           # caudal de liquido por etapa
    V: list           # caudal de vapor por etapa
    distillate: list  # composicion del destilado (liquido de la etapa 1)
    bottoms: list     # composicion del fondo (liquido de la ultima etapa)
    # Historial de iteraciones (vacio si no se pidio record_history).
    history: list = field(default_factory=list)


class Column:
    """Datos de una columna de destilacion (estructura, sin solver todavia)."""

    # Especificaciones soportadas, agrupadas segun QUE grado de libertad fijan.
    # Esto deja el diseno flexible: para sumar una nueva spec (p. ej. "boilup")
    # se agrega a uno de estos grupos y se la maneja en _resolve_specs.
    _SPLIT_SPECS = ("D", "B")     # cuanto sale por arriba (D) o por abajo (B)
    _OPERATING_SPECS = ("R",)     # como opera por dentro (reflujo R = L/D)

    def __init__(
        self,
        components,
        n_stages,
        feed_stage,
        F,
        z,
        P,
        specs,
        q=1.0,
        identifiers=None,
        identifier_type="name",
    ):
        # --- Componentes ----------------------------------------------------
        if len(components) < 2:
            raise ValueError("Hacen falta al menos 2 componentes.")
        self.components = tuple(components)
        self.n_components = len(self.components)

        # --- Geometria de la columna ----------------------------------------
        # Necesitamos al menos 2 etapas (condensador + rehervidor como minimo).
        if n_stages < 2:
            raise ValueError("n_stages debe ser >= 2.")
        # La alimentacion tiene que entrar en una etapa que exista (1..n_stages).
        if not 1 <= feed_stage <= n_stages:
            raise ValueError(
                f"feed_stage debe estar entre 1 y {n_stages} (es {feed_stage})."
            )
        self.n_stages = int(n_stages)
        self.feed_stage = int(feed_stage)

        # --- Alimentacion ---------------------------------------------------
        # z es la composicion de la alimentacion: una fraccion por componente,
        # entre 0 y 1, y todas tienen que sumar 1.
        if len(z) != self.n_components:
            raise ValueError(
                f"z debe tener {self.n_components} fracciones (una por componente)."
            )
        if any(zi < 0.0 or zi > 1.0 for zi in z):
            raise ValueError("cada fraccion de z debe estar entre 0 y 1.")
        if abs(sum(z) - 1.0) > 1e-6:
            raise ValueError("las fracciones de z deben sumar 1.")
        if F <= 0.0:
            raise ValueError("el caudal de alimentacion F debe ser positivo.")
        self.F = float(F)
        self.z = list(z)
        # Estado termico de la alimentacion: q = fraccion liquida.
        #   q = 1 -> liquido saturado (lo asumimos por defecto)
        #   q = 0 -> vapor saturado ;  0<q<1 -> mezcla L-V
        self.q = float(q)

        # --- Presion --------------------------------------------------------
        if P <= 0.0:
            raise ValueError("la presion P debe ser positiva.")
        self.P = float(P)

        # --- Especificaciones (los 2 grados de libertad) --------------------
        # Resolvemos las 2 specs en los caudales de producto y el reflujo.
        self.specs = dict(specs)
        self.D, self.B, self.R = self._resolve_specs(self.specs, self.F)

        # --- Motor termodinamico --------------------------------------------
        # Se crea AL FINAL (es lo caro): si algo de arriba esta mal, fallamos
        # antes sin gastar en construirlo.
        self.thermo = ThermoPackage(
            self.components,
            identifiers=identifiers,
            identifier_type=identifier_type,
        )

    def _resolve_specs(self, specs, F):
        """Convierte las 2 especificaciones en (D, B, R), validando que sean
        suficientes y consistentes con el balance global F = D + B."""
        # 1) Tienen que ser EXACTAMENTE 2 (ni faltan ni sobran grados de libertad).
        if len(specs) != 2:
            raise ValueError("Hay que dar EXACTAMENTE 2 especificaciones.")

        # 2) Todas las claves tienen que ser specs que conocemos.
        conocidas = set(self._SPLIT_SPECS) | set(self._OPERATING_SPECS)
        desconocidas = set(specs) - conocidas
        if desconocidas:
            raise ValueError(
                f"Especificaciones no reconocidas: {sorted(desconocidas)}. "
                f"Validas: {sorted(conocidas)}."
            )

        split = [k for k in specs if k in self._SPLIT_SPECS]
        operating = [k for k in specs if k in self._OPERATING_SPECS]

        # 3) Una (y solo una) spec de reparto: D y B estan ligados por F = D + B,
        #    asi que dar los dos fija el MISMO grado de libertad (no alcanza).
        if len(split) != 1:
            raise ValueError(
                "Hace falta UNA spec de reparto (D o B). D y B estan ligados por "
                "F = D + B: dar ambos fija el mismo grado de libertad."
            )
        # 4) Una spec de operacion (por ahora solo el reflujo R).
        if len(operating) != 1:
            raise ValueError("Hace falta UNA spec de operacion (por ahora R).")

        # 5) Reparto: con F y una de D/B, la otra sale del balance global.
        if "D" in specs:
            D = float(specs["D"])
            B = F - D
        else:
            B = float(specs["B"])
            D = F - B
        R = float(specs["R"])

        # 6) Sensatez: los dos productos tienen que existir y sumar F.
        if D <= 0.0 or B <= 0.0:
            raise ValueError(
                f"D y B deben ser positivos y sumar F={F} (dieron D={D}, B={B})."
            )
        if R < 0.0:
            raise ValueError("R (reflujo) no puede ser negativo.")

        return D, B, R

    # =========================================================================
    # PIEZAS DE LAS ECUACIONES MESH (Bloque 3). Son funciones SUELTAS: cada una
    # hace un paso y se puede probar sola. El loop que las encadena es el Bloque 4.
    # =========================================================================

    def mass_balance_system(self, K, L, V, z_i):
        """Arma el sistema tridiagonal del balance de masa de UN componente.

        En cada etapa entra liquido de arriba y vapor de abajo, y sale liquido y
        vapor. Como el vapor esta en equilibrio, sustituimos y = K*x: asi todo
        queda en funcion de las x y el sistema es tridiagonal (cada etapa toca a
        sus dos vecinas). Devuelve (a, b, c, d) listo para thomas.

        K, L, V: listas de largo n_stages (valor por etapa de ese componente).
        z_i    : fraccion del componente en la alimentacion.
        """
        N = self.n_stages
        a = [0.0] * N  # sub-diagonal: liquido L que BAJA de la etapa de arriba
        b = [0.0] * N  # diagonal: lo que SALE de la etapa
        c = [0.0] * N  # super-diagonal: vapor que SUBE de abajo (y = K*x)
        d = [0.0] * N  # termino independiente: solo la alimentacion aporta
        fs = self.feed_stage - 1  # pasamos a indice 0-based

        for j in range(N):
            if j < N - 1:
                # vapor que sube de la etapa j+1: V_{j+1} * K_{j+1}
                c[j] = V[j + 1] * K[j + 1]
            if j >= 1:
                # liquido que baja de la etapa j-1
                a[j] = L[j - 1]

            if j == 0:
                # Condensador: de la etapa 1 salen reflujo + destilado (los dos
                # liquidos, composicion x), no sale vapor. Out = (L_1 + D) * x.
                b[j] = -(L[0] + self.D)
            elif j == N - 1:
                # Rehervidor: salen el fondo B (liquido) y el vapor V*K.
                b[j] = -(self.B + V[j] * K[j])
            else:
                # Etapa interna: sale liquido L y vapor V*K.
                b[j] = -(L[j] + V[j] * K[j])

            if j == fs:
                # La alimentacion aporta F*z; al pasar al otro lado queda -F*z.
                d[j] = -self.F * z_i

        return a, b, c, d

    def solve_component(self, K, L, V, z_i):
        """Resuelve el balance de masa de un componente: arma el sistema y lo
        pasa por thomas. Devuelve las x del componente en cada etapa."""
        a, b, c, d = self.mass_balance_system(K, L, V, z_i)
        return thomas(a, b, c, d)

    def update_temperatures(self, X):
        """Perfil de temperatura nuevo: para cada etapa le pedimos a self.thermo
        el punto de burbuja de su liquido. Devuelve una T (Kelvin) por etapa.

        X: lista (una por etapa) con la composicion del liquido (todos los
           componentes), por ejemplo X[j] = [x_etanol, x_agua] en la etapa j.
        """
        return [self.thermo.bubble_point(x, self.P).T for x in X]

    def normalize(self, X):
        """Asegura que la composicion de cada etapa sume 1 (la divide por su
        suma). Hace falta porque, al resolver cada componente por separado, las
        x de una etapa no suman 1 exactamente."""
        return [[xi / sum(x) for xi in x] for x in X]

    def update_flows(self, T, X):
        """Recalcula los caudales L y V de cada etapa con el balance de ENERGIA.

        Idea: a cada etapa le pedimos la entalpia molar del liquido (h) y del
        vapor (H). Combinando el balance de energia con el de masa, el vapor de
        cada etapa sale del vapor de la de arriba (marchamos desde el tope). El
        liquido sale despues del balance de masa acumulado L_j = V_{j+1}+S_j-D.

        T: lista de temperaturas (K) por etapa.   X: composiciones por etapa.
        """
        N = self.n_stages

        # Entalpias molares de cada etapa (liquido h y vapor H).
        h, H = [], []
        for j in range(N):
            e = self.thermo.enthalpies(T[j], self.P, X[j])
            h.append(e.liquid)
            H.append(e.vapor)

        # Entalpia de la alimentacion (la asumimos liquido saturado, q = 1):
        # es la entalpia del liquido en el punto de burbuja de la composicion z.
        Tf = self.thermo.bubble_point(self.z, self.P).T
        hF = self.thermo.enthalpies(Tf, self.P, self.z).liquid

        # Alimentacion por etapa y alimentacion ACUMULADA hasta cada etapa.
        Ffeed = [self.F if j == self.feed_stage - 1 else 0.0 for j in range(N)]
        S, acc = [], 0.0
        for j in range(N):
            acc += Ffeed[j]
            S.append(acc)

        # Vapor: arrancamos del tope. El vapor que sube de la 1er etapa es
        # reflujo + destilado = (R + 1) * D. Despues, el balance de energia de
        # cada etapa nos da el vapor de la siguiente.
        V = [0.0] * N
        V[1] = (self.R + 1.0) * self.D
        for j in range(1, N - 1):
            num = (
                -V[j] * (h[j - 1] - H[j])
                - (S[j - 1] - self.D) * h[j - 1]
                - Ffeed[j] * hF
                + (S[j] - self.D) * h[j]
            )
            V[j + 1] = num / (H[j + 1] - h[j])

        # Liquido por balance de masa acumulado: L_j = V_{j+1} + S_j - D.
        # (en el tope da el reflujo R*D; en el fondo da F - D = B).
        L = []
        for j in range(N):
            V_below = V[j + 1] if j + 1 < N else 0.0
            L.append(V_below + S[j] - self.D)

        return L, V

    # =========================================================================
    # BLOQUE 4: el solver Wang-Henke. Encadena las piezas MESH en un loop.
    # =========================================================================
    def solve(self, tol=0.01, max_iter=50, record_history=False):
        """Resuelve la columna con el metodo de Wang-Henke (bubble-point).

        Es un loop de punto fijo: con un perfil de T y caudales supuestos,
        resolvemos las composiciones; con esas composiciones recalculamos T y
        caudales; y repetimos hasta que la T deja de cambiar. Version simple,
        sin damping ni aceleracion (eso es el Bloque 5).

        Si record_history=True, guarda una foto (T, X, L, V) de cada iteracion en
        result.history. Sirve para ANIMAR la convergencia en la interfaz. Por
        defecto esta apagado para no cambiar el comportamiento de siempre.
        """
        history = []

        def snapshot():
            # Copias para que cada foto sea independiente (no se pisen entre si).
            return IterationState(
                T=list(T),
                X=[list(x) for x in X],
                L=list(L),
                V=list(V),
            )
        N = self.n_stages
        nc = self.n_components

        # --- 1) INICIALIZACION -----------------------------------------------
        # Temperaturas de borde: el punto de ebullicion de cada componente puro.
        pure_T = []
        for i in range(nc):
            x_pure = [0.0] * nc
            x_pure[i] = 1.0
            pure_T.append(self.thermo.bubble_point(x_pure, self.P).T)
        T_top = min(pure_T)   # arriba va el mas volatil -> mas frio
        T_bot = max(pure_T)   # abajo el mas pesado -> mas caliente
        # Perfil lineal de T entre el tope y el fondo.
        T = [T_top + (T_bot - T_top) * j / (N - 1) for j in range(N)]

        # Caudales constantes por seccion (flujo molar constante de arranque):
        #   arriba de la alimentacion  L = reflujo = R*D
        #   en la alimentacion y abajo L = R*D + F   (feed liquido, q = 1)
        #   vapor                      V = (R + 1)*D  en todas
        L = [self.R * self.D + (self.F if j >= self.feed_stage - 1 else 0.0)
             for j in range(N)]
        V = [(self.R + 1.0) * self.D for _ in range(N)]

        # Composiciones: arrancamos con la alimentacion z en todas las etapas.
        X = [list(self.z) for _ in range(N)]

        # Foto 0: el estado inicial (la conjetura), antes de iterar.
        if record_history:
            history.append(snapshot())

        # --- 2) EL LOOP -------------------------------------------------------
        converged = False
        iterations = 0
        for it in range(1, max_iter + 1):
            iterations = it
            T_old = list(T)

            # a) K de cada etapa (uno por componente) con la T actual.
            K = [self.thermo.K_values(T[j], self.P, X[j]) for j in range(N)]

            # b) resolver las x de cada componente por separado y juntarlas.
            X = [[0.0] * nc for _ in range(N)]
            for i in range(nc):
                K_i = [K[j][i] for j in range(N)]          # K del componente i
                x_i = self.solve_component(K_i, L, V, self.z[i])
                for j in range(N):
                    X[j][i] = x_i[j]

            # c) normalizar para que cada etapa sume 1.
            X = self.normalize(X)

            # d) nuevas temperaturas (punto de burbuja de cada etapa).
            T = self.update_temperatures(X)

            # e) nuevos caudales con el balance de energia.
            L, V = self.update_flows(T, X)

            # Foto de esta iteracion (para la animacion de convergencia).
            if record_history:
                history.append(snapshot())

            # 3) convergencia: maximo cambio de T respecto de la iteracion previa.
            max_dT = max(abs(T[j] - T_old[j]) for j in range(N))
            if max_dT < tol:
                converged = True
                break

        # --- 5) RESULTADO ----------------------------------------------------
        # Composicion del vapor en equilibrio con cada etapa: y = K*x (normalizada).
        K = [self.thermo.K_values(T[j], self.P, X[j]) for j in range(N)]
        Y = []
        for j in range(N):
            y = [K[j][i] * X[j][i] for i in range(nc)]
            s = sum(y)
            Y.append([yi / s for yi in y])

        return ColumnResult(
            converged=converged,
            iterations=iterations,
            T=T,
            X=X,
            Y=Y,
            L=L,
            V=V,
            distillate=list(X[0]),     # destilado = liquido de la etapa 1
            bottoms=list(X[-1]),       # fondo = liquido de la ultima etapa
            history=history,
        )

    def __repr__(self):
        return (
            f"Column(components={self.components}, n_stages={self.n_stages}, "
            f"feed_stage={self.feed_stage}, F={self.F}, D={self.D}, B={self.B}, "
            f"R={self.R}, P={self.P})"
        )

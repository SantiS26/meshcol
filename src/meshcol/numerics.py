"""
meshcol.numerics -- utilidades numericas puras (sin termodinamica).

Por ahora trae el algoritmo de Thomas para sistemas tridiagonales, que es el
que aparece en el balance de masa de la columna.
"""


def thomas(a, b, c, d):
    """Resuelve un sistema tridiagonal  A x = d  (algoritmo de Thomas).

    Un sistema tridiagonal es uno donde cada ecuacion solo toca a la incognita
    de su etapa y a las dos vecinas. Se guarda en tres "diagonales":

        a = sub-diagonal    (coeficiente de x[i-1]; a[0] no se usa)
        b = diagonal        (coeficiente de x[i])
        c = super-diagonal   (coeficiente de x[i+1]; c[-1] no se usa)
        d = terminos independientes (lado derecho)

    Thomas es una eliminacion de Gauss aprovechando que casi todo es cero: en vez
    de O(n^3) cuesta O(n), y nunca arma la matriz completa. Es generico en N.
    """
    n = len(b)
    c2 = list(c)  # copias para no pisar las listas que nos pasaron
    d2 = list(d)

    # --- Fase 1: eliminacion hacia ADELANTE --------------------------------
    # Recorremos de arriba hacia abajo dejando cada fila como  x[i] + c2*x[i+1].
    c2[0] = c[0] / b[0]
    d2[0] = d[0] / b[0]
    for i in range(1, n):
        # 'm' es el pivote de la fila i una vez restada la fila de arriba.
        m = b[i] - a[i] * c2[i - 1]
        c2[i] = c[i] / m if i < n - 1 else 0.0
        d2[i] = (d[i] - a[i] * d2[i - 1]) / m

    # --- Fase 2: sustitucion hacia ATRAS -----------------------------------
    # La ultima etapa ya queda despejada; subimos reemplazando la vecina de abajo.
    x = [0.0] * n
    x[n - 1] = d2[n - 1]
    for i in range(n - 2, -1, -1):
        x[i] = d2[i] - c2[i] * x[i + 1]
    return x

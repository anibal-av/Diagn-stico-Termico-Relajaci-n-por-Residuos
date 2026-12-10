import numpy as np


def validar_sistema(A: np.ndarray, b: np.ndarray) -> tuple[bool, bool, str]:
    """
    Valida la matriz de coeficientes A y el vector independiente b.

    Retorna:
        (es_valido, es_diagonal_dominante, mensaje)
    """
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        return False, False, "La matriz A debe ser cuadrada (n x n)."

    n = A.shape[0]
    if b.ndim != 1 or b.shape[0] != n:
        return False, False, f"El vector b debe tener exactamente {n} elementos."

    if np.any(np.isnan(A)) or np.any(np.isnan(b)):
        return False, False, "Existen celdas vacías o valores no numéricos."

    diagonal = np.abs(np.diag(A))
    if np.any(diagonal < 1e-12):
        return False, False, "La diagonal principal no puede contener ceros."

    filas_dominantes = 0
    estricta_en_al_menos_una = False

    for i in range(n):
        diag_val = abs(A[i, i])
        suma_fila = np.sum(np.abs(A[i, :])) - diag_val
        if diag_val >= suma_fila:
            filas_dominantes += 1
            if diag_val > suma_fila:
                estricta_en_al_menos_una = True

    es_dominante = (filas_dominantes == n) and estricta_en_al_menos_una

    if es_dominante:
        mensaje = "Matriz estrictamente diagonalmente dominante: convergencia garantizada."
    else:
        mensaje = (
            "Advertencia: A no es estrictamente diagonalmente dominante; "
            "el método podría oscilar o divergir."
        )

    return True, es_dominante, mensaje
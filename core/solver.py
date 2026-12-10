import numpy as np


def resolver_relajacion_residuos(
    A: np.ndarray,
    b: np.ndarray,
    tol: float = 1e-5,
    max_iter: int = 200,
    prefijo_var: str = "T",
) -> dict:
    """
    Resuelve el sistema lineal Ax = b mediante Relajación por Residuos.
    """
    A = np.array(A, dtype=np.float64)
    b = np.array(b, dtype=np.float64)
    n = len(b)

    x = np.zeros(n, dtype=np.float64)
    r = b - A @ x
    max_res = float(np.max(np.abs(r)))

    historial = [
        {
            "iteracion": 0,
            "nodo_idx": None,
            "nodo_nombre": "Inicio",
            "residuo_anulado": 0.0,
            "delta_x": 0.0,
            "x": x.copy(),
            "r": r.copy(),
            "max_res": max_res,
        }
    ]

    iteracion = 0
    while max_res > tol and iteracion < max_iter:
        iteracion += 1

        # 1. Seleccionar el índice con mayor residuo absoluto |r_i|
        idx = int(np.argmax(np.abs(r)))
        r_objetivo = float(r[idx])

        # 2. Calcular incremento para llevar r_i a cero y actualizar x_i
        delta = r_objetivo / float(A[idx, idx])
        x[idx] += delta

        # 3. Recalcular el vector completo de residuos
        r = b - A @ x
        max_res = float(np.max(np.abs(r)))

        historial.append(
            {
                "iteracion": iteracion,
                "nodo_idx": idx,
                "nodo_nombre": f"{prefijo_var}{idx + 1}",
                "residuo_anulado": r_objetivo,
                "delta_x": delta,
                "x": x.copy(),
                "r": r.copy(),
                "max_res": max_res,
            }
        )

    return {
        "convergio": max_res <= tol,
        "iteraciones": iteracion,
        "solucion": x,
        "residuo_final": max_res,
        "historial": historial,
    }
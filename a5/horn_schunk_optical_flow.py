import numpy as np
from scipy.ndimage import correlate


def _local_average(field: np.ndarray) -> np.ndarray:
    """Compute 4-neighbor spatial average for Horn-Schunck smoothness."""
    kernel = np.array(
        [
            [0.0, 0.25, 0.0],
            [0.25, 0.0, 0.25],
            [0.0, 0.25, 0.0],
        ],
        dtype=np.float64,
    )
    return correlate(field, kernel, mode="nearest")


def horn_schunck_flow(
    Ix: np.ndarray,
    Iy: np.ndarray,
    It: np.ndarray,
    lam: float = 150.0,
    n_iters: int = 800,
    tol: float = 1e-8,
):
    """
    Horn-Schunck global optical flow solver.

    Parameters
    ----------
    Ix, Iy, It : np.ndarray
        Spatial and temporal image gradients of shape (H, W).
    lam : float
        Smoothness weight lambda.
    n_iters : int
        Maximum number of iterations.
    tol : float
        Stop early when max per-iteration change across u and v drops below tol.

    Returns
    -------
    u, v : np.ndarray
        Horizontal and vertical optical flow components of shape (H, W).
    """
    u = np.zeros_like(It, dtype=np.float64)
    v = np.zeros_like(It, dtype=np.float64)

    denom = float(lam) + Ix * Ix + Iy * Iy

    for _ in range(n_iters):
        u_avg = _local_average(u)
        v_avg = _local_average(v)

        grad_term = (Ix * u_avg + Iy * v_avg + It) / denom
        u_next = u_avg - Ix * grad_term
        v_next = v_avg - Iy * grad_term

        diff = max(
            float(np.max(np.abs(u_next - u))),
            float(np.max(np.abs(v_next - v))),
        )
        u, v = u_next, v_next

        if diff < tol:
            break

    return u, v
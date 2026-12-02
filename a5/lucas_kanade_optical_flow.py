import numpy as np
from scipy.ndimage import uniform_filter


def optical_flow(
    I1: np.ndarray,
    I2: np.ndarray,
    windowSize,
    Ix: np.ndarray,
    Iy: np.ndarray,
    It: np.ndarray,
    threshold: float = 0.01,
):
    """
    Single-scale Lucas-Kanade optical flow.

    Parameters
    ----------
    I1, I2 : np.ndarray
        Grayscale images in [0, 1] of shape (H, W).
    windowSize : array-like of length 2
        [win_w, win_h] window dimensions.
    Ix, Iy, It : np.ndarray
        Spatial and temporal image gradients of shape (H, W).
    threshold : float
        Minimum eigenvalue threshold; flow is only computed where min_eig >= threshold.

    Returns
    -------
    u, v : np.ndarray
        Horizontal and vertical optical flow components of shape (H, W).
    """
    if I1.shape != I2.shape:
        raise ValueError(f"I1 shape {I1.shape} does not match I2 shape {I2.shape}")

    win_w, win_h = int(windowSize[0]), int(windowSize[1])
    if win_w <= 0 or win_h <= 0:
        raise ValueError(f"Invalid windowSize: {windowSize}")

    # Sum over rectangular window using box filter (sum = mean * area)
    area = float(win_w * win_h)
    box_size = (win_h, win_w)

    s_xx = uniform_filter(Ix * Ix, size=box_size, mode="constant", cval=0.0) * area
    s_yy = uniform_filter(Iy * Iy, size=box_size, mode="constant", cval=0.0) * area
    s_xy = uniform_filter(Ix * Iy, size=box_size, mode="constant", cval=0.0) * area
    s_xt = -uniform_filter(Ix * It, size=box_size, mode="constant", cval=0.0) * area
    s_yt = -uniform_filter(Iy * It, size=box_size, mode="constant", cval=0.0) * area

    # Closed-form eigenvalues of symmetric 2x2 matrix [[s_xx, s_xy], [s_xy, s_yy]]
    trace = s_xx + s_yy
    diff = s_xx - s_yy
    disc = np.sqrt(np.maximum(diff * diff + 4.0 * s_xy * s_xy, 0.0))
    lambda_min = 0.5 * (trace - disc)

    # Determinant for 2x2 solve
    det = s_xx * s_yy - s_xy * s_xy
    valid = (lambda_min >= threshold) & (np.abs(det) > 1e-12)

    u = np.zeros_like(I1, dtype=np.float64)
    v = np.zeros_like(I1, dtype=np.float64)

    u[valid] = (s_yy[valid] * s_xt[valid] - s_xy[valid] * s_yt[valid]) / det[valid]
    v[valid] = (-s_xy[valid] * s_xt[valid] + s_xx[valid] * s_yt[valid]) / det[valid]

    return u, v
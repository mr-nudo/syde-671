import numpy as np
from skimage.color import rgb2gray
from skimage.filters import gaussian, sobel_h, sobel_v
from skimage.io import imread


def load_and_preprocess(path: str, sigma: float = 1.0) -> np.ndarray:
    """Load an image, convert to grayscale in [0, 1], and optionally smooth."""
    img = imread(path)

    # Convert RGB/RGBA to grayscale if needed
    if img.ndim == 3:
        if img.shape[2] == 4:
            img = img[:, :, :3]
        img = rgb2gray(img)

    img = img.astype(np.float64)

    # Normalize to [0, 1] if values exceed 1.0 (e.g., 8-bit [0, 255] or 16-bit)
    max_val = img.max()
    if max_val > 1.0:
        if max_val <= 255.0:
            img = img / 255.0
        else:
            img = img / max_val

    img = np.clip(img, 0.0, 1.0)

    if sigma > 0:
        img = gaussian(img, sigma=sigma, mode="nearest")

    return img


def compute_derivatives(I1: np.ndarray, I2: np.ndarray):
    """Compute spatial gradients (Ix, Iy) and temporal gradient (It)."""
    if I1.shape != I2.shape:
        raise ValueError(f"Shape mismatch between I1 {I1.shape} and I2 {I2.shape}")

    # Average spatial gradients across both frames for symmetric flow estimation
    Ix1 = sobel_v(I1)
    Iy1 = sobel_h(I1)
    Ix2 = sobel_v(I2)
    Iy2 = sobel_h(I2)

    Ix = 0.5 * (Ix1 + Ix2)
    Iy = 0.5 * (Iy1 + Iy2)
    It = I2 - I1

    return Ix, Iy, It
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from horn_schunk_optical_flow import horn_schunck_flow
from pre_processor import compute_derivatives, load_and_preprocess


def save_quiver(img, u, v, title, out_path, step=4, min_mag=1e-6):
    h, w = img.shape
    y, x = np.mgrid[0:h:step, 0:w:step]
    u_sub = u[::step, ::step]
    v_sub = v[::step, ::step]
    mag = np.hypot(u_sub, v_sub)
    keep = mag > min_mag

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
    if np.any(keep):
        ax.quiver(
            x[keep],
            y[keep],
            u_sub[keep],
            v_sub[keep],
            color="cyan",
            angles="xy",
            width=0.0035,
        )
    ax.set_title(title)
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    out_dir = Path("outputs/part_b")
    out_dir.mkdir(parents=True, exist_ok=True)

    datasets = [
        ("synth", "data/synth/synth_000.pgm", "data/synth/synth_001.pgm", 4),
        ("sphere", "data/sphere/sphere.0.ppm", "data/sphere/sphere.1.ppm", 6),
        ("corridor", "data/corridor/bt.000.pgm", "data/corridor/bt.001.pgm", 8),
    ]

    lambdas = [25.0, 150.0, 500.0]

    for name, p1, p2, step in datasets:
        i1 = load_and_preprocess(p1)
        i2 = load_and_preprocess(p2)
        ix, iy, it = compute_derivatives(i1, i2)

        for lam in lambdas:
            u, v = horn_schunck_flow(ix, iy, it, lam=lam, n_iters=800, tol=1e-8)
            mag = np.hypot(u, v)
            print(
                f"{name:8s} | lam={lam:5.1f} | mean_mag={mag.mean():.6f} | max_mag={mag.max():.6f}"
            )

            fname = f"{name}_lam{int(lam)}.png"
            save_quiver(
                i1,
                u,
                v,
                title=f"Horn-Schunck: {name.upper()} (lambda={int(lam)})",
                out_path=out_dir / fname,
                step=step,
            )


if __name__ == "__main__":
    main()
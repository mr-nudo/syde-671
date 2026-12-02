from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from lucas_kanade_optical_flow import optical_flow
from pre_processor import compute_derivatives, load_and_preprocess


def save_quiver(img, u, v, title, out_path, step=4):
    h, w = img.shape
    y, x = np.mgrid[0:h:step, 0:w:step]
    u_sub = u[::step, ::step]
    v_sub = v[::step, ::step]

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.imshow(img, cmap="gray", vmin=0.0, vmax=1.0)
    ax.quiver(x, y, u_sub, v_sub, color="red", angles="xy", scale_units="xy", scale=0.25, width=0.003)
    ax.set_title(title)
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close(fig)


def main():
    out_dir = Path("outputs/part_a")
    out_dir.mkdir(parents=True, exist_ok=True)

    configs = [
        ("synth", "data/synth/synth_000.pgm", "data/synth/synth_001.pgm", (9, 9), 4),
        ("synth", "data/synth/synth_000.pgm", "data/synth/synth_001.pgm", (15, 15), 4),
        ("sphere", "data/sphere/sphere.0.ppm", "data/sphere/sphere.1.ppm", (15, 15), 6),
        ("sphere", "data/sphere/sphere.0.ppm", "data/sphere/sphere.1.ppm", (21, 21), 6),
        ("corridor", "data/corridor/bt.000.pgm", "data/corridor/bt.001.pgm", (15, 15), 8),
        ("corridor", "data/corridor/bt.000.pgm", "data/corridor/bt.001.pgm", (21, 21), 8),
    ]

    threshold = 0.01

    for name, p1, p2, win, step in configs:
        i1 = load_and_preprocess(p1)
        i2 = load_and_preprocess(p2)
        ix, iy, it = compute_derivatives(i1, i2)

        u, v = optical_flow(i1, i2, win, ix, iy, it, threshold=threshold)
        mag = np.hypot(u, v)
        nonzero_ratio = np.mean(mag > 0)

        print(
            f"{name:8s} | win={win[0]}x{win[1]} | thresh={threshold} | "
            f"active={nonzero_ratio*100:5.1f}% | max_mag={mag.max():.3f}"
        )

        fname = f"{name}_{win[0]}x{win[1]}.png"
        save_quiver(
            i1,
            u,
            v,
            title=f"LK Flow: {name.upper()} ({win[0]}x{win[1]}, thresh={threshold})",
            out_path=out_dir / fname,
            step=step,
        )


if __name__ == "__main__":
    main()
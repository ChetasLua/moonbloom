"""Independent geometry and sample check of the Moonbloom generated archive and PNG.

Examples:
    python3 verify_native.py artwork.npz Moonbloom-8K.png
    python3 verify_native.py Moonbloom-8K.zip Moonbloom-8K.png
Requires NumPy and Pillow, but not the fitter or Numba.
"""

import sys
import zipfile
from contextlib import ExitStack
from pathlib import Path

import numpy as np
from PIL import Image

W, H, N = 7680, 4320, 10_000_000
MX, MY, MR = 4759.354545454546, 974.5988310308184, 492.0
FIELDS = ["x", "y", "sigma_x", "sigma_y", "shear", "peak", "red", "green", "blue"]


def load(path):
    with ExitStack() as ctx:
        source = path
        if path.suffix.lower() == ".zip":
            z = ctx.enter_context(zipfile.ZipFile(path))
            source = ctx.enter_context(z.open("artwork.npz"))
        data = ctx.enter_context(np.load(source, allow_pickle=False))
        assert set(data.files) == {"canvas", "version", *FIELDS}
        assert data["version"].item() == 1 and tuple(data["canvas"]) == (W, H)
        table = [data[f] for f in FIELDS]
    assert all(a.dtype.kind == "f" and a.shape == (N,) and np.isfinite(a).all() for a in table)
    assert all((table[i] > 0).all() for i in [2, 3, 5])
    return table


def count(table):
    active = 0
    moon = 0
    for start in range(0, N, 250000):
        x, y, sx, sy, shear, peak, *_ = [a[start : start + 250000].astype(np.float64) for a in table]
        # Show that even one particular pixel center receives a strictly
        # positive contribution from each individual ellipse.
        dy = np.clip(np.rint(y), 0, H - 1) - y
        dx = np.clip(np.rint(x), 0, W - 1) - x
        q = ((dx - shear * dy) / sx) ** 2 + (dy / sy) ** 2
        active += int(np.count_nonzero((q < 16) & (peak > 0)))
        moon += int(np.count_nonzero((x - MX) ** 2 + (y - MY) ** 2 <= MR**2))
    assert active == N
    return active, moon


def checkpoint(table, im):
    # Pixel-level audit with a separate float64 implementation of the formula.
    # Include the four corners, limb, lunar interior, trees and random pixels.
    samples = [
        (0, 0),
        (0, H - 1),
        (W - 1, 0),
        (W - 1, H - 1),
        (4759, 975),
        (4614, 903),
        (4713, 1312),
        (4267, 975),
        (5251, 975),
        (4759, 483),
        (4759, 1467),
        (5710, 2430),
        (2410, 1722),
        (5981, 3530),
    ]
    rng = np.random.default_rng(1609)
    samples.extend(zip(rng.integers(W, size=38), rng.integers(H, size=38)))
    samples.extend(zip(rng.integers(1200, 3850, size=24), rng.integers(680, 2120, size=24)))
    samples.extend(zip(rng.integers(4510, 4980, size=18), rng.integers(595, 1330, size=18)))
    limit = 4 * float(table[3].max()) + 1.0
    errors = []
    for px, py in samples:
        idx = np.flatnonzero(np.abs(table[1] - py) < limit)
        x, y, sx, sy, k, peak, r, g, b = [a[idx].astype(np.float64) for a in table]
        q = ((px - x - k * (py - y)) / sx) ** 2 + ((py - y) / sy) ** 2
        weights = peak * np.maximum(0, np.exp(-0.5 * q) - np.exp(-8.0))
        ok = weights > 0
        assert np.any(ok)
        rgb = weights[ok] @ np.stack((r[ok], g[ok], b[ok]), axis=1) / weights[ok].sum()
        errors.append(np.abs(255 * rgb.clip(0.0, 1.0) - im.getpixel((int(px), int(py)))).max())
    assert max(errors) < 0.55, max(errors)
    return len(samples), max(errors)


def verify(scene, png):
    if not __debug__:
        raise RuntimeError("Run without -O: verification requires assertions.")
    tab = load(scene)
    active, moon = count(tab)
    print(f"Canvas: {W} × {H} • 16:9. Ellipses with positive sampled footprint: {active:,}.")
    print(f"Centers inside the moon: {moon:,}.")
    with Image.open(png) as im:
        assert im.mode == "RGB" and im.size == (W, H) and im.format == "PNG"
        im.load()
        pixels, worst = checkpoint(tab, im)
        print(
            f"{pixels} independent pixel checks passed (maximum difference {worst:.5f} on a 0–255 scale, including rounding)."
        )
    return tab


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    verify(Path(sys.argv[1]), Path(sys.argv[2]))

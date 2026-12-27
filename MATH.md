# What draws a pixel?

The demo scene is a NumPy NPZ file named `artwork.npz` inside the release ZIP.
It contains two metadata fields (`version = 1` and `canvas = [7680, 4320]`) and nine
one-dimensional arrays. Each row is a single colored ellipse. The 10,000,000 rows
use float32 values in the released scene.

| Field | Meaning |
| --- | --- |
| `x`, `y` | Center in pixel coordinates; integer coordinates lie at pixel centers |
| `sigma_x`, `sigma_y` | Positive horizontal and vertical scales before shear |
| `shear` | Horizontal displacement of the ellipse axis per unit vertical displacement |
| `peak` | Positive amplitude of the Gaussian |
| `red`, `green`, `blue` | Fitted color coefficients in sRGB coordinates |

## Evaluation

For each pixel center `(px, py)`, evaluate the nearby ellipses:

```text
dy = py - y
v = dy / sigma_y
u = (px - x - shear * dy) / sigma_x
q = u*u + v*v
weight = peak * max(0, exp(-q/2) - exp(-8))
result = clip(sum(weight * color) / sum(weight), 0, 1)
```

The support ends at `q = 16`, an ellipse four standard deviations from its center.
Subtracting the value at the boundary makes the weight continuous there.
The weights are normalized per pixel, not alpha-composited in a chosen order.
The color coefficients can fall outside [0, 1] to fit sharp transitions.
Clip only after summing, then round to 8 or 16 bits per channel.

The renderer bins shapes into horizontal strips for parallel evaluation.
A pixel with zero total weight fails the render; there is no fallback
background or source texture. Reduced sizes are filtered from the native
render. Upscaling samples the same field more densely.

## Fitting

The optimizer follows local edge directions, using smaller, more numerous
ellipses in textured areas. It optimizes the centers, scales, shear,
amplitudes and colors with analytic gradients. For example, if `R` is the
current normalized color and `W` is the sum of weights, the derivative of
`R` with respect to `log(w_i)` is `(w_i / W) * (color_i - R)`.

The 8K example began with 8,400,000 ellipses. After five iterations the
optimizer placed another 1,600,000 at pixels with high weighted residuals.
The 128-pass fit gave extra weight to the moon and the cherry blossoms.
1,099,937 centers lie inside a disc of radius 492 px around
(4759.354545, 974.598831). This is a center count, not a segmentation
of every pixel touched by the moon.

## Independent verification

```sh
python3 verify_native.py Moonbloom-8K.zip rebuilt.png
```

This script uses NumPy and Pillow and does not import the renderer.
It checks the schema and count, proves that each demo ellipse contributes
positive weight at a pixel, and independently evaluates 94 locations using
the formula above in float64. It compares against the **native 8-bit PNG**,
not the downsampled JPEG. This is a spot check, not a proof of every pixel.
The checksums in the release cover the full published files. A different
CPU, numerical library or PNG encoder can produce different bytes.

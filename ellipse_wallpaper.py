#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10,<3.15"
# dependencies = ["numpy>=1.24", "Pillow>=10", "numba>=0.60", "opencv-python-headless>=4.8"]
# ///
"""Fit a photograph or illustration as a field of soft ellipses. Render it at any size.

  python3 ellipse_wallpaper.py photo.jpg --pack
  python3 ellipse_wallpaper.py photo.jpg --size 2160x3840 --ellipses 3000000
  python3 ellipse_wallpaper.py photo.ellipses.npz --long-edge 7680 -o poster.png
  python3 photo.ellipses.zip --size 2160x3840 -o phone.png

Fitting is offline by default. Use --detail best to opt into optional model-based enhancement.
The .npz is the artwork. It stores coordinates, two radii, shear, weight and
RGB per ellipse, not a bitmap. No source image or neural network is needed to
render it. See README.md for the math and options.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
from numba import get_num_threads, njit, prange, set_num_threads
from PIL import (
    Image,
    ImageCms,
    ImageColor,
    ImageOps,
    PngImagePlugin,
    UnidentifiedImageError,
)

# Fixed, public weights from the upstream Real-ESRGAN release assets.
MODELS = {
    "clean": (
        "v0.2.5.0",
        "realesr-general-x4v3.pth",
        "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292",
    ),
    "detail": (
        "v0.1.0",
        "RealESRGAN_x4plus.pth",
        "4fa0d38905f75ac06eb49a7951b426670021be3018265fd191d2125df9d682f1",
    ),
}
DEFAULT_N = 3_000_000
DEFAULT_EDGE = 3840
JIT_CACHE = Path(__file__).is_file()  # A .zip can be run without extraction.


def log(line):
    print(line, flush=True)


def read_image(path, background):
    """Orient, color-manage and flatten the first frame. Never overwrite the input."""
    try:
        src = Image.open(path)
    except UnidentifiedImageError:
        # HEIC on macOS without a third-party pillow plugin.
        if sys.platform != "darwin" or path.suffix.lower() not in {".heic", ".heif"}:
            raise
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "converted.png"
            subprocess.run(
                ["/usr/bin/sips", "-s", "format", "png", str(path.resolve()), "--out", str(p)],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            src = Image.open(p)
            src.load()
    with src:
        im = ImageOps.exif_transpose(src)
        alpha = (
            im.convert("RGBA").getchannel("A")
            if ("A" in im.getbands() or "transparency" in im.info)
            else None
        )
        if im.mode.startswith("I;16"):
            im = Image.fromarray(np.uint8(np.asarray(im) / 257.0 + 0.5))
        if im.info.get("icc_profile"):
            try:
                profile = ImageCms.ImageCmsProfile(io.BytesIO(im.info["icc_profile"]))
                color = im if im.mode in ("RGB", "CMYK", "LAB", "L") else im.convert("RGB")
                im = ImageCms.profileToProfile(
                    color, profile, ImageCms.createProfile("sRGB"), outputMode="RGB"
                )
            except (ImageCms.PyCMSError, OSError, ValueError):
                log("  Unusable color profile; assuming sRGB.")
        im = im.convert("RGB")
        if alpha is not None:
            im = Image.composite(im, Image.new("RGB", im.size, background), alpha)
        return im


def model_path(kind):
    """Only public model bytes are fetched. No image, path or prompt is sent."""
    directory = Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache")) / "ellipse-wallpaper"
    release, filename, digest = MODELS[kind]
    url = f"https://github.com/xinntao/Real-ESRGAN/releases/download/{release}/{filename}"
    path = directory / filename
    if not path.exists():
        log(f"  Fetching the public {filename} weights once.")
        directory.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=directory, delete=False) as tmp:
            name = Path(tmp.name)
            try:
                with urllib.request.urlopen(url, timeout=60) as response:
                    shutil.copyfileobj(response, tmp)
                tmp.close()
                if hashlib.sha256(name.read_bytes()).hexdigest() != digest:
                    raise ValueError("Model checksum mismatch; not loading it.")
                os.replace(name, path)
            finally:
                name.unlink(missing_ok=True)
    if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError(f"Invalid model checksum. Remove {path} to download a fresh copy.")
    return path


def super_resolve(im, threads, kind):
    """Inference on overlapping CPU tiles with the public Real-ESRGAN parameters.

    The network is used only to prepare a target for fitting. The representation
    and ellipse renderer are independent of the target generator.
    """
    import torch
    from torch.nn import functional as F

    torch.set_num_threads(min(threads, 8))
    state = torch.load(model_path(kind), map_location="cpu", weights_only=True)
    state = state["params_ema" if kind == "detail" else "params"]
    state = {
        k: (v.contiguous(memory_format=torch.channels_last) if v.ndim == 4 else v)
        for k, v in state.items()
    }

    def conv(a, name):
        return F.conv2d(a, state[name + ".weight"], state[name + ".bias"], padding=1)

    def activated(a, name):
        return F.leaky_relu_(conv(a, name), negative_slope=0.2)

    def forward(patch):
        if kind == "clean":
            z = patch
            for i in range(0, 66, 2):
                z = F.prelu(conv(z, f"body.{i}"), state[f"body.{i + 1}.weight"])
            residual = F.pixel_shuffle(conv(z, "body.66"), 4)
            return residual + F.interpolate(patch, scale_factor=4, mode="nearest")
        stem = z = conv(patch, "conv_first")
        for i in range(23):
            skip = z
            for j in (1, 2, 3):
                prefix = f"body.{i}.rdb{j}.conv"
                features = z
                for k in ("1", "2", "3", "4"):
                    features = torch.cat((features, activated(features, prefix + k)), dim=1)
                z = z + 0.2 * conv(features, prefix + "5")
            z = skip + 0.2 * z
        z = stem + conv(z, "conv_body")
        for layer in ("conv_up1", "conv_up2"):
            z = activated(F.interpolate(z, scale_factor=2, mode="nearest"), layer)
        return conv(activated(z, "conv_hr"), "conv_last")

    w, h = im.size
    # Use context outside each tile, then crossfade its inner overlap. This
    # avoids visible tile boundaries in reflections and low-contrast textures.
    tile, border, halo = (192, 32, 10) if kind == "detail" else (256, 36, 0)

    def extent(pos, length, total):
        lo = max(0, pos - halo)
        hi = min(total, pos + length + halo)
        weight = np.ones((hi - lo) * 4, np.float32)
        if halo:
            pixel = np.arange(lo * 4, hi * 4, dtype=np.float32) + 0.5
            if pos > 0:
                weight *= np.clip((pixel - (pos - halo) * 4) / (8 * halo), 0, 1)
            if pos + length < total:
                weight *= np.clip(((pos + length + halo) * 4 - pixel) / (8 * halo), 0, 1)
        return slice(lo * 4, hi * 4), slice((border + lo - pos) * 4, (border + hi - pos) * 4), weight

    src = np.pad(np.asarray(im), ((border, border), (border, border), (0, 0)), mode="reflect")
    result = np.zeros((h * 4, w * 4, 3), np.float32)
    with torch.inference_mode():
        for y in range(0, h, tile):
            for x in range(0, w, tile):
                a, b = min(w - x, tile), min(h - y, tile)
                block = src[y : y + b + 2 * border, x : x + a + 2 * border]
                v = torch.from_numpy(block.astype(np.float32) / 255).permute(2, 0, 1)[None]
                py, iy, wy = extent(y, b, h)
                px, ix, wx = extent(x, a, w)
                patch = forward(v)[0, :, iy, ix].permute(1, 2, 0).numpy()
                result[py, px] += patch * (wy[:, None] * wx)[..., None]
            log(f"  {kind.capitalize()} pass: {min(h, y + tile)}/{h} source rows")
    return np.clip(result, 0, 1, out=result)


def resize_float(rgb, size):
    """Filter before shrinking. Preserve fractional tones, even in a dark sky."""
    import cv2

    if (rgb.shape[1], rgb.shape[0]) == size:
        return rgb
    if size[0] >= rgb.shape[1] and size[1] >= rgb.shape[0]:
        return cv2.resize(rgb, size, interpolation=cv2.INTER_CUBIC)
    return np.stack(
        [
            np.asarray(Image.fromarray(rgb[..., i]).resize(size, Image.Resampling.LANCZOS))
            for i in range(3)
        ],
        axis=2,
    )


def texture_masks(src, size):
    """Separate true detail from intentionally defocused areas on two scales."""
    import cv2

    def blur(a, sigma):
        return cv2.GaussianBlur(a, (0, 0), sigma)

    def smoothstep(a):
        t = np.clip(a, 0, 1)
        return t * t * (3 - 2 * t)

    y = cv2.cvtColor(src, cv2.COLOR_RGB2GRAY)
    fine, broad = np.abs(y - blur(y, 0.85)), np.abs(y - blur(y, 3.0))
    d, c = blur(fine, 2), blur(broad, 2)
    dw, cw = blur(fine, 6), blur(broad, 6)
    local = smoothstep(np.maximum((d / (c + 0.012) - 0.15) / 0.14, (d - 0.0108) / 0.014))
    wide = smoothstep(np.maximum((dw / (cw + 0.012) - 0.171) / 0.115, (dw - 0.0078) / 0.010))
    return (
        cv2.resize(blur(local * wide, 1.25), size)[..., None],
        cv2.resize(blur(wide, 1.0), size)[..., None],
    )


def make_target(im, size, mode, threads):
    """Prepare the target, blending inferred texture only where the source supports it."""
    import cv2

    cv2.setNumThreads(min(threads, 8))
    src = np.asarray(im, dtype=np.float32) / 255.0
    base = resize_float(src, size)
    scale = max(size[0] / im.width, size[1] / im.height)
    auto = mode == "auto"
    if auto:
        mode = "best" if scale >= 1.45 and im.width * im.height <= 3_000_000 else "off"
    if mode == "off" or all(lo == hi for lo, hi in im.getextrema()):
        return np.clip(base, 0, 1, out=base)
    if im.width * im.height > 6_000_000:
        raise ValueError("For inputs over 6 MP, use --detail auto or --detail off.")
    try:
        log("Preparing detail locally with Real-ESRGAN ...")
        quick = resize_float(super_resolve(im, threads, "clean"), size)
        weight, context = texture_masks(src, size)
        diff = quick - base
        quick -= 0.70 * cv2.GaussianBlur(diff, (0, 0), 6.0) + 0.09 * diff
        smooth = cv2.GaussianBlur(quick, (0, 0), 1.45)
        clean = smooth + (0.17 + 0.83 * context) * (quick - smooth)
        del quick, smooth, context, diff
        if mode == "fast":
            return np.clip(clean, 0, 1, out=clean)
        high = resize_float(super_resolve(im, threads, "detail"), size)
    except (ImportError, OSError, RuntimeError, ValueError) as exc:
        if not auto:
            raise
        log(f"  Super-resolution unavailable ({exc}); using the offline resampler.")
        return np.clip(base, 0, 1, out=base)
    # Restore low-frequency colors from the input. Limit contrast enhancement
    # to prevent bright halos. The finished PNG is never sharpened or composited.
    diff = high - base
    high -= 0.80 * cv2.GaussianBlur(diff, (0, 0), 6.0) + 0.10 * diff
    y = cv2.transform(high, np.array([[0.2126, 0.7152, 0.0722]], dtype=np.float32))
    detail = y - cv2.GaussianBlur(y, (0, 0), 1.1)
    contrast = y - cv2.GaussianBlur(y, (0, 0), 6.0)
    high += np.clip(0.13 * detail + 0.065 * contrast, -0.022, 0.022)[..., None]
    clean += weight * (high - clean)
    return np.clip(clean, 0, 1, out=clean)


# Each row of E is (x, y, sx, sy, shear, peak, R, G, B). Pixel centers have
# integer coordinates; an ellipse has local coordinates (u, v):
#     dy = py - y;  u = (px - x - shear*dy)/sx;  v = dy/sy
# Its weight is peak * max(0, exp(-(u*u+v*v)/2) - exp(-8)).
# This is a 4-sigma compact Gaussian with a continuous edge. Normalize by
# the sum at every pixel, so splats need no depth sorting or background.
EDGE = np.float32(math.exp(-8.0))


@njit(cache=JIT_CACHE)
def row_index(e, anchors, h, stripe):
    """Index the splats overlapping each horizontal stripe. No concurrent writes."""
    nrows = (h + stripe - 1) // stripe
    spans = np.empty((len(e), 2), np.int32)
    counts = np.zeros(nrows + 1, np.int64)
    for i in range(len(e)):
        if len(anchors):
            # Enclose all subsequent optimization steps without rebuilding.
            y, dy = anchors[i, 1], anchors[i, 3] * 4.1
        else:
            y, dy = e[i, 1], e[i, 3] * 4.0
        lo = max(0, math.floor((y - dy) / stripe))
        hi = min(nrows, math.floor((y + dy) / stripe) + 1)
        spans[i, 0], spans[i, 1] = lo, hi
        for j in range(lo, hi):
            counts[j + 1] += 1
    ptr = np.cumsum(counts)
    indexes = np.empty(ptr[-1], np.int32)
    cursors = ptr.copy()
    for i in range(len(e)):
        for j in range(spans[i, 0], spans[i, 1]):
            indexes[cursors[j]] = i
            cursors[j] += 1
    return ptr, indexes


@njit(cache=JIT_CACHE, parallel=True, fastmath=True)
def raster(e, ptr, indexes, stripe, buf):
    """Scatter into stripe-local accumulators, then normalize. Channel 4 is 1/sum."""
    h, w = buf.shape[:2]
    for j in prange(len(ptr) - 1):
        start = int(j * stripe)
        stop = min(h, start + stripe)
        buf[start:stop, :, :] = 0
        for idx in range(ptr[j], ptr[j + 1]):
            i = indexes[idx]
            x, y, sx, sy, k, amp = (e[i, 0], e[i, 1], e[i, 2], e[i, 3], e[i, 4], e[i, 5])
            red, green, blue = e[i, 6], e[i, 7], e[i, 8]
            isx, isy = np.float32(1.0) / sx, np.float32(1.0) / sy
            lo = max(start, math.ceil(y - 4 * sy))
            hi = min(stop, math.floor(y + 4 * sy) + 1)
            for py in range(lo, hi):
                dy = np.float32(py) - y
                v = dy * isy
                mid = x + k * dy
                half = sx * math.sqrt(max(np.float32(0.0), np.float32(16.0) - v * v))
                left = max(0, math.ceil(mid - half))
                right = min(w, math.floor(mid + half) + 1)
                for px in range(left, right):
                    u = (np.float32(px) - mid) * isx
                    g = amp * max(np.float32(0.0), math.exp(np.float32(-0.5) * (u * u + v * v)) - EDGE)
                    buf[py, px, 0] += g * red
                    buf[py, px, 1] += g * green
                    buf[py, px, 2] += g * blue
                    buf[py, px, 3] += g
        for py in range(start, stop):
            for px in range(w):
                den = buf[py, px, 3]
                inv = np.float32(1.0) / den if den > 0 else np.float32(0.0)
                buf[py, px, 0] *= inv
                buf[py, px, 1] *= inv
                buf[py, px, 2] *= inv
                buf[py, px, 3] = inv


@njit(cache=JIT_CACHE, inline="always")
def clamp(z, a, b):
    return min(max(z, a), b)


@njit(cache=JIT_CACHE, parallel=True, fastmath=True)
def update(e, anchors, momentum, target, buf, step):
    """One block-preconditioned gradient step for normalized Gaussian regression.

    For a shape i, d(RGB)/d(log w_i) = (w_i / sum w) * (color_i - RGB).
    Accumulate six local geometric derivatives and three color derivatives
    directly over its footprint. No per-pixel list of contributors is stored.
    """
    h, w = target.shape[:2]
    for i in prange(len(e)):
        x, y, sx, sy, k, amp = (e[i, 0], e[i, 1], e[i, 2], e[i, 3], e[i, 4], e[i, 5])
        red, green, blue = e[i, 6], e[i, 7], e[i, 8]
        isx, isy = np.float32(1.0) / sx, np.float32(1.0) / sy
        mass = np.float32(1.0e-12)
        dr = dg = db = np.float32(0.0)
        gx = gy = gxx = gyy = gxy = ga = np.float32(0.0)
        hx = hy = hxx = hyy = hxy = ha = np.float32(0.0)
        for py in range(max(0, math.ceil(y - 4 * sy)), min(h, math.floor(y + 4 * sy) + 1)):
            dy = np.float32(py) - y
            v = dy * isy
            mid = x + k * dy
            half = sx * math.sqrt(max(np.float32(0.0), np.float32(16.0) - v * v))
            for px in range(max(0, math.ceil(mid - half)), min(w, math.floor(mid + half) + 1)):
                u = (np.float32(px) - mid) * isx
                uu, vv, uv = u * u, v * v, u * v
                exp_term = math.exp(np.float32(-0.5) * (uu + vv))
                factor = amp * buf[py, px, 3]
                weight = max(np.float32(0.0), exp_term - EDGE) * factor
                mass += weight
                r, g, b = buf[py, px, 0], buf[py, px, 1], buf[py, px, 2]
                er = target[py, px, 0] - r
                eg = target[py, px, 1] - g
                eb = target[py, px, 2] - b
                dr += weight * er
                dg += weight * eg
                db += weight * eb
                if step > 0:
                    cr, cg, cb = red - r, green - g, blue - b
                    dot = cr * er + cg * eg + cb * eb
                    geom = factor * exp_term
                    deriv = geom * dot
                    scale = geom * (cr * cr + cg * cg + cb * cb)
                    gx += deriv * u
                    gy += deriv * v
                    gxx += deriv * uu
                    gyy += deriv * vv
                    gxy += deriv * uv
                    ga += weight * dot
                    hx += scale * uu
                    hy += scale * vv
                    hxx += scale * uu * uu
                    hyy += scale * vv * vv
                    hxy += scale * uu * vv
                    ha += scale
        # The sum of normalized weights bounds the color block's Hessian.
        for c in range(3):
            d = dr if c == 0 else (dg if c == 1 else db)
            velocity = 0.35 * momentum[i, c] + 1.28 * d / mass
            val = clamp(e[i, c + 6] + velocity, -0.22, 1.22)
            momentum[i, c] = val - e[i, c + 6]
            e[i, c + 6] = val
        if step > 0:
            # Trust region around the initial stratification: even in the worst
            # case every cell remains covered by its own ellipse at any scale.
            x0, y0, dx, dy = anchors[i, 0], anchors[i, 1], anchors[i, 2], anchors[i, 3]
            damp = mass * 0.000018 + 1.0e-12
            du = clamp(step * gx / (hx + damp), -0.10, 0.10)
            dv = clamp(step * gy / (hy + damp), -0.10, 0.10)
            e[i, 0] = clamp(x + sx * du + k * sy * dv, x0 - 0.22 * dx, x0 + 0.22 * dx)
            e[i, 1] = clamp(y + sy * dv, y0 - 0.22 * dy, y0 + 0.22 * dy)
            e[i, 2] = clamp(
                sx * math.exp(clamp(step * gxx / (hxx + damp), -0.08, 0.08)), 0.37 * dx, 0.91 * dx
            )
            e[i, 3] = clamp(
                sy * math.exp(clamp(step * gyy / (hyy + damp), -0.08, 0.08)), 0.37 * dy, 0.91 * dy
            )
            e[i, 4] = clamp(
                k + sx / sy * clamp(step * gxy / (hxy + damp), -0.09, 0.09),
                -0.6 * dx / dy,
                0.6 * dx / dy,
            )
            e[i, 5] = clamp(amp * math.exp(clamp(step * ga / (ha + damp), -0.12, 0.12)), 0.28, 4.0)


@njit(cache=JIT_CACHE, parallel=True, fastmath=True)
def squared_error(target, buf):
    h, w = target.shape[:2]
    out = np.empty((h, w), np.float32)
    for py in prange(h):
        for px in range(w):
            a = target[py, px, 0] - buf[py, px, 0]
            b = target[py, px, 1] - buf[py, px, 1]
            c = target[py, px, 2] - buf[py, px, 2]
            out[py, px] = a * a + b * b + c * c
    return out


def layout(target, n, priority=None):
    """Estimate orientation and divide an exact budget over small regions."""
    import cv2

    h, w = target.shape[:2]
    y = cv2.transform(target, np.array([[0.27, 0.54, 0.19]], np.float32))
    gx = cv2.Sobel(y, -1, 1, 0, scale=0.125)
    gy = cv2.Sobel(y, -1, 0, 1, scale=0.125)

    def smooth(z):
        return cv2.GaussianBlur(z, (0, 0), 1.25)

    # The normalized structure tensor points across edges. Stretch splats
    # along, not across, the edge. A flat region yields circular footprints.
    xx, yy, xy = smooth(gx * gx), smooth(gy * gy), smooth(gx * gy)
    gain = 0.44 / (xx + yy + 0.000075)
    orient = np.stack(((xx - yy) * gain, 2 * xy * gain), axis=-1)
    del gx, gy, xx, yy, xy, gain, y
    # Fine RGB detail, including isoluminant edges. Average 64 shapes per tile.
    block = max(6.0, math.sqrt(w * h * 64 / n))
    nx, ny = max(1, round(w / block)), max(1, round(h / block))
    while nx * ny > max(1, n // 2):
        if nx > ny:
            nx -= 1
        else:
            ny -= 1
    err = cv2.absdiff(target, cv2.GaussianBlur(target, (0, 0), 0.95))
    power = cv2.resize(err.mean(axis=2), (nx, ny), interpolation=cv2.INTER_AREA).ravel()
    weights = np.power(power.astype(np.float64) + 0.00038, 0.61)
    if priority is not None:
        if priority.shape != (h, w) or not np.isfinite(priority).all() or not (priority > 0).all():
            raise ValueError("Priority must be an H×W array of finite positive weights.")
        weights *= cv2.resize(priority, (nx, ny), interpolation=cv2.INTER_AREA).ravel()
    # Clip the densest tiles while redistributing their excess share.
    mean = n / len(weights)
    floor = max(1.0, 0.18 * mean)
    ceiling = max(mean * 1.1, min(mean * 3.8, 0.85 * w * h / len(weights)))
    lo, hi = 0.0, ceiling / weights.min()
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if np.clip(mid * weights, floor, ceiling).sum() < n:
            lo = mid
        else:
            hi = mid
    fractions = np.clip(hi * weights, floor, ceiling)
    ptr = np.empty(len(weights) + 1, dtype=np.int64)
    ptr[0] = 0
    ptr[1:] = np.rint(np.cumsum(fractions) * (n / fractions.sum())).astype(np.int64)
    ptr[-1] = n
    return nx, ny, ptr, orient


@njit(cache=JIT_CACHE, parallel=True)
def initialize(target, nx, ny, ptr, orient, e, anchors):
    h, w = target.shape[:2]
    tw, th = w / nx, h / ny
    for tile in prange(nx * ny):
        i = ptr[tile]
        count = ptr[tile + 1] - i
        rows = max(1, min(count, round(math.sqrt(count * th / tw))))
        dy = th / rows
        for r in range(rows):
            cols = (r + 1) * count // rows - r * count // rows
            dx = tw / cols
            y = (tile // nx) * th + (r + 0.5) * dy - 0.5
            for c in range(cols):
                x = (tile % nx) * tw + (c + 0.5) * dx - 0.5
                ix, iy = int(clamp(round(x), 0, w - 1)), int(clamp(round(y), 0, h - 1))
                a, b = orient[iy, ix, 0], orient[iy, ix, 1]
                anchors[i, 0], anchors[i, 1], anchors[i, 2], anchors[i, 3] = x, y, dx, dy
                e[i, 0], e[i, 1] = x, y
                e[i, 2] = 0.555 * dx * math.sqrt(1 - a - b * b / (1 + a))
                e[i, 3] = 0.555 * dy * math.sqrt(1 + a)
                e[i, 4] = -dx / dy * b / (1 + a)
                e[i, 5] = 1.0
                # Bilinear seed; true coefficients are subsequently fitted.
                xx = clamp(x, 0.0, w - 1.0)
                yy = clamp(y, 0.0, h - 1.0)
                x0, y0 = int(xx), int(yy)
                x1, y1 = min(x0 + 1, w - 1), min(y0 + 1, h - 1)
                fx, fy = xx - x0, yy - y0
                for ch in range(3):
                    t = target[y0, x0, ch] * (1 - fx) + target[y0, x1, ch] * fx
                    btm = target[y1, x0, ch] * (1 - fx) + target[y1, x1, ch] * fx
                    e[i, 6 + ch] = t * (1 - fy) + btm * fy
                i += 1


@njit(cache=JIT_CACHE, parallel=True)
def add_details(indices, target, buf, e, anchors, spacing):
    """Add a second layer at the most difficult residuals, not uniformly."""
    w = target.shape[1]
    base = len(e) - len(indices)
    for t in prange(len(indices)):
        i = base + t
        y, x = indices[t] // w, indices[t] % w
        anchors[i, 0], anchors[i, 1] = x, y
        anchors[i, 2], anchors[i, 3] = spacing, spacing
        e[i, 0], e[i, 1], e[i, 2], e[i, 3] = x, y, 0.52 * spacing, 0.52 * spacing
        e[i, 4], e[i, 5] = 0.0, clamp(1.0 / max(0.01, buf[y, x, 3]), 0.7, 2.2)
        for c in range(3):
            value = target[y, x, c]
            e[i, 6 + c] = clamp(value + 0.76 * (value - buf[y, x, c]), -0.18, 1.18)


def psnr(err):
    mse = np.mean(err, dtype=np.float64) / 3
    return -10 * math.log10(max(1e-16, mse))


def fit(target, n, passes, priority=None):
    """Fit to float32 sRGB. Optional positive per-pixel priority controls both budgets."""
    start = time.monotonic()
    h, w = target.shape[:2]
    stripe = min(16, max(1, h // (get_num_threads() * 5)))
    extra = min(round(n * 0.16), w * h // 3)
    base = n - extra
    e = np.empty((n, 9), np.float32)
    anchors = np.empty((n, 4), np.float32)
    momentum = np.zeros((n, 3), np.float32)
    buf = np.empty((h, w, 4), np.float32)
    log(f"Fitting {n:,} soft ellipses on a {w} × {h} canvas ...")
    nx, ny, offsets, orientation = layout(target, base, priority)
    initialize(target, nx, ny, offsets, orientation, e, anchors)
    del orientation
    count = base
    ptr, ids = row_index(e[:count], anchors[:count], h, stripe)
    split = min(5, max(1, passes // 3))
    for iteration in range(passes + 1):
        raster(e[:count], ptr, ids, stripe, buf)
        if iteration in (0, split, passes) or (iteration and iteration % 5 == 0):
            if (buf[:, :, 3] == 0).any():
                raise ValueError("Coverage check failed during fitting.")
            err = squared_error(target, buf)
            log(
                f"  Pass {iteration:2d}/{passes}   {psnr(err):.2f} dB vs. target   "
                f"{time.monotonic() - start:.1f}s"
            )
        if iteration == passes:
            break
        if iteration == split and extra:
            rank = err if priority is None else err * priority
            inds = np.argpartition(rank.ravel(), -extra)[-extra:].copy()
            del rank
            inds.sort()
            add_details(inds, target, buf, e, anchors, min(3.0, max(1.0, 0.54 * math.sqrt(w * h / n))))
            count = n
            ptr, ids = row_index(e, anchors, h, stripe)
            log(f"  Added {extra:,} detail shapes where the fit was least accurate.")
            raster(e, ptr, ids, stripe, buf)
        step = 0.23 if iteration < passes - 3 else 0.0
        update(e[:count], anchors[:count], momentum[:count], target, buf, np.float32(step))
    return e


# Scene files contain only numeric, named arrays. Coordinates stay float32 to
# preserve subpixel positions near the far edge. Keep full float precision for the master.
FIELDS = ("x", "y", "sigma_x", "sigma_y", "shear", "peak", "red", "green", "blue")
MAX_N = 12_000_000


def check_size(size):
    w, h = size
    if not (1 <= min(size) and max(size) <= 16384 and w * h <= 80_000_000):
        raise ValueError("Dimensions must be positive, at most 16,384 per side and 80 MP total.")
    return size


def save_scene(stream, e, canvas):
    arrays = {k: e[:, i].astype("<f4") for i, k in enumerate(FIELDS)}
    np.savez_compressed(stream, version=np.array(1, "<u2"), canvas=np.array(canvas, "<i4"), **arrays)


def load_scene(path):
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != {"version", "canvas", *FIELDS} or data["version"].item() != 1:
            raise ValueError("Not a supported Ellipse Wallpaper scene.")
        canvas = check_size(tuple(map(int, data["canvas"])))
        e = None
        for i, name in enumerate(FIELDS):
            v = data[name]
            if v.ndim != 1 or v.dtype.kind != "f" or not 1 <= v.size <= MAX_N:
                raise ValueError(f"Invalid array: {name}")
            if e is None:
                e = np.empty((len(v), 9), np.float32)
            if len(v) != len(e):
                raise ValueError("Inconsistent ellipse counts.")
            e[:, i] = v
    if (
        not np.isfinite(e).all()
        or (e[:, 2:4] <= 0).any()
        or (e[:, 5] <= 0).any()
        or np.abs(e).max() > 32768
    ):
        raise ValueError("Invalid ellipse geometry or colors.")
    return e, canvas


def render(e, canvas, size, cover=False):
    """The only renderer: inputs are the ellipse table and dimensions. No image access."""
    w, h = canvas
    out_w, out_h = size
    fx, fy = out_w / w, out_h / h
    if max(fx, fy) > 1:
        # Enlarge by sampling the continuous scene, not a pre-rendered bitmap.
        if cover:
            fx = fy = max(fx, fy)
        e = e.copy()
        e[:, 0] = (e[:, 0] + 0.5 - w * 0.5) * fx + out_w * 0.5 - 0.5
        e[:, 1] = (e[:, 1] + 0.5 - h * 0.5) * fy + out_h * 0.5 - 0.5
        e[:, 2] *= fx
        e[:, 3] *= fy
        e[:, 4] *= fx / fy
        w, h = size
    buf = np.empty((h, w, 4), np.float32)
    stripe = min(16, max(1, h // (get_num_threads() * 5)))
    ptr, ids = row_index(e, np.empty((0, 4), np.float32), h, stripe)
    raster(e, ptr, ids, stripe, buf)
    if not np.isfinite(buf).all() or (buf[:, :, 3] <= 0).any():
        raise ValueError("Scene did not cover every output pixel.")
    rgb = np.clip(buf[:, :, :3], 0, 1)
    if (w, h) == size:
        return rgb
    if cover and max(fx, fy) == 1 and (w - out_w) % 2 == (h - out_h) % 2 == 0:
        x, y = (w - out_w) // 2, (h - out_h) // 2
        return rgb[y : y + out_h, x : x + out_w].copy()
    # Shrink from a native rendering to avoid point-sampling aliasing.
    channels = []
    for i in range(3):
        band = Image.fromarray(rgb[:, :, i])
        if cover:
            band = ImageOps.fit(band, size, Image.Resampling.LANCZOS)
        else:
            band = band.resize(size, Image.Resampling.LANCZOS)
        channels.append(np.asarray(band))
    return np.clip(np.stack(channels, axis=-1), 0, 1)


def save_png(f, rgb, bits, count):
    if bits == 16:
        import cv2

        pixels = np.rint(rgb[:, :, ::-1] * 65535).astype(np.uint16)
        ok, data = cv2.imencode(".png", pixels, [cv2.IMWRITE_PNG_COMPRESSION, 5])
        if not ok:
            raise OSError("Could not encode the 16-bit PNG.")
        # OpenCV does not mark color space. Insert sRGB after the IHDR chunk.
        if bytes(data[12:16]) != b"IHDR":
            raise OSError("Unexpected PNG header.")
        f.write(data[:33])
        PngImagePlugin.putchunk(f, b"sRGB", bytes([0]))
        PngImagePlugin.putchunk(
            f,
            b"tEXt",
            b"Description\x00" + f"Rendered from {count:,} fitted Gaussian ellipses".encode("ascii"),
        )
        f.write(data[33:])
    else:
        info = PngImagePlugin.PngInfo()
        info.add(b"sRGB", bytes([0]))
        info.add_text("Description", f"Rendered from {count:,} fitted Gaussian ellipses")
        Image.fromarray(np.rint(rgb * 255).astype(np.uint8)).save(
            f, "PNG", pnginfo=info, compress_level=6
        )


def save_csv(stream, e, canvas):
    with gzip.GzipFile(fileobj=stream, mode="wb", compresslevel=5, mtime=0) as f:
        header = (
            f"canvas: {canvas[0]} x {canvas[1]}; sRGB; pixel centers at integers\n"
            "v=(py-y)/sigma_y; u=(px-x-shear*(py-y))/sigma_x\n"
            "weight=peak*max(0,exp(-0.5*(u*u+v*v))-exp(-8)); normalize per pixel\n" + ",".join(FIELDS)
        )
        np.savetxt(f, e, delimiter=",", fmt="%.9g", header=header)


def save_bundle(f, scene):
    """A normal, extractable code+data ZIP that is also a Python zip application."""
    entry = """import runpy, sys
sys.argv.insert(1, sys.argv[0])
runpy.run_module('ellipse_wallpaper', run_name='__main__')
"""
    guide = """Ellipse Wallpaper
=================
This file contains a Python program and an ellipse scene, not a photo.

Replace YOUR-SCENE.zip with this file’s actual name:
    python3 YOUR-SCENE.zip -o wallpaper.png
    python3 YOUR-SCENE.zip --bits 16 -o master.png
    python3 YOUR-SCENE.zip --long-edge 3840 -o desktop-4K.png

Or extract and run:
    python3 ellipse_wallpaper.py artwork.npz -o wallpaper.png
    python3 ellipse_wallpaper.py another_image.jpg --pack

For a normal render: python3 -m pip install numpy numba Pillow
For 16-bit output and new fits also install opencv-python-headless.
For optional local detail inference also install torch (2.6 or newer).
"""
    with zipfile.ZipFile(f, "w") as pack:
        pack.write(scene, "artwork.npz", compress_type=zipfile.ZIP_STORED)
        pack.write(Path(__file__), "ellipse_wallpaper.py", compress_type=zipfile.ZIP_DEFLATED)
        pack.writestr("__main__.py", entry)
        pack.writestr("START.txt", guide)
        license_path = Path(__file__).with_name("LICENSE")
        if license_path.is_file():
            pack.write(license_path, "LICENSE", compress_type=zipfile.ZIP_DEFLATED)


def open_scene(path):
    if path.suffix.lower() != ".zip":
        return load_scene(path)
    with zipfile.ZipFile(path) as pack:
        if "artwork.npz" not in pack.namelist():
            raise ValueError("Not an Ellipse Wallpaper bundle.")
        with pack.open("artwork.npz") as data:
            return load_scene(data)


def atomic_write(path, writer, *args):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".ellipse-", delete=False) as f:
        tmp = Path(f.name)
        try:
            writer(f, *args)
            f.close()
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)
    log(f"  Wrote {path}  ({path.stat().st_size / 1048576:.1f} MiB)")


def parse_size(s):
    try:
        w, h = map(int, s.lower().replace("×", "x").split("x"))
        return check_size((w, h))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected a size like 2160x3840. {exc}") from None


def scaled(size, edge):
    if edge is None:
        return size
    k = edge / max(size)
    return check_size(tuple(max(1, round(a * k)) for a in size))


def arguments():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("input", type=Path, help="image, .npz scene, or .zip bundle")
    p.add_argument("-o", "--output", type=Path, help="output PNG; a new fit also saves a sibling .npz")
    dims = p.add_mutually_exclusive_group()
    dims.add_argument(
        "--long-edge", type=int, help="keep the entire frame (default: 3840 for a new fit)"
    )
    dims.add_argument(
        "--size",
        type=parse_size,
        metavar="WxH",
        help="exact wallpaper dimensions; center-crop rather than stretch",
    )
    p.add_argument("--bits", type=int, choices=(8, 16), default=8, help="PNG bit depth per channel")
    p.add_argument(
        "--pack", action="store_true", help="also build a self-rendering .zip of code and scene"
    )
    p.add_argument("--csv", action="store_true", help="also write a human-readable .csv.gz table")
    p.add_argument("--threads", type=int, default=min(12, get_num_threads()), help="CPU thread limit")
    p.add_argument("--force", action="store_true", help="replace existing outputs (never the input)")
    g = p.add_argument_group("when fitting an image")
    g.add_argument("-n", "--ellipses", type=int, help="exact count (default: 3 million at 4K)")
    g.add_argument("--passes", type=int, default=48, help="optimization steps (default: 48)")
    g.add_argument(
        "--detail",
        choices=("auto", "best", "fast", "off"),
        default="off",
        help="auto: enhance low-res inputs; best: dual model; fast: small model; off: offline (default)",
    )
    g.add_argument("--background", default="#000000", help="matte color for transparent input")
    a = p.parse_args()
    a.input = a.input.expanduser()
    if a.output:
        a.output = a.output.expanduser()
    if not a.input.is_file():
        p.error(f"File not found: {a.input}")
    if a.output and a.output.suffix.lower() != ".png":
        p.error("Use a .png file for --output.")
    if a.long_edge is not None and not 1 <= a.long_edge <= 16384:
        p.error("--long-edge must be between 1 and 16384.")
    if a.ellipses is not None and not 1 <= a.ellipses <= MAX_N:
        p.error(f"--ellipses must be between 1 and {MAX_N:,}.")
    if not 4 <= a.passes <= 1000:
        p.error("--passes must be between 4 and 1000.")
    if not 1 <= a.threads <= get_num_threads():
        p.error(f"--threads must be between 1 and {get_num_threads()}.")
    if a.input.suffix.lower() == ".zip" and a.pack:
        p.error("This scene is already packed.")
    if a.input.suffix.lower() in (".npz", ".zip") and a.ellipses is not None:
        p.error("The number of ellipses in a saved scene is fixed. Fit an image to change it.")
    return a


def main(a):
    start = time.monotonic()
    set_num_threads(a.threads)
    existing = a.input.suffix.lower() in (".npz", ".zip")
    output = a.output or a.input.with_suffix(".render.png" if existing else ".ellipses.png")
    scene = a.input if existing else output.with_suffix(".npz")
    csv = output.with_suffix(".csv.gz")
    bundle = output.with_suffix(".zip")
    files = [output] + ([] if existing else [scene])
    if a.csv:
        files.append(csv)
    if a.pack:
        files.append(bundle)
    for dest in files:
        if dest.resolve() == a.input.resolve():
            raise ValueError("Refusing to overwrite the input. Use a different --output.")
        if dest.exists() and not a.force:
            raise FileExistsError(f"{dest} already exists. Choose a new name or use --force.")

    if not existing:
        image = read_image(a.input, ImageColor.getrgb(a.background))
        log(f"Input: {image.width} × {image.height}  |  {a.threads} CPU threads")
        size = a.size or scaled(image.size, a.long_edge or DEFAULT_EDGE)
        if a.size:
            k = min(image.width / size[0], image.height / size[1])
            w = max(1, round(k * size[0]))
            h = max(1, round(k * size[1]))
            x, y = (image.width - w) // 2, (image.height - h) // 2
            image = image.crop((x, y, x + w, y + h))
        n = a.ellipses or min(DEFAULT_N, max(1, round(0.45 * size[0] * size[1])))
        if n > size[0] * size[1]:
            raise ValueError("Choose at most one ellipse per output pixel, or increase the resolution.")
        target = make_target(image, size, a.detail, a.threads)
        e = fit(target, n, a.passes)
        atomic_write(scene, save_scene, e, size)
        del e, image, target

    # Exercise the same independent decoder for both a new fit and a re-render.
    e, canvas = open_scene(scene)
    size = a.size or scaled(canvas, a.long_edge)
    log(f"Rendering {len(e):,} ellipses from {scene.name} at {size[0]} × {size[1]} ...")
    rgb = render(e, canvas, size, cover=a.size is not None)
    atomic_write(output, save_png, rgb, a.bits, len(e))
    if a.csv:
        atomic_write(csv, save_csv, e, canvas)
    if a.pack:
        atomic_write(bundle, save_bundle, scene)
    log(f"Done in {time.monotonic() - start:.1f}s.")


if __name__ == "__main__":
    try:
        main(arguments())
    except (
        OSError,
        ValueError,
        ImportError,
        RuntimeError,
        zipfile.BadZipFile,
        subprocess.CalledProcessError,
    ) as exc:
        sys.exit(f"Ellipse Wallpaper: {exc}")

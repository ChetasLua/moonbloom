"""Optional Moonbloom 8K fitting recipe, not used by the renderer.

To draw from the ten million already fitted ellipses use the main ZIP directly.
Only this optional, scene-specific refit needs the five generated references.
See README.md for the optional input archive. This recipe does not edit the originals.

python3 refit_moonbloom.py /path/to/references /path/to/new-work-directory
"""

import argparse
import hashlib
import os
import shutil
import time
from pathlib import Path

import cv2
import numpy as np
from PIL import Image
from scipy.interpolate import PchipInterpolator
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, maximum_flow

import ellipse_wallpaper as ew

cv2.setNumThreads(6)
W, H = 7680, 4320
sx, sy = W / 1672.0, H / 941.0
regions = {
    "west": ((20, 249, 354, 535), "west-spray"),
    "tip": ((766, 256, 1100, 542), "tip-spray"),
    "base": ((245, 490, 913, 735), "trunk"),
    "crown": ((220, 70, 890, 540), "crown"),
    "east": ((979, 354, 1450, 690), "east-tree"),
}


def project(x, y, w, h):
    return tuple(round(i * r) for i, r in zip((x, y, w, h), (sx, sy, sx, sy)))


def gaussian(a, s):
    # Large-radius lowpass written as a resampled Gaussian for memory locality.
    if s > 6:
        k = round(s / 4.5)
        h, w = a.shape[:2]
        half = cv2.resize(a, (max(1, round(w / k)), max(1, round(h / k))), interpolation=cv2.INTER_AREA)
        return cv2.resize(cv2.GaussianBlur(half, (0, 0), s / k), (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.GaussianBlur(a, (0, 0), s)


def lum(rgb):
    return cv2.transform(rgb, np.array([[0.236, 0.622, 0.142]], np.float32))


def clamp(x):
    return np.clip(x, 0.0, 1.0)


def scale(a, size):
    return cv2.resize(a, size, interpolation=cv2.INTER_LANCZOS4)


def write(file, x):
    arr = np.uint8(np.clip(x * 255 + 0.5, 0, 255))
    Image.fromarray(arr).save(file)


def baseline():
    source = np.array(Image.open("reference.png")).astype("f") / 255.0
    base = scale(source, (W, H))
    quick = scale(np.load("clean.npy", mmap_mode="r"), (W, H))
    weight, context = ew.texture_masks(source, (W, H))
    delta = quick - base
    quick -= 0.68 * gaussian(delta, 7.0) + 0.14 * delta
    smooth = gaussian(quick, 1.15)
    quick = smooth + (0.22 + 0.78 * context) * (quick - smooth)
    del delta, context, smooth
    high = scale(np.load("detail.npy", mmap_mode="r"), (W, H))
    delta = high - base
    high -= 0.76 * gaussian(delta, 7.0) + 0.14 * delta
    del delta, base
    y = lum(high)
    h = y - gaussian(y, 1.1)
    t = y - gaussian(y, 7.0)
    high += np.clip(0.11 * h + 0.054 * t, -0.018, 0.018)[..., None]
    quick += weight * (high - quick)
    np.clip(quick, 0.0, 1.0, out=quick)
    np.save("basefield.npy", quick)
    return quick


# Fitted at reference resolution using ECC of a blurred luminance image. The
# sharper exposure can then be sampled directly at 8K with almost no distortion.
aff = {
    "crown": [1.0010, 0.0005, -0.7268, 0.0003, 1.0029, 0.6179],
    "west": [1.0017, 0.0006, -0.2167, 0.0003, 1.0, 0.4463],
    "tip": [1.0037, 0.0008, -0.5788, 0.0008, 0.9987, 0.4923],
    "base": [1.0006, 0.0014, -0.016, -0.0004, 0.9886, -1.0100],
    "east": [0.9991, 0.0014, 0.599, -0.0004, 0.9679, -2.7587],
}


def field_plate(key, kind="plain"):
    box, file = regions[key]
    x0, y0, x1, y1 = project(*box)
    w = x1 - x0
    h = y1 - y0
    w0, h0 = box[2] - box[0], box[3] - box[1]
    raw = np.array(Image.open(file + ".png")).astype("f") / 255.0
    a = scale(raw, (w, h))
    if kind in ("sr", "both", "fine"):
        # combine super-resolved substructure with the local high-res exposure.
        hi = np.load(key + "_sr.npy", mmap_mode="r")
        hi = ew.resize_float(hi, (w, h))
        d = hi - a
        if kind == "sr":
            a += 0.91 * d - 0.76 * gaussian(d, 4.5)
        elif kind == "fine":
            t = {"crown": 0.735, "base": 0.60, "west": 0.75, "tip": 0.73, "east": 0.59}[key]
            a += t * (d - 0.835 * gaussian(d, 4.5))
        else:
            a += 0.40 * d - 0.30 * gaussian(d, 4.5)
    # Local contrast without a global hue shift
    y = lum(a)
    d = (y - gaussian(y, 1.2)) * 0.13 + (y - gaussian(y, 5.0)) * 0.045
    a += np.clip(d, -0.018, 0.018)[..., None]
    # Map one native pixel center into another exposure of that region
    scale_matrix = np.array(
        [[w0 / w, 0, 0.5 * w0 / w - 0.5], [0, h0 / h, 0.5 * h0 / h - 0.5], [0, 0, 1]], np.float64
    )
    m = (
        np.linalg.inv(scale_matrix)
        @ np.array(aff[key] + [0, 0, 1], np.float64).reshape(3, 3)
        @ scale_matrix
    )
    a = cv2.warpAffine(
        a,
        m[:2],
        (w, h),
        flags=cv2.INTER_LANCZOS4 | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    if key == "east":
        a = gaussian(a, 0.79 if kind == "fine" else 1.04)
    return clamp(a)


# Normalize target geometry: an exactly circular lunar limb in the 16:9 canvas.
MX, MY, MR = (1035.76 + 0.5) * sx - 0.5, (211.9 + 0.5) * sy - 0.5, 492.0


def smooth(x):
    a = clamp(x)
    return a * a * (3.0 - 2.0 * a)


def lunar(field, version=0):
    # This calibrated lighting curve maps the detail texture to the original icy-blue glow.
    moon = np.asarray(Image.open("lunar.png")).astype("f")
    x0, y0 = round(MX) - 610, round(MY) - 610
    size = 1221
    p = field[y0 : y0 + size, x0 : x0 + size]
    yy, xx = np.indices((size, size), dtype="f")
    xx += x0 - MX
    yy += y0 - MY
    dist = np.hypot(xx, yy)
    # Avoid sampling the backdrop of the high resolution exposure.
    d = np.maximum(1.0, dist / MR)
    sx0 = xx / d / MR
    sy0 = yy / d / MR
    a = cv2.remap(
        moon,
        623.24 + sx0 * 555.5,
        610.63 + sy0 * 558.9,
        cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    curves = [
        ([0, 45, 95, 145, 180, 204, 226, 246, 255], [46, 90, 138, 186, 214, 232, 244, 251, 253]),
        ([0, 70, 115, 156, 189, 207, 220, 239, 255], [67, 132, 171, 207, 227, 237, 244, 250, 254]),
        ([0, 95, 142, 185, 211, 227, 243, 255], [91, 177, 207, 232, 244, 250, 253, 255]),
    ]
    for i, (nodes, values) in enumerate(curves):
        a[:, :, i] = PchipInterpolator(nodes, values)(a[:, :, i].clip(0, 255)) / 255.0
    y = lum(a)
    fine = y - gaussian(y, 1.1)
    relief = y - gaussian(y, 8)
    a += np.clip(0.105 * fine + 0.095 * relief, -0.038, 0.038)[..., None]
    if version == 1:
        a = 1.0 - (1.0 - a) * 0.886
    if version == 2:
        a += np.array([0.028, 0.018, 0.007], np.float32)
    # Cool atmospheric scattering off the bright limb
    limb = 0.087 * smooth((dist - MR + 30) / 29) + 0.57 * np.exp(-(((dist - MR + 1.25) / 3.6) ** 2))
    a += (np.array([0.979, 0.995, 1.0], np.float32) - a) * limb[..., None]
    # Very faint tight outer glow. The wide halo already exists in the base.
    incident = 0.084 * np.exp(-0.5 * ((dist - MR) / 6.8) ** 2) + 0.022 * np.exp(
        -0.5 * ((dist - MR) / 29) ** 2
    )
    p += (np.array([0.76, 0.88, 1.0], np.float32) - p) * incident[..., None]
    coverage = smooth(0.5 + (MR - dist) / 3.95)[..., None]
    p += coverage * (clamp(a) - p)
    return p


def constrain(key, inside, outside, box, blur):
    gy, gx = np.ogrid[: inside.shape[0], : inside.shape[1]]
    gx = box[0] + (gx + 0.5) / blur
    gy = box[1] + (gy + 0.5) / blur
    if key == "tip":
        # Trace just below the last tip of the foreground twig and leave
        # its distant counterpart to the in-focus far-canopy exposure.
        t = np.interp(
            gx,
            [1011, 1019, 1022, 1026, 1030, 1036, 1042, 1045, 1049, 1052, 1055, 1057, 1060, 1065, 1073],
            [524, 513, 512, 513, 513, 504, 504, 509, 512, 511, 509, 503, 502, 502, 497],
        )
        zone = (gx > 1011) & (gx < 1074)
        outside[zone & (gy > t + 0.75)] = 1
        inside[zone & (gx > 1017) & (gx < 1065) & (gy >= 489) & (gy < t - 0.85)] = 1
    if key == "east":
        outside[(gx > 1380) & (gy < 399)] = 1
    if key == "crown":
        # Switch exposures where the fine upper twig matches and both sides
        # are in shadow; avoid bisecting the narrow gap between two petals.
        t = np.interp(
            gy,
            [292, 301, 308, 312, 316, 322, 329, 337, 343],
            [836, 824, 818, 815, 815, 818, 827, 831, 829],
        )
        zone = (gy > 292) & (gy < 343)
        outside[zone & (gx > t + 3.0)] = 1
        inside[zone & (gx > 801) & (gx < t - 3.0)] = 1


def match_sky(diff, mask):
    # Suppress a difference in the sky's illumination at the upper cut.
    # Estimate it robustly from low-contrast sky, skipping the very tips
    # of the branches. Retain every high-frequency detail.
    a = diff[:225]
    h, _w = a.shape[:2]
    mw = cv2.GaussianBlur(mask[:h], (0, 0), 4.0)
    ok = (np.abs(a).max(axis=2) < 0.088).astype(np.float32)
    ok = cv2.erode(ok, np.ones((13, 13), "uint8"))

    def blur(z):
        return cv2.GaussianBlur(z, (0, 0), sigmaX=36, sigmaY=16)

    subj = ok * mw
    offset = blur(a * subj[..., None]) / np.maximum(0.09, blur(subj))[..., None]
    v = np.clip((np.arange(h, dtype=np.float32) - 8) / 191, 0, 1)
    fade = 1 - v * v * (3 - 2 * v)
    a -= fade[:, None, None] * offset * 0.945


regions_of_interest = {
    "east": [
        (998, 431),
        (1015, 396),
        (1113, 378),
        (1170, 365),
        (1245, 364),
        (1421, 391),
        (1441, 512),
        (1437, 604),
        (1358, 660),
        (1280, 686),
        (1082, 679),
        (999, 638),
        (994, 564),
    ],
    "base": [
        (264, 706),
        (298, 635),
        (379, 564),
        (430, 503),
        (555, 501),
        (711, 503),
        (798, 499),
        (899, 502),
        (902, 549),
        (852, 655),
        (806, 716),
        (679, 725),
        (419, 723),
        (340, 714),
    ],
    "west": [
        (48, 281),
        (108, 269),
        (170, 260),
        (227, 290),
        (322, 281),
        (336, 330),
        (340, 453),
        (322, 512),
        (236, 521),
        (226, 441),
        (110, 426),
        (31, 403),
        (32, 344),
    ],
    "tip": [
        (776, 277),
        (803, 271),
        (882, 262),
        (911, 265),
        (932, 303),
        (968, 325),
        (1008, 387),
        (1052, 397),
        (1055, 457),
        (1070, 486),
        (1072, 508),
        (1014, 525),
        (890, 531),
        (846, 529),
        (819, 498),
        (780, 451),
    ],
    "crown": [
        (246, 139),
        (305, 115),
        (404, 100),
        (452, 80),
        (542, 85),
        (592, 71),
        (668, 71),
        (743, 106),
        (832, 166),
        (867, 248),
        (868, 267),
        (834, 292),
        (829, 344),
        (828, 401),
        (830, 440),
        (813, 475),
        (794, 511),
        (755, 526),
        (657, 534),
        (597, 534),
        (504, 517),
        (465, 532),
        (380, 522),
        (322, 511),
        (291, 459),
        (268, 406),
        (248, 347),
        (235, 306),
        (225, 274),
        (225, 228),
        (232, 193),
    ],
}


def seam(ref, plate, key, box, blur=2):
    # Cut the boundary through soft, matching areas rather than through bright
    # petals or across a twig. Work only on nodes in the perimeter corridor.
    x0, y0, x1, y1 = box
    h, w = ref.shape[:2]
    size = ((x1 - x0) * blur, (y1 - y0) * blur)
    poly = np.asarray(regions_of_interest[key], np.int32)
    poly = (poly - np.array([x0, y0], np.int32)) * blur
    mask = np.zeros(size[::-1], np.uint8)
    cv2.fillPoly(mask, [poly], 1)
    d = cv2.distanceTransform(mask, cv2.DIST_L2, 5) - cv2.distanceTransform(1 - mask, cv2.DIST_L2, 5)
    t = blur * 14
    a = cv2.resize(ref, size, interpolation=cv2.INTER_AREA)
    b = cv2.resize(plate, size, interpolation=cv2.INTER_AREA)
    inside = d > t
    outside = d < -t
    # 0.8 pixels of safety inside the mapped data.
    outer = {
        "crown": (1, 7, 6, 3),
        "west": (6, 7, 7, 5),
        "base": (8, 10, 8, 7),
        "tip": (5, 4, 6, 6),
        "east": (11, 15, 9, 6),
    }
    top, left, right, bottom = outer[key]
    outside[:top, :] = 1
    outside[:, :left] = 1
    outside[:, -right:] = 1
    outside[-bottom:, :] = 1
    constrain(key, inside, outside, box, blur)
    inside[outside] = False
    free = ~(inside | outside)
    mag = lum(np.abs(a - b))
    power = lum(a + b) * 0.5
    edge = np.maximum(np.abs(lum(a) - gaussian(lum(a), 1.6)), np.abs(lum(b) - gaussian(lum(b), 1.6)))
    mm = gaussian(mag, 0.78)
    cost = (0.006 + mm + 0.10 * power + 0.55 * edge + 0.3 * gaussian(mag, 2)) * (
        1 + (0.68 * d / t) ** 2
    )
    nodes = np.zeros(mask.shape, np.int32)
    nodes[inside] = 1
    n = int(free.sum()) + 2
    nodes[free] = np.arange(2, n, dtype=np.int32)
    ri = []
    ci = []
    vi = []
    for i, j in [
        ((slice(1, None), slice(None)), (slice(None, -1), slice(None))),
        ((slice(None), slice(1, None)), (slice(None), slice(None, -1))),
    ]:
        valid = (nodes[i] != nodes[j]) & (free[i] | free[j])
        ri.append(nodes[i][valid])
        ci.append(nodes[j][valid])
        vi.append((16000 * (cost[i][valid] + cost[j][valid])).astype(np.int32))
    ri.append(nodes[free])
    ci.append(np.int32(d[free] >= 0))
    vi.append((1 + 65 * np.abs(d[free]) / t).astype(np.int32))
    graph = coo_matrix(
        (np.concatenate(vi), (np.concatenate(ri), np.concatenate(ci))), shape=(n, n), dtype=np.int32
    ).tocsr()
    graph += graph.T
    flow = maximum_flow(graph, 1, 0)
    residual = graph - flow.flow
    residual.eliminate_zeros()
    used = breadth_first_order(residual, 1, return_predecessors=False)
    label = np.zeros(n, np.float32)
    label[used] = 1.0
    out = label[nodes]
    return cv2.resize(out, (w, h), interpolation=cv2.INTER_LINEAR)


def multiscale(a, b, mask, key, depth=6):
    # Split the field into spatial bands, using only a narrow transition at
    # high frequencies. Correct only the slow lighting drift between exposures.
    diff = b - a
    low = gaussian(diff, 82.0)
    diff -= 0.68 * low
    if key == "crown":
        match_sky(diff, mask)
    d = diff
    alpha = gaussian(mask, 1.9)
    levels = []
    for _ in range(depth):
        h, w = d.shape[:2]
        nxt = cv2.pyrDown(d)
        levels.append(alpha[..., None] * (d - cv2.pyrUp(nxt, dstsize=(w, h))))
        d = nxt
        alpha = cv2.pyrDown(alpha)
    composite = d * alpha[..., None]
    while levels:
        band = levels.pop()
        h, w = band.shape[:2]
        composite = cv2.pyrUp(composite, dstsize=(w, h)) + band
    # Keep the difference exactly zero at outside edges of the crop.
    h, w = mask.shape
    fy, fx = np.ogrid[:h, :w]
    fade = clamp(np.minimum(np.minimum(fx, w - fx - 1), np.minimum(fy, h - 1 - fy)).astype("f") / 21)
    fade = fade * fade * (3 - 2 * fade)
    a += composite * fade[..., None]
    np.clip(a, 0, 1, out=a)


def make(name, kind):
    t = time.time()
    base = np.load("basefield.npy", mmap_mode="c")
    coverage = np.zeros((H, W), np.uint8)
    for index, key in enumerate(("east", "base", "west", "tip", "crown")):
        box, _file = regions[key]
        x, y, x1, y1 = project(*box)
        a = base[y:y1, x:x1]
        plate = field_plate(key, kind)
        mask = seam(a, plate, key, box)
        multiscale(a, plate, mask, key)
        coverage[y:y1, x:x1][mask > 0.5] = index + 1
        print(key, time.time() - t, flush=True)
    lunar(base, 2)
    write(name + ".png", cv2.resize(base, (1920, 1080), interpolation=cv2.INTER_AREA))
    np.save(name + ".npy", base)
    np.save("regions-" + name + ".npy", coverage)
    cut = cv2.resize(coverage, (1672, 941), interpolation=cv2.INTER_NEAREST)
    outline = cv2.dilate(cut, np.ones((3, 3), np.uint8)) != cut
    vis = cv2.resize(base, (1672, 941), interpolation=cv2.INTER_AREA)
    vis[outline] = np.asarray([0.2, 1, 0.6], np.float32)
    write("seams-" + name + ".png", vis)


def radiance(field, amount=1.0):
    """Calibrate the low-frequency pink illumination of clusters of bright flowers."""
    h, w = field.shape[:2]
    probe = cv2.resize(field, (1920, 1080), interpolation=cv2.INTER_AREA)
    R, G, B = cv2.split(probe)
    sat = clamp(((R - 0.55 * G - 0.45 * B) - 0.015) * 3.6)
    bright = clamp((R - 0.42) * 1.95)
    sources = (bright * sat) ** 1.42
    light = (
        0.123 * gaussian(sources, 8.4) + 0.16 * gaussian(sources, 32.0) + 0.08 * gaussian(sources, 74.0)
    ) * amount
    # Restrained atmospheric light, with a soft white roll-off for shiny petals.
    illumination = cv2.resize(light, (w, h), interpolation=cv2.INTER_CUBIC)
    for c, k in enumerate([1.0, 0.179, 0.50]):
        v = field[..., c]
        v += illumination * (1.0 - v) * (1.0 - 0.6 * v) * k
    return np.clip(field, 0, 1, out=field)


def emphasis(regions):
    # Build the mask in a smaller space, soften it before assigning weights.
    small = cv2.resize(regions, (W // 4, H // 4), interpolation=cv2.INTER_NEAREST)
    weights = np.array([1.0, 1.24, 1.10, 1.36, 1.36, 1.36], np.float32)[small]
    y, x = np.ogrid[: H // 4, : W // 4]
    weights[((x * 4 + 1.5 - MX) ** 2 + (y * 4 + 1.5 - MY) ** 2) < (MR + 5.0) ** 2] = 2.18
    return cv2.resize(cv2.GaussianBlur(weights, (0, 0), 2.65), (W, H), interpolation=cv2.INTER_LINEAR)


def optimize(tag, passes=128):
    ew.set_num_threads(min(12, ew.get_num_threads()))
    cv2.setNumThreads(6)
    img = np.load(tag + ".npy", mmap_mode="c")
    assert img.dtype == np.float32 and img.shape == (H, W, 3) and np.isfinite(img).all()
    p = emphasis(np.load("regions-" + tag + ".npy"))
    print(f"Emphasis range {p.min():.2f}–{p.max():.2f}, {ew.get_num_threads()} threads", flush=True)
    n = 10_000_000
    scene = ew.fit(img, n, passes, priority=p)
    del img, p
    assert (
        len(scene) == n
        and np.isfinite(scene).all()
        and (scene[:, 2:4] > 0).all()
        and (scene[:, 5] > 0).all()
    )
    out = Path("Moonbloom-8K.npz")
    ew.atomic_write(out, ew.save_scene, scene, (W, H))
    print("Finished.", flush=True)


REFERENCE_HASHES = {
    "reference.png": "5ba96d12c8c7c49b0e8e33dd0d703a9c2a3b535ce0d4df7aa746ed9b6281cae1",
    "lunar.png": "dde72cc6033ffabe62feb68cdefc86d7f92ec8f6f0055714ce018fe96cbeec93",
    "crown.png": "e8ef9f6a694080374c56bd4d76508795cfab32ba4d2a1148849df260c0e14f90",
    "east-tree.png": "24166e5d016833f2a56ef55def81ca198bfceb0159c47cb4fb2eb64fd6aed241",
    "edge-map.png": "0c5a8bd3b3263c4baccde06d96e36cd04ad2e19e0f24f6b0834ed28b1e1d05e4",
}


def references(root):
    """Validate the five release inputs before starting any processing."""
    found = {}
    for name, digest in REFERENCE_HASHES.items():
        p = root / name
        if p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == digest:
            found[name] = p
    missing = set(REFERENCE_HASHES) - set(found)
    if missing:
        raise ValueError("Missing or changed references: " + ", ".join(sorted(missing)))
    return found


def obtain(name, im, kind, cache):
    """Inference is local. Cache files, when supplied, must belong to this scene."""
    path = Path(name + ".npy")
    if cache is not None:
        old = cache / path
        z = np.load(old, allow_pickle=False, mmap_mode="r")
        if z.shape != (im.height * 4, im.width * 4, 3) or z.dtype != np.float32:
            raise ValueError(f"Unexpected dimensions or type: {old}")
        shutil.copyfile(old, path)
    else:
        print(f"Preparing {name} ...", flush=True)
        np.save(path, ew.super_resolve(im, 8, kind))


def build(refs, work, cache, prepare_only):
    inputs = references(refs)
    if work.exists():
        raise FileExistsError("Use a new working directory: " + str(work))
    work.mkdir(parents=True)
    here = Path.cwd()
    try:
        os.chdir(work)
        for name, p in inputs.items():
            shutil.copyfile(p, name)
        with Image.open("reference.png") as im:
            for mode in ["clean", "detail"]:
                obtain(mode, im, mode, cache)
        baseline()
        with Image.open("edge-map.png") as e:
            e.crop((0, 0, 703, 597)).save("west-spray.png")
            e.crop((706, 0, e.width, 597)).save("tip-spray.png")
            e.crop((0, 599, e.width, e.height)).save("trunk.png")
        for key, (_, file) in regions.items():
            with Image.open(file + ".png") as im:
                obtain(key + "_sr", im, "detail", cache)
        make("master", "fine")
        plate = np.load("master.npy", mmap_mode="r+")
        radiance(plate, 0.82)
        plate.flush()
        write("reference-8k-preview.png", cv2.resize(plate, (1920, 1080), interpolation=cv2.INTER_AREA))
        del plate
        if prepare_only:
            return
        optimize("master", 128)
        scene, canvas = ew.load_scene("Moonbloom-8K.npz")
        rgb = ew.render(scene, canvas, canvas)
        ew.atomic_write(Path("Moonbloom-8K.png"), ew.save_png, rgb, 8, len(scene))
    finally:
        os.chdir(here)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("references", type=Path, help="Folder with five generated references")
    parser.add_argument(
        "work", type=Path, help="A new, not yet existing directory for cache files and results"
    )
    parser.add_argument(
        "--inference-cache",
        type=Path,
        help="Optional working directory from a prior run to reuse the seven .npy model outputs",
    )
    parser.add_argument(
        "--prepare-only", action="store_true", help="Prepare the target without fitting or rendering"
    )
    a = parser.parse_args()
    build(
        a.references.resolve(),
        a.work.resolve(),
        a.inference_cache and a.inference_cache.resolve(),
        a.prepare_only,
    )

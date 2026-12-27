#!/usr/bin/env python3
"""Draw a scene as a UHD, full-chroma JPEG without reading a bitmap."""

import argparse
import io
from pathlib import Path

import numpy as np
from PIL import Image, ImageFile

import ellipse_wallpaper as ew

UHD = (3840, 2160)
MAX_BYTES = 4_900_000


def encode(rgb, limit=MAX_BYTES):
    """Preserve fine color boundaries and find the highest quality under the cap."""
    frame = Image.fromarray(np.rint(rgb * 255).astype(np.uint8))
    # With very noisy images Pillow's default buffer may be smaller than
    # the full progressive JPEG. Restore the process-wide setting afterwards.
    previous = ImageFile.MAXBLOCK
    try:
        ImageFile.MAXBLOCK = max(previous, 4 * frame.width * frame.height + 65536)
        for quality in range(100, 0, -1):
            f = io.BytesIO()
            frame.save(f, "JPEG", quality=quality, subsampling=0, optimize=True, progressive=True)
            if f.tell() <= limit:
                return f.getvalue(), quality
    finally:
        ImageFile.MAXBLOCK = previous
    raise ValueError("The JPEG cannot fit the byte limit.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scene", type=Path, help="A .npz scene or a Moonbloom ZIP")
    p.add_argument("-o", "--output", type=Path, default=Path("Moonbloom-4K-X.jpg"))
    args = p.parse_args()
    if args.output.suffix.lower() not in {".jpg", ".jpeg"} or args.output.exists():
        p.error("Choose a new .jpg or .jpeg path.")
    ew.set_num_threads(min(12, ew.get_num_threads()))
    ellipses, canvas = ew.open_scene(args.scene)
    print(f"Drawing {len(ellipses):,} ellipses at 3840 × 2160 (center crop for non-16:9 scenes).")
    rgb = ew.render(ellipses, canvas, UHD, cover=True)
    jpg, quality = encode(rgb)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("xb") as f:
        f.write(jpg)
    print(f"{args.output} • {len(jpg):,} bytes • JPEG quality {quality}, 4:4:4")


if __name__ == "__main__":
    main()

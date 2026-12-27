"""Package a verified release of the Moonbloom scene, separate from the reference images."""

import argparse
import zipfile
from pathlib import Path

import ellipse_wallpaper as ew
import verify_native


def package(scene, destination):
    """Pack a numeric scene and the exact source files next to this script."""
    if scene.suffix.lower() != ".npz" or destination.suffix.lower() != ".zip":
        raise ValueError("Expected an input .npz and output .zip.")
    verify_native.count(verify_native.load(scene))
    root = Path(__file__).resolve().parent
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as stream:
        ew.save_bundle(stream, scene)
    with zipfile.ZipFile(destination, "a", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in ("MATH.md", "verify_native.py", "export_4k.py"):
            archive.write(root / name, name)
    with zipfile.ZipFile(destination) as archive:
        bad = archive.testzip()
        if bad is not None:
            raise ValueError(f"Archive failed CRC check: {bad}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    package(args.scene, args.destination)

"""Offline regression tests. Run with: python3 -m unittest -v"""

import gzip
import io
import subprocess
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import ellipse_wallpaper as ew
from export_4k import encode


class TestEllipses(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ew.set_num_threads(min(4, ew.get_num_threads()))
        cv2.setNumThreads(2)

    def test_pixel_formula(self):
        e = np.array(
            [
                [2.2, 1.1, 3.8, 2.5, -0.14, 0.6, 0.9, 0.15, 0.1],
                [3.1, 0.75, 0.8, 0.45, 0.55, 1.2, 0.1, 0.1, 0.9],
            ],
            np.float32,
        )
        for w, h in [(7, 5), (14, 10)]:
            # Independent reference: dense, float64, no stripe or bounding box.
            yy, xx = np.indices((h, w), dtype=np.float64)
            yy, xx = (yy + 0.5) * 5 / h - 0.5, (xx + 0.5) * 7 / w - 0.5
            weights = []
            for x, y, sx, sy, k, amp, *_ in e:
                q = ((xx - x - k * (yy - y)) / sx) ** 2 + ((yy - y) / sy) ** 2
                weights.append(amp * np.maximum(0, np.exp(-0.5 * q) - np.exp(-8.0)))
            wt = np.stack(weights, axis=-1)
            expected = (wt @ e[:, 6:]) / wt.sum(axis=-1, keepdims=True)
            actual = ew.render(e, (7, 5), (w, h))
            np.testing.assert_allclose(expected, actual, atol=1e-6, rtol=0)

    def test_scene_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            y, x = np.mgrid[:65, :103]
            target = np.stack([0.5 + 0.4 * np.sin(x / 5.3 + y / 7), y / 71, x / 103], axis=2).astype(
                "f"
            )
            target[(x - 70) ** 2 + (y - 44) ** 2 < 13**2] = [0.96, 0.2, 0.68]
            e = ew.fit(target, 2643, 16)
            path = Path(d) / "test.npz"
            ew.atomic_write(path, ew.save_scene, e, (103, 65))
            with np.load(path, allow_pickle=False) as data:
                self.assertEqual(set(data.files), {"canvas", "version", *ew.FIELDS})
                for name in ew.FIELDS:
                    self.assertEqual(data[name].shape, (2643,))
            original, size = ew.load_scene(path)
            self.assertEqual(size, (103, 65))
            path.unlink()
            rgb = ew.render(original, size, size)
            self.assertGreater(-10 * np.log10(np.mean((rgb - target) ** 2)), 41.0)
            crop = ew.render(original, size, (91, 65), cover=True)
            np.testing.assert_array_equal(crop, rgb[:, 6:-6])
            for dims, cover in [((217, 172), True), ((61, 40), True), ((33, 21), False)]:
                self.assertEqual(ew.render(original, size, dims, cover).shape, dims[::-1] + (3,))
            f = io.BytesIO()
            ew.save_csv(f, original, size)
            decoded = np.loadtxt(io.BytesIO(gzip.decompress(f.getvalue())), delimiter=",", dtype="f")
            np.testing.assert_array_equal(original, decoded)

    def test_solid_and_thin_images(self):
        for w, h, n in [(1, 1, 1), (1, 93, 35), (96, 1, 43), (37, 18, 4)]:
            target = np.full((h, w, 3), [0.97, 0.36, 0.16], np.float32)
            e = ew.fit(target, n, 5)
            self.assertEqual(e.shape, (n, 9))
            np.testing.assert_allclose(ew.render(e, (w, h), (w, h)), target, atol=2e-6)

    def test_inputs(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "grayscale.jpg"
            exif = Image.Exif()
            exif[274] = 6
            Image.new("L", (50, 94), 135).save(path, exif=exif)
            decoded = ew.read_image(path, "#000000")
            self.assertEqual(decoded.size, (94, 50))
            self.assertEqual(decoded.mode, "RGB")
            path = Path(d) / "alpha.png"
            Image.new("RGBA", (23, 32), (0, 0, 0, 0)).save(path)
            rgb = ew.read_image(path, (200, 20, 255))
            self.assertEqual(rgb.getpixel((2, 3)), (200, 20, 255))
            target = ew.make_target(rgb, (50, 70), "off", 2)
            self.assertEqual(target.shape, (70, 50, 3))
            self.assertEqual(ew.scaled((768, 1344), 3840), (2194, 3840))

    def test_png_channels_and_depth(self):
        rgb = np.array([[[0.1, 0.5, 0.88], [1.0, 0.0, 0.2]]], np.float32)
        for bits, dtype in [(8, np.uint8), (16, np.uint16)]:
            f = io.BytesIO()
            ew.save_png(f, rgb, bits, 2)
            decoded = cv2.imdecode(np.frombuffer(f.getvalue(), np.uint8), cv2.IMREAD_UNCHANGED)
            self.assertEqual(decoded.dtype, dtype)
            np.testing.assert_array_equal(decoded[:, :, ::-1], np.rint(rgb * np.iinfo(dtype).max))

    def test_standalone_archive_and_protected_source(self):
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            original = folder / "Example image.png"
            Image.new("RGB", (61, 43), (22, 70, 227)).save(original)
            initial = original.read_bytes()
            tool = [sys.executable, ew.__file__, str(original)]
            bad = subprocess.run(
                tool + ["--force", "-o", str(original)], check=False, capture_output=True
            )
            self.assertNotEqual(bad.returncode, 0)
            self.assertEqual(original.read_bytes(), initial)
            subprocess.run(
                tool
                + ["--size", "170x120", "--passes", "6", "--detail", "off", "--threads", "1", "--pack"],
                cwd=d,
                check=True,
                capture_output=True,
            )
            original.unlink()
            scene = folder / "Example image.ellipses.npz"
            scene.unlink()
            pack = folder / "Example image.ellipses.zip"
            with zipfile.ZipFile(pack) as archive:
                self.assertEqual(
                    set(archive.namelist()),
                    {"artwork.npz", "ellipse_wallpaper.py", "__main__.py", "START.txt", "LICENSE"},
                )
            subprocess.run(
                [sys.executable, str(pack), "-o", "copy.png"], cwd=d, check=True, capture_output=True
            )
            self.assertEqual(
                (folder / "Example image.ellipses.png").read_bytes(), (folder / "copy.png").read_bytes()
            )

    def test_priority_controls_the_base_budget(self):
        flat = np.full((128, 256, 3), 0.5, dtype=np.float32)
        emphasis = np.ones((128, 256), dtype=np.float32)
        emphasis[:, :128] = 2
        nx, ny, offsets, _ = ew.layout(flat, 8192, emphasis)
        counts = np.diff(offsets).reshape(ny, nx)
        self.assertEqual(counts.sum(), 8192)
        self.assertGreater(counts[:, : nx // 2].sum(), counts[:, nx // 2 :].sum())
        for invalid in (emphasis[:17], emphasis * 0, emphasis * np.nan):
            with self.assertRaises(ValueError):
                ew.layout(flat, 8192, invalid)

    def test_bounded_full_chroma_jpeg(self):
        from PIL.JpegImagePlugin import get_sampling

        a = np.random.default_rng(129).random((128, 224, 3), dtype=np.float32)
        data, q = encode(a, 75_000)
        self.assertLessEqual(len(data), 75_000)
        self.assertLess(q, 100)
        with Image.open(io.BytesIO(data)) as im:
            self.assertEqual(im.size, (224, 128))
            self.assertEqual(get_sampling(im), 0)
            self.assertFalse(im.getexif())

    def test_corrupt_scene(self):
        with self.assertRaises(ValueError):
            ew.render(np.array([[0, 0, 1.0, 1.0, 0.1, 0.2, 1, 1, 1]], np.float32), (8, 9), (8, 9))
        f = io.BytesIO()
        ew.save_scene(f, np.zeros((10, 9), np.float32), (60, 60))
        f.seek(0)
        with self.assertRaises(ValueError):
            ew.load_scene(f)


if __name__ == "__main__":
    unittest.main()

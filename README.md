# Moonbloom

**10,000,000 colored ellipses. 7,680 × 4,320 pixels.** A Python renderer that turns a table of soft ellipses into a picture, and a fitter that builds a new table from your own image.

[![Two pink cherry trees glowing beside a pond under a full moon](assets/moonbloom.jpg)](https://github.com/ChetasLua/moonbloom/releases/download/v1.0.0/Moonbloom-8K.png)

[**Runnable scene** · 283 MiB](https://github.com/ChetasLua/moonbloom/releases/download/v1.0.0/Moonbloom-8K.zip) · [8K PNG](https://github.com/ChetasLua/moonbloom/releases/download/v1.0.0/Moonbloom-8K.png) · [4K PNG](https://github.com/ChetasLua/moonbloom/releases/download/v1.0.0/Moonbloom-4K.png) · [4K JPEG](https://github.com/ChetasLua/moonbloom/releases/download/v1.0.0/Moonbloom-4K-X.jpg) · [Checksums](https://github.com/ChetasLua/moonbloom/releases/download/v1.0.0/SHA256SUMS.txt)

## Render it offline

Download **Moonbloom-8K.zip** using the link above, not GitHub's source-code ZIP. In a Python 3.10+ environment (tested on 3.13), run these commands in the download folder:

```sh
python3 -m pip install numpy numba Pillow
python3 Moonbloom-8K.zip -o rebuilt.png
```

No extraction required. After setup you can disconnect from the network. The renderer runs on the CPU with no API key, model weights, source picture or GPU. Allow a few GB of free RAM. For a smaller output, add `--long-edge 3840`. For a 16-bit PNG, install `opencv-python-headless` and add `--bits 16`.

**What's in the ZIP?** The code and a numeric scene called `artwork.npz`, not a hidden PNG. Each ellipse has a center, two scales, shear, weight and RGB color. The table stores the picture as geometry and color, so it is much larger than a JPEG. The code alone cannot reconstruct this particular picture without those numbers.

## Look closer

![Actual-size samples of luminous cherry petals and the cratered moon, side by side](assets/details.jpg)

The moon is 984 pixels across. **1,099,937** ellipse centers fall inside it. The fitter places more shapes around the craters, petals and fine twigs than in the smooth sky. After five passes it allocates the final 1.6 million shapes to the largest weighted errors.

This is a **fitted reconstruction**, not a scene invented by equations alone. The 16:9 reference and detail studies were made with OpenAI ImageGen from a portrait composition. The preparation stage used Real-ESRGAN and multiscale blending. The final render uses only the ellipse table. The two JPEGs displayed in this README are documentation, never renderer inputs.

[Read the math](MATH.md) · [Inspect the independent verifier](verify_native.py) · [See the scene-specific fitting code](refit_moonbloom.py)

## Try your own image

Clone the repository and use a virtual environment. On Windows use `.venv\Scripts\activate` for activation and `python` in place of `python3`.

```sh
git clone https://github.com/ChetasLua/moonbloom.git
cd moonbloom
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt

# Quick offline example using the small README preview
python3 ellipse_wallpaper.py assets/moonbloom.jpg --long-edge 960 -n 120000 --passes 12 --pack -o study.png
python3 study.zip -o replay.png
```

Replace the example path with a photo or illustration. A new fit writes a PNG and an editable numeric `.npz`. Add `--pack` to build a self-rendering ZIP. The CLI refuses to replace existing outputs unless you specify `--force`.

```sh
# Preserve proportions; fit at 4K along the longer edge
python3 ellipse_wallpaper.py photo.jpg --long-edge 3840 -n 3000000 -o wallpaper.png

# Fit an 8K desktop scene, center-cropping to 16:9 if necessary
python3 ellipse_wallpaper.py landscape.jpg --size 7680x4320 -n 10000000 --passes 128 --pack -o desktop.png

# Draw a full-chroma UHD JPEG under 4.9 MB from a saved scene
python3 export_4k.py desktop.npz -o share.jpg
```

Fitting defaults to model-free processing. Optional `--detail fast`, `best` or `auto` can use PyTorch and download checksum-verified Real-ESRGAN weights. Your images stay local. Run `python3 ellipse_wallpaper.py --help` for other options, including CSV export and CPU thread limits.

## Check the result

From the cloned repository, put the runnable scene in the current directory. This path reads the ZIP as data without executing its bundled Python code.

```sh
python3 ellipse_wallpaper.py Moonbloom-8K.zip -o my-render.png
python3 verify_native.py Moonbloom-8K.zip my-render.png
python3 -m unittest -v
```

The verifier checks that all 10 million ellipses have nonzero weight somewhere on the canvas. It also computes 94 pixels separately in double precision, including points on the lunar rim and in the blossoms. See [MATH.md](MATH.md) for the exact formula.

<details>
<summary>Optional: repeat the full 128-pass fit from the generated studies</summary>

The [separate input pack](https://github.com/ChetasLua/moonbloom/releases/download/v1.0.0/Moonbloom-Refit-Inputs.zip) contains the five generated PNG studies. These are only for fitting, not rendering. The original portrait is not included. This route needs several GB of scratch space, more time and two public Real-ESRGAN models. The program checks the input files before processing.

```sh
python3 -m pip install -r requirements-refit.txt
python3 -m zipfile -e Moonbloom-Refit-Inputs.zip references
python3 refit_moonbloom.py references refit
python3 build_demo.py refit/Moonbloom-8K.npz my-scene.zip
```

Choose a new directory for each run. Add `--prepare-only` to stop before optimization. A fresh fit can differ across platforms; use the released numeric scene to reproduce the distributed artwork.

</details>

## Credits and license

Inspired by [Shridhar's ellipse reconstruction](https://gist.github.com/shridharathi/c13dab76609d0eb8d2bf0cfd375f6d8f). This is an independent implementation with a different scene format and fitting algorithm. The optional enhancement step uses [Real-ESRGAN](https://github.com/xinntao/Real-ESRGAN).

The source code and documentation are [MIT licensed](LICENSE). The sample artwork, its fitted scene data and third-party model weights are separate from the code license. No model weights are included.

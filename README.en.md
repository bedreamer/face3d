# face3d — one frontal photo → a 3D face mesh

[简体中文](README.md) | English

**Feed it one frontal face photo, get a textured 3D face mesh** — `OBJ` / `GLB` / `BLEND` in a single run.
`model.blend` opens with a double click. CPU only, a few seconds, reproducible, with an honest error budget.

> **Who is it for**: you have a single frontal photo (no depth camera, no multi-view rig) but want a
> **textured face mesh you can open in Blender** — for a 3D avatar, a base for rigging, a render asset,
> or just to see your photo as a model. No PyTorch, no licensed 3DMM files, no GPU:
> `pip install` four common packages + two small official models is all it takes.

![Four-view render](docs/images/preview_views.jpg)

---

## Contents

- [Gallery](#gallery)
- [Quick start](#quick-start)
- [Output files](#output-files)
- [Opening in Blender](#opening-in-blender)
- [How it works](#how-it-works)
- [Accuracy and limits](#accuracy-and-limits)
- [Options](#options)
- [Tests](#tests)
- [Layout](#layout)
- [Engineering notes](#engineering-notes)
- [License](#license)

---

## Gallery

| | |
|---|---|
| ![input](docs/images/sample_face.jpg) **① Input**: one 1024×1024 frontal photo | ![geometry](docs/images/preview_geometry.jpg) **② Geometry** (no texture) |
| ![drawing](docs/images/drawing_three_view.jpg) **③ Three-view drawing** (mm, dimensioned) | ![blender](docs/images/blender_render.jpg) **④ Rendered from `model.blend` in Blender** |
| ![measure](docs/images/measure_annotated.jpg) **⑤ Measured dimensions** (478 landmarks + table) | ![depth](docs/images/measure_depth.jpg) **⑥ Depth map / midline profile / cross-sections** |
| ![reproject](docs/images/verify_reproject.jpg) **⑦ Re-projection check**: photo / render / diff | ![crosscheck](docs/images/verify_crosscheck.jpg) **⑧ Independent depth cross-check** (Pearson 0.887) |

---

## Quick start

Requirements: Python ≥ 3.9, Windows / Linux / macOS. **No GPU needed.**

```bash
git clone https://github.com/bedreamer/face3d.git
cd face3d

# 1) deploy: install deps + unpack the two model assets (face3d_assets.zip ships with the repo - no network needed)
./deploy.sh          # Linux / macOS
.\deploy.ps1         # Windows PowerShell

# 2) one-shot demo on the bundled sample image
./demo.sh            # or .\demo.ps1
#    -> samples/sample_3d/{model.obj, model.mtl, model_texture.png,
#                          model.glb, model.blend, model_report.json, preview.png}

# 3) your own photo
.\run.ps1 -Image C:\pics\face.jpg -Out D:\models\alice -Preview
#   or  python face3d.py face.jpg --out out/alice --preview
```

Expected output for the bundled `samples/sample_face.png` (if the numbers match, the install is fine):

```
fit     : scale 30.658 px/cm   rotation -0.26 deg   residual 9.55 px (3.1 mm)
depth   : z = -32.920 * Z + 136.91   R2 0.9888   residual 1.92 mm
mesh    : 7257 vertices / 14368 triangles (subdiv=2)
texture : 1024x1024 atlas, 18.4% filled
sizes   : face width 148.1 mm | face height 167.3 mm | IPD 66.7 mm | nose protrusion 41.8 mm
```

### Where the model assets come from

| Order | Source | Behaviour |
|---|---|---|
| ① | `./models` already holds files that pass the **SHA-256 check** | used as is, no network |
| ② | offline pack `face3d_assets.zip` (**shipped in the repo root**; or `-Pack <path>`) | unpacked + verified |
| ③ | network download (Google GCS / GitHub raw) | only when ①② are unavailable |

The two assets are public Google MediaPipe files, **bundled in `face3d_assets.zip` at the repo root** (3.35 MB; `deploy` picks it up automatically, no network needed):

| File | Size | Source |
|---|---|---|
| `face_landmarker.task` | 3.76 MB | MediaPipe official (Google Cloud Storage) |
| `canonical_face_model.obj` | 46 KB | MediaPipe canonical face model (468 v / 898 tri, with UV) |

---

## Output files

| File | Content |
|---|---|
| `model.obj` | mesh: vertices + per-corner UV + normals, units **cm**, +X right / +Y up / +Z toward camera |
| `model.mtl` | material, `map_Kd model_texture.png` |
| `model_texture.png` | 1024×1024 UV atlas baked from the photo |
| **`model.glb`** | **glTF 2.0 binary**, units **metres**, PNG embedded — drag into Blender |
| **`model.blend`** | **native Blender scene** (auto-generated when Blender is installed; texture packed) |
| `model_report.json` | input info, fit parameters, residuals, mesh stats, 23 anthropometric measurements (mm) |
| `preview.png` | optional (`-Preview`), four-view render |

---

## Opening in Blender

| Way | How |
|---|---|
| `.blend` (simplest) | double-click `model.blend`, or File ▸ Open |
| `.glb` | drag it into the Blender window, or File ▸ Import ▸ glTF 2.0 |
| `.obj` | File ▸ Import ▸ Wavefront (.obj) — the OBJ is in cm, set Scale to 0.01 for metres |

`model.blend` is produced by importing `model.glb` into a fresh scene with headless Blender, so both match:

- 7257 vertices / 14368 triangles, size **15.07 × 10.31 × 16.72 cm**
- material `face` + packed texture `Image_0`, UV layer `UVMap`, smooth shading on

No Blender found → `.blend` is skipped silently; point to one with `-BlenderExe` or `BLENDER_EXE`.

---

## How it works

```
photo ──► 478 3D landmarks ──► similarity fit to the canonical face model ──► depth residual ──► mesh + texture ──► OBJ/GLB/BLEND
          (MediaPipe)          (scale / rotation / translation)                 (dZ)              (Loop subdiv ×2)   (UV bake)
```

1. **Landmarks**: MediaPipe FaceLandmarker → 478 3D landmarks (468 face mesh + 10 iris; z is relative depth).
2. **Fit**: least-squares similarity transform from the canonical face model (468 v / 898 tri, cm) to the landmarks
   → scale (px/cm), in-plane rotation, translation.
3. **Depth calibration**: `z_landmark = a · Z_canonical + b` regression (R² = 0.989 here).
4. **Identity residual**: `dZ = Z_detected − Z_canonical` (std 1.9 mm here), blended by `alpha`.
5. **Mesh**: canonical topology, vertices at the measured metric positions (the 468 originals stay pinned;
   Loop subdivision only adds interior vertices).
6. **Texture**: orthographic rasterisation of the front view → per-corner UV bake → export OBJ / GLB / BLEND.

Metric frame (cm): `X = Re((p − t)/w)`, `Y = −Im((p − t)/w)`, `Z = (z − b)/a`.

![pipeline](docs/images/sketch_pipeline.jpg)

---

## Accuracy and limits

| Item | Value | Status |
|---|---|---|
| In-plane XY | ±3 mm (landmark residual vs template 3.1 mm = 2.07 % of face width) | measured |
| Depth Z | ±5 mm | **learned prior, not measured** |
| Absolute scale | ±5 % (from fitting the average face template; no reference object) | assumption |
| Re-projection | luminance corr **0.957**, mean abs diff 0.193 inside the mesh | measured |
| Independent depth cross-check (DepthAnythingV2) | Pearson **0.887**, R² 0.786, Spearman 0.863 | measured |
| Shading consistency (shape-from-shading) | corr 0.670; depth scale β optimum 0.85–1.0 | measured (weak) |
| Robustness (rotate 15° / scale 60 %) | max deviation **1.6 mm** over 6 measurements | measured |
| Mesh sanity | 21480 interior edges + 144 boundary edges, no degenerate faces | measured |

**Known limits**

- **Face patch only**: hairline → chin, temple → temple. No scalp, ears, neck, hair or shoulders.
  No glasses geometry (the frame lives only in the texture).
- **Depth is a learned prior, not a measurement** — cross-checked against two independent channels, but there is no ground truth.
- **Absolute scale is an assumption** (±5 %).
- **Open surface** (144 boundary edges) — not watertight, not ready for 3D printing.
- **Pose**: assumes a roughly frontal face (orthographic). Large yaw raises the printed residual — watch it.
- **Lighting**: the texture is baked from the photo, so shading is baked into the colour.

---

## Options

| Option | Default | Meaning |
|---|---|---|
| `-Image` / positional | required | input image (jpg / png / webp, grey or with alpha) |
| `-Out` / `--out` | `<image dir>/<stem>_3d/` | output folder |
| `-Subdiv` / `--subdiv` | `2` | Loop subdivision levels 0–3 (0→898, 1→3592, 2→14368, 3→57472 tris) |
| `-Alpha` / `--alpha` | `1.0` | how much of the identity depth residual to keep (0–1) |
| `-TextureSize` / `--texture-size` | `1024` | UV atlas size |
| `-NoTexture` / `--no-texture` | off | geometry only |
| `-NoBlend` / `--no-blend` | off | skip `model.blend` |
| `-BlenderExe` / `--blender` | auto-detect | path to blender.exe / blender |
| `--no-glb` | off | skip `model.glb` |
| `-Preview` / `--preview` | off | also write `preview.png` |
| `--quiet` | off | less output |
| `--selftest` | — | run the maths self-test only (no photo needed) |

**Exit codes**: `0` ok ｜ `2` no face detected ｜ `3` model assets missing (run deploy) ｜ `4` bad image / args

---

## Tests

```bash
python tests/test_face3d.py                  # default: samples/sample_face.png
python tests/test_face3d.py path/to/face.png # or any other photo
python face3d.py --selftest                  # maths self-test, no photo needed
```

`test_face3d.py` runs the pipeline on four variants of the same face (outputs kept in `tests/_out/<case>/`):

| Case | Expectation | Measured |
|---|---|---|
| original | exit 0 | ✓ |
| rotated 15° | exit 0, measurements within 2 mm | 1.6 mm |
| scaled to 60 % | exit 0, scale re-derived (30.66 → 18.41 px/cm) | 0.5 mm |
| blank image | exit 2, clean error | ✓ |

---

## Layout

```
face3d/
├── face3d.py              main program (~900 lines, single file: detect → fit → mesh → texture → export)
├── deploy.py              deploy: deps + unpack/download assets + self-test
├── deploy.ps1 / deploy.sh entry points (Windows / Linux·macOS)
├── run.ps1 / run.sh       run a photo → model
├── demo.ps1 / demo.sh     one-shot demo on the bundled sample
├── make_pack.py           rebuild the offline asset pack face3d_assets.zip
├── face3d_assets.zip      * offline asset pack (3.35 MB): two model assets + manifest.json (sha256)
├── requirements.txt       numpy / opencv-python / scipy / mediapipe
├── tests/test_face3d.py   robustness tests
├── samples/sample_face.png  sample photo (1024×1024 frontal)
├── docs/
│   ├── ENGINEERING.md     assumptions H1–H6, constraints, route comparison, failure log, sensitivity
│   └── images/            images used by the READMEs
├── LICENSE (MIT)
└── CHANGELOG.md
```

---

## Engineering notes

Everything about the method, the assumptions, the constraints, the routes that were compared, the bugs that
were hit, the sensitivity table and the list of unverified items lives in
**[docs/ENGINEERING.md](docs/ENGINEERING.md)** (Chinese; the numbers and tables are language independent).

---

## License

[MIT](LICENSE)

The model assets (`face_landmarker.task` / `canonical_face_model.obj`) come from Google MediaPipe and
remain under their respective licenses.

#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
face3d.py - reconstruct a 3D face mesh from ONE frontal photo.

    python face3d.py face.png                 -> ./face_3d/model.obj ...
    python face3d.py face.png --out D:\\res    -> D:\\res\\model.obj ...
    python face3d.py --selftest               -> verify the maths on synthetic data

Pipeline
    1. MediaPipe FaceLandmarker  -> 478 3D landmarks (468 face mesh + 10 iris)
    2. least-squares similarity fit of the MediaPipe canonical face model
       (468 v / 898 tri, cm) to those landmarks
       -> scale (px/cm), in-plane rotation, translation
    3. depth channel calibration:  z_landmark = a * Z_canonical + b
    4. identity depth residual  dZ = Z_detected - Z_canonical   (blended by alpha)
    5. mesh = canonical topology with vertices at the measured metric positions
       (the 468 original vertices stay pinned; Loop subdivision adds interior
        vertices so the surface is smooth)
    6. UV texture baked from the photo, OBJ + MTL + PNG exported

Output files (default directory: <image dir>/<stem>_3d/)
    model.obj  model.mtl  model_texture.png  model_report.json  [preview.png]

Exit codes: 0 ok | 2 no face found | 3 assets missing (run deploy) | 4 bad input
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys

import numpy as np
import cv2

# silence the MediaPipe / LiteRT INFO spam on stderr (must be set before import)
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GRPC_VERBOSITY", "ERROR")

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.environ.get("FACE3D_MODELS", os.path.join(HERE, "models"))
LANDMARK_MODEL = os.path.join(MODELS_DIR, "face_landmarker.task")
TEMPLATE_OBJ = os.path.join(MODELS_DIR, "canonical_face_model.obj")

N_CANON = 468          # vertices of the canonical face model
N_TOTAL = 478          # landmarks returned by the landmark model

# landmark indices used for the reported measurements
IDX = dict(
    trichion=10, menton=152, gonion_l=172, gonion_r=397, temple_l=103, temple_r=332,
    cheek_l=234, cheek_r=454, iris_l=468, iris_r=473,
    eye_out_l=33, eye_in_l=133, eye_out_r=263, eye_in_r=362,
    lid_top_l=159, lid_bot_l=145, lid_top_r=386, lid_bot_r=374,
    nasion=168, pronasale=1, subnasale=2,
    alar_l=129, alar_r=358, cheilion_l=61, cheilion_r=291,
    lip_top=0, lip_bot=17, stomion_up=13, stomion_lo=14,
)


class FaceError(Exception):
    """fatal, user-facing error (carries an exit code)"""

    def __init__(self, msg: str, code: int = 1):
        super().__init__(msg)
        self.code = code


# --------------------------------------------------------------------------- #
# geometry helpers
# --------------------------------------------------------------------------- #
def rasterize(p2, depth, faces, w, h):
    """Orthographic z-buffer rasterisation.

    p2    : (N,2) pixel coordinates (x right, y down)
    depth : (N,)  larger value = closer to the camera
    faces : (M,3) vertex indices
    returns zmap (h,w) (-inf = empty), tri (h,w) int (-1 = empty), bary (h,w,3)
    """
    zmap = np.full((h, w), -np.inf, dtype=np.float64)
    tri = np.full((h, w), -1, dtype=np.int32)
    bary = np.zeros((h, w, 3), dtype=np.float32)
    x = p2[:, 0]
    y = p2[:, 1]
    for k in range(len(faces)):
        i0, i1, i2 = faces[k]
        x0, y0, x1, y1, x2, y2 = x[i0], y[i0], x[i1], y[i1], x[i2], y[i2]
        minx = max(int(np.floor(min(x0, x1, x2))), 0)
        maxx = min(int(np.ceil(max(x0, x1, x2))), w - 1)
        miny = max(int(np.floor(min(y0, y1, y2))), 0)
        maxy = min(int(np.ceil(max(y0, y1, y2))), h - 1)
        if minx > maxx or miny > maxy:
            continue
        den = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(den) < 1e-12:
            continue
        gx, gy = np.meshgrid(np.arange(minx, maxx + 1) + 0.5, np.arange(miny, maxy + 1) + 0.5)
        w0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) / den
        w1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) / den
        w2 = 1.0 - w0 - w1
        inside = (w0 >= -1e-6) & (w1 >= -1e-6) & (w2 >= -1e-6)
        if not inside.any():
            continue
        z = w0 * depth[i0] + w1 * depth[i1] + w2 * depth[i2]
        sub = zmap[miny:maxy + 1, minx:maxx + 1]
        upd = inside & (z > sub)
        if not upd.any():
            continue
        sub[upd] = z[upd]
        tri[miny:maxy + 1, minx:maxx + 1][upd] = k
        b = bary[miny:maxy + 1, minx:maxx + 1]
        b[upd, 0] = w0[upd]
        b[upd, 1] = w1[upd]
        b[upd, 2] = w2[upd]
    return zmap, tri, bary


def vertex_normals(v, f):
    n = np.zeros_like(v, dtype=np.float64)
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    fn = np.cross(b - a, c - a)
    for j in range(3):
        np.add.at(n, f[:, j], fn)
    ln = np.linalg.norm(n, axis=1, keepdims=True)
    ln[ln == 0] = 1.0
    return n / ln


def loop_subdivide(v, f, uvc=None):
    """One Loop subdivision step; original vertices stay pinned.
    uvc: (M,3,2) per-corner uv -> subdivided the same way (per corner)."""
    v = np.asarray(v, dtype=np.float64)
    nv = len(v)
    edges = {}
    for tri_ in f:
        for a, b in ((tri_[0], tri_[1]), (tri_[1], tri_[2]), (tri_[2], tri_[0])):
            edges.setdefault((min(a, b), max(a, b)), None)
    edge_list = list(edges.keys())
    mid_index = {e: nv + i for i, e in enumerate(edge_list)}
    mid = np.array([0.5 * (v[a] + v[b]) for a, b in edge_list])
    v2 = np.vstack([v, mid])
    f2, uv2 = [], []
    for k in range(len(f)):
        a, b, c = f[k]
        ab = mid_index[(min(a, b), max(a, b))]
        bc = mid_index[(min(b, c), max(b, c))]
        ca = mid_index[(min(c, a), max(c, a))]
        f2 += [[a, ab, ca], [ab, b, bc], [ca, bc, c], [ab, bc, ca]]
        if uvc is not None:
            ua, ub, uc = uvc[k]
            uab, ubc, uca = 0.5 * (ua + ub), 0.5 * (ub + uc), 0.5 * (uc + ua)
            uv2 += [[ua, uab, uca], [uab, ub, ubc], [uca, ubc, uc], [uab, ubc, uca]]
    f2 = np.array(f2, dtype=np.int32)
    uv2 = np.array(uv2) if uvc is not None else None
    return v2, f2, uv2


# --------------------------------------------------------------------------- #
# assets
# --------------------------------------------------------------------------- #
def load_template(path=TEMPLATE_OBJ):
    """Parse the MediaPipe canonical face model (obj)."""
    v, vt, f, ft = [], [], [], []
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        for line in fh:
            if line.startswith("v "):
                v.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("vt "):
                vt.append([float(x) for x in line.split()[1:3]])
            elif line.startswith("f "):
                vi, ti = [], []
                for tok in line.split()[1:]:
                    parts = tok.split("/")
                    vi.append(int(parts[0]) - 1)
                    ti.append(int(parts[1]) - 1 if len(parts) > 1 and parts[1] else -1)
                f.append(vi)
                ft.append(ti)
    v = np.array(v, dtype=np.float64)
    vt = np.array(vt, dtype=np.float64)
    f = np.array(f, dtype=np.int32)
    ft = np.array(ft, dtype=np.int32)
    if len(v) != N_CANON:
        raise FaceError("template %s has %d vertices, expected %d" % (path, len(v), N_CANON), 3)
    return v, f, vt[ft]


def check_assets():
    missing = [p for p in (LANDMARK_MODEL, TEMPLATE_OBJ) if not os.path.exists(p)]
    if missing:
        raise FaceError(
            "missing model assets:\n  " + "\n  ".join(missing) +
            "\nrun the deploy script first (deploy.ps1 / deploy.py)", 3)


# --------------------------------------------------------------------------- #
# landmarks
# --------------------------------------------------------------------------- #
@contextlib.contextmanager
def _quiet_stderr():
    """Redirect fd 2 to /dev/null (the MediaPipe/LiteRT C++ layer logs INFO lines there)."""
    try:
        saved = os.dup(2)
        devnull = os.open(os.devnull, os.O_WRONLY)
    except Exception:
        yield
        return
    try:
        os.dup2(devnull, 2)
        yield
    finally:
        os.dup2(saved, 2)
        os.close(devnull)
        os.close(saved)


def detect_landmarks(rgb, model_path=LANDMARK_MODEL, min_conf=0.3, verbose=False):
    """Run MediaPipe FaceLandmarker. Returns (landmarks (478,5) normalised, face count)."""
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mtp
        from mediapipe.tasks.python import vision
    except Exception as exc:                                   # pragma: no cover
        raise FaceError("mediapipe is not installed (%s). Run the deploy script." % exc, 3)

    h, w = rgb.shape[:2]
    image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
    opts = vision.FaceLandmarkerOptions(
        base_options=mtp.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.IMAGE,
        num_faces=5,
        min_face_detection_confidence=min_conf,
        min_face_presence_confidence=min_conf,
        min_tracking_confidence=min_conf,
    )
    with (contextlib.nullcontext() if verbose else _quiet_stderr()):
        with vision.FaceLandmarker.create_from_options(opts) as det:
            res = det.detect(image)

    if not res.face_landmarks:
        return None, 0

    faces = []
    for lm in res.face_landmarks:
        arr = np.array([[p.x, p.y, p.z, p.visibility, p.presence] for p in lm], dtype=np.float64)
        # normalised -> pixel units (z is normalised by image width, same as x)
        arr[:, 0] *= w
        arr[:, 1] *= h
        arr[:, 2] *= w
        faces.append(arr)
    if len(faces) > 1:                                        # keep the biggest face
        def area(a):
            return (a[:, 0].max() - a[:, 0].min()) * (a[:, 1].max() - a[:, 1].min())
        faces.sort(key=area, reverse=True)
    return faces[0], len(faces)


# --------------------------------------------------------------------------- #
# fitting
# --------------------------------------------------------------------------- #
def fit_frame(lm, canon_v):
    """Fit the canonical template to the detected landmarks.

    lm       : (N,3) pixel x, y and relative depth z
    canon_v  : (468,3) template vertices in cm (Y up, Z toward camera)

    Returns a dict with the similarity parameters and metric coordinates.
    """
    n = N_CANON
    src = canon_v[:, 0] + 1j * (-canon_v[:, 1])      # template, Y-up -> image Y-down
    dst = lm[:n, 0] + 1j * lm[:n, 1]
    a_mat = np.stack([src, np.ones(n)], 1)
    sol, *_ = np.linalg.lstsq(a_mat, dst, rcond=None)
    w, t = sol[0], sol[1]
    scale = abs(w)
    if scale <= 1e-9:
        raise FaceError("degenerate similarity fit (scale=0)", 2)
    ang = math.degrees(math.atan2(w.imag, w.real))
    res2d = np.abs(w * src + t - dst)

    # metric coordinates of every landmark in the upright template frame (cm)
    uv = (dst - t) / w                               # complex: X + i*(-Y)
    mx, my = uv.real, -uv.imag

    # depth channel calibration: z_pixel = slope * Z_canon + intercept
    az = np.stack([canon_v[:, 2], np.ones(n)], 1)
    coef, *_ = np.linalg.lstsq(az, lm[:n, 2], rcond=None)
    slope, intercept = float(coef[0]), float(coef[1])
    depth_ok = slope < 0 and abs(slope) / scale > 0.3
    if depth_ok:
        z_det = (lm[:n, 2] - intercept) / slope
        z_fit = az @ coef
        r2z = 1.0 - float(np.var(lm[:n, 2] - z_fit) / max(np.var(lm[:n, 2]), 1e-12))
        z_res_std = float(np.std(lm[:n, 2] - z_fit))
    else:                                            # fall back to template depth only
        z_det = canon_v[:, 2].copy()
        r2z, z_res_std = float("nan"), float("nan")

    return dict(w=w, t=t, scale=float(scale), rotation_deg=float(ang),
                res2d=res2d, x=mx, y=my, z_det=z_det, slope=slope, intercept=intercept,
                r2z=float(r2z), z_res_std=z_res_std, depth_ok=bool(depth_ok))


def to_metric(lm_all, fit, canon_v):
    """Metric coordinates (cm) for all 478 landmarks."""
    n_all = len(lm_all)
    out = np.zeros((n_all, 3))
    dst = lm_all[:, 0] + 1j * lm_all[:, 1]
    uv = (dst - fit["t"]) / fit["w"]
    out[:, 0] = uv.real
    out[:, 1] = -uv.imag
    z = lm_all[:, 2]
    if fit["depth_ok"]:
        out[:, 2] = (z - fit["intercept"]) / fit["slope"]
    else:                                            # template depth for the 468, 0 beyond
        out[:N_CANON, 2] = canon_v[:, 2]
    return out


# --------------------------------------------------------------------------- #
# mesh + texture
# --------------------------------------------------------------------------- #
def build_mesh(fit, canon_v, canon_f, uvc0, alpha=1.0, subdiv=2):
    z = canon_v[:, 2] + alpha * (fit["z_det"] - canon_v[:, 2])
    v = np.stack([fit["x"], fit["y"], z], 1)
    verts, faces, uvc = v, canon_f, uvc0
    for _ in range(max(0, subdiv)):
        verts, faces, uvc = loop_subdivide(verts, faces, uvc)
    return verts, faces, uvc


def bake_texture(rgb, p2, depth, faces, uvc0, tex_size=1024):
    """Rasterise the front view and bake the photo colours into the UV atlas."""
    h, w = rgb.shape[:2]
    zmap, tri, bary = rasterize(p2, depth, faces, w, h)
    cov = tri >= 0
    tex = np.zeros((tex_size, tex_size, 3), np.uint8)
    filled = np.zeros((tex_size, tex_size), bool)
    if cov.any():
        ys, xs = np.nonzero(cov)
        t = tri[ys, xs]
        b = bary[ys, xs]
        uv = (b[:, 0:1] * uvc0[t][:, 0] + b[:, 1:2] * uvc0[t][:, 1] + b[:, 2:3] * uvc0[t][:, 2])
        tx = np.clip((uv[:, 0] * (tex_size - 1)).astype(int), 0, tex_size - 1)
        ty = np.clip(((1 - uv[:, 1]) * (tex_size - 1)).astype(int), 0, tex_size - 1)
        tex[ty, tx] = rgb[ys, xs]
        filled[ty, tx] = True
    coverage = float(cov.mean())
    if filled.any() and not filled.all():
        from scipy.ndimage import distance_transform_edt
        idx = distance_transform_edt(~filled, return_distances=False, return_indices=True)
        tex = tex[idx[0], idx[1]]
    return tex, coverage, float(filled.mean())


def write_obj(path, v, f, uvc, vn):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("# 3D face mesh reconstructed from a single frontal photo (face3d.py)\n")
        fh.write("# units: cm ; +X right, +Y up, +Z toward camera ; origin = face centre\n")
        fh.write("# %d vertices, %d triangles\n" % (len(v), len(f)))
        fh.write("mtllib model.mtl\no face\n")
        for p in v:
            fh.write("v %.4f %.4f %.4f\n" % tuple(p))
        for k in range(len(f)):
            for j in range(3):
                fh.write("vt %.5f %.5f\n" % tuple(uvc[k, j]))
        for n in vn:
            fh.write("vn %.4f %.4f %.4f\n" % tuple(n))
        fh.write("usemtl face\ns 1\n")
        for k in range(len(f)):
            a, b, c = f[k] + 1
            ta, tb, tc = 3 * k + 1, 3 * k + 2, 3 * k + 3
            fh.write("f %d/%d/%d %d/%d/%d %d/%d/%d\n" % (a, ta, a, b, tb, b, c, tc, c))


def write_mtl(path):
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("newmtl face\nKa 0.25 0.25 0.25\nKd 1.0 1.0 1.0\nKs 0.05 0.05 0.05\n"
                 "Ns 10\nillum 2\nmap_Kd model_texture.png\n")


def write_glb(path, v, f, uvc, vn, tex_png_bytes):
    """Write a glTF 2.0 binary (.glb) - opens directly in Blender (glTF importer).

    v     : (N,3) vertices in **cm**   -> stored in metres (cm/100), as the glTF spec requires
    f     : (M,3) triangle indices
    uvc   : (M,3,2) per-corner uv (OBJ convention, v up) -> flipped to glTF (v down)
    vn    : (N,3) vertex normals
    tex_png_bytes : PNG file content, embedded in the binary buffer
    """
    import struct

    v = np.asarray(v, dtype=np.float64) / 100.0          # cm -> m

    # glTF attributes are per-vertex -> split vertices where the uv differs
    key_to_idx = {}
    pos, nrm, uv, idx = [], [], [], []
    for k in range(len(f)):
        for j in range(3):
            vi = int(f[k, j])
            u, vv = float(uvc[k, j, 0]), float(uvc[k, j, 1])
            key = (vi, round(u, 6), round(vv, 6))
            gi = key_to_idx.get(key)
            if gi is None:
                gi = len(pos)
                key_to_idx[key] = gi
                pos.append(v[vi])
                nrm.append(vn[vi])
                uv.append((u, 1.0 - vv))                  # OBJ v-up -> glTF v-down
            idx.append(gi)
    pos = np.asarray(pos, dtype=np.float32)
    nrm = np.asarray(nrm, dtype=np.float32)
    uv = np.asarray(uv, dtype=np.float32)
    idx = np.asarray(idx, dtype=np.uint32)

    blobs, views, offset = [], [], 0

    def add_view(data, target=None):
        nonlocal offset
        pad = (-len(data)) % 4
        bv = {"buffer": 0, "byteOffset": offset, "byteLength": len(data)}
        if target is not None:
            bv["target"] = target
        views.append(bv)
        blobs.append(data + b"\x00" * pad)
        offset += len(data) + pad
        return len(views) - 1

    v_pos = add_view(pos.tobytes(), 34962)
    v_nrm = add_view(nrm.tobytes(), 34962)
    v_uv = add_view(uv.tobytes(), 34962)
    v_idx = add_view(idx.tobytes(), 34963)
    v_img = add_view(tex_png_bytes) if tex_png_bytes else None

    accessors = [
        {"bufferView": v_pos, "componentType": 5126, "count": int(len(pos)), "type": "VEC3",
         "min": [float(x) for x in pos.min(0)], "max": [float(x) for x in pos.max(0)]},
        {"bufferView": v_nrm, "componentType": 5126, "count": int(len(nrm)), "type": "VEC3"},
        {"bufferView": v_uv, "componentType": 5126, "count": int(len(uv)), "type": "VEC2"},
        {"bufferView": v_idx, "componentType": 5125, "count": int(len(idx)), "type": "SCALAR"},
    ]
    gltf = {
        "asset": {"version": "2.0", "generator": "face3d.py"},
        "scene": 0,
        "scenes": [{"nodes": [0]}],
        "nodes": [{"mesh": 0, "name": "face"}],
        "meshes": [{"name": "face", "primitives": [
            {"attributes": {"POSITION": 0, "NORMAL": 1, "TEXCOORD_0": 2},
             "indices": 3, "material": 0, "mode": 4}]}],
        "materials": [{"name": "face", "pbrMetallicRoughness": {
            "baseColorTexture": {"index": 0}, "metallicFactor": 0.0, "roughnessFactor": 0.85},
            "doubleSided": True}],
        "samplers": [{"magFilter": 9729, "minFilter": 9987, "wrapS": 33071, "wrapT": 33071}],
        "accessors": accessors,
        "bufferViews": views,
        "buffers": [{"byteLength": offset}],
    }
    if v_img is not None:
        gltf["images"] = [{"bufferView": v_img, "mimeType": "image/png"}]
        gltf["textures"] = [{"sampler": 0, "source": 0}]
    else:                                    # geometry only -> drop the texture references
        gltf["materials"][0]["pbrMetallicRoughness"].pop("baseColorTexture")
        gltf.pop("samplers")

    js = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    js += b" " * ((-len(js)) % 4)
    bin_blob = b"".join(blobs)
    total = 12 + 8 + len(js) + 8 + len(bin_blob)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<4sII", b"glTF", 2, total))
        fh.write(struct.pack("<II", len(js), 0x4E4F534A))     # JSON chunk
        fh.write(js)
        fh.write(struct.pack("<II", len(bin_blob), 0x004E4942))  # BIN chunk
        fh.write(bin_blob)
    return len(pos), len(idx) // 3


# --------------------------------------------------------------------------- #
# Blender .blend (optional, needs a local Blender executable)
# --------------------------------------------------------------------------- #
_BLENDER_SCRIPT = r'''
import bpy, sys
argv = sys.argv[sys.argv.index("--") + 1:]
src, dst = argv[0], argv[1]
bpy.ops.wm.read_factory_settings(use_empty=True)
if src.lower().endswith((".glb", ".gltf")):
    bpy.ops.import_scene.gltf(filepath=src)
else:
    bpy.ops.wm.obj_import(filepath=src)
meshes = [o for o in bpy.data.objects if o.type == "MESH"]
for o in meshes:
    o.name = "face"
    o.data.name = "face_mesh"
try:
    bpy.ops.file.pack_all()
except Exception as exc:
    print("pack_all skipped:", exc)
bpy.ops.wm.save_as_mainfile(filepath=dst)
nv = len(meshes[0].data.vertices) if meshes else 0
nf = len(meshes[0].data.polygons) if meshes else 0
print("FACE3D_BLEND_OK %s %d %d" % (dst, nv, nf))
'''


def find_blender(explicit=None):
    """Locate a Blender executable. Returns a path or None."""
    import glob
    import shutil as _sh
    cands = []
    if explicit:
        cands.append(explicit)
    if os.environ.get("BLENDER_EXE"):
        cands.append(os.environ["BLENDER_EXE"])
    w = _sh.which("blender") or _sh.which("blender.exe")
    if w:
        cands.append(w)
    pats = [
        r"C:\Program Files\Blender Foundation\Blender *\blender.exe",
        r"C:\Program Files (x86)\Blender Foundation\Blender *\blender.exe",
        "/Applications/Blender.app/Contents/MacOS/Blender",
        "/usr/bin/blender", "/usr/local/bin/blender", "/snap/bin/blender",
    ]
    found = []
    for p in pats:
        found += sorted(glob.glob(p))
    cands += list(reversed(found))                     # newest version first
    for c in cands:
        if c and os.path.exists(c):
            return c
    return None


def write_blend(glb_path, blend_path, blender_exe, timeout=180):
    """Import the GLB into a fresh Blender scene and save it as a .blend."""
    import subprocess
    import tempfile
    script = os.path.join(tempfile.gettempdir(), "face3d_to_blend.py")
    with open(script, "w", encoding="utf-8") as fh:
        fh.write(_BLENDER_SCRIPT)
    r = subprocess.run([blender_exe, "--background", "--factory-startup",
                        "--python", script, "--", glb_path, blend_path],
                       capture_output=True, text=True, timeout=timeout)
    ok = os.path.exists(blend_path) and r.returncode == 0
    if ok:                                   # Blender leaves a .blend1 backup when overwriting
        for junk in (blend_path + "1", blend_path + "@"):
            if os.path.exists(junk):
                try:
                    os.remove(junk)
                except OSError:
                    pass
    return ok, (r.stdout or "") + (r.stderr or "")


# --------------------------------------------------------------------------- #
# preview
# --------------------------------------------------------------------------- #
def render_view(v, f, uvc, tex, yaw=0.0, pitch=0.0, scale=22.0, size=512, light=(-0.05, 0.48, 0.88)):
    ry = np.radians(yaw)
    rp = np.radians(pitch)
    rmat = (np.array([[math.cos(ry), 0, math.sin(ry)], [0, 1, 0], [-math.sin(ry), 0, math.cos(ry)]]) @
            np.array([[1, 0, 0], [0, math.cos(rp), -math.sin(rp)], [0, math.sin(rp), math.cos(rp)]]))
    vr = v @ rmat.T
    p2 = np.stack([size / 2 + scale * vr[:, 0], size / 2 - scale * vr[:, 1]], 1)
    zmap, tri, bary = rasterize(p2, vr[:, 2], f, size, size)
    nrm = vertex_normals(vr, f)
    fi = f[np.clip(tri, 0, None)]
    n = (bary[:, :, 0:1] * nrm[fi[:, :, 0]] + bary[:, :, 1:2] * nrm[fi[:, :, 1]] +
         bary[:, :, 2:3] * nrm[fi[:, :, 2]])
    n /= np.maximum(np.linalg.norm(n, axis=2, keepdims=True), 1e-9)
    ldir = np.array(light, float)
    ldir /= np.linalg.norm(ldir)
    sh = 0.42 + 0.58 * np.clip(n @ ldir, 0, None)
    img = np.full((size, size, 3), 0.94, dtype=np.float64)
    cov = (tri >= 0) & (n[:, :, 2] > 0)
    if tex is not None and cov.any():
        t = tri[cov]
        b = bary[cov]
        uv = (b[:, 0:1] * uvc[t][:, 0] + b[:, 1:2] * uvc[t][:, 1] + b[:, 2:3] * uvc[t][:, 2])
        ts = tex.shape[0]
        tx = np.clip((uv[:, 0] * (ts - 1)).astype(int), 0, ts - 1)
        ty = np.clip(((1 - uv[:, 1]) * (ts - 1)).astype(int), 0, ts - 1)
        img[cov] = np.clip(tex[ty, tx].astype(np.float64) / 255.0 * sh[cov][:, None], 0, 1)
    elif cov.any():
        img[cov] = np.clip(np.array([0.82, 0.78, 0.74])[None, :] * sh[cov][:, None], 0, 1)
    return (img * 255).astype(np.uint8)


def write_preview(path, v, f, uvc, tex, scale=22.0):
    views = [(0, 0, "front"), (-35, 0, "three-quarter"), (-88, 0, "profile"), (0, -55, "top")]
    tiles = []
    for yaw, pitch, name in views:
        im = render_view(v, f, uvc, tex, yaw, pitch, scale=scale)
        im = cv2.cvtColor(im, cv2.COLOR_RGB2BGR)
        cv2.putText(im, name, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40, 40, 40), 2)
        tiles.append(im)
    grid = np.concatenate([np.concatenate(tiles[:2], 1), np.concatenate(tiles[2:], 1)], 0)
    cv2.imwrite(path, grid)


# --------------------------------------------------------------------------- #
# measurements
# --------------------------------------------------------------------------- #
def measure(metric_mm):
    def d(i, j):
        return float(np.linalg.norm(metric_mm[i] - metric_mm[j]))

    eye_plane = float(np.mean(metric_mm[[IDX["eye_out_l"], IDX["eye_in_l"],
                                         IDX["eye_out_r"], IDX["eye_in_r"]], 2]))
    out = {
        "face_width_bizygomatic": d(IDX["cheek_l"], IDX["cheek_r"]),
        "face_height_trichion_menton": d(IDX["trichion"], IDX["menton"]),
        "jaw_width_gonion": d(IDX["gonion_l"], IDX["gonion_r"]),
        "forehead_width": d(IDX["temple_l"], IDX["temple_r"]),
        "ipd_iris_centres": d(IDX["iris_l"], IDX["iris_r"]),
        "ipd_outer_canthi": d(IDX["eye_out_l"], IDX["eye_out_r"]),
        "eye_width_left": d(IDX["eye_out_l"], IDX["eye_in_l"]),
        "eye_width_right": d(IDX["eye_in_r"], IDX["eye_out_r"]),
        "eye_height_left": d(IDX["lid_top_l"], IDX["lid_bot_l"]),
        "eye_height_right": d(IDX["lid_top_r"], IDX["lid_bot_r"]),
        "nose_length_nasion_subnasale": d(IDX["nasion"], IDX["subnasale"]),
        "nose_width_alar": d(IDX["alar_l"], IDX["alar_r"]),
        "nose_bridge_nasion_tip": d(IDX["nasion"], IDX["pronasale"]),
        "mouth_width": d(IDX["cheilion_l"], IDX["cheilion_r"]),
        "lip_height_vermilion": d(IDX["lip_top"], IDX["lip_bot"]),
        "philtrum_length": d(IDX["subnasale"], IDX["lip_top"]),
        "chin_height": d(IDX["lip_bot"], IDX["menton"]),
        "upper_face_third": d(IDX["trichion"], IDX["nasion"]),
        "middle_face_third": d(IDX["nasion"], IDX["subnasale"]),
        "lower_face_third": d(IDX["subnasale"], IDX["menton"]),
        "nose_tip_protrusion_vs_eye_plane": float(metric_mm[IDX["pronasale"], 2] - eye_plane),
        "nose_protrusion_from_subnasale": float(metric_mm[IDX["pronasale"], 2] - metric_mm[IDX["subnasale"], 2]),
        "face_depth_span": float(metric_mm[:N_CANON, 2].max() - metric_mm[:N_CANON, 2].min()),
    }
    return {k: round(v, 1) for k, v in out.items()}


# --------------------------------------------------------------------------- #
# main pipeline
# --------------------------------------------------------------------------- #
def read_image(path):
    if not os.path.exists(path):
        raise FaceError("image not found: %s" % path, 4)
    img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FaceError("cannot decode image: %s" % path, 4)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    if img.shape[2] == 4:                                   # flatten alpha on white
        alpha = img[:, :, 3:4].astype(np.float32) / 255.0
        img = (img[:, :, :3].astype(np.float32) * alpha + 255.0 * (1 - alpha)).astype(np.uint8)
    elif img.dtype != np.uint8:
        img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def run(image_path, out_dir=None, subdiv=2, alpha=1.0, tex_size=1024,
        texture=True, preview=False, quiet=False,
        glb=True, blend=None, blender_exe=None):
    def log(*a):
        if not quiet:
            print(*a)

    check_assets()
    canon_v, canon_f, uvc0 = load_template()
    rgb = read_image(image_path)
    h, w = rgb.shape[:2]
    log("assets  : %s" % MODELS_DIR)
    log("          face_landmarker.task %d B | canonical_face_model.obj %d B"
        % (os.path.getsize(LANDMARK_MODEL), os.path.getsize(TEMPLATE_OBJ)))
    log("image   : %s  (%dx%d)" % (image_path, w, h))

    lm, n_faces = detect_landmarks(rgb, verbose=bool(os.environ.get("FACE3D_VERBOSE")))
    if lm is None:
        raise FaceError("no face detected in %s" % image_path, 2)
    if n_faces > 1:
        log("note    : %d faces detected, using the largest one" % n_faces)
    log("landmarks: %d  (3D, MediaPipe FaceLandmarker)" % len(lm))

    fit = fit_frame(lm, canon_v)
    log("fit     : scale %.3f px/cm   rotation %+.2f deg   residual %.2f px (%.1f mm)"
        % (fit["scale"], fit["rotation_deg"], fit["res2d"].mean(),
           fit["res2d"].mean() / fit["scale"] * 10))
    if fit["depth_ok"]:
        log("depth   : z = %.3f * Z + %.2f   R2 %.4f   residual %.2f mm"
            % (fit["slope"], fit["intercept"], fit["r2z"], fit["z_res_std"] / abs(fit["slope"]) * 10))
    else:
        log("depth   : WARNING depth channel unusable -> using template depth only")

    v, f, uvc = build_mesh(fit, canon_v, canon_f, uvc0, alpha=alpha, subdiv=subdiv)
    vn = vertex_normals(v, f)
    log("mesh    : %d vertices / %d triangles (subdiv=%d)" % (len(v), len(f), subdiv))

    out_dir = out_dir or os.path.join(os.path.dirname(os.path.abspath(image_path)),
                                      os.path.splitext(os.path.basename(image_path))[0] + "_3d")
    os.makedirs(out_dir, exist_ok=True)

    tex = None
    cov = 0.0
    fill = 0.0
    if texture:
        tex, cov, fill = bake_texture(rgb, lm[:N_CANON, :2], fit["z_det"] if fit["depth_ok"] else canon_v[:, 2],
                                      canon_f, uvc0, tex_size=tex_size)
        cv2.imwrite(os.path.join(out_dir, "model_texture.png"), cv2.cvtColor(tex, cv2.COLOR_RGB2BGR))
        log("texture : %dx%d atlas, %.1f%% filled" % (tex_size, tex_size, fill * 100))

    write_obj(os.path.join(out_dir, "model.obj"), v, f, uvc, vn)
    write_mtl(os.path.join(out_dir, "model.mtl"))

    # ---- glTF 2.0 binary (Blender: File > Import > glTF, or just drag & drop) ----
    glb_path = None
    if glb:
        glb_path = os.path.join(out_dir, "model.glb")
        tex_bytes = None
        if texture:
            with open(os.path.join(out_dir, "model_texture.png"), "rb") as fh:
                tex_bytes = fh.read()
        nv_gltf, nf_gltf = write_glb(glb_path, v, f, uvc, vn, tex_bytes)
        log("glb     : %s  (%d verts / %d tris, units = metres)" % (glb_path, nv_gltf, nf_gltf))

    # ---- native Blender file (optional, needs a local Blender) ----
    blend_path = os.path.join(out_dir, "model.blend")
    blend_ok = False
    want_blend = True if blend is None else bool(blend)
    if want_blend:
        exe = find_blender(blender_exe)
        if exe is None:
            log("blend   : skipped (no Blender executable found; set BLENDER_EXE or use --blender PATH)")
        elif glb_path is None:
            log("blend   : skipped (needs --glb output)")
        else:
            ok, out = write_blend(glb_path, blend_path, exe)
            blend_ok = ok
            if ok:
                log("blend   : %s  (via %s)" % (blend_path, exe))
            else:
                tail = [l for l in out.strip().splitlines() if l.strip()][-3:]
                log("blend   : FAILED - " + " | ".join(tail))

    if preview:
        write_preview(os.path.join(out_dir, "preview.png"), v, f, uvc, tex,
                      scale=min(22.0, 0.42 * 512 * 2.2 / max(np.ptp(v[:, 0]), 1e-6)))
        log("preview : %s" % os.path.join(out_dir, "preview.png"))

    metric_mm = to_metric(lm, fit, canon_v) * 10.0
    meas = measure(metric_mm)

    report = {
        "input": os.path.abspath(image_path),
        "image_size_px": [w, h],
        "faces_detected": int(n_faces),
        "face_bbox_px": [float(lm[:N_CANON, 0].min()), float(lm[:N_CANON, 1].min()),
                         float(lm[:N_CANON, 0].max()), float(lm[:N_CANON, 1].max())],
        "fit": {
            "scale_px_per_cm": round(fit["scale"], 4),
            "rotation_deg": round(fit["rotation_deg"], 3),
            "residual_2d_mean_mm": round(float(fit["res2d"].mean() / fit["scale"] * 10), 2),
            "residual_2d_p95_mm": round(float(np.percentile(fit["res2d"], 95) / fit["scale"] * 10), 2),
            "depth_slope": round(fit["slope"], 4),
            "depth_intercept": round(fit["intercept"], 3),
            "depth_r2": None if not fit["depth_ok"] else round(fit["r2z"], 4),
            "depth_residual_mm": None if not fit["depth_ok"] else round(fit["z_res_std"] / abs(fit["slope"]) * 10, 2),
            "depth_used": fit["depth_ok"],
            "alpha": alpha,
        },
        "mesh": {
            "vertices": int(len(v)), "triangles": int(len(f)),
            "bbox_mm": [round(float(x) * 10, 1) for x in (v.max(0) - v.min(0))],
            "subdiv": subdiv, "texture": bool(texture), "texture_coverage": round(fill, 4),
        },
        "exports": {
            "obj": "model.obj  (cm)",
            "glb": "model.glb  (metres, glTF 2.0, texture embedded)" if glb_path else None,
            "blend": "model.blend  (Blender scene)" if blend_ok else None,
        },
        "measurements_mm": meas,
        "notes": [
            "units: cm in the OBJ, mm in this report",
            "depth is a learned prior, not a measurement",
            "absolute scale comes from the canonical face model fit (+/-5%)",
            "face patch only: no scalp, ears, neck or glasses geometry",
        ],
    }
    with open(os.path.join(out_dir, "model_report.json"), "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2, ensure_ascii=False)

    log("output  : %s" % out_dir)
    written = ["model.obj", "model.mtl"]
    if texture:
        written.append("model_texture.png")
    if glb_path:
        written.append("model.glb")
    if blend_ok:
        written.append("model.blend")
    written.append("model_report.json")
    if preview:
        written.append("preview.png")
    for fn in written:
        log("          %s" % os.path.join(out_dir, fn))
    log("sizes   : face width %.1f mm | face height %.1f mm | IPD %.1f mm | nose protrusion %.1f mm"
        % (meas["face_width_bizygomatic"], meas["face_height_trichion_menton"],
           meas["ipd_iris_centres"], meas["nose_tip_protrusion_vs_eye_plane"]))
    return report


# --------------------------------------------------------------------------- #
# self test (no photo needed)
# --------------------------------------------------------------------------- #
def selftest():
    ok = True
    print("== face3d self-test ==")

    # 1) assets
    for p in (LANDMARK_MODEL, TEMPLATE_OBJ):
        e = os.path.exists(p)
        print("  asset %-24s %s" % (os.path.basename(p), "OK %d bytes" % os.path.getsize(p) if e else "MISSING"))
        ok &= e
    if not ok:
        print("  -> run deploy first")
        return 1

    # 2) template
    v, f, uvc = load_template()
    print("  template: %d vertices, %d triangles, bbox cm %s"
          % (len(v), len(f), np.round(v.max(0) - v.min(0), 2)))
    ok &= len(v) == N_CANON and len(f) == 898

    # 3) synthetic landmarks: project the template itself, fit it back
    for scale, rot, tx, ty, zslope, zint in [(30.0, 0.0, 500.0, 520.0, -32.0, 130.0),
                                             (24.5, 17.0, 300.0, 410.0, -27.0, 90.0)]:
        w = scale * complex(math.cos(math.radians(rot)), math.sin(math.radians(rot)))
        src = v[:, 0] + 1j * (-v[:, 1])
        dst = w * src + complex(tx, ty)
        lm = np.zeros((N_TOTAL, 5))
        lm[:N_CANON, 0] = dst.real
        lm[:N_CANON, 1] = dst.imag
        lm[:N_CANON, 2] = zslope * v[:, 2] + zint
        fit = fit_frame(lm, v)
        err_s = abs(fit["scale"] - scale) / scale
        err_a = abs(fit["rotation_deg"] - rot)
        err_r = float(fit["res2d"].max())
        m = to_metric(lm, fit, v)
        err_m = float(np.abs(m[:N_CANON] - v).max())
        good = err_s < 1e-6 and err_a < 1e-4 and err_r < 1e-4 and err_m < 1e-4
        print("  synth scale=%5.1f rot=%5.1f -> recovered s=%.4f rot=%.3f  residual=%.2e  metric err=%.2e  %s"
              % (scale, rot, fit["scale"], fit["rotation_deg"], err_r, err_m, "PASS" if good else "FAIL"))
        ok &= good

    # 4) subdivision
    v2, f2, uv2 = loop_subdivide(v, f, uvc)
    print("  subdivide: %d v / %d f (expected 1833 / 3592)" % (len(v2), len(f2)))
    ok &= len(v2) == 1833 and len(f2) == 3592

    # 5) rasteriser sanity: a quad should cover ~its area
    p2 = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], float)
    zmap, tri, bary = rasterize(p2, np.ones(4), np.array([[0, 1, 2], [0, 2, 3]]), 120, 120)
    print("  rasteriser: covered %d px (expected ~10000)" % int((tri >= 0).sum()))
    ok &= abs(int((tri >= 0).sum()) - 10000) < 200

    print("== %s ==" % ("ALL PASS" if ok else "FAILED"))
    return 0 if ok else 1


# --------------------------------------------------------------------------- #
def main(argv=None):
    ap = argparse.ArgumentParser(
        description="Reconstruct a 3D face mesh (OBJ + texture) from one frontal photo.")
    ap.add_argument("image", nargs="?", help="input face photo (jpg/png/webp)")
    ap.add_argument("--out", default=None, help="output directory (default: <image>_3d/)")
    ap.add_argument("--subdiv", type=int, default=2, choices=[0, 1, 2, 3],
                    help="Loop subdivision levels (default 2 -> 14368 triangles)")
    ap.add_argument("--alpha", type=float, default=1.0,
                    help="how much of the identity depth residual to keep (0..1, default 1.0)")
    ap.add_argument("--texture-size", type=int, default=1024, help="UV atlas size (default 1024)")
    ap.add_argument("--no-texture", action="store_true", help="skip texture baking (geometry only)")
    ap.add_argument("--no-glb", action="store_true", help="skip model.glb (glTF 2.0 binary)")
    ap.add_argument("--no-blend", action="store_true", help="skip model.blend (needs Blender)")
    ap.add_argument("--blender", default=None, metavar="EXE", help="path to blender.exe / blender")
    ap.add_argument("--preview", action="store_true", help="also write preview.png (4 views)")
    ap.add_argument("--selftest", action="store_true", help="run the built-in self-test and exit")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    if args.selftest:
        return selftest()
    if not args.image:
        ap.print_help()
        return 4
    try:
        run(args.image, out_dir=args.out, subdiv=args.subdiv, alpha=args.alpha,
            tex_size=args.texture_size, texture=not args.no_texture,
            preview=args.preview, quiet=args.quiet,
            glb=not args.no_glb, blend=(False if args.no_blend else None),
            blender_exe=args.blender)
    except FaceError as exc:
        print("ERROR: %s" % exc, file=sys.stderr)
        return exc.code
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())

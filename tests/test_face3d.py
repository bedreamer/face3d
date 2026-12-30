#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_face3d.py - robustness tests for the face3d tool.

    python tests/test_face3d.py [face.png]     (default: samples/sample_face.png)
    python tests/test_face3d.py --out D:\\tmp\\face3d_test

Runs the pipeline on
    a) the original image
    b) the same image rotated by 15 deg  (must give the same measurements)
    c) the same image scaled to 60 %     (must give the same measurements)
    d) a blank image                     (must exit with code 2, no crash)

The four test images and the models they produce are kept under tests/_out/
so you can open them; the paths are printed at the end.
"""
import json
import os
import subprocess
import sys

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
TOOL = os.path.join(os.path.dirname(HERE), "face3d.py")
SAMPLE = os.path.join(os.path.dirname(HERE), "samples", "sample_face.png")
DEFAULT_OUT = os.path.join(HERE, "_out")

KEYS = ["face_width_bizygomatic", "face_height_trichion_menton", "ipd_iris_centres",
        "nose_width_alar", "mouth_width", "nose_tip_protrusion_vs_eye_plane"]

CASES = ["original", "rotated_15deg", "scaled_60pct", "blank_no_face"]


def run(image, outdir):
    """Run face3d.py on one image. Returns (exit_code, report_dict|None, stderr_tail)."""
    r = subprocess.run([sys.executable, TOOL, image, "--out", outdir, "--quiet", "--no-blend"],
                       capture_output=True, text=True)
    rep = None
    p = os.path.join(outdir, "model_report.json")
    if os.path.exists(p):
        rep = json.load(open(p, encoding="utf-8"))
    tail = r.stderr.strip().splitlines()[-1] if r.stderr.strip() else ""
    return r.returncode, rep, tail


def main():
    args = sys.argv[1:]
    out_root = DEFAULT_OUT
    if "--out" in args:
        i = args.index("--out")
        out_root = os.path.abspath(args[i + 1])
        args = args[:i] + args[i + 2:]
    src = args[0] if args else SAMPLE
    print("test image :", src)
    print("output root:", out_root)
    if not os.path.exists(src):
        print("ERROR: test image not found:", src)
        print(__doc__)
        return 4

    img = cv2.imread(src, cv2.IMREAD_COLOR)
    if img is None:
        print("cannot read", src)
        return 4
    os.makedirs(out_root, exist_ok=True)

    h, w = img.shape[:2]
    m = cv2.getRotationMatrix2D((w / 2, h / 2), 15.0, 1.0)          # 15 deg, ccw
    rot = cv2.warpAffine(img, m, (w, h), borderValue=(200, 200, 200))
    small = cv2.resize(img, None, fx=0.6, fy=0.6, interpolation=cv2.INTER_AREA)
    blank = np.full((512, 512, 3), 210, np.uint8)

    inputs = [("original", img), ("rotated 15 deg", rot), ("scaled 60%", small), ("blank (no face)", blank)]
    results, model_paths = {}, {}

    for name, im in zip(CASES, [x[1] for x in inputs]):
        case_dir = os.path.join(out_root, name)
        os.makedirs(case_dir, exist_ok=True)
        img_path = os.path.join(case_dir, "input.png")
        cv2.imwrite(img_path, im)
        rc, rep, err = run(img_path, case_dir)
        results[name] = (rc, rep, err)
        obj = os.path.join(case_dir, "model.obj")
        if os.path.exists(obj):
            model_paths[name] = obj
        print("%-16s exit=%d  %-9s %s"
              % (name, rc,
                 ("scale %.4f" % rep["fit"]["scale_px_per_cm"]) if rep else err,
                 ("-> " + obj) if os.path.exists(obj) else "(no model file)"))

    base = results["original"][1]
    print("\n%-34s %10s %12s %12s" % ("measurement (mm)", "original", "rotated 15", "scaled 60%"))
    worst = 0.0
    for k in KEYS:
        a = base["measurements_mm"][k]
        b = results["rotated_15deg"][1]["measurements_mm"][k]
        c = results["scaled_60pct"][1]["measurements_mm"][k]
        worst = max(worst, abs(a - b), abs(a - c))
        print("%-34s %10.1f %12.1f %12.1f" % (k, a, b, c))
    print("\nmax deviation across rotation/scale: %.2f mm" % worst)

    print("\nmodel files produced by this test:")
    for name in CASES:
        if name in model_paths:
            print("  %-16s %s" % (name, model_paths[name]))
    print("  (each folder also holds model.mtl, model_texture.png, model_report.json)")

    sample_out = os.path.join(os.path.dirname(HERE), "samples", "sample_3d", "model.obj")
    print("\nfor a normal single run use:")
    print("  .\\run.ps1 -Image .\\samples\\sample_face.png -Preview")
    print("  -> %s%s" % (sample_out, "" if os.path.exists(sample_out) else "   (not generated yet)"))

    ok = all(results[n][0] == 0 for n in CASES[:3]) and results["blank_no_face"][0] == 2 and worst < 2.0
    print("\nRESULT:", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

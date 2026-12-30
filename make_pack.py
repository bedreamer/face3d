#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
make_pack.py - build the offline asset pack  face3d_assets.zip  from ./models

    python make_pack.py                    # -> face3d_assets.zip next to this file
    python make_pack.py --out D:\\pack.zip

Pack layout
    models/face_landmarker.task
    models/canonical_face_model.obj
    manifest.json          (sizes + sha256, used by deploy.py to verify)

deploy.py reads this pack first; the network is only touched when neither the
pack nor ./models is available.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(HERE, "models")
ASSETS = ["face_landmarker.task", "canonical_face_model.obj"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description="Build the face3d offline asset pack.")
    ap.add_argument("--models-dir", default=MODELS_DIR)
    ap.add_argument("--out", default=os.path.join(HERE, "face3d_assets.zip"))
    args = ap.parse_args()

    entries = {}
    for name in ASSETS:
        p = os.path.join(args.models_dir, name)
        if not os.path.exists(p):
            print("ERROR: missing %s (run deploy.py first or copy the file in)" % p)
            return 1
        entries[name] = {"size": os.path.getsize(p), "sha256": sha256(p)}

    manifest = {
        "pack": "face3d_assets",
        "pack_version": 1,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": {
            "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task",
            "canonical_face_model.obj": "https://raw.githubusercontent.com/google-ai-edge/mediapipe/master/mediapipe/modules/face_geometry/data/canonical_face_model.obj",
        },
        "assets": entries,
    }

    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("manifest.json", json.dumps(manifest, indent=2))
        for name in ASSETS:
            z.write(os.path.join(args.models_dir, name), "models/" + name)

    print("wrote %s  (%.2f MB)" % (args.out, os.path.getsize(args.out) / 1e6))
    for name, meta in entries.items():
        print("  %-26s %9d bytes  %s" % (name, meta["size"], meta["sha256"][:16] + "..."))
    return 0


if __name__ == "__main__":
    sys.exit(main())

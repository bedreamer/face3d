#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
deploy.py - one-shot setup for the face3d tool.

    python deploy.py                 # deps + assets (pack first, download last) + self-test
    python deploy.py --check         # only report status, change nothing
    python deploy.py --pack D:\\dl\\face3d_assets.zip

Steps
    1. python version check (>= 3.9)
    2. pip install the missing third-party packages
    3. model assets, in this order of preference
         a) ./models already holds valid files (size + sha256 match)   -> use them
         b) the offline asset pack  face3d_assets.zip  is found         -> unpack it
            (searched: --pack, $FACE3D_ASSET_PACK, ./face3d_assets.zip,
                       ./models/face3d_assets.zip)
         c) download from the network (Google / GitHub)                 -> last resort
       every file is verified by sha256 whichever path was taken
    4. run the built-in self-test (math on synthetic data, no photo needed)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.environ.get("FACE3D_MODELS", os.path.join(HERE, "models"))
PACK_NAME = "face3d_assets.zip"

REQUIREMENTS = [
    ("numpy", "numpy>=1.24"),
    ("cv2", "opencv-python>=4.8"),
    ("scipy", "scipy>=1.10"),
    ("mediapipe", "mediapipe>=0.10"),
]

ASSET_META = {
    "face_landmarker.task": {
        "size": 3758596,
        "sha256": "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
        "urls": ["https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                 "face_landmarker/float16/1/face_landmarker.task"],
    },
    "canonical_face_model.obj": {
        "size": 45999,
        "sha256": "8bac80443397e113f41a8b565ea72c59390bc031d9defab289dba7bc0c54e618",
        "urls": ["https://raw.githubusercontent.com/google-ai-edge/mediapipe/master/"
                 "mediapipe/modules/face_geometry/data/canonical_face_model.obj"],
    },
}


def say(msg=""):
    print(msg, flush=True)


def step(n, text):
    say("\n[%d] %s" % (n, text))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_file(name, path):
    """True when the file exists, has the expected size and the expected sha256."""
    meta = ASSET_META[name]
    if not os.path.exists(path):
        return False, "missing"
    if os.path.getsize(path) != meta["size"]:
        return False, "size %d != %d" % (os.path.getsize(path), meta["size"])
    digest = sha256_file(path)
    if digest != meta["sha256"]:
        return False, "sha256 mismatch (%s...)" % digest[:12]
    return True, "ok"


# --------------------------------------------------------------------------- #
def check_python():
    v = sys.version_info
    say("python %d.%d.%d  (%s)" % (v.major, v.minor, v.micro, sys.executable))
    if (v.major, v.minor) < (3, 9):
        say("ERROR: python >= 3.9 required")
        return False
    return True


def check_imports():
    missing = []
    for mod, req in REQUIREMENTS:
        try:
            __import__(mod)
            say("  %-12s OK" % mod)
        except Exception:
            say("  %-12s MISSING  (%s)" % (mod, req))
            missing.append(req)
    return missing


def pip_install(reqs, dry=False):
    if not reqs:
        return True
    if dry:
        say("  would run: pip install %s" % " ".join(reqs))
        return False
    say("  pip install %s" % " ".join(reqs))
    r = subprocess.run([sys.executable, "-m", "pip", "install", "--disable-pip-version-check", *reqs])
    return r.returncode == 0


# --------------------------------------------------------------------------- #
def find_pack(explicit=None):
    """Locate the offline asset pack. Returns a path or None."""
    cands = []
    if explicit:
        cands.append(explicit)
    env = os.environ.get("FACE3D_ASSET_PACK")
    if env:
        cands.append(env)
    cands += [
        os.path.join(HERE, PACK_NAME),
        os.path.join(MODELS_DIR, PACK_NAME),
        os.path.join(os.path.dirname(HERE), PACK_NAME),
    ]
    for c in cands:
        if c and os.path.exists(c):
            return os.path.abspath(c)
    if explicit:
        say("  pack not found at %s" % explicit)
    return None


def extract_pack(pack, dest_dir):
    """Unpack the assets from the pack into dest_dir. Returns the list of names written."""
    written = []
    os.makedirs(dest_dir, exist_ok=True)
    with zipfile.ZipFile(pack) as z:
        names = z.namelist()
        if "manifest.json" in names:
            try:
                man = json.loads(z.read("manifest.json").decode("utf-8"))
                say("  pack manifest: %s v%s  created %s"
                    % (man.get("pack"), man.get("pack_version"), man.get("created")))
            except Exception as exc:
                say("  pack manifest unreadable (%s) - continuing" % exc)
        for member in names:
            base = os.path.basename(member)
            if base not in ASSET_META:
                continue                      # ignore everything else (zip-slip safe)
            target = os.path.join(dest_dir, base)
            with z.open(member) as src, open(target + ".part", "wb") as dst:
                dst.write(src.read())
            os.replace(target + ".part", target)
            written.append(base)
    return written


def download(name, dest):
    meta = ASSET_META[name]
    tmp = dest + ".part"
    last = None
    for url in meta["urls"]:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (face3d-deploy)"})
            with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as fh:
                total = int(resp.headers.get("Content-Length") or 0)
                done = 0
                while True:
                    chunk = resp.read(1 << 16)
                    if not chunk:
                        break
                    fh.write(chunk)
                    done += len(chunk)
                    if total:
                        sys.stdout.write("\r    %s %5.1f%%  %5.2f / %5.2f MB"
                                         % (name, 100.0 * done / total, done / 1e6, total / 1e6))
                        sys.stdout.flush()
            say("")
            os.replace(tmp, dest)
            return True
        except Exception as exc:
            last = exc
            say("    %s failed: %s" % (url, exc))
    if os.path.exists(tmp):
        os.remove(tmp)
    say("    download failed: %s" % last)
    return False


def ensure_assets(dry=False, pack=None):
    """Make sure ./models holds valid assets. Returns True on success."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    status = {}
    todo = []
    for name in ASSET_META:
        path = os.path.join(MODELS_DIR, name)
        ok, why = verify_file(name, path)
        status[name] = ("present", why) if ok else ("missing", why)
        if not ok:
            todo.append(name)
        say("  %-26s %-9s %s" % (name, "OK" if ok else "NEEDED", why if not ok else ""))

    if not todo:
        say("  -> all assets already in %s (no pack, no network needed)" % MODELS_DIR)
        return True

    # ---- offline pack -------------------------------------------------------
    pack_path = find_pack(pack)
    if pack_path:
        say("  -> offline pack found: %s" % pack_path)
        if dry:
            say("     would unpack: %s" % ", ".join(todo))
            return False
        try:
            written = extract_pack(pack_path, MODELS_DIR)
            say("     unpacked: %s" % (", ".join(written) if written else "(nothing matched)"))
        except Exception as exc:
            say("     pack unusable: %s" % exc)
    else:
        say("  -> no offline pack found (looked for %s next to deploy.py)" % PACK_NAME)

    # ---- verify what we now have, download the rest -------------------------
    still = []
    for name in todo:
        ok, why = verify_file(name, os.path.join(MODELS_DIR, name))
        say("  %-26s %s" % (name, "verified from pack" if ok else "still missing (%s)" % why))
        if not ok:
            still.append(name)

    if still and not dry:
        say("  -> downloading %d file(s) from the network" % len(still))
        for name in list(still):
            dest = os.path.join(MODELS_DIR, name)
            if download(name, dest):
                ok, why = verify_file(name, dest)
                say("     %s: %s" % (name, "verified" if ok else why))
                if ok:
                    still.remove(name)

    if dry and still:
        say("  -> would download: %s" % ", ".join(still))
        return False

    if still:
        say("  ERROR: assets still missing/invalid: %s" % ", ".join(still))
        return False
    return True


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Deploy the face3d tool (deps + assets + self-test).")
    ap.add_argument("--check", action="store_true", help="only report status, change nothing")
    ap.add_argument("--skip-pip", action="store_true", help="never call pip")
    ap.add_argument("--models-dir", default=None, help="where to keep the model assets")
    ap.add_argument("--pack", default=None, help="path to face3d_assets.zip")
    args = ap.parse_args()

    if args.models_dir:
        global MODELS_DIR
        MODELS_DIR = args.models_dir
        os.environ["FACE3D_MODELS"] = MODELS_DIR

    say("=" * 62)
    say(" face3d deploy  -  %s" % ("CHECK ONLY" if args.check else "INSTALL"))
    say("=" * 62)
    say("tool dir   : %s" % HERE)
    say("models dir : %s" % MODELS_DIR)

    step(1, "python")
    if not check_python():
        return 1

    step(2, "python packages")
    missing = check_imports()
    if missing and not args.skip_pip:
        if not pip_install(missing, dry=args.check):
            say("  -> packages still missing: %s" % ", ".join(missing))
            return 1
        if not args.check:
            missing = check_imports()

    step(3, "model assets")
    assets_ok = ensure_assets(dry=args.check, pack=args.pack)

    if args.check:
        say("\nstatus: %s" % ("READY" if (not missing and assets_ok) else "NOT READY"))
        return 0 if (not missing and assets_ok) else 1

    if not assets_ok:
        say("\nDEPLOY FAILED - model assets are missing.")
        say("Put face3d_assets.zip next to deploy.py (or pass --pack <path>) and run again.")
        return 1

    step(4, "self-test")
    sys.path.insert(0, HERE)
    import face3d
    rc = face3d.selftest()

    say("\n" + "=" * 62)
    if rc == 0:
        say(" model assets are in: %s" % MODELS_DIR)
        for nm in ASSET_META:
            say("   %-40s %9d B" % (os.path.join(MODELS_DIR, nm), os.path.getsize(os.path.join(MODELS_DIR, nm))))
        say("")
        say(" DEPLOY OK - now run:")
        say('   python face3d.py <your_face.jpg> --preview')
        say("   or:  .\\run.ps1 -Image <your_face.jpg> -Preview")
    else:
        say(" DEPLOY FAILED - see the self-test output above")
    say("=" * 62)
    return rc


if __name__ == "__main__":
    sys.exit(main())

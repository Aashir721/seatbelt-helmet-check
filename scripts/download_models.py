"""Download the pre-trained models for Seat Belt and Helmet Check.

Downloads:
- models/seatbelt_yolov8.pt   <- HamzaBurney/driver-safety-monitor (best3.pt)
- models/plate_yolov8.pt      <- Koushim/yolov8-license-plate-detection (best.pt)
- models/yolov8n.pt           <- Ultralytics COCO (vehicle/person presence gate)
- models/helmet_yolo11m.pt    <- nnsohamnn/helmet-detection-yolo11 (optional, for
                                 the helmet check; HELMET_MODEL changes the path)

SEATBELT_MODEL, PLATE_MODEL and GATE_MODEL change the other paths, as in the app.

Usage:
    python scripts/download_models.py
"""

import hashlib
import os
import sys
import urllib.request

# dest: (url, description, expected SHA-256)
MODELS = {
    os.environ.get('SEATBELT_MODEL', 'models/seatbelt_yolov8.pt'): (
        'https://raw.githubusercontent.com/HamzaBurney/driver-safety-monitor/main/best3.pt',
        'seat belt detector (HamzaBurney/driver-safety-monitor)',
        'afb606ba2996097ba3799902bd09dfa8938e36dc339e4af05a96d1165acb910d',
    ),
    os.environ.get('PLATE_MODEL', 'models/plate_yolov8.pt'): (
        'https://huggingface.co/Koushim/yolov8-license-plate-detection/resolve/main/best.pt',
        'number plate detector (Koushim/yolov8-license-plate-detection)',
        '2d95861825bb4184404344c9cf809f40fd31dba785fe54e8ba5b9a3583789822',
    ),
    os.environ.get('GATE_MODEL', 'models/yolov8n.pt'): (
        'https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt',
        'COCO person/vehicle gate (ultralytics yolov8n)',
        'f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36',
    ),
}

# The app runs without these; only the check that needs one is switched off.
OPTIONAL_MODELS = {
    os.environ.get('HELMET_MODEL', 'models/helmet_yolo11m.pt'): (
        ('https://huggingface.co/nnsohamnn/helmet-detection-yolo11/resolve/'
         'ce801e79e1642cfdab8b03ce5f02f639cc720fd6/yolov11m%28100epochs%29.pt'),
        'helmet detector (nnsohamnn/helmet-detection-yolo11)',
        '5769c45395a73739cb35cf28ed16e5d0acc3a0c90e1fac588fdb8a7403b3a930',
    ),
}

HEADERS = {'User-Agent': 'Mozilla/5.0 (seatbelt-violation-system)'}
TIMEOUT_SECONDS = 60  # per network operation, not for the whole download


def download(url, dest, description, sha256):
    """Download to <dest>.part and move it to dest only if the SHA-256 matches."""
    print(f"Downloading {description} -> {dest}")
    print(f"  {url}")
    os.makedirs(os.path.dirname(dest) or '.', exist_ok=True)

    part = dest + '.part'
    digest = hashlib.sha256()
    request = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response, \
                open(part, 'wb') as out:
            total = int(response.headers.get('Content-Length', 0))
            downloaded = 0
            while True:
                chunk = response.read(1024 * 256)
                if not chunk:
                    break
                out.write(chunk)
                digest.update(chunk)
                downloaded += len(chunk)
                if total:
                    pct = downloaded * 100 // total
                    print(f"\r  {pct}% ({downloaded / 1e6:.1f} MB / {total / 1e6:.1f} MB)",
                          end='')
        print()
        if digest.hexdigest() != sha256:
            raise ValueError(f"SHA-256 mismatch: expected {sha256}, got {digest.hexdigest()}")
        os.replace(part, dest)
    finally:
        if os.path.exists(part):
            os.remove(part)


def _fetch(models):
    """Download the missing ones. False if any of them failed."""
    ok = True
    for dest, (url, description, sha256) in models.items():
        if os.path.exists(dest):
            print(f"Skipping {dest}: already exists.")
            continue
        try:
            download(url, dest, description, sha256)
        except Exception as exc:  # noqa: BLE001 - report it and try the next model
            ok = False
            print(f"  FAILED: {exc}", file=sys.stderr)
    return ok


def main():
    if all(os.path.exists(dest) for dest in (*MODELS, *OPTIONAL_MODELS)):
        print("Models already present. Nothing to do.")
        return

    ok = _fetch(MODELS)
    if not _fetch(OPTIONAL_MODELS):
        print("\nThe optional helmet model was not downloaded; "
              "the helmet check stays off.", file=sys.stderr)

    if not ok:
        print("\nSome models failed to download. You can place the files manually:")
        for dest, (_, description, _) in MODELS.items():
            print(f"  {dest}  <- {description}, or other YOLOv8 weights for the same job")
        sys.exit(1)
    print("All required models are present.")


if __name__ == '__main__':
    main()

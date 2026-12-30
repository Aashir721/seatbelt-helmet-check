# Setup

You need Python 3.13 and an internet connection for the first install, the model
download and the first plate read. Get the project folder (clone it or unpack the
ZIP) and run every command from that folder.

## Windows

The easy way: double-click `start.bat`. It creates `.venv`, installs the
packages, downloads the models and starts the app. Later starts are quicker. If
there is a `start_local.ps1` file (a script for one PC, not part of the
repository), `start.bat` runs that instead.

By hand, in PowerShell:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
.venv\Scripts\python.exe scripts\download_models.py
.venv\Scripts\python.exe main.py
```

If `python` is not found, install Python 3.13 from
[python.org](https://www.python.org/downloads/) with **Add python.exe to PATH**
ticked, then open a new terminal. With the `py` launcher you can use
`py -3.13 -m venv .venv` as the first line.

`main.py` serves the app at <http://localhost:8000> and opens it in your browser.
Press `Ctrl+C` to stop it.

## Linux and macOS

These steps have not been tested.

```bash
python3 -m venv .venv
source .venv/bin/activate

# Linux only: libraries for OpenCV, then the smaller CPU build of torch
sudo apt-get install libgl1 libglib2.0-0
grep -E '^torch(vision)?==' requirements.txt > /tmp/torch.txt
pip install -r /tmp/torch.txt --index-url https://download.pytorch.org/whl/cpu

pip install -r requirements.txt
python scripts/download_models.py
python main.py
```

## Docker

The image was never built by hand (there is no Docker on the developer's PC). The
GitHub Actions workflow is meant to build it and to check `/health` on every push,
so look at the latest run before you rely on it. The app itself was tested on Windows with
Python 3.13 on the CPU.

```bash
docker compose -f docker/compose.yaml build
docker compose -f docker/compose.yaml run --rm download-models     # weights, into ./models
docker compose -f docker/compose.yaml up -d                        # then open http://localhost:8000
```

On Linux, let the download write into your own folder:

```bash
docker compose -f docker/compose.yaml run --rm --user "$(id -u):$(id -g)" download-models
```

- After restarting the PC or Docker, run `docker compose -f docker/compose.yaml up -d` again.
- Cases, evidence pictures and caches are in a Docker volume.
  **`docker compose -f docker/compose.yaml down -v` deletes all cases and evidence.**
- `scripts/evaluate.py` is not in the image.
- `docker/compose.yaml` publishes the port to this PC only. A plain
  `docker run -p 8000:8000` of the image exposes an app without a login to your
  network.

## Settings

Set these as environment variables before you start the app.

| Variable | Default | Meaning |
|---|---|---|
| `SEATBELT_HOST` | `127.0.0.1` | Address to listen on. `0.0.0.0` opens the app to your network, and **there is no login**. |
| `SEATBELT_MODEL` | `models/seatbelt_yolov8.pt` | Seat belt model file. |
| `PLATE_MODEL` | `models/plate_yolov8.pt` | Plate detector file. |
| `GATE_MODEL` | `models/yolov8n.pt` | Vehicle and person detector file. |
| `HELMET_MODEL` | `models/helmet_yolo11m.pt` | Helmet model file. |
| `HELMET_SECOND_MODEL` | empty (off) | Optional second helmet model file (`.pt`). |
| `HELMET_CLASSIFIER` | empty (off) | Optional rider classifier file (`.onnx`). |
| `SEATBELT_DOWNLOAD_HINT` | `python scripts/download_models.py` | Command shown in the "model is missing" message. |

`scripts/download_models.py` saves each model where its path variable points, unless a
file is already there. The port is always 8000. The libraries read their own
variables too, for example `EASYOCR_MODULE_PATH`, `YOLO_CONFIG_DIR` and
`TORCH_HOME`, to choose where they keep files.

## Own models

Put your model files in `models/` and point the variables at them:

```powershell
$env:SEATBELT_MODEL = 'models\seatbelt_yolo11_v2.pt'
$env:HELMET_MODEL = 'models\helmet_yolo11_v2.pt'
.venv\Scripts\python.exe main.py
```

See [how to train them](training/README.md). Two more files can
[help the helmet check](../models/README.md#helpers-of-the-helmet-check).

## Where files are stored

| What | Where |
|---|---|
| Saved cases | `violations.db`, in the folder you start the app from |
| Evidence pictures | `output/`, in the same folder |
| Videos being checked | `uploads_tmp/`, deleted afterwards |
| Model files | `models/` |
| Theme and last video | your browser |

The reader and detector libraries keep their own files (such as EasyOCR's models)
in your user folder, unless you set the variables above.

## Use it from a phone or another PC

Set `SEATBELT_HOST` to `0.0.0.0` before you start the app, then open
`http://IP-ADDRESS-OF-THE-PC:8000` on the other device. Windows may ask whether to
allow it. **There is no login: anyone who can reach the app can see and delete the
cases.** Do this only on a network you trust.

The app answers only requests addressed to `localhost`, to an IP address or to the
name set in `SEATBELT_HOST`, and it refuses changes that a browser marks as coming
from another website. So a computer name (such as `http://my-pc:8000`) does not
work unless `SEATBELT_HOST` is that name. This is not a login.

## Privacy settings

The Ultralytics library sends anonymous usage statistics by default. To turn that
off:

```powershell
.venv\Scripts\python.exe -c "from ultralytics import settings; settings.update({'sync': False})"
```

The first plate read downloads EasyOCR's models (an Arabic one may be downloaded
later, when a plate is not in a known format).

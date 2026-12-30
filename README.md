# Seat Belt and Helmet Check

[![CI](https://github.com/Aashir721/seatbelt-helmet-check/actions/workflows/ci.yml/badge.svg)](https://github.com/Aashir721/seatbelt-helmet-check/actions/workflows/ci.yml)
![Python 3.13](https://img.shields.io/badge/Python-3.13-3776AB)
![FastAPI](https://img.shields.io/badge/FastAPI-web%20app-009688)
![Ultralytics YOLO](https://img.shields.io/badge/Ultralytics-YOLO-111F68)
![Licence AGPL-3.0](https://img.shields.io/badge/licence-AGPL--3.0-green)

**Finds drivers without a seat belt and motorcycle riders without a helmet in photos
and videos, reads the number plate, and lets a person decide.**

It runs on your own PC, in the browser. Photos and videos are not sent anywhere.

![Motorcycles at night, checked for helmets](docs/images/03-helmet-result.png)

*Real photos, real answers, mistakes included: both riders of motorcycle 2 wear helmets,
and a person has to dismiss that case. Faces and number plates are blurred. Photo:
PattayaPatrol, CC BY-SA 2.0; [all sources](docs/real-photo-test.md#the-pictures-in-this-documentation).*

**New here?** The [project overview](docs/project-overview.md) explains everything in
plain words, with a picture of every screen.

[What it does](#what-it-does) · [Screenshots](#screenshots) ·
[Quick start](#quick-start-windows) · [Using it](#using-it) ·
[How it works](#how-it-works) · [Results](#results) ·
[Project layout](#project-layout) · [Documentation](#documentation) ·
[Limits](#most-important-limits) · [Privacy](#privacy)

| At a glance | |
|---|---|
| Input | JPG or PNG photos, and videos up to 2 minutes |
| Output | A list of cases with picture, reason and number plate |
| Who decides | Always a person |
| Measured | Helmets 87% right on one road camera, 57% on new photos. Seat belts 63% and 44%. [With models that are not published](#results) |
| Runs on | A Windows PC, no graphics card needed |
| Built with | Python, FastAPI, YOLO, EasyOCR, SQLite, plain JavaScript |

## What it does

- **Seat belts:** checks each car, bus or truck of a photo or video.
- **Helmets:** checks each motorcycle with all its riders.
- **Number plates:** reads the plate of each case it saves, when it is readable.
- **You decide:** every case waits for a person to confirm or dismiss it.
- **Case list:** search, filter, and export as CSV or JSON.

The app is an aid. It never declares a violation by itself.

## Screenshots

| Seat belt check | Your decision |
|---|---|
| ![Cars at a junction: one belt seen, four that need a check](docs/images/02-seat-belt-result.png) | ![One case waiting for a decision](docs/images/07-review-case.png) |
| **Video check** | **All cases** |
| ![Eight motorcycles found in a video of a street in the rain](docs/images/06-video-result.png) | ![The table of all cases](docs/images/09-all-cases.png) |
| **Helmet found** | **On a phone, dark theme** |
| ![A motorcycle rider with a helmet](docs/images/04-helmet-found.png) | <img src="docs/images/13-phone-dark-review.png" alt="Deciding a case on a phone" width="220"> |

More: [a tour of all screens](docs/project-overview.md#a-tour-of-the-screens).

## Quick start (Windows)

You need [Python 3.13](https://www.python.org/downloads/) and an internet
connection for the first install, the model download and the first plate read.

1. Get the project folder: clone it, or use **Code → Download ZIP** and unpack it.
2. Double-click `start.bat`. The first start takes several minutes.
3. The app opens at <http://localhost:8000>. Press `Ctrl+C` to stop it.

Or type these commands in a terminal in the project folder:

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt
.venv\Scripts\python.exe scripts\download_models.py
.venv\Scripts\python.exe main.py
```

Linux, macOS, Docker and settings: [docs/setup.md](docs/setup.md).

## Using it

1. Pick **Seat belt**, **Helmet** or **Both** (Both is for video only).
2. Choose or drop a JPG or PNG photo, or a video.
3. Read the result: one card for each vehicle or motorcycle.
4. Under **Waiting for your decision**, look at the picture, then **Confirm
   violation** (key `C`) or **Dismiss** (key `D`). You can undo.
5. Under **All cases**, search by plate, filter, export or delete.

| On screen | What it means |
|---|---|
| Needs your check | Look at the picture: a belt or helmet may be missing, could not be seen, or the app is not sure. |
| Belt seen | The model saw a belt. **It can be wrong, above all on road cameras.** |
| Helmet found | A helmet was seen for each rider the app noticed. |
| Nothing to check / No rider to check | The app found nothing it could check. |

## How it works

```mermaid
flowchart TD
    A[Photo or video] --> B[Find vehicles and people]
    B --> C[Seat belt check: each car, bus or truck]
    B --> D[Helmet check: each motorcycle and its riders]
    C --> E{Verdict}
    D --> E
    E -->|needs_review| F[Read the plate, save a case and a picture]
    E -->|belt_found, helmet_found, no_vehicle| G[Show the result, save nothing]
    F --> H[A person confirms or dismisses]
```

**No answer is proof.** A belt can be hidden by the angle, glare, dark glass or
clothing, and a rider can be missed. [More detail](docs/how-it-works.md).

## Results

Share of clear, correct answers. The rest was wrong or "not sure"; "not sure" goes to a
person.

| Setup | Tested on | Helmets | Seat belts |
|---|---|---|---|
| Our own models, with [two helmet helpers](docs/accuracy.md#with-the-two-optional-helpers) | one road camera in Karachi | **97 of 112 (87%)** | 34 of 54 (63%) |
| The same | [new photos and cameras](docs/real-photo-test.md) | 16 of 28 (57%) | 50 of 113 (44%) |
| **What this repository downloads** | the Karachi camera | 27 of 112 (24%) | 0 of 54: all sent to a person |

- The app was set up with pictures of the Karachi camera, so **expect the second row on
  your own photos, not the first**.
- Riders without a helmet were rarely overlooked: 59 of 65 and 9 of 10 were flagged.
  Drivers without a belt often were: 15 of 28 and 20 of 49 were flagged.
- Our own models are **not published**, because one of their datasets states no clear
  licence. You can [train your own](docs/training/README.md) with the notebook.

All numbers, false alarms and methods: [docs/accuracy.md](docs/accuracy.md) and
[docs/real-photo-test.md](docs/real-photo-test.md).

## Project layout

```
main.py                     the web app and its API: start reading here
src/detector.py             seat belt check and vehicle detection
src/helmet.py               riders and helmets
src/video.py                video jobs and vehicle tracking
src/plate_recognizer.py     number plate detection and reading
src/violation_tracker.py    case storage (SQLite)
src/utils.py                image decoding and evidence pictures
static/                     the web page (HTML, CSS, JavaScript)

models/README.md            about the model files, which are downloaded here
scripts/download_models.py  downloads the model files and checks their SHA-256
scripts/evaluate.py         accuracy check on your own photos
notebooks/train_models.ipynb   train your own models on Kaggle or Colab

docs/                       documentation, screenshots, training scores
tests/                      test suite
docker/                     Docker (never built by hand)
.github/workflows/ci.yml    checks for GitHub Actions
start.bat                   double-click to start on Windows
requirements.txt            packages the app needs
requirements-dev.txt        packages for tests
LICENSE                     AGPL-3.0
```

## Documentation

| Page | Contents |
|---|---|
| [Project overview](docs/project-overview.md) | Everything in plain words, with a picture of every screen |
| [Setup](docs/setup.md) | Install, settings, own models, other devices |
| [How it works](docs/how-it-works.md) | Answers, how photos and videos are checked, limits |
| [Results](docs/accuracy.md) | The measurements, and how to measure on your own photos |
| [Test on real photos](docs/real-photo-test.md) | How the app did on new photos and a video, and where the pictures come from |
| [Training](docs/training/README.md) | How the own models were trained |
| [Models](models/README.md) | Model files, sources and licences |
| [API](docs/api.md) | Endpoints and example answers |

## Most important limits

- Uploaded photos and videos only. No live camera.
- Small, distant vehicles are not checked: under 96 pixels on the shorter side,
  for cars, buses and trucks, and in videos for motorcycles too.
- Children on motorcycles are often not seen as riders.
- In videos, motorcycles close together can be mixed up, and one can be missed.
- Auto-rickshaws are mostly judged like cars.
- On cameras it was not set up for, the app is clearly weaker.
- Number plates can be wrong or not read. Check each one against the picture.

The full list is in [how it works](docs/how-it-works.md#limits).

## Privacy

Photos, plates and evidence pictures stay on the computer that runs the app, in
`violations.db` and `output/`. There is **no login**: keep the app on this PC.
Get permission before you record people or vehicles, and follow your local law.
The Ultralytics library sends anonymous usage statistics by default;
[you can turn that off](docs/setup.md#privacy-settings).

## Tests

```powershell
.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements-dev.txt
.venv\Scripts\python.exe -m pytest
.venv\Scripts\python.exe -m ruff check .
```

The normal tests use fake models and a temporary folder. `-m real_model` uses the
real weights in `models/`. With Node.js, `node tests/ui_behaviour.js` tests the
web console script.

## Credits and licence

Built with [Ultralytics YOLO](https://github.com/ultralytics/ultralytics),
[EasyOCR](https://github.com/JaidedAI/EasyOCR),
[FastAPI](https://fastapi.tiangolo.com/), PyTorch and OpenCV. The model authors
and dataset authors are listed in [models/README.md](models/README.md) and
[docs/training/README.md](docs/training/README.md).

This project is licensed under the [GNU AGPL-3.0](LICENSE), because Ultralytics
YOLO is AGPL-3.0. The screenshots contain other people's photos and are shared under
CC BY-SA 4.0: [authors and licences](docs/real-photo-test.md#the-pictures-in-this-documentation).
This is not legal advice.

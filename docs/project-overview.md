# Project overview

This page explains the whole project in plain words, with a picture of every
screen. No technical knowledge is needed for the first four parts.

1. [The problem and the idea](#the-problem-and-the-idea)
2. [A tour of the screens](#a-tour-of-the-screens)
3. [What the answers mean](#what-the-answers-mean)
4. [How good it is](#how-good-it-is)
5. [How it is built](#how-it-is-built)
6. [What is in which folder](#what-is-in-which-folder)
7. [The models](#the-models)
8. [Limits and what could come next](#limits-and-what-could-come-next)
9. [Questions and answers](#questions-and-answers)

*The pictures show the real app with its real answers on real photos and a real video,
right and wrong ones. Faces and number plates are blurred. Sources, authors and licences:
[pictures](real-photo-test.md#the-pictures-in-this-documentation).*

## The problem and the idea

Seat belts and helmets save lives, but looking through hours of road photos and
videos for people without them is slow and tiring.

This app does the first look. It goes through a photo or video, finds the vehicles
and riders, and puts the ones worth a second look in a list. **A person then looks
at each picture and decides.** The app never declares a violation by itself, because
it makes mistakes, and a mistake about a person matters.

It runs on an ordinary Windows PC, in the browser. Photos and videos are not sent
anywhere.

## A tour of the screens

### 1. Start

Choose what to check (**Seat belt**, **Helmet** or **Both**) and drop in a photo or
video. "Both" is for videos.

![The start screen: the upload box on the left, empty case lists on the right](images/01-start.png)

### 2. Seat belt check of a photo

Every vehicle gets a number, its own answer and its own picture. Here the app says "belt
seen" for car 1 and is not sure about the others: behind the windscreens almost nothing
can be seen. That is normal for photos taken from the roadside.

![Cars at a junction: one belt seen, four that need a check](images/02-seat-belt-result.png)

### 3. Helmet check of a photo

Every motorcycle is checked with all its riders. On motorcycle 1 the rider has no helmet,
on 3 the passenger wears only a cap: both are flagged correctly. **On motorcycle 2 both
riders wear helmets, and the app flags it anyway.** This is why a person decides.

![Motorcycles at night: three flagged, one of them wrongly](images/03-helmet-result.png)

When every rider the app noticed wears a helmet, nothing is saved:

![A motorcycle rider with a helmet: helmet found](images/04-helmet-found.png)

### 4. Checking a video

A video takes a while. The bar shows how far it is, and you can cancel.

<img src="images/05-video-running.png" alt="The progress bar of a video check" width="360">

### 5. Result of a video

The app follows each vehicle through the video, so each one is meant to be listed
only once, with its best picture and the time it was seen. The first card is the one
rider without a helmet.

![Eight motorcycles found in a video of a street in the rain](images/06-video-result.png)

### 6. Your decision

This is the most important screen. Look at the picture, compare the number plate if one
was read, and choose **Confirm violation** (key `C`) or **Dismiss** (key `D`). You can
undo it.

![One case waiting for a decision, with its picture and two buttons](images/07-review-case.png)

Click the picture to enlarge it.

![The enlarged evidence picture](images/08-enlarged-picture.png)

### 7. All cases

Every saved case, with its status. Case 2, the wrong alarm from above, was dismissed.
Search by number plate, filter, export the list as CSV (for Excel) or JSON, or delete
cases.

![The table of all cases: some waiting, two confirmed, one dismissed](images/09-all-cases.png)

### 8. Dark theme, tablet and phone

The page adapts to the screen, and there is a dark theme.

![The app in the dark theme](images/10-dark-theme.png)

| Tablet | Phone | Phone, dark theme |
|---|---|---|
| <img src="images/11-tablet.png" alt="The app at tablet width" width="300"> | <img src="images/12-phone.png" alt="The app at phone width" width="200"> | <img src="images/13-phone-dark-review.png" alt="Deciding a case on a phone, in the dark theme" width="200"> |

By default the app can be opened only on the PC that runs it.
[Other devices](setup.md#use-it-from-a-phone-or-another-pc) need a setting, and there
is no login.

## What the answers mean

| On screen | Meaning | Saved as a case? |
|---|---|---|
| **Needs your check** | A belt or helmet may be missing, could not be seen, or the app is not sure. | Yes |
| **Belt seen** | The app saw a belt. It can be wrong, above all on road cameras. | No |
| **Helmet found** | A helmet was seen for each rider the app noticed. | No |
| **Nothing to check** / **No rider to check** | The app found nothing it could check. | No |
| **Violation confirmed** | A person looked at the case and confirmed it. | It was one already |
| **Dismissed** | A person looked at the case and said it is fine. | It was one already |

## How good it is

It depends a lot on the camera. "Right" means the app gave the correct clear answer; the
rest was wrong or "not sure", and "not sure" goes to a person.

| Check, best setup | On one road camera in Karachi | On new photos and cameras |
|---|---|---|
| Helmets | 97 of 112 pictures (87%) | 16 of 28 motorcycles (57%) |
| Bare heads that were flagged | 59 of 65 (91%) | 9 of 10 |
| Seat belts | 34 of 54 drivers (63%) | 50 of 113 drivers (44%) |
| Missing belts that were flagged | 15 of 28 (54%) | 20 of 49 (41%) |

The Karachi numbers are the better ones, because the app was set up with pictures of that
camera. **Expect the right-hand column on your own photos.** Seat belts are the hard part:
behind the windscreen, a driver is only a few pixels large.

**A fresh download does not reach these numbers.** Our own models are not published,
because one of the datasets they learned from has no clear licence. With the models
that the project downloads instead, the app gave no clear seat belt answer for any of
the 54 drivers, and flagged 16 of the 65 bare heads.

Everything about the measurements, including what went wrong: [results](accuracy.md) and
[the test on real photos](real-photo-test.md).

## How it is built

```mermaid
flowchart LR
    U[Browser] -->|photo or video| A["Web app<br/>main.py"]
    A --> G["Find vehicles<br/>and people"]
    G --> B["Seat belt check<br/>src/detector.py"]
    G --> H["Helmet check<br/>src/helmet.py"]
    B --> P["Read the number plate<br/>src/plate_recognizer.py"]
    H --> P
    P --> D[("Cases<br/>violations.db")]
    P --> O[("Pictures<br/>output folder")]
    D --> U
    O --> U
```

What happens with a photo:

1. **Find.** A general model finds cars, buses, trucks, motorcycles and people.
2. **Cut out.** Each vehicle is cut out of the photo and looked at on its own.
3. **Look several times.** The helmet model and our own belt model see the cut-out in
   three sizes, and the answers are averaged. One look alone is unsteady.
4. **Match.** Each head is matched to a rider, so that someone standing beside a
   motorcycle does not count.
5. **Save.** If a person should look, the app reads the number plate and saves a case
   with a picture.

A video is read twice: first to learn how traffic moves, then to follow each vehicle
and check its best pictures. The details: [how it works](how-it-works.md).

| Part | Made with |
|---|---|
| Web app and API | Python, FastAPI |
| Finding vehicles, belts, helmets and plates | Ultralytics YOLO, PyTorch |
| Reading number plates | EasyOCR |
| Pictures and videos | OpenCV |
| Saved cases | SQLite (one file, nothing to install) |
| Web page | HTML, CSS and plain JavaScript |
| Tests | pytest, ruff, a Node.js script |

## What is in which folder

| Folder or file | What is in it | Needed to run the app? |
|---|---|---|
| `main.py` | The web app: start here to read the code | yes |
| `src/` | The checks: belts, helmets, videos, number plates, case storage | yes |
| `static/` | The web page | yes |
| `models/` | The model files (downloaded, not in the repository) | yes |
| `requirements.txt` | The packages the app needs | yes |
| `start.bat` | Installs everything and starts the app on Windows | handy |
| `scripts/` | Download the models, measure the accuracy | the download, once |
| `notebooks/` | Train your own models on Kaggle or Colab | no |
| `tests/` | Automatic tests | no |
| `docs/` | This page and the others | no |
| `docker/`, `.github/` | Docker files and automatic checks on GitHub | no |

While it runs, the app makes `violations.db` (the cases), `output/` (their pictures)
and `uploads_tmp/` (videos being checked). They are private and git ignores them.

## The models

| Job | Model | Where from |
|---|---|---|
| Vehicles and people | YOLOv8n | downloaded |
| Seat belts | default model, or our own | downloaded, or trained by us |
| Helmets | default model, or our own, with two optional helpers | downloaded, or trained by us |
| Number plates | plate detector, then EasyOCR | downloaded |

Sources and licences: [model files](../models/README.md). How we trained ours, with all
scores and charts: [training](training/README.md).

## Limits and what could come next

The most important limits:

- No live camera, only uploaded photos and videos.
- Small, distant vehicles are not checked.
- Seat belts are often missed on road cameras.
- Number plates can be wrong or not read.
- There is no login, so it is a tool for one PC, not a public website.

The full list: [limits](how-it-works.md#limits). What would help most:

1. More labelled road photos of drivers with and without belts, from several cameras.
   A larger model and longer training on the same photos did
   [not help](training/README.md#second-run).
2. More tests on roads and cameras the models have never seen. The
   [first one](real-photo-test.md) shows how much that matters.
3. A login, before anyone else uses it over a network.

## Questions and answers

**Does it decide who broke the law?** No. It suggests; a person decides. Even then, a
picture can mislead.

**Does it need the internet?** For the installation, the model download and the first
plate read. After that it works without. The Ultralytics library sends anonymous
usage statistics unless you [turn that off](setup.md#privacy-settings).

**Does it need a graphics card?** No. It was tested on a laptop without one. Videos
take much longer to check than to watch.

**Can I use my own models?** Yes: see [own models](setup.md#own-models).

**How do I start?** [Quick start](../README.md#quick-start-windows).

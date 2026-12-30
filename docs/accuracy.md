# Results

Measured on 2026-12-27 with the finished app and our own trained models (see
[training](training/README.md)), on a CPU laptop (Intel i5-10310U). Those
weights are **not published**, so a fresh download of this project does not give
these results.

**All road results below are from one camera in one place (Karachi) and few
photos. They do not tell how good the app is on other roads.** The photos are
single frames of one recording of about two minutes, about 3 a second. For the
video checks the frames were put together again: nine clips, 89 seconds in all.
Where a frame was missing, the clip repeats the one before it.

For photos and cameras the app had not seen before, see the
[test on real photos](real-photo-test.md): the app is clearly weaker there.

## Seat belts

43 photos (54 drivers), used neither for training nor for choosing the settings
of the belt check. They come from the same recording as some training photos, so
they are not independent of the training data. (The rules that join two boxes of
one vehicle were chosen on all frames, these included.) The photos are from the
dataset `uzairahmad1434/seatbelt-detection` (CC BY 4.0 in its `data.yaml`). Three
boxes around whole cars were left out as labelling mistakes.

| | "No belt" | Not sure | "Belt seen" |
|---|---|---|---|
| 28 drivers without a belt | 15 | 5 | 8 (missed) |
| 26 drivers with a belt | 4 (false alarm) | 3 | 19 |

- "No belt" and "not sure" both go to a person.
- "No belt" answers were right 15 of 19 times.
- "Belt seen" answers were right 19 of 27 times. **It is no all-clear.**
- Counted per photo with `scripts/evaluate.py`: 7 of 28 photos with someone without a belt
  were not flagged, 25.0% (95% range 12.7% to 43.4%).
- 10 of the 15 photos in which every labelled driver wears a belt were still sent
  to a person, 66.7% (95% range 41.7% to 84.8%).

With the belt model that `scripts/download_models.py` fetches, the app gave no clear
answer for any of the 54 drivers: all 43 photos were sent to a person.

## Helmets

112 pictures of 57 motorcycles from the nine clips, never used to train the helmet
models. Nine more motorcycles were left out, because they could not be judged by
eye. The truth was read from enlarged pictures with the help of an AI assistant
and **not double-checked**.

| Our model, all nine clips | Flagged | Not sure | Passed or recognised |
|---|---|---|---|
| 65 pictures with a bare head | 45 | 20 | 0 passed as fine |
| 47 pictures with helmets | 4 (false alarm) | 11 | 32 recognised |

The settings were chosen on two of the clips. The other seven are the fairer test:

| Our model, the seven other clips | Flagged | Not sure | Passed or recognised |
|---|---|---|---|
| 36 pictures with a bare head | 22 | 14 | 0 passed as fine |
| 28 pictures with helmets | 2 (false alarm) | 9 | 17 recognised |

The default helmet model on all nine clips:

| Default model | Flagged | Not sure | Passed or recognised |
|---|---|---|---|
| 65 pictures with a bare head | 16 | 44 | 5 passed as fine |
| 47 pictures with helmets | 3 (false alarm) | 33 | 11 recognised |

### With the two optional helpers

Measured on 2026-12-30 on the same pictures: our model together with a second
helmet model and a rider classifier, both downloaded and not trained by us (see
[model files](../models/README.md#helpers-of-the-helmet-check)). Any of the three can
flag a bare head.

| Three models, all nine clips | Flagged | Not sure | Passed or recognised |
|---|---|---|---|
| 65 pictures with a bare head | 59 | 5 | 1 passed as fine |
| 47 pictures with helmets | 7 (false alarm) | 2 | 38 recognised |

| Three models, the seven other clips | Flagged | Not sure | Passed or recognised |
|---|---|---|---|
| 36 pictures with a bare head | 33 | 3 | 0 passed as fine |
| 28 pictures with helmets | 5 (false alarm) | 0 | 23 recognised |

That is 97 of 112 right instead of 77. The looks and limits of the second model were
chosen on the first two clips. Seven downloaded helmet models were tried in all and
several ways to combine them compared, also on these pictures, so **expect somewhat
less on other roads**. In video this was only run on two of the clips, without
checking each answer by eye. A picture takes about 0.9 seconds on a busy laptop.

Four downloaded seat belt models were tried too. None was better than ours, alone or
together with it.

## Following vehicles in a video

In the nine clips the app followed 88 motorcycles and 106 cars, buses and trucks.
Looked through by eye, **7 of the 88 motorcycles and 1 of the 106 cars were mixed up
with another one**, each time where the clip repeats two frames in a row, so that the
picture stands still. When that happens, one vehicle can hide another.

In a replay of the frames without repeats, 4 of 85 motorcycles and none of 115 cars
were mixed up. A script that notices only vehicles jumping back up the road finds 1
of these 4, and 21 mixed tracks of 180 before the tracking was redesigned.

## Number plates

On 144 **generated** plates, 95 were stored and 91 of those were right (96%). On
the road camera the app could read no plate with certainty, so it stored none. How
well it reads real plates is not known.

## Time

About 0.5 seconds per photo without plate reading. Reading plates takes much
longer: a crowded photo with 20 motorcycles took 20 to 40 seconds. The nine clips
(89 seconds) took about 10 minutes; the result lists 192 vehicles, because 2 of the
motorcycles could not be checked for a rider.

## Measure it on your own photos

`scripts/evaluate.py` gives the same verdicts as the app and saves nothing in the app.

1. Put photos (`.jpg`, `.jpeg`, `.png`, `.bmp` or `.webp`) in `datasets/eval/`
   (create the folder; git ignores it).
2. Make the table: `.venv\Scripts\python.exe scripts\evaluate.py --make-labels`
3. Open `datasets/eval/labels.csv`, fill it in and save it as CSV (in Excel:
   "CSV UTF-8"). Leave a cell empty to skip it.

   | Column | Values |
   |---|---|
   | `file` | filled in for you |
   | `belt` | `worn`, `not_worn`, `not_visible`, `no_vehicle` |
   | `helmet` | `all`, `missing`, `not_visible`, `no_rider` |
   | `plate` | the plate number, or `unreadable` |

4. Run it: `.venv\Scripts\python.exe scripts\evaluate.py`

On Linux and macOS use `python` with the virtual environment active. Options:
`--data FOLDER`, `--check seat_belt|helmet|both`, `--json FILE` (totals),
`--mistakes FILE` (the wrong photos).

How to read the report:

- The key number is **"not flagged at all"**: people without a belt or helmet that
  the app passed as fine. Lower is better.
- It counts **photos, not people or vehicles**. A photo can count as flagged
  because of another rider or another vehicle.
- Quote results as **"x of n" with the 95% range**. With fewer than 30 photos for
  a label, do not trust the number.
- Do not tune the app on the photos you test it with.
- Video is not measured by this tool.
- Plate figures cover labelled plates, although the app itself reads plates only
  for flagged cases. A plate label is left out when the photo has several
  motorcycles, or several cars, buses or trucks that are checked, because it is
  not known which plate was meant.
- Do not share the `--mistakes` file: it names your photos.

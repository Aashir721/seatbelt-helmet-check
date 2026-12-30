# Training our own models

Two models were trained with [the notebook](../../notebooks/train_models.ipynb) on
a free cloud GPU: a helmet model (`With Helmet`, `Without Helmet`) and a
two-class seat belt model (`seatbelt`, `no_seatbelt`). Both start from
`yolo11s.pt` at 640 pixels. The weights are **not published**, because one of the
datasets states no clear licence.

These are the first run's models, and the app's results were measured with them.
The notebook is now set for a [second run](#second-run), which was not better on
the road.

## Datasets

| Model | Kaggle dataset | Licence shown on Kaggle |
|---|---|---|
| Helmet | `chhasnainallahditta/helmet-and-number-plates-detection-pk` (7,496 images, Pakistan) | CC0 |
| Seat belt | `harshal0704/seatbelt-detection4yolov11` (8,000+ images, many inside the car) | Unknown |
| Seat belt | `uzairahmad1434/seatbelt-detection` (313 frames, Karachi road camera) | Apache 2.0 |

The `data.yaml` inside each one says CC BY 4.0 (Roboflow), which differs from the
Kaggle page. Credit the authors and do not re-publish the images.

## Scores

Scores on the test images of the training run. These images come from the same
collections as the training images, partly as neighbouring frames of one video, so
**they are not the accuracy on real roads**. For road results see
[Results](../accuracy.md).

| Model, test images | Class | Boxes | Precision | Recall |
|---|---|---|---|---|
| Seat belt, all | `seatbelt` | 963 | 0.787 | 0.945 |
| Seat belt, all | `no_seatbelt` | 422 | 0.736 | 0.633 |
| Seat belt, road camera only | `seatbelt` | 29 | 0.500 | 0.793 |
| Seat belt, road camera only | `no_seatbelt` | 28 | 0.557 | 0.807 |
| Helmet, all | `With Helmet` | 748 | 0.805 | 0.674 |
| Helmet, all | `Without Helmet` | 637 | 0.706 | 0.692 |

**Recall** is the share of the real cases the model finds. **Precision** is how
often it is right when it says so. The road camera rows rest on very few boxes.

All numbers: [seat belt](seatbelt/metrics.json), [helmet](helmet/metrics.json).
Settings: [seat belt](seatbelt/training_settings.yaml),
[helmet](helmet/training_settings.yaml). History:
[seat belt](seatbelt/training_history.csv),
[helmet](helmet/training_history.csv).

## Second run

A second run used a larger model (`yolo11m.pt`), more epochs and more "no belt"
pictures. Same test images as above:

| Model, test images | Class | Precision, first | second | Recall, first | second | mAP50, first | second |
|---|---|---|---|---|---|---|---|
| Seat belt, all | `seatbelt` | 0.787 | 0.822 | 0.945 | 0.970 | 0.904 | 0.884 |
| Seat belt, all | `no_seatbelt` | 0.736 | 0.889 | 0.633 | 0.656 | 0.661 | 0.707 |
| Seat belt, road camera only | `seatbelt` | 0.500 | 0.515 | 0.793 | 0.690 | 0.733 | 0.638 |
| Seat belt, road camera only | `no_seatbelt` | 0.557 | 0.588 | 0.807 | 0.786 | 0.618 | 0.590 |
| Helmet, all | `With Helmet` | 0.805 | 0.716 | 0.674 | 0.671 | 0.758 | 0.737 |
| Helmet, all | `Without Helmet` | 0.706 | 0.782 | 0.692 | 0.656 | 0.702 | 0.711 |

In the finished app, on the road pictures of [Results](../accuracy.md):

| | First run | Second run |
|---|---|---|
| 28 drivers without a belt | 15 flagged, 5 not sure, 8 missed | 13 flagged, 4 not sure, 11 missed |
| 26 drivers with a belt | 4 false alarms, 3 not sure, 19 seen | 6 false alarms, 1 not sure, 19 seen |
| 65 pictures with a bare head | 45 flagged, 20 not sure, 0 passed | 41 flagged, 20 not sure, 4 passed |
| 47 pictures with helmets | 4 false alarms, 11 not sure, 32 recognised | 4 false alarms, 7 not sure, 36 recognised |

The app's settings were chosen for the first models, so they were chosen anew for
the second ones: belts on 61 validation drivers, helmets on the same two clips as
before. That did not turn it around. On the validation drivers the belt models came
out about level, and on the 112 pictures the helmet model flagged 45 bare heads,
still passed 1 and recognised 26 helmets instead of 32. The numbers are small, so
the differences are not certain. The first run's models stay in use.

All numbers of the second run: [seat belt](seatbelt/metrics_second_run.json),
[helmet](helmet/metrics_second_run.json).

## Charts

These show the first run.

Seat belt:

- [Confusion matrix](seatbelt/test_confusion_matrix.svg),
  [normalised](seatbelt/test_confusion_matrix_normalized.svg),
  [road camera only](seatbelt/test_confusion_matrix_road_camera.svg)
- [Precision and recall](seatbelt/test_precision_recall.svg),
  [F1](seatbelt/test_f1.svg), [training curves](seatbelt/training_curves.svg)

![Seat belt confusion matrix](seatbelt/test_confusion_matrix.svg)

Helmet:

- [Confusion matrix](helmet/test_confusion_matrix.svg),
  [normalised](helmet/test_confusion_matrix_normalized.svg)
- [Precision and recall](helmet/test_precision_recall.svg),
  [F1](helmet/test_f1.svg), [training curves](helmet/training_curves.svg)

![Helmet confusion matrix](helmet/test_confusion_matrix.svg)

## Honest limits

- The test images are close relatives of the training images.
- The road camera data is a single video.
- The helmet data comes from one collection.
- Own photos of your own road, taken from a bridge and labelled, would help most.

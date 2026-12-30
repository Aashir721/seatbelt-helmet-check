# Model files

The weight files are not part of this repository. To fetch them into this folder,
run `python scripts/download_models.py` from the project folder, in the virtual
environment. It checks the SHA-256 of each file it downloads. Files that are
already there are kept and not checked.

| File | Used for | Needed | Source | Licence |
|---|---|---|---|---|
| `seatbelt_yolov8.pt` | seat belts (one class: belt) | yes | [HamzaBurney/driver-safety-monitor](https://github.com/HamzaBurney/driver-safety-monitor) | **none stated** by the source |
| `plate_yolov8.pt` | finding plates | yes | [Koushim/yolov8-license-plate-detection](https://huggingface.co/Koushim/yolov8-license-plate-detection) | listed as MIT on its Hugging Face page (looked up 2026-12-24) |
| `yolov8n.pt` | finding vehicles and people | yes | [Ultralytics assets](https://github.com/ultralytics/assets) | AGPL-3.0 (Ultralytics) |
| `helmet_yolo11m.pt` | helmets | optional | [nnsohamnn/helmet-detection-yolo11](https://huggingface.co/nnsohamnn/helmet-detection-yolo11) | listed as MIT |

Without the helmet file the app runs with the helmet check switched off.

## Helpers of the helmet check

Optional, not downloaded by the script and off by default. Save them in this folder,
under any name, and point the variable at the file. What they change:
[results](../docs/accuracy.md#with-the-two-optional-helpers).

| Variable | Source | Licence |
|---|---|---|
| `HELMET_SECOND_MODEL` | `model/helmet_best.pt` of [Jingjing468/motorcycle-helmet-violation-detection](https://github.com/Jingjing468/motorcycle-helmet-violation-detection) | **none stated** by the source (looked up 2026-12-30): ask the author before you publish or sell anything with it |
| `HELMET_CLASSIFIER` | `helmet_classifier.onnx` of [yomaestro/motorcycle-helmet-classifier](https://huggingface.co/yomaestro/motorcycle-helmet-classifier), trained on the [HELMET dataset](https://osf.io/4pwj8/) | CC BY 4.0: credit the author |

A `.pt` file can run code when it is opened: only use files from a source you trust.

## Own trained models

`seatbelt_yolo11_v2.pt` (two classes) and `helmet_yolo11_v2.pt` can be made with the
[training notebook](../notebooks/train_models.ipynb). Put them in this folder and
point `SEATBELT_MODEL` and `HELMET_MODEL` at them; see
[setup](../docs/setup.md#own-models). Our trained weights are **not published**,
because one of their datasets states no clear licence. How they scored:
[training](../docs/training/README.md).

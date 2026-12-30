# API

The app serves it at <http://localhost:8000>. Interactive documentation is at
<http://localhost:8000/docs> (that page loads its scripts from the internet).
There is no login.

## Endpoints

| Method and path | What it does |
|---|---|
| `GET /` | The web console (its files are under `/static/`). |
| `GET /health` | Health check. |
| `GET /checks` | Which checks can run, and why not. |
| `GET /stats` | Totals, average time, CPU or GPU, uptime. |
| `POST /detect` | Check a photo. Form field `file`; `check` is `seat_belt` (default) or `helmet`. |
| `POST /videos` | Start a video check. Form field `file`; `check` is `seat_belt` (default), `helmet` or `both`. Answers `202` with a `job_id`. |
| `GET /videos/{job_id}` | Progress and results of that video. |
| `GET /videos/{job_id}/vehicles/{number}.jpg` | Picture of one vehicle. |
| `DELETE /videos/{job_id}` | Cancel the video. Cases already saved stay. |
| `GET /violations` | Saved cases, newest first. Options: `limit` (1 to 1000, default 100), `status`, `check_type`. |
| `PATCH /violations/{violation_id}` | Record a decision, as JSON: `{"status": "violation"}`, `"dismissed"` or `"needs_review"`. Add `"processed": false` to undo. |
| `DELETE /violations/{violation_id}` | Delete one case and its picture. |
| `DELETE /violations` | Delete **all** cases and pictures. |
| `GET /annotated/{violation_id}` | Evidence picture of a case. |
| `GET /export` | All cases as JSON. |
| `GET /export/csv` | All cases as CSV. |

The examples below have the shape of real answers, from a run with drawn pictures
and scripted models.

## Check a photo for seat belts

```powershell
curl.exe -F "file=@photo.jpg" -F "check=seat_belt" http://127.0.0.1:8000/detect
```

(On Linux and macOS use `curl`.)

```json
{
  "success": true,
  "timestamp": 1798327887.54,
  "verdict": "needs_review",
  "reason": "no_seatbelt",
  "violation_detected": false,
  "vehicle_scene": true,
  "total_persons_detected": 2,
  "violators": [
    {"person_box": [561, 223, 646, 316], "confidence": 0.9,
     "class_name": "no_seatbelt", "seatbelt_status": "no_seatbelt"}
  ],
  "vehicles": [
    {"n": 1, "verdict": "belt_found", "reason": null, "box": [55, 197, 395, 462]},
    {"n": 2, "verdict": "needs_review", "reason": "no_seatbelt",
     "box": [470, 197, 810, 462],
     "license_plate": {"number": "DEMO-002", "confidence": 0.9,
                       "plate_box": [584, 379, 696, 409], "is_valid_format": true},
     "violation_id": 1, "annotated_image": "output/DEMO-002_1.jpg"}
  ],
  "processing_time": 2.34
}
```

`vehicles` lists each checked car, bus or truck. The top `verdict` and `reason`
are those of the most serious one. Only a photo judged as a whole has
`license_plate`, `violation_id` and `annotated_image` at the top, and no
`vehicles`. A `note` says what was not checked, a `warning` what went wrong.
`violators` lists the "no belt" boxes even though the verdict is `needs_review`
and `violation_detected` is `false`.

## Check a photo for helmets

```powershell
curl.exe -F "file=@photo.jpg" -F "check=helmet" http://127.0.0.1:8000/detect
```

```json
{
  "success": true,
  "timestamp": 1798327888.99,
  "check": "helmet",
  "verdict": "needs_review",
  "reason": "no_helmet",
  "violation_detected": false,
  "vehicle_scene": true,
  "total_persons_detected": 2,
  "violators": [],
  "motorcycles": [
    {"n": 1, "verdict": "needs_review", "reason": "no_helmet", "riders": 2,
     "box": [321, 331, 657, 555],
     "license_plate": {"number": "DEMO-006", "confidence": 0.9,
                       "plate_box": [300, 406, 398, 442], "is_valid_format": true},
     "violation_id": 3, "annotated_image": "output/DEMO-006_3.jpg"}
  ],
  "processing_time": 1.38
}
```

## Check a video

`POST /videos` answers at once:

```json
{"job_id": "bc924ac9fe6445baa2f09f4e5a1c1442"}
```

Ask `GET /videos/{job_id}` until `state` is `done`, `failed` or `cancelled`
(before that it is `queued` or `running`):

```json
{
  "job_id": "bc924ac9fe6445baa2f09f4e5a1c1442",
  "check": "both",
  "state": "done",
  "progress": 1.0,
  "vehicles": [
    {"n": 1, "check": "seat_belt", "verdict": "needs_review", "reason": "no_seatbelt",
     "time": 1.2, "plate": "DEMO-004", "plate_valid": true, "violation_id": 4,
     "warning": null,
     "image": "/videos/bc924ac9fe6445baa2f09f4e5a1c1442/vehicles/1.jpg"},
    {"n": 2, "check": "helmet", "verdict": "helmet_found", "reason": null,
     "riders": 1, "time": 5.4, "plate": null, "plate_valid": false,
     "violation_id": null, "warning": null,
     "image": "/videos/bc924ac9fe6445baa2f09f4e5a1c1442/vehicles/2.jpg"}
  ],
  "error": null,
  "note": null
}
```

A vehicle whose case was deleted has `case_deleted`.

## Record a decision

In Windows PowerShell 5.1:

```powershell
curl.exe -X PATCH http://127.0.0.1:8000/violations/1 -H "Content-Type: application/json" -d '{\"status\": \"violation\"}'
```

In bash or PowerShell 7 (use `curl.exe` on Windows):

```bash
curl -X PATCH http://127.0.0.1:8000/violations/1 -H "Content-Type: application/json" -d '{"status": "violation"}'
```

```json
{"success": true, "id": 1, "status": "violation"}
```

A saved case, from `GET /violations`:

```json
{
  "success": true,
  "violations": [
    {"id": 1, "timestamp": "2026-12-27T04:31:25.548933", "plate_number": "DEMO-002",
     "plate_confidence": 0.9, "location": null, "image_path": "DEMO-002_1.jpg",
     "violation_type": "no_seatbelt", "processed": 1, "status": "violation",
     "source": "image", "video_time": null, "check_type": "seat_belt"}
  ]
}
```

## Errors

Errors come as `{"detail": "..."}` with a text. Most `422` answers are different:
`detail` is a list of entries such as `{"type": ..., "loc": [...], "msg": ...}`.

| Code | Meaning |
|---|---|
| `400` | The file cannot be used. |
| `403` | The request came from another website, or used a host name other than `localhost`, an IP address or the name in `SEATBELT_HOST`. |
| `404` | No such case, video job or picture. |
| `409` | A video is already being checked. |
| `413` | The file is too large. |
| `422` | A field or option has a value that is not allowed. |
| `503` | The helmet check is off. |

## What `confidence` means

In `license_plate`, `confidence` is only how sure the app is that it **found a
plate**, not that the number is right. `plate_confidence` of a saved case
(`confidence` in the CSV export) means the same. `is_valid_format` is `true` only
if the number is certain enough to be stored.

## Names that differ

The same thing has different names in different places:

| Meaning | In a request or answer | In a saved case |
|---|---|---|
| Kind of check | `check` | `check_type` |
| Why | `reason` | `violation_type` |
| Plate number | `license_plate.number` (photo), `plate` (video) | `plate_number` (CSV: `plate`) |
| Plate detector confidence | `license_plate.confidence` | `plate_confidence` (CSV: `confidence`) |
| Number is certain | `is_valid_format` (photo), `plate_valid` (video) | only certain numbers are stored |
| Evidence picture | `annotated_image` (photo), `image` (video) | `image_path` (CSV: `image_name`) |

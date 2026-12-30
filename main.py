"""The web app: serves the console and the API for seat belt and helmet checks."""

import ipaddress
import json
import logging
import os
import re
import tempfile
import threading
import time
import webbrowser
from contextlib import asynccontextmanager
from typing import Annotated, Literal
from urllib.parse import urlsplit

import cv2
from fastapi import FastAPI, File, Form, HTTPException, Path, Query, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, StrictBool

from src.detector import SeatBeltDetector, car_scene, same_vehicle
from src.helmet import (
    SECOND_BARE_CONFIDENCE,
    SECOND_HELMET_CONFIDENCE,
    SECOND_LOOKS,
    HelmetDetector,
    RiderClassifier,
    check_riders,
    find_riders,
    make_scene,
    plate_is_own,
)
from src.plate_recognizer import LicensePlateRecognizer
from src.utils import annotate_violation, decode_image, enlarge
from src.video import (
    FLAGGED,
    Busy,
    VideoJobs,
    check_video,
    checkable,
    scale_boxes,
    strongest_belt,
    too_far_note,
    vehicle_boxes,
    video_suffix,
)
from src.violation_tracker import ViolationTracker

SEATBELT_MODEL = os.environ.get('SEATBELT_MODEL', 'models/seatbelt_yolov8.pt')
PLATE_MODEL = os.environ.get('PLATE_MODEL', 'models/plate_yolov8.pt')
GATE_MODEL = os.environ.get('GATE_MODEL', 'models/yolov8n.pt')
# Optional: without this file the app runs, with the helmet check switched off.
HELMET_MODEL = os.environ.get('HELMET_MODEL', 'models/helmet_yolo11m.pt')
# Optional helpers of the helmet check, off unless a path is set
HELMET_SECOND_MODEL = os.environ.get('HELMET_SECOND_MODEL', '')
HELMET_CLASSIFIER = os.environ.get('HELMET_CLASSIFIER', '')
# What a "model is missing" message tells the user to run (the Docker image sets it).
DOWNLOAD_HINT = os.environ.get('SEATBELT_DOWNLOAD_HINT', 'python scripts/download_models.py')
OUTPUT_DIR = 'output'
DB_PATH = 'violations.db'
# Uploads are written here (in the working directory), not in the system temp folder.
UPLOAD_DIR = 'uploads_tmp'
UPLOAD_PREFIX = 'seatbelt_video_'
# Only this PC can reach the server unless SEATBELT_HOST is set (e.g. 0.0.0.0).
HOST = os.environ.get('SEATBELT_HOST') or '127.0.0.1'  # empty would mean every network
MAX_UPLOAD_MB = 20
MAX_VIDEO_MB = 200
MAX_MOTORCYCLES = 20  # per photo; each one costs a helmet check and a plate read
MAX_CARS = 20  # the same for cars, buses and trucks in a seat belt check
# The models are not thread safe; a video job and /detect take turns.
MODEL_LOCK = threading.Lock()
STATIC_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'static')
START_TIME = time.time()
Status = Literal['violation', 'needs_review', 'dismissed']  # same as tracker STATUSES
CheckType = Literal['seat_belt', 'helmet']  # same as tracker CHECK_TYPES
VideoCheck = Literal['seat_belt', 'helmet', 'both']
CaseId = Annotated[int, Path(ge=1, le=2**63 - 1)]  # the range SQLite can store
logger = logging.getLogger(__name__)


def _local_url():
    """The address to open in a browser on this PC."""
    host = 'localhost' if HOST in ('127.0.0.1', '0.0.0.0', '::') else HOST
    return f"http://[{host}]:8000" if ':' in host else f"http://{host}:8000"


def _host_allowed(host):
    """Is the Host header localhost, an IP address or the name in SEATBELT_HOST?

    A DNS name made to point at this app (rebinding) looks like the app's own
    site to a browser, so no other name is answered. An address cannot be made
    to point somewhere else.
    """
    match = re.fullmatch(r'(?:\[([^][]*)\]|([^][:@]+))(?::\d*)?', host)
    if not match:
        return False
    ipv6, name = match.groups()
    try:
        if ipv6 is not None:
            ipaddress.IPv6Address(ipv6)
        elif name.rstrip('.') not in ('localhost', HOST.lower().rstrip('.')):
            ipaddress.IPv4Address(name)  # strict: refuses 127.1 and 2130706433
    except ValueError:
        return False
    return True


def _refusal(request):
    """Why a request is refused (it may come from another website), or None."""
    host = request.headers.get('host', '').lower()
    if not _host_allowed(host):
        return "Refused: open the app by localhost or its IP address"
    if request.method not in ('POST', 'PUT', 'PATCH', 'DELETE'):
        return None
    origin = request.headers.get('origin')
    foreign = request.headers.get('sec-fetch-site') == 'cross-site'
    if origin is not None:  # "null" has no host, so it never matches
        try:
            parts = urlsplit(origin)
        except ValueError:
            parts = urlsplit('')
        port = ':443' if parts.scheme == 'https' else ':80'  # may be left out
        netloc = parts.netloc.lower()
        foreign = (foreign or not netloc
                   or netloc.removesuffix(port) != host.removesuffix(port))
    return "Refused: this request came from another website" if foreign else None


def _require_model(path):
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"Model not found: {path}\n"
            f"Download it first: {DOWNLOAD_HINT}"
        )


def load_models():
    """Load the real models at startup, not on import, so tests can replace this."""
    for path in (SEATBELT_MODEL, PLATE_MODEL, GATE_MODEL):
        _require_model(path)
    print(f"Loading seat belt detector ({SEATBELT_MODEL})...")
    detector = SeatBeltDetector(SEATBELT_MODEL, gate_model_path=GATE_MODEL)
    print(f"Loading number plate reader ({PLATE_MODEL})...")
    plates = LicensePlateRecognizer(PLATE_MODEL)
    return detector, plates


def load_helmet():
    """(helmet detector, None), or (None, why the helmet check is off)."""
    if not os.path.isfile(HELMET_MODEL):
        return None, ("The helmet model file is missing. "
                      f"Run: {DOWNLOAD_HINT}")
    for path in filter(None, (HELMET_SECOND_MODEL, HELMET_CLASSIFIER)):
        if not os.path.isfile(path):
            return None, f"The helmet model file {os.path.basename(path)} is missing"
    try:
        print(f"Loading helmet detector ({HELMET_MODEL})...")
        helmet = HelmetDetector(HELMET_MODEL)
        if HELMET_SECOND_MODEL:
            print(f"Loading second helmet detector ({HELMET_SECOND_MODEL})...")
            helmet.second = HelmetDetector(HELMET_SECOND_MODEL, SECOND_LOOKS,
                                           SECOND_BARE_CONFIDENCE, SECOND_HELMET_CONFIDENCE)
        if HELMET_CLASSIFIER:
            print(f"Loading rider classifier ({HELMET_CLASSIFIER})...")
            helmet.classifier = RiderClassifier(HELMET_CLASSIFIER)
        return helmet, None
    except Exception:
        logger.exception("Could not load the helmet model")
        return None, "The helmet model file could not be loaded"


def _require_helmet():
    if app.state.helmet is None:
        raise HTTPException(status_code=503, detail=app.state.helmet_reason)


def _prepare_upload_dir():
    """Create the upload folder and delete videos left over by an earlier run."""
    folder = os.path.abspath(UPLOAD_DIR)
    os.makedirs(folder, exist_ok=True)
    with os.scandir(folder) as entries:
        for entry in entries:
            if entry.name.startswith(UPLOAD_PREFIX) and entry.is_file():
                try:
                    os.remove(entry.path)
                except OSError:
                    logger.exception("Could not delete a leftover upload")
    return folder


@asynccontextmanager
async def lifespan(app):
    app.state.detector, app.state.plates = load_models()  # before any file is created
    app.state.helmet, app.state.helmet_reason = load_helmet()
    print("Opening the case list...")
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    app.state.tracker = ViolationTracker(DB_PATH, OUTPUT_DIR)
    app.state.videos = VideoJobs(app.state.detector, app.state.plates, app.state.tracker,
                                 save_case, revise_case, MODEL_LOCK,
                                 helmet=app.state.helmet)
    _stats.update(analyses=0, total_time=0.0)
    if getattr(app.state, 'open_browser', False):
        threading.Timer(2.0, webbrowser.open, [_local_url()]).start()
    # Starlette spools large multipart uploads to the default temp folder
    system_temp, tempfile.tempdir = tempfile.tempdir, _prepare_upload_dir()
    try:
        yield
        app.state.videos.shutdown()  # the worker writes to the database
        app.state.tracker.conn.close()
    finally:
        tempfile.tempdir = system_temp


app = FastAPI(
    title="Seat Belt and Helmet Check",
    description="Seat belt and helmet checks with automatic "
                "number plate recognition",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def no_cache_static(request, call_next):
    """Never cache the dashboard files - stale browser copies break the UI."""
    response = await call_next(request)
    if response.status_code == 413:
        # FastAPI answers an oversized Content-Length with plain text.
        limit = MAX_VIDEO_MB if request.url.path == '/videos' else MAX_UPLOAD_MB
        return JSONResponse({"detail": f"File is too large (limit {limit} MB)"},
                            status_code=413)
    if request.url.path.startswith('/static/') or request.url.path == '/':
        response.headers['Cache-Control'] = 'no-store, max-age=0'
    return response


@app.middleware("http")
async def refuse_other_websites(request, call_next):
    """Refuse before the body is read; see _refusal."""
    reason = _refusal(request)
    if reason:
        return JSONResponse({"detail": reason}, status_code=403)
    return await call_next(request)


_stats_lock = threading.Lock()
_stats = {'analyses': 0, 'total_time': 0.0}


@app.get("/")
def dashboard():
    """Serve the web dashboard."""
    return FileResponse(os.path.join(STATIC_DIR, 'index.html'))


@app.get("/stats")
def get_stats():
    """Dashboard stats: totals, average processing time, engine, uptime."""
    counts = app.state.tracker.counts()
    with _stats_lock:
        avg = round(_stats['total_time'] / _stats['analyses'], 2) if _stats['analyses'] else None
        return {
            'analyses': _stats['analyses'],
            'violations': counts['violations'],
            'needs_review': counts['needs_review'],
            'plates_read': counts['plates_read'],
            'avg_time': avg,
            'engine': 'gpu' if app.state.plates.use_gpu else 'cpu',
            'uptime': round(time.time() - START_TIME),
        }


@app.get("/annotated/{violation_id}")
def annotated_image(violation_id: CaseId):
    """Serve the annotated evidence image for a logged violation."""
    row = app.state.tracker.get_by_id(violation_id)
    if not row:
        raise HTTPException(status_code=404, detail="Violation not found")
    name = row.get('image_path')
    path = (os.path.join(OUTPUT_DIR, os.path.basename(name)) if name
            else os.path.join(OUTPUT_DIR, f'violation_{violation_id}.jpg'))
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Annotated image not found")
    # A video merge can replace the picture of an existing case
    return FileResponse(path, media_type='image/jpeg',
                        headers={'Cache-Control': 'no-cache'})


def _write_evidence(case_id, image, plate, plate_info, box, reason, check_type):
    """Write the annotated image. Returns its file name, or None if that failed."""
    image_name = f"{plate or 'unread'}_{case_id}.jpg"
    try:
        annotated = annotate_violation(image, (plate_info or {}).get('plate_box'),
                                       plate, box, reason, check_type)
        written = cv2.imwrite(os.path.join(OUTPUT_DIR, image_name), annotated)
    except (cv2.error, OSError):
        logger.exception("Could not write the evidence image for case %s", case_id)
        written = False
    return image_name if written else None


def _plate_text(plate_info):
    info = plate_info or {}
    return info.get('plate_text') if info.get('is_valid') else None


def save_case(tracker, image, status, reason, plate_info=None, box=None,
              source='image', video_time=None, check_type='seat_belt'):
    """Store one case with its evidence image (from a photo or a video).

    A plate that is missing or has an unrecognised format is stored as NULL.
    Returns (record id, image path, or None if the image could not be written).
    """
    plate = _plate_text(plate_info)
    case_id = tracker.log_violation(
        plate_number=plate,
        confidence=plate_info.get('confidence') if plate else None,
        violation_type=reason,
        status=status,
        source=source,
        video_time=video_time,
        check_type=check_type,
    )
    image_name = _write_evidence(case_id, image, plate, plate_info, box, reason,
                                 check_type)
    if not image_name:
        return case_id, None
    tracker.set_image_name(case_id, image_name)
    return case_id, os.path.join(OUTPUT_DIR, image_name)


def revise_case(tracker, case_id, image, reason, plate_info, box, video_time,
                check_type='seat_belt'):
    """Update a video case in place (see ViolationTracker.revise).

    Returns (False if the case was reviewed or deleted, image path or None).
    """
    names = []

    def write():
        names.append(_write_evidence(case_id, image, _plate_text(plate_info),
                                     plate_info, box, reason, check_type))
        return names[0]

    if not tracker.revise(case_id, reason, video_time, write):
        return False, None
    return True, os.path.join(OUTPUT_DIR, names[0]) if names[0] else None


def _requested_check(form, query):
    """The check named as a form field or a query parameter (default seat_belt)."""
    if form and query and form != query:
        raise HTTPException(status_code=422, detail="Two different checks were asked for")
    return form or query or 'seat_belt'


def _read_plate(image):
    """(plate info or None, list with a warning if the reader crashed)."""
    try:
        with MODEL_LOCK:
            return app.state.plates.recognize(image), []
    except Exception:
        logger.exception("Plate recognition failed")
        return None, ["The plate reader failed; the case is saved without a plate"]


def _plate_response(plate_info, plate_box):
    return {"number": plate_info['plate_text'],
            "confidence": plate_info['confidence'],
            "plate_box": plate_box,
            "is_valid_format": plate_info['is_valid']}


def _save_and_report(report, warnings, *case, **kwargs):
    """Save a case and put its id, picture and warnings into the response."""
    case_id, image_path = save_case(app.state.tracker, *case, **kwargs)
    report["violation_id"] = case_id
    if image_path:
        report["annotated_image"] = image_path.replace('\\', '/')
    else:
        warnings.append("Case saved, but the evidence image could not be written")
    if warnings:
        report["warning"] = '. '.join(warnings)


# The overall answer for a picture is that of its most serious vehicle
_SERIOUS = ('violation', 'no_helmet', 'no_seatbelt', 'helmet_not_visible',
            'belt_not_visible', 'low_confidence', 'helmet_found', 'belt_found', None)


def _seriousness(item):
    verdict, reason = item['verdict'], item['reason']
    return _SERIOUS.index(
        verdict if verdict in ('violation', 'helmet_found', 'belt_found') else reason)


def _read_own_plate(scene):
    """_read_plate for one vehicle; a plate that may be another's is dropped."""
    plate_info, warnings = _read_plate(scene.plate_image)
    if (plate_info and plate_info['plate_box']
            and not plate_is_own(scene, plate_info['plate_box'])):
        plate_info = None
    return plate_info, warnings


def _save_vehicle(item, scene, verdict, reason, marked, check_type):
    """One vehicle's case: its own picture with the marked boxes (of scene.image),
    and its own plate. Both are added to item."""
    plate_info, warnings = _read_own_plate(scene)
    evidence, scale = enlarge(scene.image)
    if plate_info and plate_info['plate_box']:
        x1, y1, x2, y2 = plate_info['plate_box']
        left, top = scene.plate_offset
        inside = [x1 + left, y1 + top, x2 + left, y2 + top]  # in the crop
        x, y = scene.origin
        full = [inside[0] + x, inside[1] + y, inside[2] + x, inside[3] + y]
        plate_info = {**plate_info, 'plate_box': scale_boxes([inside], scale)[0]}
    else:
        full = None
    if plate_info and plate_info['plate_text']:
        item["license_plate"] = _plate_response(plate_info, full)
    _save_and_report(item, warnings, evidence, verdict, reason, plate_info,
                     scale_boxes(marked, scale), check_type=check_type)


def _find_cars(image):
    """(all that the gate model sees, the car, bus and truck boxes, the ones of
    them that are checked: large enough, at most MAX_CARS, the largest, the
    motorcycle boxes)."""
    with MODEL_LOCK:
        found = app.state.detector.find_in_photo(image, people=True)
    height, width = image.shape[:2]
    cars = sorted(vehicle_boxes(found, width, height))
    largest = sorted(filter(checkable, cars), reverse=True,
                     key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    bikes = vehicle_boxes(found, width, height, ('motorcycle',))
    return found, cars, sorted(largest[:MAX_CARS]), bikes


def _check_one_car(image, car, rivals, other_cars, bikes, save=True):
    """One car is one case. rivals: the other cars that are checked, so that no
    belt goes to one that is not; other_cars and bikes: all other vehicles, whose
    plates are not this car's.

    Returns (the item of this car, its belt detections).
    """
    with MODEL_LOCK:
        verdict, reason, detections = app.state.detector.check_car(image, car, rivals)
    item = {"verdict": verdict, "reason": reason, "box": car}
    if save and verdict in FLAGGED:
        # a motorcycle boxed like the car itself is the same vehicle seen twice
        scene = car_scene(image, car, other_cars,
                          [b for b in bikes if not same_vehicle(car, b)])
        # mark the strongest belt box, without one the car itself
        best = strongest_belt(detections)
        x, y = scene.origin
        x1, y1, x2, y2 = best['person_box'] if best else car
        _save_vehicle(item, scene, verdict, reason,
                      [[x1 - x, y1 - y, x2 - x, y2 - y]], 'seat_belt')
    return item, detections


def _check_belts(image, save=True):
    """The /detect answer for seat belts. save=False only decides (evaluate.py):
    no plate is read and nothing is stored.

    Every car, bus or truck is judged on its own. If none can be checked, the
    whole photo is (a person, a photo taken inside a car)."""
    found, cars, checked, bikes = _find_cars(image)
    large = sum(map(checkable, cars))
    notes = []
    if large > len(checked):
        notes.append(f"{len(cars)} vehicles were found; only the "
                     f"{MAX_CARS} largest were checked")
    if len(cars) > large:
        notes.append(too_far_note(len(cars) - large))
    note = {"note": '. '.join(notes)} if notes else {}
    if not checked:
        return {**note, **_check_whole_photo(image, found, save)}

    items, detections, violators = [], [], []
    for number, car in enumerate(checked, 1):
        item, seen = _check_one_car(image, car, [c for c in checked if c != car],
                                    [c for c in cars if c != car], bikes, save)
        items.append({"n": number, **item})
        detections += seen
        if item['reason'] == 'no_seatbelt':
            violators += seen
    worst = min(items, key=_seriousness)
    return {
        **note,
        "verdict": worst['verdict'],
        "reason": worst['reason'],
        "violation_detected": worst['verdict'] == 'violation',
        "vehicle_scene": True,
        "total_persons_detected": len(detections),
        "violators": violators,
        "vehicles": items,
    }


def _check_whole_photo(image, found, save):
    """The seat belt answer for a photo without a car that can be checked."""
    detector = app.state.detector
    with MODEL_LOCK:
        result = detector.detect(image, found=found)
    # a motorcycle scene has no belt to judge, whatever the belt model saw
    detections = [] if result.get('motorcycle_only') else result['detections']
    violators = detector.get_violators(detections)
    verdict, reason = detector.assess(result)

    response = {
        "verdict": verdict,
        "reason": reason,
        "violation_detected": verdict == 'violation',
        "vehicle_scene": result['vehicle_scene'],
        "total_persons_detected": len(detections),
        "violators": violators,
    }

    # Cases a person may need to act on: read the plate and save them
    if save and verdict in FLAGGED:
        plate_info, warnings = _read_plate(image)
        if plate_info and plate_info['plate_text']:
            response["license_plate"] = _plate_response(plate_info,
                                                        plate_info['plate_box'])

        # Draw the strongest "no belt" box, else the strongest belt box
        best = strongest_belt(detections)
        box = best['person_box'] if best else None
        _save_and_report(response, warnings, image, verdict, reason, plate_info, box)
    return response


def _check_one_motorcycle(image, bike, riders, other_bikes, people, other_riders,
                          cars, rivals, save=True):
    """One motorcycle is one case: its own riders, evidence and plate."""
    item = {"verdict": 'no_vehicle', "reason": None, "riders": len(riders), "box": bike}
    scene = make_scene(image, bike, riders, other_bikes, people, other_riders, cars)
    # rivals: the other motorcycles that are checked, so no head goes to one that is not
    x, y = scene.origin
    with MODEL_LOCK:
        verdict, reason, marked, _ = check_riders(
            app.state.helmet, scene,
            [[b[0] - x, b[1] - y, b[2] - x, b[3] - y] for b in rivals])
    item.update(verdict=verdict, reason=reason)
    if save and verdict in FLAGGED:
        _save_vehicle(item, scene, verdict, reason, marked, 'helmet')
    return item


def _find_motorcycles(image):
    """(motorcycle boxes, person boxes, the riders of each motorcycle, the car,
    bus and truck boxes)."""
    with MODEL_LOCK:
        found = app.state.detector.find_in_photo(image, people=True)
    height, width = image.shape[:2]
    bikes = sorted(vehicle_boxes(found, width, height, ('motorcycle',)))
    people = vehicle_boxes(found, width, height, ('person',))
    cars = vehicle_boxes(found, width, height)
    return bikes, people, find_riders(bikes, people), cars


def _check_helmets(image, save=True):
    """The /detect answer for helmets; save=False as in _check_belts."""
    bikes, people, riders, cars = _find_motorcycles(image)
    largest = sorted(range(len(bikes)), reverse=True,
                     key=lambda i: (bikes[i][2] - bikes[i][0]) * (bikes[i][3] - bikes[i][1]))
    checked = sorted(largest[:MAX_MOTORCYCLES])
    items = [_check_one_motorcycle(
        image, bikes[i], riders[i], bikes[:i] + bikes[i + 1:], people,
        [r for j, own in enumerate(riders) if j != i for r in own], cars,
        [bikes[j] for j in checked if j != i], save)
        for i in checked]
    for number, item in enumerate(items, 1):
        item["n"] = number
    worst = min(items, key=_seriousness, default={"verdict": 'no_vehicle', "reason": None})
    note = ({"note": f"{len(bikes)} motorcycles were found; only the "
                     f"{MAX_MOTORCYCLES} largest were checked"}
            if len(bikes) > MAX_MOTORCYCLES else {})
    return {
        **note,
        "check": 'helmet',
        "verdict": worst['verdict'],
        "reason": worst['reason'],
        "violation_detected": worst['verdict'] == 'violation',
        "vehicle_scene": bool(bikes),
        "total_persons_detected": sum(len(own) for own in riders),
        "violators": [],
        "motorcycles": items,
    }


@app.post("/detect", max_body_size=MAX_UPLOAD_MB * 1024 * 1024)
def detect_violation(
        file: Annotated[UploadFile, File()],
        check: Annotated[CheckType | None, Form()] = None,
        check_query: Annotated[CheckType | None, Query(alias='check')] = None):
    """Check an image for seat belts or helmets and identify number plates.

    Returns JSON with the verdict (violation, needs_review, belt_found,
    helmet_found or no_vehicle), its reason, and for saved cases the plate and
    evidence image. A helmet check lists each motorcycle in "motorcycles". A seat
    belt check lists each car, bus or truck in "vehicles", each with its own plate
    and case; only a photo without such a vehicle that can be checked has one
    verdict, plate and case at the top level.

    In "license_plate", "confidence" is only how sure the app is that it found a
    plate there, not that the number is right (the same holds for plate_confidence
    of a saved case). "is_valid_format" says whether the number is certain enough
    to be stored: a known format with letters and digits, read the same way twice.

    A seat belt check does not answer violation by itself: a "no belt" answer is
    needs_review with the reason no_seatbelt. "violators" lists those boxes.
    """
    start_time = time.time()
    check = _requested_check(check, check_query)
    if check == 'helmet':
        _require_helmet()

    contents = file.file.read()
    try:
        image = decode_image(contents)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    result = _check_helmets(image) if check == 'helmet' else _check_belts(image)

    processing_time = round(time.time() - start_time, 2)
    with _stats_lock:
        _stats['analyses'] += 1
        _stats['total_time'] += processing_time

    return JSONResponse(content={"success": True, "timestamp": time.time(), **result,
                                 "processing_time": processing_time})


def _store_upload(source):
    """Stream an uploaded video to UPLOAD_DIR under a generated name."""
    head = source.read(12)
    suffix = video_suffix(head)
    if not suffix:
        raise HTTPException(status_code=400,
                            detail="Please upload an MP4, MOV, AVI, MKV or WebM video")
    handle, path = tempfile.mkstemp(prefix=UPLOAD_PREFIX, suffix=suffix,
                                    dir=os.path.abspath(UPLOAD_DIR))
    try:
        with os.fdopen(handle, 'wb') as target:
            size, chunk = 0, head
            while chunk:
                size += len(chunk)
                if size > MAX_VIDEO_MB * 1024 * 1024:
                    raise HTTPException(status_code=413, detail="File is too large")
                target.write(chunk)
                chunk = source.read(1024 * 1024)
        check_video(path)
    except ValueError as e:
        os.remove(path)
        raise HTTPException(status_code=400, detail=str(e))
    except BaseException:
        os.remove(path)
        raise
    return path


@app.post("/videos", status_code=202, max_body_size=MAX_VIDEO_MB * 1024 * 1024)
def upload_video(
        file: Annotated[UploadFile, File()],
        check: Annotated[VideoCheck | None, Form()] = None,
        check_query: Annotated[VideoCheck | None, Query(alias='check')] = None):
    """Start the check of a video. Poll /videos/{job_id} for results."""
    check = _requested_check(check, check_query)
    if check != 'seat_belt':
        _require_helmet()
    jobs = app.state.videos
    busy = HTTPException(status_code=409, detail="A video is already being checked. "
                                                 "Wait for it or cancel it.")
    try:
        jobs.reserve()
    except Busy:
        raise busy from None
    try:
        path = _store_upload(file.file)
        try:
            job_id = jobs.start(path, check)
        except BaseException:
            os.remove(path)
            raise
    except Busy:  # the server is shutting down
        jobs.release()
        raise busy from None
    except BaseException:
        jobs.release()  # on success start() has already freed the slot
        raise
    return {"job_id": job_id}


def _video_job(job_id):
    job = app.state.videos.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Video job not found")
    return job


@app.get("/videos/{job_id}")
def video_status(job_id: str):
    return app.state.videos.snapshot(_video_job(job_id))


@app.get("/videos/{job_id}/vehicles/{number}.jpg")
def video_screenshot(job_id: str, number: int):
    data = app.state.videos.screenshot(_video_job(job_id), number)
    if not data:
        raise HTTPException(status_code=404, detail="Screenshot not found")
    return Response(content=data, media_type='image/jpeg')


@app.delete("/videos/{job_id}")
def cancel_video(job_id: str):
    """Cancel a job. Cases it has already saved stay in the history."""
    _video_job(job_id).cancel.set()
    return {"success": True, "job_id": job_id}


app.mount('/static', StaticFiles(directory=STATIC_DIR), name='static')


@app.get("/violations")
def get_violations(limit: Annotated[int, Query(ge=1, le=1000)] = 100,
                   status: Status | None = None,
                   check_type: CheckType | None = None):
    """Retrieve recent cases, optionally only one status or one kind of check."""
    violations = app.state.tracker.get_violations(limit, status, check_type)
    return JSONResponse(content={"success": True, "violations": violations})


class Review(BaseModel):
    status: Status
    processed: StrictBool = True  # False only to undo a decision


@app.patch("/violations/{violation_id}")
def review_violation(violation_id: CaseId, review: Review):
    """Record a person's decision on a case (confirm, dismiss or reopen).

    "processed": false puts the case back as not yet reviewed, to undo a decision.
    """
    if not app.state.tracker.set_status(violation_id, review.status, review.processed):
        raise HTTPException(status_code=404, detail="Violation not found")
    return {"success": True, "id": violation_id, "status": review.status}


@app.delete("/violations/{violation_id}")
def delete_violation(violation_id: CaseId):
    """Delete a violation record and its evidence image."""
    removed = app.state.tracker.delete_by_id(violation_id)
    if not removed:
        raise HTTPException(status_code=404, detail="Violation not found")
    return JSONResponse(content={"success": True, "deleted": violation_id})


@app.delete("/violations")
def clear_violations():
    """Clear all violation records and evidence images."""
    removed = app.state.tracker.delete_all()
    return JSONResponse(content={"success": True, "cleared": removed})


@app.get("/export")
def export_report():
    """Export all violation records as JSON (built on request, nothing is saved)."""
    violations = app.state.tracker.get_violations(limit=-1)
    return Response(content=json.dumps(violations, indent=2),
                    media_type='application/json',
                    headers={'Content-Disposition':
                             'attachment; filename="violations_report.json"'})


@app.get("/export/csv")
def export_csv():
    """Download all violation records as CSV (built on request, nothing is saved)."""
    return Response(content=app.state.tracker.export_csv(), media_type='text/csv',
                    headers={'Content-Disposition':
                             'attachment; filename="violations.csv"'})


@app.get("/checks")
def available_checks():
    """Which checks can run, for the dashboard."""
    return {"seat_belt": {"available": True, "reason": None},
            "helmet": {"available": app.state.helmet is not None,
                       "reason": app.state.helmet_reason}}


@app.get("/health")
def health_check():
    return {"status": "healthy", "models_loaded": True}


if __name__ == "__main__":
    import uvicorn

    print("\n" + "=" * 60)
    print(f"  Dashboard : {_local_url()}")
    print(f"  API docs  : {_local_url()}/docs")
    print("=" * 60 + "\n")
    app.state.open_browser = True
    uvicorn.run(app, host=HOST, port=8000)

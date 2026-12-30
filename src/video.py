"""Seat belt and helmet check of an uploaded video.

Frames are sampled, each vehicle is followed so that it is counted once, and its
clearest crops get the same check as a photo: belts for cars, buses and trucks,
helmets for motorcycles. One job runs at a time, in a background thread; only
the latest job's results are kept in memory.

A video is read in two rounds. The first finds the vehicles in every sampled
frame and keeps only their boxes and colours; from them it learns how traffic
usually moves at each place of the picture. The second follows the vehicles with
that knowledge, cuts them out and judges them.
"""
import contextlib
import itertools
import logging
import math
import os
import threading
import uuid
from typing import NamedTuple

import cv2
import numpy as np

from src.detector import car_scene, same_vehicle
from src.helmet import (
    check_riders,
    find_riders,
    group_box,
    make_scene,
    overlap_share,
    plate_is_own,
)
from src.plate_recognizer import LicensePlateRecognizer
from src.utils import MAX_IMAGE_PIXELS, annotate_violation, enlarge

MAX_SECONDS = 120
MAX_VEHICLES = 300         # results kept per job (a busy road: about 140 a minute)
SAMPLES_PER_SECOND = 5
FIRST_ROUND = 0.5          # share of the progress bar for the first round
DEFAULT_FPS = 30.0         # used when the file does not say
MIN_SIGHTINGS = 3
MIN_FPS = 3                # with fewer pictures a second, following is unreliable
# Of a motorcycle's height: with less picture above it, a rider is cut off and the
# detector may not see the person at all
RIDER_ROOM = 0.5
MAX_UNSEEN = 1.0           # seconds; a vehicle unseen for longer is a new one
BEST_CROPS = 3
RIDERLESS_SAMPLES = 24     # pictures kept of a motorcycle seen without a rider
RIDERLESS_BYTES = 200 * 1024 * 1024  # and for all followed motorcycles together
RIDERLESS_PICKS = (0.2, 0.6, 0.85)  # checked: one in each third of its time in view
MIN_VEHICLE_SIDE = 96      # px, shorter box side; below this nothing can be judged
SEATBELT_VEHICLES = ('car', 'bus', 'truck')
FLAGGED = ('violation', 'needs_review')
TOO_LONG = f"Video is too long (limit {MAX_SECONDS // 60} minutes)"
CHANGED = "The video could not be read a second time. Please try again"
UNREADABLE = "Unable to read the video. Please upload an MP4, MOV, AVI, MKV or WebM file"

logger = logging.getLogger(__name__)
_iou = LicensePlateRecognizer._iou


# ---------- reading ----------

def video_suffix(head):
    """File suffix for the first bytes of a known video container, else None.

    Checked before OpenCV sees the file, so that playlist-like text files (which
    FFmpeg would follow to other files or addresses) are never opened.
    """
    if head[4:8] in (b'ftyp', b'moov', b'mdat', b'wide', b'free', b'skip'):
        return '.mp4'
    if head[:4] == b'RIFF' and head[8:12] == b'AVI ':
        return '.avi'
    if head[:4] == b'\x1a\x45\xdf\xa3':
        return '.mkv'
    return None


def _open(path):
    return cv2.VideoCapture(path, cv2.CAP_FFMPEG)


def _fps(capture):
    fps = capture.get(cv2.CAP_PROP_FPS)
    return fps if math.isfinite(fps) and 0 < fps <= 1000 else None


def check_video(path):
    """Quick check at upload. Raises ValueError with a user-facing message."""
    capture = _open(path)
    try:
        ok, frame = capture.read() if capture.isOpened() else (False, None)
        if not ok:
            raise ValueError(UNREADABLE)
        if frame.shape[0] * frame.shape[1] > MAX_IMAGE_PIXELS:
            raise ValueError("Video frames are too large (limit 25 megapixels)")
        fps, frames = _fps(capture), capture.get(cv2.CAP_PROP_FRAME_COUNT)
        if fps and frames / fps > MAX_SECONDS:
            raise ValueError(TOO_LONG)
    finally:
        capture.release()


# ---------- following vehicles ----------

def _centre(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def _touches_edge(box, width, height):
    return box[0] <= 1 or box[1] <= 1 or box[2] >= width - 1 or box[3] >= height - 1


def crop_score(frame, box):
    """Rank a sighting: whole vehicles first, then large and sharp ones."""
    x1, y1, x2, y2 = box
    height, width = frame.shape[:2]
    grey = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2GRAY)
    sharpness = cv2.Laplacian(grey, cv2.CV_64F).var()
    return (not _touches_edge(box, width, height),
            (x2 - x1) * (y2 - y1) * math.sqrt(sharpness + 1))


def checkable(box):
    """Is the vehicle large enough in the picture for anything to be judged?"""
    return min(box[2] - box[0], box[3] - box[1]) >= MIN_VEHICLE_SIDE


def too_far_note(count):
    what = 'vehicle was' if count == 1 else 'vehicles were'
    return f"{count} {what} too far away to check"


# ---------- who is who ----------
# The limits of following. A "box size" is the longer side of the last box.

class Limits(NamedTuple):
    reach: float  # how far from its expected place a vehicle may be, in box sizes
    first: float  # first link with nothing known about the place: any direction
    known: float  # first link where the usual movement at the place is known


LEARN_LIMITS = Limits(reach=0.75, first=1.6, known=1.0)   # first round: careful
FOLLOW_LIMITS = Limits(reach=1.0, first=1.6, known=1.2)
AREA_CHANGE = (0.45, 2.6)  # a box cannot shrink or grow more than this at once
COLOUR_LIMIT = 26          # mean difference of two fingerprints (LAB values)
COLOUR_WEIGHT = 0.02       # one LAB value of difference counts as this many box sizes
STANDING_OVERLAP = 0.7     # a box on its last one this much has not moved
MOVING = 0.25              # box sizes per sample; slower is standing or creeping
LEAST_STEP = 0.4           # a moving vehicle makes at least this share of its step
FLOW_NEIGHBOURS = 7        # the usual movement: median of this many nearest moves
FLOW_FEWEST = 4            # and at least this many
FLOW_NEAR = 0.13           # within this share of the picture's width


def fingerprint(frame, box, motorcycle=False):
    """A few mean colours of a vehicle, to tell it from the next one. A motorcycle
    is taken with its rider, who is above its box."""
    x1, y1, x2, y2 = box
    width, height = x2 - x1, y2 - y1
    up, down, side, cells = ((-0.8, 0.1, 0.05, (3, 5)) if motorcycle
                             else (0.06, 0.06, 0.12, (3, 4)))
    part = frame[max(0, int(y1 + up * height)):int(y2 - down * height),
                 max(0, int(x1 + side * width)):int(x2 - side * width)]
    if not part.size:
        return None
    small = cv2.resize(cv2.cvtColor(part, cv2.COLOR_BGR2LAB), cells,
                       interpolation=cv2.INTER_AREA)
    return small.astype(np.int16).ravel()


def _colour_gap(first, second):
    if first is None or second is None:
        return 0.0
    return float(np.mean(np.abs(first - second)))


class Flow:
    """How traffic usually moves at each place of the picture (pixels per second)."""

    def __init__(self, width):
        self.width = width
        self.moves = []  # (x, y, speed to the right, speed downwards)
        self._array = None

    def add(self, before, after, seconds):
        (ax, ay), (bx, by) = _centre(before), _centre(after)
        self.moves.append((ax, ay, (bx - ax) / seconds, (by - ay) / seconds))
        self._array = None

    def at(self, box):
        """(vx, vy) at the place of box, or None if too little is known there or
        the vehicles there move in different ways."""
        if len(self.moves) < FLOW_FEWEST:
            return None
        if self._array is None:
            self._array = np.array(self.moves)
        x, y = _centre(box)
        distance = np.hypot(self._array[:, 0] - x, self._array[:, 1] - y)
        nearest = np.argsort(distance, kind='stable')[:FLOW_NEIGHBOURS]
        nearest = nearest[distance[nearest] < FLOW_NEAR * self.width]
        if len(nearest) < FLOW_FEWEST:
            return None
        speeds = self._array[nearest, 2:]
        usual = np.median(speeds, axis=0)
        speed = math.hypot(*usual)
        spread = np.mean(np.hypot(*(speeds - usual).T))
        if not speed or spread >= 0.7 * speed + self.width / 64:
            return None
        return float(usual[0]), float(usual[1])


class Sample(NamedTuple):
    """What the first round keeps of one sampled frame."""
    index: int
    time: float
    cars: list
    car_looks: list  # their fingerprints
    bikes: list
    bike_looks: list
    people: list


def learn_flow(samples, width):
    """Follow the stored boxes once and keep the moves of the vehicles that were
    followed to the end. Cars and motorcycles teach one shared flow."""
    seen = Flow(width)  # what is known so far, while learning
    trackers = [VehicleTracker(flow=seen, limits=LEARN_LIMITS) for _ in range(2)]
    tracks = []
    for sample in samples:
        tracks += trackers[0].update(sample.time, None, sample.cars, sample.car_looks)
        tracks += trackers[1].update(sample.time, None, sample.bikes, sample.bike_looks)
    tracks += trackers[0].finish() + trackers[1].finish()
    learned = Flow(width)
    for track in tracks:
        for (then, before), (now, after) in itertools.pairwise(track.path):
            learned.add(before, after, now - then)
    return learned


class Track:
    """One vehicle followed over the sampled frames. cars, bikes: the boxes of
    the current frame (lists the caller refills for each frame)."""

    _ids = itertools.count()

    def __init__(self, time, box, cars=(), bikes=()):
        self.cars, self.bikes = cars, bikes
        self.path = [(time, box)]
        self.look = None  # the fingerprint of the last sighting
        self.id = next(self._ids)
        self.together = set()  # ids of tracks seen apart from it: other vehicles
        self.box, self.time, self.first_time = box, time, time
        self.velocity = (0.0, 0.0)
        self.sightings = 1
        self.crops = []  # best first: ((big enough, crop score), time, image)

    def move(self, time, box):
        dt = time - self.time
        if dt > 0:
            (ax, ay), (bx, by) = _centre(self.box), _centre(box)
            vx, vy = (bx - ax) / dt, (by - ay) / dt
            if self.sightings > 1:
                vx, vy = (vx + self.velocity[0]) / 2, (vy + self.velocity[1]) / 2
            self.velocity = (vx, vy)
        self.box, self.time = box, time
        self.path.append((time, box))
        self.sightings += 1

    def keep_crop(self, time, frame, box):
        def scene():
            # each vehicle has one box (vehicle_boxes); a motorcycle boxed like
            # this car is this car seen twice
            return car_scene(
                frame, box,
                [b for b in self.cars if b != box],
                [b for b in self.bikes if not same_vehicle(box, b)])
        self._keep_best(self.crops, self._score(frame, box), time, scene)

    @staticmethod
    def _score(frame, box):
        return checkable(box), crop_score(frame, box)  # a big enough sighting wins

    @staticmethod
    def _keep_best(crops, score, time, make, limit=BEST_CROPS):
        """make() builds the picture; it is only called if the score gets in."""
        if len(crops) == limit and score <= crops[-1][0]:
            return
        crops.append((score, time, make()))
        crops.sort(key=lambda c: c[0], reverse=True)
        del crops[limit:]

    def big_enough(self):
        return self.crops[0][0][0]  # even the best sighting may be too small


class MotorcycleTrack(Track):
    """A motorcycle. seen maps each box of the current frame to (riders, other
    motorcycles, people, other riders, cars). The crops take in the riders, up and
    sideways."""

    def __init__(self, time, box, seen):
        super().__init__(time, box)
        self.seen = seen
        self.ridden_sightings = 0
        self.cut_off = False  # a rider may be where the picture ends
        self.rider_places = []  # (motorcycle centre, its size, riders from there)
        self.empty = []  # evenly spaced pictures of it without a rider
        self.empty_seen, self.spacing = 0, 1

    def keep_crop(self, time, frame, box):
        riders, other_bikes, people, other_riders, cars = self.seen[tuple(box)]
        score = self._score(frame, group_box(box, riders))

        def scene():
            return make_scene(frame, box, riders, other_bikes, people, other_riders,
                              cars)
        if not riders:
            height, width = frame.shape[:2]
            self.cut_off = self.cut_off or box[1] < RIDER_ROOM * (box[3] - box[1]) or any(
                overlap_share(person, box) > 0
                and (_touches_edge(person, width, height)
                     or _touches_edge(box, width, height))
                for person in people)
        if riders:
            self.ridden_sightings += 1
            x, y = _centre(box)
            self.rider_places.append((
                (x, y), max(box[2] - box[0], box[3] - box[1]),
                [(_centre(r)[0] - x, _centre(r)[1] - y) for r in riders]))
            self._keep_best(self.crops, score, time, scene)
            return
        if self.empty_seen % self.spacing == 0:
            self.empty.append((score, time, scene()))
            if len(self.empty) > RIDERLESS_SAMPLES:
                self.thin()
        self.empty_seen += 1

    def thin(self):
        """Drop every other riderless picture; the rest stay evenly spaced."""
        del self.empty[1::2]
        self.spacing *= 2

    def empty_bytes(self):
        return sum(scene.image.nbytes + scene.plate_image.nbytes
                   for _, _, scene in self.empty)

    def riderless_picks(self):
        """Pictures spread over its whole time in view, not the sharpest ones:
        those are often the ones with a passer-by covering the motorcycle."""
        big = [sample for sample in self.empty if sample[0][0]]
        return [big[i] for i in sorted({int(len(big) * at) for at in RIDERLESS_PICKS}
                                       if big else ())]

    @staticmethod
    def _same_seat(first, second):
        """A person kept the same place on the motorcycle between two sightings."""
        return any(math.dist(a, b) < 0.25 * first[1] for a in first[2] for b in second[2])

    def follows(self):
        """The motorcycle moved on and a person moved with it."""
        return any(math.dist(a[0], b[0]) >= 0.5 * a[1] and self._same_seat(a, b)
                   for a, b in itertools.combinations(self.rider_places, 2))

    def passed_by(self):
        """The person moved across the motorcycle: someone passing."""
        places = self.rider_places
        return len(places) > 1 and not self._same_seat(places[0], places[-1])

    def ridden(self):
        """Seen with a rider at least half of the time, or with one who travels
        with it, so that a person walking past a parked motorcycle does not count."""
        return 2 * self.ridden_sightings >= self.sightings or self.follows()

    def big_enough(self):
        return self.crops[0][0][0] if self.ridden() else bool(self.riderless_picks())


def limit_riderless(tracks):
    """Keep fewer riderless pictures per motorcycle when together they are too big.

    Pictures are never shrunk (a saved case shows one). Each motorcycle keeps at
    least 3 to 5, enough to check, so very many large ones can exceed the limit.
    """
    share = RIDERLESS_BYTES // max(1, len(tracks))
    for track in tracks:
        while len(track.empty) > 5 and track.empty_bytes() > share:
            track.thin()


class VehicleTracker:
    """Gives each box of a frame to the followed vehicle it fits best: by where
    that vehicle is expected from its own movement (at first, from the usual
    movement there), by size and by colour. A vehicle that stands still stays.

    Splitting one vehicle into two is preferred to mixing two. Limits:
    - a vehicle in fewer than MIN_SIGHTINGS samples is not counted;
    - one that moves more than `first` box sizes per sample where nothing is known
      about the traffic is not followed;
    - motorcycles riding close together can be mixed, also clearly different
      ones, above all where the picture stands still (7 of 88 motorcycles and
      1 of 106 cars on road clips).
    """

    def __init__(self, new_track=Track, flow=None, limits=FOLLOW_LIMITS):
        self.tracks = []
        self.new_track = new_track
        self.flow, self.limits = flow, limits
        self._learns = limits is LEARN_LIMITS

    def _cost(self, track, box, look, time, usual):
        """How badly box fits track (smaller is better), or None if it cannot."""
        colour = _colour_gap(track.look, look)
        if colour > COLOUR_LIMIT:
            return None
        last, seconds = track.box, time - track.time
        width, height = last[2] - last[0], last[3] - last[1]
        size = max(width, height)
        standing = (track.sightings == 1
                    or math.hypot(*track.velocity) * seconds < MOVING * size)
        if standing and _iou(last, box) >= STANDING_OVERLAP:
            return 0.15 + COLOUR_WEIGHT * colour
        change = (box[2] - box[0]) * (box[3] - box[1]) / (width * height)
        if not AREA_CHANGE[0] <= change <= AREA_CHANGE[1]:
            return None
        (ax, ay), (bx, by) = _centre(last), _centre(box)
        step = (bx - ax, by - ay)
        velocity = track.velocity if track.sightings > 1 else usual
        if velocity is None:
            far = math.hypot(*step) / size
            return far + 0.3 + COLOUR_WEIGHT * colour if far < self.limits.first else None
        expected = (velocity[0] * seconds, velocity[1] * seconds)
        off = math.dist(step, expected) / size
        if off > (self.limits.reach if track.sightings > 1 else self.limits.known):
            return None
        length = math.hypot(*expected)
        along = (step[0] * expected[0] + step[1] * expected[1]) / (length or 1)
        if length > MOVING * size and along < LEAST_STEP * length:
            return None  # a moving vehicle does not stop or turn back at once
        return off + COLOUR_WEIGHT * colour

    def update(self, time, frame, boxes, prints=None):
        """Add one sampled frame's vehicle boxes and their fingerprints. Without a
        frame no pictures are kept. Returns the tracks that ended."""
        ended = [t for t in self.tracks if time - t.time > MAX_UNSEEN + 1e-6]
        self.tracks = [t for t in self.tracks if t not in ended]
        prints = prints or [None] * len(boxes)

        pairs = []
        for i, track in enumerate(self.tracks):
            usual = (self.flow.at(track.box)
                     if self.flow and track.sightings == 1 else None)
            for j, box in enumerate(boxes):
                cost = self._cost(track, box, prints[j], time, usual)
                if cost is not None:
                    pairs.append((cost, i, j))
        used_tracks, used_boxes = set(), set()
        for _, i, j in sorted(pairs):
            if i in used_tracks or j in used_boxes:
                continue
            used_tracks.add(i)
            used_boxes.add(j)
            track = self.tracks[i]
            if self._learns and track.sightings > 1:
                self.flow.add(track.box, boxes[j], time - track.time)
            track.move(time, boxes[j])
            track.look = prints[j]
            if frame is not None:
                track.keep_crop(time, frame, boxes[j])

        for j, box in enumerate(boxes):
            if j not in used_boxes:
                track = self.new_track(time, box)
                track.look = prints[j]
                if frame is not None:
                    track.keep_crop(time, frame, box)
                self.tracks.append(track)
        return [t for t in ended if t.sightings >= MIN_SIGHTINGS]

    def finish(self):
        ended, self.tracks = self.tracks, []
        return [t for t in ended if t.sightings >= MIN_SIGHTINGS]


def vehicle_boxes(detections, width, height, classes=SEATBELT_VEHICLES):
    """Boxes of the wanted classes clipped to the frame, one per object.

    The model can report one vehicle or person twice (see same_vehicle); only the
    more confident box is kept.
    """
    kept = []
    for d in sorted(detections, key=lambda d: d['confidence'], reverse=True):
        if d['class_name'] not in classes:
            continue
        x1, y1, x2, y2 = d['box']
        box = [max(0, x1), max(0, y1), min(width, x2), min(height, y2)]
        if box[2] - box[0] < 2 or box[3] - box[1] < 2:
            continue
        motorcycle = d['class_name'] == 'motorcycle'
        if not any(same_vehicle(box, other, motorcycle) for other in kept):
            kept.append(box)
    return kept


# ---------- judging one vehicle ----------

def combine(verdicts):
    """One (verdict, reason) from the crops' verdicts; disagreement -> review.

    A bare head, or a sure "no belt", in any crop stays the reason, as in a photo.
    """
    if len(set(verdicts)) > 1:
        for _, reason in verdicts:
            if reason in ('no_helmet', 'no_seatbelt'):
                return 'needs_review', reason
    if len({verdict for verdict, _ in verdicts}) > 1:
        return 'needs_review', 'low_confidence'
    reasons = {reason for _, reason in verdicts}
    return verdicts[0][0], reasons.pop() if len(reasons) == 1 else 'low_confidence'


def strongest_belt(detections):
    """The strongest "no belt" detection, else the strongest belt one, else None."""
    return max(detections, default=None,
               key=lambda d: (d['seatbelt_status'] == 'no_seatbelt', d['confidence']))


def scale_boxes(boxes, scale, offset=(0, 0)):
    """Boxes moved by offset (before scaling), then scaled."""
    return [[int((box[0] + offset[0]) * scale), int((box[1] + offset[1]) * scale),
             int((box[2] + offset[0]) * scale), int((box[3] + offset[1]) * scale)]
            for box in boxes]


def _jpeg(image):
    ok, data = cv2.imencode('.jpg', image)
    return data.tobytes() if ok else None


# ---------- jobs ----------

class Busy(Exception):
    pass


class _Cancelled(Exception):
    pass


class VideoJob:
    def __init__(self, path, check='seat_belt'):
        self.id = uuid.uuid4().hex
        self.path = path
        self.check = check  # seat_belt, helmet or both
        self.state = 'queued'
        self.progress = 0.0
        self.error = None
        self.note = None
        self.too_far = 0  # vehicles too small in the picture to check
        self.limited = False  # stopped at MAX_VEHICLES
        self.unsure = 0  # motorcycles with a rider seen too rarely, or cut off
        self.slow = False  # fewer than MIN_FPS pictures a second
        self.vehicles = []  # dicts; 'jpeg' and '_...' keys stay on the server
        self.cancel = threading.Event()


class VideoJobs:
    """Runs one video job at a time and keeps the latest job's results."""

    def __init__(self, detector, plates, tracker, save_case, revise_case, model_lock,
                 helmet=None):
        self.detector, self.plates, self.tracker = detector, plates, tracker
        self.helmet = helmet
        self.save_case, self.revise_case = save_case, revise_case
        self.model_lock = model_lock
        self.job = None
        self._thread = None
        self._reserved = False
        self._closed = False
        self._lock = threading.Lock()

    def reserve(self):
        """Claim the worker while an upload is received. Raises Busy."""
        with self._lock:
            running = self.job and self.job.state in ('queued', 'running')
            if self._closed or self._reserved or running:
                raise Busy
            self._reserved = True

    def release(self):
        with self._lock:
            self._reserved = False

    def start(self, path, check='seat_belt'):
        """Process the file in the background; the file is deleted afterwards."""
        with self._lock:
            if self._closed:
                raise Busy
            job = VideoJob(path, check)
            thread = threading.Thread(target=self._run, args=(job,),
                                      name='video-job', daemon=True)
            thread.start()
            # only now: a job whose thread never started must not look "running"
            self.job, self._thread = job, thread
            self._reserved = False
            return job.id

    def get(self, job_id):
        job = self.job
        return job if job and job.id == job_id else None

    def snapshot(self, job):
        with self._lock:
            vehicles = [{k: v for k, v in vehicle.items()
                         if k != 'jpeg' and not k.startswith('_')}
                        for vehicle in job.vehicles]
            result = {'job_id': job.id, 'check': job.check, 'state': job.state,
                      'progress': round(job.progress, 3), 'vehicles': vehicles,
                      'error': job.error, 'note': job.note}
        for vehicle in vehicles:  # a person may have deleted the case meanwhile
            case_id = vehicle['violation_id']
            if case_id and not self.tracker.get_by_id(case_id):
                vehicle.update(violation_id=None, case_deleted=True)
        return result

    def screenshot(self, job, number):
        with self._lock:
            if 1 <= number <= len(job.vehicles):
                return job.vehicles[number - 1]['jpeg']
        return None

    def shutdown(self):
        """Cancel and wait, so the database is not closed under the worker."""
        with self._lock:
            self._closed = True
            thread = self._thread
            if self.job:
                self.job.cancel.set()
        if thread:
            thread.join()

    # ---------- worker ----------

    def _run(self, job):
        state = 'failed'
        try:
            job.state = 'running'
            self._process(job)
            state = 'done'
        except _Cancelled:
            state = 'cancelled'
        except ValueError as e:
            job.error = str(e)
        except Exception:
            logger.exception("Video processing failed")
            job.error = "The video could not be processed"
        finally:
            try:
                os.remove(job.path)
            except OSError:
                logger.exception("Could not delete the uploaded video")
            if state == 'done':
                job.progress = 1.0
            job.state = state  # last, so a finished job has no file left

    @staticmethod
    def _check_cancel(job):
        if job.cancel.is_set():
            raise _Cancelled

    def _count_frames(self, job):
        """Read through the file once: the header can be wrong about the length,
        and a too long video must be refused before anything is saved."""
        capture = _open(job.path)
        try:
            fps = _fps(capture) or DEFAULT_FPS
            frames = 0
            while capture.grab():
                self._check_cancel(job)
                frames += 1
                if frames / fps > MAX_SECONDS:
                    raise ValueError(TOO_LONG)
        finally:
            capture.release()
        if not frames:
            raise ValueError(UNREADABLE)
        return frames, fps

    def _sampled(self, job, total, fps):
        """Yield (index, time, frame) of the frames that are looked at."""
        capture = _open(job.path)
        try:
            last_sample = -1
            for index in range(total):
                self._check_cancel(job)
                if not capture.grab():
                    break
                time = index / fps
                sample = int(time * SAMPLES_PER_SECOND + 1e-6)
                if sample == last_sample:
                    continue
                last_sample = sample
                ok, frame = capture.retrieve()
                if ok:
                    yield index, time, frame
        finally:
            capture.release()

    def _find(self, job, total, fps):
        """The first round: what is where in each sampled frame."""
        samples, frame_width = [], 0
        helmets = job.check != 'seat_belt'
        with contextlib.closing(self._sampled(job, total, fps)) as frames:
            for index, time, frame in frames:
                with self.model_lock:
                    found = (self.detector.find_vehicles(frame, people=True) if helmets
                             else self.detector.find_vehicles(frame))
                height, frame_width = frame.shape[:2]
                cars = vehicle_boxes(found, frame_width, height)
                bikes = vehicle_boxes(found, frame_width, height, ('motorcycle',))
                samples.append(Sample(
                    index, time, cars, [fingerprint(frame, b) for b in cars], bikes,
                    [fingerprint(frame, b, motorcycle=True) for b in bikes],
                    vehicle_boxes(found, frame_width, height, ('person',))))
                job.progress = FIRST_ROUND * index / total
        return samples, frame_width

    def _process(self, job):
        total, fps = self._count_frames(job)  # before the slow rounds
        job.slow = fps < MIN_FPS
        self._set_note(job)
        samples, width = self._find(job, total, fps)
        self._check_cancel(job)
        flow = learn_flow(samples, width)
        self._follow(job, total, fps, {s.index: s for s in samples}, flow)

    def _follow(self, job, total, fps, samples, flow):
        """The second round: follow the vehicles, cut them out and judge them."""
        belts, helmets = job.check != 'helmet', job.check != 'seat_belt'
        seen = {}  # motorcycle box -> (riders, other bikes, people, other riders,
        #            cars)
        cars_now, bikes_now = [], []  # the boxes of the current frame
        # cars and motorcycles are followed apart
        vehicles = VehicleTracker(
            lambda time, box: Track(time, box, cars_now, bikes_now), flow)
        motorcycles = VehicleTracker(
            lambda time, box: MotorcycleTrack(time, box, seen), flow)
        plates_seen = {}  # (check, valid plate) -> vehicles
        read = 0
        with contextlib.closing(self._sampled(job, total, fps)) as frames:
            for index, time, frame in frames:
                sample = samples.get(index)
                if sample is None:
                    continue
                read += 1
                cars_now[:], bikes_now[:] = sample.cars, sample.bikes
                ended = []
                if belts:
                    ended += vehicles.update(time, frame, sample.cars, sample.car_looks)
                if helmets:
                    bikes, people = sample.bikes, sample.people
                    seen.clear()
                    riders = find_riders(bikes, people)
                    seen.update({tuple(bike): (
                        own, [b for b in bikes if b != bike], people,
                        [r for b, others in zip(bikes, riders) if b != bike
                         for r in others], sample.cars)
                        for bike, own in zip(bikes, riders)})
                    ended += motorcycles.update(time, frame, bikes, sample.bike_looks)
                    limit_riderless(motorcycles.tracks)
                current = [t for t in vehicles.tracks + motorcycles.tracks
                           if t.time == time]
                ids = [t.id for t in current]
                for track in current:  # one box each, so these are other vehicles
                    track.together.update(ids)
                if not self._judge_all(job, ended, plates_seen):
                    return
                job.progress = FIRST_ROUND + (0.99 - FIRST_ROUND) * index / total
        if not samples or read < 0.9 * len(samples):  # removed or damaged meanwhile
            raise ValueError(CHANGED)
        self._judge_all(job, vehicles.finish() + motorcycles.finish(), plates_seen)

    def _judge_all(self, job, tracks, plates_seen):
        """False once the per-job vehicle limit is reached."""
        for track in sorted(tracks, key=lambda t: t.first_time):
            if not track.big_enough():
                job.too_far += 1
                self._set_note(job)
                continue
            if len(job.vehicles) >= MAX_VEHICLES:
                job.limited = True
                self._set_note(job)
                return False
            self._judge(job, track, plates_seen)
        return True

    @staticmethod
    def _set_note(job):
        notes = []
        if job.slow:
            notes.append(f"This video has fewer than {MIN_FPS} pictures a second, so "
                         "vehicles can be mixed up or missed")
        if job.too_far:
            notes.append(too_far_note(job.too_far))
        if job.unsure:
            what = 'motorcycle' if job.unsure == 1 else 'motorcycles'
            notes.append(f"{job.unsure} {what} could not be checked for a rider")
        if job.limited:
            notes.append(f"Only the first {MAX_VEHICLES} vehicles were checked")
        job.note = '. '.join(notes) or None

    def _judge(self, job, track, plates_seen):
        """Check one vehicle's best crops; save it if a person should look."""
        if isinstance(track, MotorcycleTrack):
            if track.ridden():
                looks = self._helmet_looks(job, track.crops)
            else:
                # no rider: only a bare head seen at different times counts
                looks = self._helmet_looks(job, track.riderless_picks())
                flagged = [look for look in looks if look['verdict'][0] in FLAGGED]
                if len(flagged) < min(2, len(looks)):
                    self._no_rider(job, track)
                    return
                looks = flagged
        else:
            looks = self._belt_looks(job, track)

        verdict, reason = combine([look['verdict'] for look in looks])
        # Screenshot: the crop with the strongest evidence, else the clearest one
        best = max(looks, key=lambda look: look['rank'])
        check = best['check']
        vehicle = self._result(check, verdict, reason, best['time'])
        if check == 'helmet':
            vehicle['riders'] = max(look['riders'] for look in looks)
        if verdict not in FLAGGED:
            self._add(job, vehicle, _jpeg(best['image']))
            return

        # after the best look, those that could take its place as evidence
        ordered = sorted(looks, key=lambda look: (
            look is not best, look['verdict'] != best['verdict']))
        plate_info, plate_image, warning = self._read_plate(job, ordered)
        self._check_cancel(job)
        vehicle['warning'] = warning
        if plate_info:
            vehicle['plate'] = plate_info['plate_text']
            # A track can mix two vehicles, so a plate is only stored if it was
            # read in the evidence picture; a look with the same verdict can be that
            read_in = next(l for l in ordered if l['plate_image'] is plate_image)
            if plate_info['is_valid'] and read_in['verdict'] == best['verdict']:
                best = read_in
                vehicle['time'] = round(best['time'], 1)
            if read_in is not best:
                plate_info = {**plate_info, 'plate_box': None, 'is_valid': False}
            elif plate_info['plate_box']:
                plate_info = {**plate_info,
                              'plate_box': best['place_plate'](plate_info['plate_box'])}
            vehicle['plate_valid'] = plate_info['is_valid']
        case = (best['image'], plate_info, best['box'], vehicle['time'])
        key = (check, vehicle['plate'])
        if vehicle['plate_valid']:
            # the same plate is the same vehicle, unless both were seen apart
            earlier = next((v for v in plates_seen.get(key, [])
                            if not v['_tracks'] & track.together), None)
            if earlier:
                earlier['_tracks'].add(track.id)
                self._merge(job, earlier, verdict, reason, case)
                return

        jpeg = self._save(vehicle, case)
        # _case holds a full picture; a merge only needs it for a violation
        vehicle.update(_case=case if verdict == 'violation' else None,
                       _violation_seen=verdict == 'violation',
                       _tracks={track.id})
        self._add(job, vehicle, jpeg)
        if vehicle['plate_valid']:
            plates_seen.setdefault(key, []).append(vehicle)

    def _no_rider(self, job, track):
        """Show a motorcycle as having no rider, or say that this cannot be told."""
        if track.cut_off or (track.ridden_sightings and not track.passed_by()):
            job.unsure += 1
            self._set_note(job)
            return
        picks = track.riderless_picks()
        _, time, scene = picks[len(picks) // 2]
        self._add(job, {**self._result('helmet', 'no_vehicle', None, time), 'riders': 0},
                  _jpeg(enlarge(scene.image)[0]))

    @staticmethod
    def _result(check, verdict, reason, time):
        return {'check': check, 'verdict': verdict, 'reason': reason,
                'time': round(time, 1), 'plate': None, 'plate_valid': False,
                'violation_id': None, 'warning': None}

    def _belt_looks(self, job, track):
        looks = []
        for (big, _), time, scene in track.crops:
            if not big:
                continue
            self._check_cancel(job)
            rivals = [car for car in scene.others if checkable(car)]
            with self.model_lock:
                verdict, reason, detections = self.detector.check_car(
                    scene.image, scene.bike, rivals)
            image, scale = enlarge(scene.image)
            detection = strongest_belt(detections)
            looks.append({
                'check': 'seat_belt', 'time': time, 'image': image,
                'verdict': (verdict, reason),
                'box': (scale_boxes([detection['person_box']], scale)[0]
                        if detection else None),
                'rank': (reason == 'no_seatbelt',
                         detection['confidence'] if detection else 0.0),
                'plate_image': scene.plate_image,
                'place_plate': lambda box, scale=scale: scale_boxes([box], scale)[0],
                'own_plate': lambda box, scene=scene: plate_is_own(scene, box)})
        return looks

    def _helmet_looks(self, job, crops):
        looks = []
        for (big, _), time, scene in crops:
            if not big:
                continue
            self._check_cancel(job)
            with self.model_lock:
                verdict, reason, marked, sure = check_riders(
                    self.helmet, scene, scene.other_bikes)
            image, scale = enlarge(scene.image)
            looks.append({
                'check': 'helmet', 'time': time, 'image': image,
                'verdict': (verdict, reason), 'riders': len(scene.riders),
                'box': scale_boxes(marked, scale),
                'rank': (reason == 'no_helmet', sure),
                'plate_image': scene.plate_image,
                'place_plate': lambda box, offset=scene.plate_offset, scale=scale:
                    scale_boxes([box], scale, offset)[0],
                'own_plate': lambda box, scene=scene: plate_is_own(scene, box)})
        return looks

    def _read_plate(self, job, looks):
        """(plate info, image it was read from, warning); stops at a valid plate."""
        best, best_image, warning = None, None, None
        for look in looks:
            image = look['plate_image']
            self._check_cancel(job)
            try:
                with self.model_lock:
                    info = self.plates.recognize(image)
            except Exception:
                logger.exception("Plate recognition failed")
                warning = "The plate reader failed on this vehicle"
                continue
            if not info or not info['plate_text']:
                continue
            if info['plate_box'] and not look['own_plate'](info['plate_box']):
                continue
            if info['is_valid']:
                return info, image, None
            if best is None or info['confidence'] > best['confidence']:
                best, best_image = info, image
        return best, best_image, warning

    def _save(self, vehicle, case):
        """Store a new case and return the screenshot to show for it."""
        image, plate_info, box, time = case
        case_id, image_path = self.save_case(
            self.tracker, image, vehicle['verdict'], vehicle['reason'], plate_info,
            box, source='video', video_time=time, check_type=vehicle['check'])
        vehicle['violation_id'] = case_id
        return self._screenshot_of(vehicle, case, image_path)

    @staticmethod
    def _screenshot_of(vehicle, case, image_path):
        """The evidence image as written, else drawn again in memory."""
        if image_path:
            with open(image_path, 'rb') as f:
                return f.read()
        image, plate_info, box, _ = case
        vehicle['warning'] = "Case saved, but the evidence image could not be written"
        plate = vehicle['plate'] if vehicle['plate_valid'] else None
        return _jpeg(annotate_violation(image, (plate_info or {}).get('plate_box'),
                                        plate, box, vehicle['reason'],
                                        vehicle['check']))

    def _merge(self, job, earlier, verdict, reason, case):
        """The same plate again: one vehicle. Differing verdicts need a person.

        The record keeps its id and is updated in place, showing the evidence of
        a "violation" if either sighting was one, else of a bare head or a no-belt
        box if either had one. A case that a person has reviewed or deleted is left alone.

        Only sightings of the same check are compared (never a car with a
        motorcycle), and only flagged ones: plates of "belt_found" and
        "helmet_found" vehicles are not read (it is slow), so one of those stays
        a separate result.
        """
        seen = earlier['_violation_seen']
        merged_as = ('needs_review', 'low_confidence')
        if verdict == 'violation':
            if seen:
                return
            seen = True
        elif earlier['verdict'] == 'violation':
            case = earlier['_case']
        elif (reason in ('no_helmet', 'no_seatbelt') and earlier['reason'] != reason
              and not seen):
            merged_as = ('needs_review', reason)
        else:
            return
        image, plate_info, box, time = case
        merged = {**earlier, 'verdict': merged_as[0], 'reason': merged_as[1],
                  'time': time, '_case': case, '_violation_seen': seen}
        found, image_path = self.revise_case(
            self.tracker, merged['violation_id'], image, merged['reason'],
            plate_info, box, time, merged['check'])
        if not found:
            return
        merged['jpeg'] = self._screenshot_of(merged, case, image_path)
        # A new address, so the browser does not show the old picture
        merged['image'] = (f"/videos/{job.id}/vehicles/{merged['n']}.jpg"
                           f"?at={time}")
        with self._lock:
            earlier.update(merged)

    def _add(self, job, vehicle, jpeg):
        with self._lock:
            number = len(job.vehicles) + 1
            vehicle.update(n=number, jpeg=jpeg,
                           image=f'/videos/{job.id}/vehicles/{number}.jpg')
            job.vehicles.append(vehicle)

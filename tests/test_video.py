"""Uploaded video: tracking, verdicts, limits, cleanup. Fake models, tiny videos.

The fake models work on colour: a saturated rectangle is a vehicle; a red one has
no belt, a green one has a belt, a blue one shows no belt box at all.
"""
import math
import os
import re
import sqlite3
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pytest
from conftest import BASE_URL, FakeDetector, FakePlates, make_image_bytes, upload
from fastapi.testclient import TestClient

from src import video
from src.utils import MIN_CROP_WIDTH
from src.video import VehicleTracker, combine, crop_score, vehicle_boxes
from src.violation_tracker import ViolationTracker

RED, GREEN, BLUE = (0, 0, 220), (0, 200, 0), (220, 0, 0)
SIZE = (640, 360)


class ColourDetector(FakeDetector):
    def __init__(self):
        super().__init__()
        self.fail = False

    def find_vehicles(self, image, people=False):
        if self.fail:
            raise RuntimeError('model broke')
        mask = (np.ptp(image.astype(np.int16), axis=2) > 120).astype(np.uint8)
        count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
        return [{'box': [x, y, x + w, y + h], 'class_name': 'car', 'confidence': 0.9}
                for x, y, w, h, area in (map(int, s) for s in stats[1:count])
                if area > 300]

    def detect(self, image, found=None):
        colour = colour_of(image)
        status = {'red': 'no_seatbelt', 'green': 'seatbelt'}.get(colour)
        h, w = image.shape[:2]
        box = [w // 4, h // 4, w * 3 // 4, h * 3 // 4]
        found = [] if status is None else [{
            'person_box': box, 'seatbelt_status': status,
            'class_name': status, 'confidence': 0.9}]
        return {'detections': found, 'vehicle_scene': False}  # crops override this


def colour_of(image):
    saturated = image[np.ptp(image.astype(np.int16), axis=2) > 120]
    if not len(saturated):
        return None
    return ('blue', 'green', 'red')[int(saturated.mean(axis=0).argmax())]


class ColourPlates(FakePlates):
    """Reads a fixed valid plate per colour (RED-111, BLU-222)."""

    def recognize(self, image):
        self.calls += 1
        if self.error:
            raise self.error
        text = {'red': 'RED-111', 'blue': 'BLU-222'}.get(colour_of(image))
        return text and {'plate_text': text, 'confidence': 0.8,
                         'plate_box': [2, 2, 40, 20], 'is_valid': True}


def moving(colour, y, x=20, speed=12, size=(150, 100), frames=range(30)):
    return {'colour': colour, 'x': x, 'y': y, 'speed': speed, 'size': size,
            'frames': frames}


def make_video(path, vehicles, frames=30, fps=10):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), fps, SIZE)
    assert writer.isOpened()
    for i in range(frames):
        image = np.full((SIZE[1], SIZE[0], 3), 90, np.uint8)
        for v in vehicles:
            if i in v['frames']:
                x = v['x'] + v['speed'] * (i - v['frames'][0])
                w, h = v['size']
                cv2.rectangle(image, (x, v['y']), (x + w, v['y'] + h), v['colour'], -1)
        writer.write(image)
    writer.release()
    return Path(path).read_bytes()


TWO = [moving(RED, 40), moving(GREEN, 220)]


@pytest.fixture
def api(tmp_path, monkeypatch):
    import main

    detector, plates = ColourDetector(), ColourPlates()
    monkeypatch.setattr(main, 'DB_PATH', str(tmp_path / 'violations.db'))
    monkeypatch.setattr(main, 'OUTPUT_DIR', str(tmp_path / 'output'))
    monkeypatch.setattr(main, 'load_models', lambda: (detector, plates))
    with TestClient(main.app, base_url=BASE_URL) as client:
        client.detector, client.plates = detector, plates
        client.output_dir, client.temp = tmp_path / 'output', tmp_path / 'uploads_tmp'
        yield client


def clip(tmp_path, vehicles=TWO, **kwargs):
    return make_video(tmp_path / 'clip.avi', vehicles, **kwargs)


def post(client, data, name='road.avi'):
    return client.post('/videos', files={'file': (name, data)})


def wait(client, job_id, states=('done', 'failed', 'cancelled')):
    for _ in range(600):
        job = client.get(f'/videos/{job_id}').json()
        if job['state'] in states:
            return job
        time.sleep(0.02)
    raise AssertionError(f'job stayed {job["state"]}')


def run(client, data):
    r = post(client, data)
    assert r.status_code == 202, r.text
    assert set(r.json()) == {'job_id'}
    return wait(client, r.json()['job_id'])


def rows(client):
    return client.get('/violations').json()['violations']


class Gate:
    """Holds the worker inside the tracker (not holding the model lock)."""

    def __init__(self, monkeypatch):
        self.entered, self.open = threading.Event(), threading.Event()
        real = VehicleTracker.update

        def update(tracker, *args):
            self.entered.set()
            assert self.open.wait(10)
            return real(tracker, *args)
        monkeypatch.setattr(VehicleTracker, 'update', update)


# ---------- tracker ----------

FRAME = np.zeros((400, 1000, 3), np.uint8)


def follow(samples, step=0.2):
    """Feed a list of box lists, one per sample; return the counted tracks."""
    tracker, ended = VehicleTracker(), []
    for i, boxes in enumerate(samples):
        ended += tracker.update(i * step, FRAME, boxes)
    return ended + tracker.finish()


def box(x, y=100, w=100, h=60):
    return [x, y, x + w, y + h]


def test_crossing_vehicles_keep_their_identity():
    samples = [[box(100 + 60 * i, 100), box(700 - 60 * i, 120)] for i in range(11)]
    tracks = follow(samples)
    assert len(tracks) == 2
    assert sorted((t.sightings, t.box[0]) for t in tracks) == [(11, 100), (11, 700)]


def test_vehicle_hidden_while_crossing_stays_one():
    samples = [[box(100 + 60 * i), box(700 - 60 * i, 120)] for i in range(11)]
    for i in (4, 5, 6):
        samples[i] = samples[i][:1]  # the second one is hidden behind the first
    tracks = follow(samples)
    assert sorted((t.sightings, t.box[0]) for t in tracks) == [(8, 100), (11, 700)]


@pytest.mark.parametrize('missing, count', [(3, 1), (4, 1), (6, 2)])
def test_gap(missing, count):
    samples = ([[box(100)]] * 4) + ([[]] * missing) + ([[box(100)]] * 4)
    assert len(follow(samples)) == count


def test_fast_vehicle_without_any_overlap_is_one_track():
    tracks = follow([[box(130 * i)] for i in range(6)])
    assert [t.sightings for t in tracks] == [6]


@pytest.mark.parametrize('sightings, counted', [(1, 0), (2, 0), (3, 1)])
def test_needs_three_sightings(sightings, counted):
    assert len(follow([[box(100)]] * sightings + [[]] * 8)) == counted


def test_tracks_in_first_and_last_sample_are_counted():
    samples = [[box(0)]] * 3 + [[]] * 10 + [[box(900, 300)]] * 3
    assert [t.first_time for t in follow(samples)] == [0, pytest.approx(2.6)]


def test_vehicle_boxes_filters_classes_and_duplicates():
    def det(name, confidence, b):
        return {'class_name': name, 'confidence': confidence, 'box': b}
    found = [det('truck', 0.4, box(100)), det('car', 0.9, box(102)),
             det('motorcycle', 0.9, box(400)), det('bus', 0.5, [-20, -5, 50, 500]),
             det('car', 0.9, box(2000))]
    assert vehicle_boxes(found, 1000, 400) == [box(102), [0, 0, 50, 400]]


def test_one_vehicle_boxed_twice_is_one_box_but_two_people_stay_two():
    def det(name, confidence, b):
        return {'class_name': name, 'confidence': confidence, 'box': b}
    bike, with_shadow = [100, 50, 180, 200], [20, 45, 185, 205]
    found = [det('motorcycle', 0.8, bike), det('motorcycle', 0.6, with_shadow),
             det('person', 0.8, [100, 10, 180, 180]), det('person', 0.7, [110, 10, 200, 170])]
    assert vehicle_boxes(found, 400, 300, ('motorcycle',)) == [bike]
    assert len(vehicle_boxes(found, 400, 300, ('person',))) == 2  # a rider and a passenger
    cars = [det('car', 0.9, [100, 100, 500, 400]), det('truck', 0.5, [100, 100, 480, 390]),
            det('car', 0.8, [100, 220, 500, 520])]
    assert vehicle_boxes(cars, 1000, 1000) == [[100, 100, 500, 400], [100, 220, 500, 520]]


# ---------- best crops and verdicts ----------

def _textured():
    return np.random.default_rng(0).integers(0, 255, (400, 1000, 3), np.uint8)


def test_crop_score_prefers_whole_then_large_then_sharp():
    frame = _textured()
    whole = crop_score(frame, box(100))
    assert whole > crop_score(frame, box(0, w=300, h=200))  # touches the edge
    assert crop_score(frame, box(100, w=200, h=100)) > whole
    assert whole > crop_score(cv2.GaussianBlur(frame, (15, 15), 0), box(100))


def test_only_the_three_best_crops_are_kept_with_a_margin():
    frame = _textured()
    track = video.Track(0, box(100))
    for i, width in enumerate((100, 300, 50, 200, 250)):
        track.keep_crop(i, frame, box(200, w=width))
    assert [c[1] for c in track.crops] == [1, 4, 3]
    assert track.crops[0][2].image.shape[:2] == (60 + 2 * 6, 300 + 2 * 30)
    assert track.crops[0][2].bike == [30, 6, 330, 66]  # the car inside its picture


@pytest.mark.parametrize('verdicts, expected', [
    ([('belt_found', None)] * 3, ('belt_found', None)),
    ([('violation', 'no_seatbelt')] * 3, ('violation', 'no_seatbelt')),
    ([('needs_review', 'belt_not_visible')] * 2, ('needs_review', 'belt_not_visible')),
    ([('needs_review', 'belt_not_visible'), ('needs_review', 'low_confidence')],
     ('needs_review', 'low_confidence')),
    ([('belt_found', None), ('needs_review', 'belt_not_visible')],
     ('needs_review', 'low_confidence')),
    # a sure "no belt" in any look stays the reason
    ([('violation', 'no_seatbelt'), ('belt_found', None)],
     ('needs_review', 'no_seatbelt')),
    ([('needs_review', 'belt_not_visible'), ('needs_review', 'no_seatbelt')],
     ('needs_review', 'no_seatbelt')),
])
def test_combine(verdicts, expected):
    assert combine(verdicts) == expected


# ---------- whole job ----------

def test_two_moving_vehicles_give_two_results_with_one_screenshot_each(api, tmp_path):
    job = run(api, clip(tmp_path))
    assert (job['state'], job['progress'], job['error']) == ('done', 1.0, None)
    assert [v['n'] for v in job['vehicles']] == [1, 2]
    assert sorted(v['verdict'] for v in job['vehicles']) == ['belt_found', 'needs_review']
    for v in job['vehicles']:
        assert 'jpeg' not in v and '_case' not in v
        r = api.get(v['image'])
        assert (r.status_code, r.headers['content-type']) == (200, 'image/jpeg')
        shot = cv2.imdecode(np.frombuffer(r.content, np.uint8), cv2.IMREAD_COLOR)
        assert shot.shape[1] >= MIN_CROP_WIDTH - 1  # a 150 px vehicle, enlarged
    assert api.get(f"/videos/{job['job_id']}/vehicles/3.jpg").status_code == 404
    assert api.get(f"/videos/{job['job_id']}/vehicles/0.jpg").status_code == 404
    assert list(api.temp.iterdir()) == []


def test_only_flagged_vehicles_are_saved(api, tmp_path):
    job = run(api, clip(tmp_path, [moving(RED, 20), moving(GREEN, 140),
                                   moving(BLUE, 260)]))
    by_reason = {v['reason']: v for v in job['vehicles']}
    assert set(by_reason) == {'no_seatbelt', None, 'belt_not_visible'}
    assert by_reason['no_seatbelt']['verdict'] == 'needs_review'
    assert by_reason[None]['verdict'] == 'belt_found'
    assert by_reason[None]['violation_id'] is None
    saved = {r['id']: r for r in rows(api)}
    assert set(saved) == {by_reason[k]['violation_id']
                          for k in ('no_seatbelt', 'belt_not_visible')}
    for row in saved.values():
        assert row['source'] == 'video' and row['processed'] == 0
        assert 0 <= row['video_time'] <= 3
        assert (api.output_dir / row['image_path']).is_file()
    assert len(list(api.output_dir.iterdir())) == 2
    assert {r['plate_number'] for r in saved.values()} == {'RED-111', 'BLU-222'}
    assert api.plates.calls == 2  # none for the belted vehicle


def test_disagreeing_crops_need_review(api, tmp_path, monkeypatch):
    answers = iter(['seatbelt', None, 'seatbelt'])

    def detect(image):
        status = next(answers)
        found = [] if status is None else [{'person_box': [1, 1, 30, 30],
                                            'seatbelt_status': status,
                                            'confidence': 0.9}]
        return {'detections': found, 'vehicle_scene': False}
    monkeypatch.setattr(api.detector, 'detect', detect)
    [v] = run(api, clip(tmp_path, TWO[:1]))['vehicles']
    assert (v['verdict'], v['reason']) == ('needs_review', 'low_confidence')
    assert [r['status'] for r in rows(api)] == ['needs_review']


def test_crop_without_any_detection_is_never_no_vehicle(api, tmp_path):
    [v] = run(api, clip(tmp_path, [moving(BLUE, 100)]))['vehicles']
    assert (v['verdict'], v['reason']) == ('needs_review', 'belt_not_visible')


def test_same_plate_is_merged(api, tmp_path):
    late = range(30, 50)
    job = run(api, clip(tmp_path, [moving(RED, 40, frames=range(15)),
                                   moving(RED, 220, frames=late)], frames=50))
    assert len(job['vehicles']) == 1
    assert len(rows(api)) == 1 and len(list(api.output_dir.iterdir())) == 1


def test_merge_with_a_different_verdict_needs_review(api, tmp_path, monkeypatch):
    real = api.detector.detect

    first_ids = []

    def detect(image):
        result = real(image)
        if len(rows(api)):  # the second time round no belt box is seen
            first_ids[:] = [r['id'] for r in rows(api)]
            result['detections'] = []
        return result
    monkeypatch.setattr(api.detector, 'detect', detect)
    job = run(api, clip(tmp_path, [moving(RED, 40, frames=range(15)),
                                   moving(RED, 220, frames=range(30, 50))], frames=50))
    [v] = job['vehicles']
    [row] = rows(api)
    assert (v['verdict'], v['violation_id']) == ('needs_review', row['id'])
    assert (row['status'], row['source']) == ('needs_review', 'video')
    assert [p.name for p in api.output_dir.iterdir()] == [row['image_path']]
    assert first_ids == [row['id']]  # updated in place, not saved again


def test_plate_reader_crash_still_saves(api, tmp_path):
    api.plates.error = RuntimeError('ocr broke')
    [v] = run(api, clip(tmp_path, TWO[:1]))['vehicles']
    assert 'plate reader failed' in v['warning'] and v['plate'] is None
    assert [r['plate_number'] for r in rows(api)] == [None]


def test_failed_evidence_write_keeps_record_and_screenshot(api, tmp_path, monkeypatch):
    data = clip(tmp_path, TWO[:1])
    monkeypatch.setattr(cv2, 'imwrite', lambda path, image: False)
    [v] = run(api, data)['vehicles']
    assert 'could not be written' in v['warning']
    assert len(rows(api)) == 1
    assert api.get(v['image']).content.startswith(b'\xff\xd8')


@pytest.mark.parametrize('vehicles', [[], [moving(RED, 40, frames=range(5, 6))]])
def test_no_vehicles(api, tmp_path, vehicles):
    job = run(api, clip(tmp_path, vehicles))
    assert (job['state'], job['vehicles']) == ('done', [])
    assert rows(api) == [] and list(api.temp.iterdir()) == []


def test_vehicle_limit(api, tmp_path, monkeypatch):
    monkeypatch.setattr(video, 'MAX_VEHICLES', 1)
    job = run(api, clip(tmp_path))
    assert job['state'] == 'done' and len(job['vehicles']) == 1
    assert job['note'] == 'Only the first 1 vehicles were checked'


def test_only_the_latest_job_is_kept(api, tmp_path):
    first = run(api, clip(tmp_path))['job_id']
    second = run(api, clip(tmp_path, []))['job_id']
    assert api.get(f'/videos/{first}').status_code == 404
    assert api.get(f'/videos/{first}/vehicles/1.jpg').status_code == 404
    assert api.delete(f'/videos/{first}').status_code == 404
    assert api.get(f'/videos/{second}').status_code == 200


def test_model_error_fails_the_job_and_deletes_the_file(api, tmp_path):
    api.detector.fail = True
    job = run(api, clip(tmp_path))
    assert (job['state'], job['error']) == ('failed', 'The video could not be processed')
    assert list(api.temp.iterdir()) == []
    api.detector.fail = False
    assert run(api, clip(tmp_path))['state'] == 'done'


@pytest.mark.parametrize('fps', [0.0, math.nan, -1.0, 90000.0])
def test_unknown_frame_rate(api, tmp_path, monkeypatch, fps):
    _lie(monkeypatch, {cv2.CAP_PROP_FPS: fps})
    job = run(api, clip(tmp_path))
    assert job['state'] == 'done' and len(job['vehicles']) == 2


def _lie(monkeypatch, values):
    """Make the video header report the given values."""
    real = video._open

    class Capture:
        def __init__(self, path):
            self.real = real(path)

        def get(self, prop):
            return values.get(prop, self.real.get(prop))

        def __getattr__(self, name):
            return getattr(self.real, name)
    monkeypatch.setattr(video, '_open', Capture)


# ---------- running job ----------

def test_progress_409_and_image_checks_during_a_job(api, tmp_path, monkeypatch):
    gate = Gate(monkeypatch)
    data = clip(tmp_path)
    job_id = post(api, data).json()['job_id']
    assert gate.entered.wait(10)
    job = api.get(f'/videos/{job_id}').json()
    assert job['state'] == 'running' and 0 <= job['progress'] < 1
    second = post(api, data)
    assert second.status_code == 409
    assert len(list(api.temp.iterdir())) == 1
    assert upload(api, make_image_bytes()).status_code == 200
    gate.open.set()
    assert wait(api, job_id)['state'] == 'done'
    assert post(api, data).status_code == 202


def test_cancel(api, tmp_path, monkeypatch):
    gate = Gate(monkeypatch)
    job_id = post(api, clip(tmp_path)).json()['job_id']
    assert gate.entered.wait(10)
    r = api.delete(f'/videos/{job_id}')
    assert r.status_code == 200
    gate.open.set()
    assert wait(api, job_id)['state'] == 'cancelled'
    assert list(api.temp.iterdir()) == [] and rows(api) == []
    assert api.delete(f'/videos/{job_id}').status_code == 200  # again is harmless


def test_shutdown_during_a_job(tmp_path, monkeypatch):
    import main

    monkeypatch.setattr(main, 'DB_PATH', str(tmp_path / 'violations.db'))
    monkeypatch.setattr(main, 'OUTPUT_DIR', str(tmp_path / 'output'))
    monkeypatch.setattr(main, 'load_models', lambda: (ColourDetector(), ColourPlates()))
    temp = tmp_path / 'uploads_tmp'
    gate = Gate(monkeypatch)
    with TestClient(main.app, base_url=BASE_URL) as client:
        post(client, clip(tmp_path))
        assert gate.entered.wait(10)
        jobs, tracker = main.app.state.videos, main.app.state.tracker
        threading.Timer(0.3, gate.open.set).start()
    assert jobs.job.state == 'cancelled'
    assert not jobs._thread.is_alive()
    assert list(temp.iterdir()) == []
    with pytest.raises(sqlite3.ProgrammingError):
        tracker.get_violations()  # closed, after the worker stopped
    with pytest.raises(video.Busy):
        jobs.reserve()


def test_unknown_job_is_404(api):
    assert api.get('/videos/nope').status_code == 404
    assert api.delete('/videos/nope').status_code == 404
    assert api.get('/videos/nope/vehicles/1.jpg').status_code == 404


# ---------- limits and bad files ----------

def _refused(api, response, status, detail):
    assert response.status_code == status, response.text
    assert response.json()['detail'].startswith(detail)
    assert list(api.temp.iterdir()) == [] and rows(api) == []


@pytest.mark.parametrize('data', [
    b'', b'not a video', make_image_bytes(),
    b'#EXTM3U\n#EXTINF:1,\nfile:///c:/secret.ts\n',
])
def test_other_file_types_are_400(api, data):
    _refused(api, post(api, data), 400, 'Please upload an MP4')


@pytest.mark.parametrize('data', [
    b'RIFF\x00\x00\x00\x00AVI ' + b'junk' * 100,
    b'\x00\x00\x00\x18ftypisom' + b'\x00' * 200,
])
def test_damaged_files_are_400(api, data):
    _refused(api, post(api, data), 400, 'Unable to read the video')


def test_cut_off_file_does_not_crash(api, tmp_path):
    data = clip(tmp_path)
    r = post(api, data[:len(data) // 2])
    assert r.status_code in (202, 400)
    if r.status_code == 202:
        assert wait(api, r.json()['job_id'])['state'] == 'done'
    assert list(api.temp.iterdir()) == []


def test_too_big_is_413_with_the_video_limit(api, monkeypatch):
    import main

    declared = api.post('/videos', content=b'x', headers={
        'Content-Type': 'multipart/form-data; boundary=x',
        'Content-Length': str(201 * 1024 * 1024)})
    _refused(api, declared, 413, 'File is too large (limit 200 MB)')
    monkeypatch.setattr(main, 'MAX_VIDEO_MB', 1)
    big = b'RIFF\x00\x00\x00\x00AVI ' + b'0' * (2 * 1024 * 1024)
    _refused(api, post(api, big), 413, 'File is too large (limit 1 MB)')
    # the job slot is free again
    assert post(api, b'nope').status_code == 400


def test_video_bigger_than_the_image_limit_is_accepted(api):
    data = b'RIFF\x00\x00\x00\x00AVI ' + b'0' * (21 * 1024 * 1024)
    assert post(api, data).status_code == 400  # read in full, then found unreadable


def test_too_long_by_the_header_is_400(api, tmp_path, monkeypatch):
    monkeypatch.setattr(video, 'MAX_SECONDS', 2)
    _refused(api, post(api, clip(tmp_path)), 400, 'Video is too long')


def test_too_long_with_a_wrong_header_fails_while_reading(api, tmp_path, monkeypatch):
    monkeypatch.setattr(video, 'MAX_SECONDS', 2)
    _lie(monkeypatch, {cv2.CAP_PROP_FRAME_COUNT: 5.0})
    job = run(api, clip(tmp_path))
    assert job['state'] == 'failed' and job['error'].startswith('Video is too long')
    assert job['vehicles'] == [] and rows(api) == []
    assert list(api.temp.iterdir()) == []


# ---------- too far away ----------

SMALL = (90, 60)


@pytest.mark.parametrize('count, note', [
    (1, '1 vehicle was too far away to check'),
    (3, '3 vehicles were too far away to check'),
])
def test_small_vehicles_are_not_checked_saved_or_shown(api, tmp_path, monkeypatch,
                                                       count, note):
    looks = []
    monkeypatch.setattr(api.detector, 'detect', lambda image: looks.append(image))
    small = [moving(RED, 20 + 120 * i, size=SMALL) for i in range(count)]
    job = run(api, clip(tmp_path, small))
    assert (job['state'], job['vehicles'], job['note']) == ('done', [], note)
    assert looks == [] and api.plates.calls == 0
    assert rows(api) == [] and list(api.output_dir.iterdir()) == []


def test_small_vehicle_beside_a_big_one(api, tmp_path):
    job = run(api, clip(tmp_path, [moving(RED, 40), moving(RED, 220, size=SMALL)]))
    assert len(job['vehicles']) == 1 and len(rows(api)) == 1
    assert job['note'] == '1 vehicle was too far away to check'


def test_small_vehicles_do_not_use_up_the_limit(api, tmp_path, monkeypatch):
    monkeypatch.setattr(video, 'MAX_VEHICLES', 1)
    job = run(api, clip(tmp_path, [moving(RED, 40, size=SMALL), moving(GREEN, 220)]))
    assert [v['verdict'] for v in job['vehicles']] == ['belt_found']
    assert job['note'] == '1 vehicle was too far away to check'


# ---------- where uploads are written ----------

def test_large_upload_never_touches_the_system_temp_folder(tmp_path, monkeypatch):
    """Both Starlette's spool file and the stored video go to uploads_tmp/."""
    import main

    monkeypatch.setattr(main, 'DB_PATH', str(tmp_path / 'violations.db'))
    monkeypatch.setattr(main, 'OUTPUT_DIR', str(tmp_path / 'output'))
    monkeypatch.setattr(main, 'load_models', lambda: (ColourDetector(), ColourPlates()))
    system = tmp_path / 'system_temp'
    system.mkdir()
    monkeypatch.setattr(tempfile, 'tempdir', str(system))
    made = []

    def spy(real):
        def wrapper(*args, **kwargs):
            result = real(*args, **kwargs)
            name = result[1] if isinstance(result, tuple) else result.name
            if isinstance(name, int):  # Linux: TemporaryFile has a descriptor, no name
                name = os.readlink(f'/proc/self/fd/{name}')
            made.append(Path(name))
            return result
        return wrapper

    for name in ('TemporaryFile', 'mkstemp'):
        monkeypatch.setattr(tempfile, name, spy(getattr(tempfile, name)))
    data = b'RIFF\x00\x00\x00\x00AVI ' + b'0' * (3 * 1024 * 1024)
    with TestClient(main.app, base_url=BASE_URL) as client:
        assert post(client, data).status_code == 400
    assert len(made) >= 2  # the spool file and our copy
    assert {p.parent for p in made} == {tmp_path / 'uploads_tmp'}
    assert list(system.iterdir()) == []
    assert tempfile.tempdir == str(system)  # restored on shutdown


def test_startup_deletes_only_our_leftovers(tmp_path, monkeypatch):
    import main

    monkeypatch.setattr(main, 'DB_PATH', str(tmp_path / 'violations.db'))
    monkeypatch.setattr(main, 'OUTPUT_DIR', str(tmp_path / 'output'))
    monkeypatch.setattr(main, 'load_models', lambda: (ColourDetector(), ColourPlates()))
    folder = tmp_path / 'uploads_tmp'
    (folder / 'seatbelt_video_folder').mkdir(parents=True)
    for name in ('seatbelt_video_old.mp4', 'holiday.mp4'):
        (folder / name).write_bytes(b'x')
    (tmp_path / 'seatbelt_video_elsewhere.mp4').write_bytes(b'x')
    with TestClient(main.app, base_url=BASE_URL):
        pass
    assert sorted(p.name for p in folder.iterdir()) == ['holiday.mp4',
                                                        'seatbelt_video_folder']
    assert (tmp_path / 'seatbelt_video_elsewhere.mp4').exists()


def test_uploads_folder_is_git_ignored():
    ignore = Path(__file__).resolve().parent.parent / '.gitignore'
    assert 'uploads_tmp/' in ignore.read_text(encoding='utf-8').split()


# ---------- fast traffic ----------

WIDE = np.zeros((400, 4000, 3), np.uint8)


def follow_wide(samples):
    tracker, ended = VehicleTracker(), []
    for i, boxes in enumerate(samples):
        ended += tracker.update(i * 0.2, WIDE, boxes)
    return ended + tracker.finish()


@pytest.mark.parametrize('widths', [1.2, 1.5])  # box sizes per sample; limit 1.6
def test_fast_vehicle_is_one_track(widths):
    step = int(200 * widths)
    tracks = follow_wide([[box(step * i, w=200, h=120)] for i in range(8)])
    assert [t.sightings for t in tracks] == [8]


@pytest.mark.parametrize('spacing', [700, 900, 1400])
def test_fast_vehicles_one_behind_another_stay_two(spacing):
    """Same lane, 1.5 widths per sample, the follower entering behind the leader."""
    lead = [300 * i for i in range(12)]
    samples = [[box(x, w=200, h=120) for x in (front, front - spacing)
                if 0 <= x <= 3800] for front in lead]
    tracks = follow_wide(samples)
    assert sorted(t.sightings for t in tracks) == sorted(
        sum(0 <= front - back <= 3800 for front in lead) for back in (0, spacing))


def test_distant_first_link_stays_in_the_same_lane():
    samples = [[box(0, 0, 200, 120)], [box(400, 200, 200, 120)]]
    tracker = VehicleTracker()
    for i, boxes in enumerate(samples):
        tracker.update(i * 0.2, WIDE, boxes)
    assert [t.sightings for t in tracker.tracks] == [1, 1]


# ---------- the same plate again, and a person's decisions ----------

def _twice(api, monkeypatch, first, second, meanwhile=None):
    """Two RED vehicles one after the other. first/second: what detect() sees."""
    real = api.detector.detect
    before = {}

    def detect(image):
        later = bool(rows(api)) or bool(before)
        if later and not before:
            [row] = rows(api)
            if meanwhile:
                meanwhile(row['id'])
            row = next(iter(rows(api)), None)  # as the person left it
            path = row and api.output_dir / row['image_path']
            before.update(row=row, image=path and path.read_bytes())
        result = real(image)
        if not (second if later else first):
            result['detections'] = []
        return result
    monkeypatch.setattr(api.detector, 'detect', detect)
    return before


LATE = [moving(RED, 40, frames=range(15)),
        moving(RED, 220, size=(220, 100), frames=range(30, 50))]


def test_later_violation_replaces_the_weaker_evidence(api, tmp_path, monkeypatch):
    before = _twice(api, monkeypatch, first=False, second=True)
    job = run(api, clip(tmp_path, LATE, frames=50))
    [v] = job['vehicles']
    [row] = rows(api)
    assert (row['id'], row['status']) == (before['row']['id'], 'needs_review')
    assert (v['verdict'], v['violation_id']) == ('needs_review', row['id'])
    assert row['video_time'] >= 3 and v['time'] >= 3 and row['processed'] == 0
    image = (api.output_dir / row['image_path']).read_bytes()
    assert image != before['image']
    assert api.get(v['image']).content == image
    assert api.get(f"/annotated/{row['id']}").headers['cache-control'] == 'no-cache'
    assert [p.name for p in api.output_dir.iterdir()] == [row['image_path']]


@pytest.mark.parametrize('first, second', [(True, False), (False, True)])
def test_merge_leaves_a_reviewed_case_alone(api, tmp_path, monkeypatch, first, second):
    import main

    before = _twice(api, monkeypatch, first, second, meanwhile=lambda i:
                    main.app.state.tracker.set_status(i, 'dismissed'))
    [v] = run(api, clip(tmp_path, LATE, frames=50))['vehicles']
    [row] = rows(api)
    assert row == before['row'] and row['status'] == 'dismissed'
    assert (api.output_dir / row['image_path']).read_bytes() == before['image']
    assert v['violation_id'] == row['id'] and v['time'] < 3


@pytest.mark.parametrize('first, second', [(True, False), (False, True)])
def test_merge_does_not_bring_back_a_deleted_case(api, tmp_path, monkeypatch,
                                                  first, second):
    import main

    _twice(api, monkeypatch, first, second,
           meanwhile=lambda i: main.app.state.tracker.delete_by_id(i))
    [v] = run(api, clip(tmp_path, LATE, frames=50))['vehicles']
    assert rows(api) == [] and list(api.output_dir.iterdir()) == []
    assert v['violation_id'] is None and v['case_deleted'] is True


def test_card_drops_a_case_deleted_after_the_job(api, tmp_path):
    job = run(api, clip(tmp_path, TWO[:1]))
    [v] = job['vehicles']
    assert v['violation_id'] and 'case_deleted' not in v
    assert api.delete(f"/violations/{v['violation_id']}").status_code == 200
    [v] = api.get(f"/videos/{job['job_id']}").json()['vehicles']
    assert v['violation_id'] is None and v['case_deleted'] is True


# ---------- the job slot ----------

def test_simultaneous_posts_start_one_job(api, tmp_path, monkeypatch):
    gate = Gate(monkeypatch)
    data = clip(tmp_path)
    barrier = threading.Barrier(6)

    def send(_):
        barrier.wait(10)
        return post(api, data).status_code
    with ThreadPoolExecutor(6) as pool:
        codes = list(pool.map(send, range(6)))
    assert sorted(codes) == [202] + [409] * 5
    assert len(list(api.temp.iterdir())) == 1
    gate.open.set()


def test_a_finished_upload_does_not_release_the_next_ones_slot(api, tmp_path,
                                                               monkeypatch):
    import main

    jobs = main.app.state.videos
    real = jobs.start

    def start(path, check):
        job_id = real(path, check)
        jobs._thread.join(10)
        jobs.reserve()  # the next upload arrives before the first request returns
        return job_id
    monkeypatch.setattr(jobs, 'start', start)
    assert post(api, clip(tmp_path, [])).status_code == 202
    with pytest.raises(video.Busy):
        jobs.reserve()
    jobs.release()


@pytest.mark.parametrize('phase', ['detect', 'plate'])
def test_cancel_during_a_model_call(api, tmp_path, monkeypatch, phase):
    target = api.detector if phase == 'detect' else api.plates
    name = 'detect' if phase == 'detect' else 'recognize'
    real = getattr(target, name)
    entered, go = threading.Event(), threading.Event()

    def held(image):
        entered.set()
        assert go.wait(10)
        return real(image)
    monkeypatch.setattr(target, name, held)
    job_id = post(api, clip(tmp_path, TWO[:1])).json()['job_id']
    assert entered.wait(10)
    assert api.delete(f'/videos/{job_id}').status_code == 200
    go.set()
    job = wait(api, job_id)
    assert (job['state'], job['vehicles']) == ('cancelled', [])
    assert rows(api) == [] and list(api.temp.iterdir()) == []


# ---------- no tracking through ultralytics ----------

def test_the_app_never_calls_model_track():
    root = Path(__file__).resolve().parent.parent
    for path in [root / 'main.py', *(root / 'src').glob('*.py')]:
        assert not re.search(r'\.track\(', path.read_text(encoding='utf-8')), path


# ---------- old databases ----------

HEAD_COLUMNS = '''id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT,
    plate_number TEXT, plate_confidence REAL, location TEXT, image_path TEXT,
    violation_type TEXT, processed BOOLEAN DEFAULT 0'''
STAGE2_COLUMNS = HEAD_COLUMNS + ", status TEXT NOT NULL DEFAULT 'needs_review'"
OLD = (3, '2020-01-01T00:00:00', 'ABC123', 0.9, 'gate', 'ABC123_3.jpg', 'no_seatbelt', 1)


@pytest.mark.parametrize('columns, row, expected', [
    (HEAD_COLUMNS, OLD, (*OLD, 'needs_review', 'image', None, 'seat_belt')),
    (STAGE2_COLUMNS, (*OLD, 'dismissed'),
     (*OLD, 'dismissed', 'image', None, 'seat_belt')),
])
def test_old_databases_keep_every_row_and_value(tmp_path, columns, row, expected):
    db_path = str(tmp_path / 'violations.db')
    conn = sqlite3.connect(db_path)
    conn.execute(f'CREATE TABLE violations ({columns})')
    conn.execute(f'INSERT INTO violations VALUES ({",".join("?" * len(row))})', row)
    conn.commit()
    conn.close()
    for _ in range(2):  # two restarts
        tracker = ViolationTracker(db_path, str(tmp_path))
        tracker.conn.close()
        conn = sqlite3.connect(db_path)
        assert conn.execute('SELECT * FROM violations').fetchall() == [expected]
        names = [c[1] for c in conn.execute('PRAGMA table_info(violations)')]
        conn.close()
        assert names[-3:] == ['source', 'video_time', 'check_type']


def test_later_no_belt_evidence_replaces_a_belt_not_seen(api, tmp_path, monkeypatch):
    before = _twice(api, monkeypatch, first=False, second=True)
    [v] = run(api, clip(tmp_path, LATE, frames=50))['vehicles']
    [row] = rows(api)
    assert before['row']['violation_type'] == 'belt_not_visible'
    assert (v['verdict'], v['reason']) == ('needs_review', 'no_seatbelt')
    assert (row['id'], row['violation_type']) == (before['row']['id'], 'no_seatbelt')


# ---------- two rounds: how traffic moves, then who is who ----------

def road_of(samples, step=0.2, width=WIDE.shape[1]):
    """samples: {vehicle name: box} for each sample. Both rounds, as a job does
    them. Returns the names each counted track is made of."""
    taken = [video.Sample(i, i * step, list(boxes.values()), [None] * len(boxes),
                          [], [], []) for i, boxes in enumerate(samples)]
    tracker = VehicleTracker(flow=video.learn_flow(taken, width))
    ended = []
    for i, (sample, boxes) in enumerate(zip(taken, samples)):
        ended += tracker.update(sample.time, None, list(boxes.values()))
    owner = {(i * step, tuple(b)): name for i, boxes in enumerate(samples)
             for name, b in boxes.items()}
    return sorted(sorted({owner[time, tuple(b)] for time, b in track.path})
                  for track in ended + tracker.finish())


def lane(names, starts, step, y=100, w=200, h=120, until=2000, samples=30):
    """Vehicles driving right: the same speed, one behind the other."""
    return [{name: box(start + step * i, y, w, h)
             for name, start in zip(names, starts)
             if 0 <= start + step * i <= until} for i in range(samples)]


def merged(*roads):
    return [{k: v for road in roads if i < len(road) for k, v in road[i].items()}
            for i in range(max(map(len, roads)))]


@pytest.mark.parametrize('short', [0, 40])
def test_a_follower_does_not_take_the_leaders_place(short):
    """The leader is gone, and the next sample has another vehicle where it was."""
    road = ([{'a': box(250 * i, w=200, h=120)} for i in range(6)]
            + [{'b': box(1250 - short + 250 * i, w=200, h=120)} for i in range(6)])
    assert road_of(road) == [['a'], ['b']]


def test_a_line_of_vehicles_is_not_mixed():
    road = lane('abcd', [0, -600, -1200, -1800], step=250, until=1500)
    assert road_of(road) == [['a'], ['b'], ['c'], ['d']]


def test_fast_motorcycles_are_each_followed():
    road = [{name: box(500, 130 * i - back, 60, 120) for name, back in
             (('a', 0), ('b', 400), ('c', 800)) if 0 <= 130 * i - back <= 900}
            for i in range(16)]
    assert road_of(road) == [['a'], ['b'], ['c']]


def test_a_parked_car_keeps_apart_from_traffic_passing_it():
    parked = [{'p': box(600, 150)}] * 20
    passing = lane('ab', [0, -400], step=120, y=190, w=100, h=60, samples=20)
    assert road_of(merged(parked, passing)) == [['a'], ['b'], ['p']]


def test_two_way_traffic_stays_two_ways():
    right = lane('ab', [0, -450], step=150, y=100)
    left = [{name: box(start - 150 * i, 260, 200, 120) for name, start in
             (('c', 1500), ('d', 1950)) if 0 <= start - 150 * i <= 1500}
            for i in range(20)]
    assert road_of(merged(right, left)) == [['a'], ['b'], ['c'], ['d']]


def test_a_vehicle_braking_to_a_stop_stays_one():
    steps = [100, 100, 100, 90, 80, 70, 60, 50, 40, 30, 20, 10, 0, 0, 0]
    places = [sum(steps[:i]) for i in range(len(steps))]
    assert road_of([{'a': box(x, w=200, h=120)} for x in places]) == [['a']]


@pytest.mark.parametrize('samples', [1, 2])
def test_too_few_samples_count_nothing(samples):
    assert road_of([{'a': box(100)}] * samples) == []


def test_colour_keeps_two_vehicles_apart():
    frame = np.zeros((400, 1000, 3), np.uint8)
    frame[100:220, 100:300] = (0, 0, 200)
    frame[100:220, 400:600] = (200, 0, 0)
    red, blue = (video.fingerprint(frame, box(x, w=200, h=120)) for x in (100, 400))
    tracker = VehicleTracker()
    tracker.update(0, None, [box(100, w=200, h=120)], [red])
    tracker.update(0.2, None, [box(100, w=200, h=120)], [blue])  # same place
    assert [t.sightings for t in tracker.tracks] == [1, 1]
    assert len(video.fingerprint(frame, box(100), motorcycle=True)) == 45
    assert len(red) == 36


def test_a_still_camera_counts_a_parked_car_once(api, tmp_path):
    job = run(api, clip(tmp_path, [moving(RED, 100, speed=0)]))
    assert [v['verdict'] for v in job['vehicles']] == ['needs_review']


def test_a_video_of_one_picture_is_done_with_nothing(api, tmp_path):
    job = run(api, clip(tmp_path, TWO, frames=1))
    assert (job['state'], job['vehicles']) == ('done', [])


def test_progress_rises_through_both_rounds_and_the_detector_runs_once(api, tmp_path,
                                                                      monkeypatch):
    import main

    seen, calls = [], []
    find = api.detector.find_vehicles

    def found(image, people=False):
        calls.append(1)
        seen.append(main.app.state.videos.job.progress)
        return find(image)
    monkeypatch.setattr(api.detector, 'find_vehicles', found)
    update = VehicleTracker.update

    def followed(tracker, time, frame, boxes, prints=None):
        if frame is not None:
            seen.append(main.app.state.videos.job.progress)
        return update(tracker, time, frame, boxes, prints)
    monkeypatch.setattr(VehicleTracker, 'update', followed)
    job = run(api, clip(tmp_path, TWO, frames=30, fps=10))
    assert len(calls) == 15  # every sampled picture once, in the first round only
    assert seen == sorted(seen) and seen[14] < 0.5 <= seen[-1] < 1
    assert job['progress'] == 1.0


def test_cancel_in_the_first_round_saves_nothing(api, tmp_path, monkeypatch):
    entered, go = threading.Event(), threading.Event()
    find = api.detector.find_vehicles

    def held(image, people=False):
        entered.set()
        assert go.wait(10)
        return find(image)
    monkeypatch.setattr(api.detector, 'find_vehicles', held)
    job_id = post(api, clip(tmp_path, TWO)).json()['job_id']
    assert entered.wait(10)
    api.delete(f'/videos/{job_id}')
    go.set()
    assert wait(api, job_id)['state'] == 'cancelled'
    assert rows(api) == [] and list(api.temp.iterdir()) == []


# ---------- the second round, and slow files ----------

def _cut(path):
    data = path.read_bytes()
    path.write_bytes(data[:len(data) // 4])


@pytest.mark.parametrize('damage', [os.remove, lambda p: Path(p).write_bytes(b'x'),
                                    lambda p: _cut(Path(p))])
def test_a_video_that_cannot_be_read_again_fails(api, tmp_path, monkeypatch, damage):
    import main

    real = video.learn_flow

    def learn(samples, width):
        damage(main.app.state.videos.job.path)
        return real(samples, width)
    monkeypatch.setattr(video, 'learn_flow', learn)
    job = run(api, clip(tmp_path, TWO))
    assert (job['state'], job['vehicles']) == ('failed', [])
    assert job['error'] == 'The video could not be read a second time. Please try again'


@pytest.mark.parametrize('fps, warned', [(2, True), (2.9, True), (3, False)])
def test_few_pictures_a_second_are_checked_with_a_warning(api, tmp_path, fps, warned):
    job = run(api, clip(tmp_path, [moving(RED, 100, speed=0)], frames=12, fps=fps))
    assert job['state'] == 'done' and len(job['vehicles']) == 1
    assert job['note'] == ('This video has fewer than 3 pictures a second, so vehicles '
                           'can be mixed up or missed' if warned else None)

"""Helmet check: rules, riders, photos, videos, database. Fake models only.

The fake gate model reports scripted motorcycle and person boxes. The fake helmet
model and plate reader work on colour squares drawn into the picture: red is a
bare head, green a helmet, magenta and cyan are two number plates.
"""
import csv
import io
import sqlite3
import threading

import cv2
import numpy as np
import pytest
from conftest import BASE_URL, FakeDetector, FakePlates
from fastapi.testclient import TestClient
from test_video import rows, wait

from src import video
from src.helmet import (
    NO_HELMET_STATUS,
    HelmetDetector,
    RiderClassifier,
    check_riders,
    find_riders,
    helmet_class,
    judge,
    make_scene,
    match_heads,
)
from src.violation_tracker import ViolationTracker

RED, GREEN, MAGENTA, CYAN = (0, 0, 220), (0, 200, 0), (220, 0, 220), (220, 220, 0)
BIKE, RIDER = [60, 180, 200, 300], [90, 90, 170, 280]
HEAD, PLATE_AT = [115, 95, 145, 125], [75, 250, 125, 275]


def shift(box, dx=0, dy=0):
    return [box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy]


def squares(image, colour):
    mask = np.all(np.abs(image.astype(np.int16) - colour) < 70, axis=2).astype(np.uint8)
    count, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    return [[x, y, x + w, y + h] for x, y, w, h, area in
            (map(int, s) for s in stats[1:count]) if area > 60]


class Gate(FakeDetector):
    """world: list of (class name, box), or a function of the call number."""

    def __init__(self):
        super().__init__()
        self.world, self.calls, self.asked_people = [], 0, []

    def find_vehicles(self, image, people=False):
        world = self.world(self.calls) if callable(self.world) else self.world
        self.calls += 1
        self.asked_people.append(people)
        return [{'class_name': name, 'box': list(box), 'confidence': 0.9}
                for name, box in world if people or name != 'person']


class Heads:
    def __init__(self):
        self.confidence = 0.9

    def heads(self, image):
        return [{'box': box, 'helmet': colour == GREEN, 'confidence': self.confidence}
                for colour in (RED, GREEN) for box in squares(image, colour)]


class Plates(FakePlates):
    def recognize(self, image):
        self.calls += 1
        if self.error:
            raise self.error
        for colour, text in ((MAGENTA, 'MAG-111'), (CYAN, 'CYN-222')):
            for box in squares(image, colour):
                return {'plate_text': text, 'confidence': 0.8, 'plate_box': box,
                        'is_valid': True}
        return None


def draw(marks, size=(640, 360)):
    image = np.full((size[1], size[0], 3), 90, np.uint8)
    for colour, (x1, y1, x2, y2) in marks:
        cv2.rectangle(image, (x1, y1), (x2 - 1, y2 - 1), colour, -1)
    return image


@pytest.fixture
def api(tmp_path, monkeypatch):
    import main

    gate, plates, heads = Gate(), Plates(), Heads()
    monkeypatch.setattr(main, 'DB_PATH', str(tmp_path / 'violations.db'))
    monkeypatch.setattr(main, 'OUTPUT_DIR', str(tmp_path / 'output'))
    monkeypatch.setattr(main, 'load_models', lambda: (gate, plates))
    monkeypatch.setattr(main, 'load_helmet', lambda: (heads, None))
    with TestClient(main.app, base_url=BASE_URL) as client:
        client.gate, client.plates, client.heads = gate, plates, heads
        client.output_dir = tmp_path / 'output'
        yield client


def check(client, image, **kwargs):
    data = cv2.imencode('.png', image)[1]
    kwargs.setdefault('data', {'check': 'helmet'})
    return client.post('/detect', files={'file': ('road.png', data.tobytes())}, **kwargs)


def bike_world(*bikes):
    """bikes: (motorcycle box, [rider boxes])"""
    return ([('motorcycle', bike) for bike, _ in bikes]
            + [('person', rider) for _, riders in bikes for rider in riders])


# ---------- class names ----------

@pytest.mark.parametrize('name, kind', [
    ('With Helmet', True), ('Without Helmet', False), ('with helmet', True),
    ('without_helmet', False), ('no helmet', False), ('No_Helmet', False),
    ('no-helmet', False), ('WithoutHelmet', False), ('Helmet', True),
    ('plate', None), ('rider', None), ('helmet_rider', None), ('motorcycle', None),
])
def test_class_names(name, kind):
    assert helmet_class(name) is kind


def test_a_model_without_helmet_classes_is_refused(monkeypatch):
    import sys
    from types import SimpleNamespace

    fake = SimpleNamespace(YOLO=lambda path: SimpleNamespace(names={0: 'plate'}))
    monkeypatch.setitem(sys.modules, 'ultralytics', fake)
    with pytest.raises(ValueError, match='no helmet classes'):
        HelmetDetector('x.pt')


# ---------- several looks ----------

def _helmet_model(monkeypatch, looks):
    """looks: (class, box in the picture shown, confidence) for each look."""
    import sys
    from types import SimpleNamespace

    seen = []

    class Box:
        def __init__(self, cls, xyxy, conf):
            self.cls, self.conf = [cls], [conf]
            self.xyxy = [np.array(xyxy, dtype=float)]

    class FakeYOLO:
        def __init__(self, path):
            self.names = {0: 'With Helmet', 1: 'Without Helmet'}

        def __call__(self, image, verbose=False, imgsz=None):
            found = looks[len(seen)]
            seen.append((image.shape[:2], imgsz))
            return [SimpleNamespace(boxes=[Box(*b) for b in found])]
    monkeypatch.setitem(sys.modules, 'ultralytics', SimpleNamespace(YOLO=FakeYOLO))
    return HelmetDetector('x.pt'), seen


def test_a_head_is_averaged_over_three_looks(monkeypatch):
    # a 320 x 160 rider picture: 2x, then 1.5x narrowed to 3/4, then 1.2x
    detector, seen = _helmet_model(monkeypatch, [
        [(0, [100, 40, 200, 140], 0.6), (1, [400, 40, 500, 140], 0.9)],
        [(0, [56, 30, 113, 105], 0.9), (1, [58, 30, 113, 105], 0.3)],
        [(0, [60, 24, 120, 84], 0.3)]])
    helmet, other = detector.heads(np.zeros((320, 160, 3), np.uint8))
    assert seen == [((640, 320), 640), ((480, 180), 480), ((384, 192), 384)]
    assert (helmet['helmet'], helmet['box']) == (True, [50, 20, 100, 70])
    assert helmet['confidence'] == pytest.approx(0.6)  # 0.6, 0.9 and 0.3
    assert (other['helmet'], other['confidence']) == (False, pytest.approx(0.3))


@pytest.mark.parametrize('helmet_conf, bare_conf, helmet', [
    (0.9, 0.3, False),   # clearly both: bare wins
    (0.9, 0.2, True),
    (0.2, 0.25, False),  # neither clear: the stronger one
    (0.25, 0.2, True),
])
def test_bare_wins_when_it_is_clear(monkeypatch, helmet_conf, bare_conf, helmet):
    box = [100, 40, 200, 140]
    look = [(0, box, helmet_conf), (1, box, bare_conf)]
    detector, _ = _helmet_model(monkeypatch, [look] + [
        [(0, [b * s for b, s in zip(box, scale)], helmet_conf),
         (1, [b * s for b, s in zip(box, scale)], bare_conf)]
        for scale in ((0.5625, 0.75, 0.5625, 0.75), (0.6, 0.6, 0.6, 0.6))])
    [head_] = detector.heads(np.zeros((320, 160, 3), np.uint8))
    assert head_['helmet'] is helmet
    assert head_['confidence'] == pytest.approx(helmet_conf if helmet else bare_conf)


# ---------- the optional helpers ----------

BARE_HEAD = {'box': HEAD, 'helmet': False, 'confidence': 0.25, 'clear': True}
HELMET_HEAD = {'box': HEAD, 'helmet': True, 'confidence': 0.4, 'clear': True}
UNCLEAR_HEAD = {'box': HEAD, 'helmet': True, 'confidence': 0.4, 'clear': False}


class Helper:
    """A helmet model or rider classifier with one fixed answer."""

    def __init__(self, heads=(), sure=0.0):
        self.found, self.sure, self.calls = list(heads), sure, 0
        self.second = self.classifier = None

    def heads(self, image):
        self.calls += 1
        return self.found

    def bare(self, scene):
        self.calls += 1
        return self.sure


def _scene(riders):
    return make_scene(np.zeros((400, 400, 3), np.uint8), BIKE, riders)


def _in_scene(head):
    x, y = _scene([RIDER]).origin
    x1, y1, x2, y2 = head['box']
    return {**head, 'box': [x1 - x, y1 - y, x2 - x, y2 - y]}


@pytest.mark.parametrize('first, second, sure, expected', [
    (BARE_HEAD, HELMET_HEAD, 0.0, 'no_helmet'),       # any one of them can flag
    (HELMET_HEAD, BARE_HEAD, 0.0, 'no_helmet'),
    (HELMET_HEAD, HELMET_HEAD, 0.5, 'no_helmet'),
    (UNCLEAR_HEAD, HELMET_HEAD, 0.49, 'helmet_found'),  # else the second decides
    (HELMET_HEAD, UNCLEAR_HEAD, 0.0, 'low_confidence'),
])
def test_the_helpers_of_the_helmet_check(first, second, sure, expected):
    detector = Helper([_in_scene(first)])
    detector.second = Helper([_in_scene(second)])
    detector.classifier = Helper(sure=sure)
    verdict, reason, marked, _ = check_riders(detector, _scene([RIDER]))
    assert (reason or verdict) == expected
    assert bool(marked) == (expected != 'helmet_found')
    if first is BARE_HEAD:
        assert detector.second.calls == detector.classifier.calls == 0


def test_each_helper_works_alone():
    detector = Helper([_in_scene(HELMET_HEAD)])
    assert check_riders(detector, _scene([RIDER]))[0] == 'helmet_found'
    detector.classifier = Helper(sure=0.9)
    assert check_riders(detector, _scene([RIDER]))[1] == 'no_helmet'
    detector.classifier, detector.second = None, Helper([_in_scene(BARE_HEAD)])
    assert check_riders(detector, _scene([RIDER]))[1] == 'no_helmet'


def test_the_classifier_is_not_asked_about_a_parked_motorcycle():
    detector = Helper()
    detector.classifier = Helper(sure=1.0)
    assert check_riders(detector, _scene([]))[0] == 'no_vehicle'
    assert detector.classifier.calls == 0


def test_the_classifier_is_shown_the_motorcycle_with_its_riders():
    shown = []

    class Net:
        def setInput(self, blob):
            shown.append(blob)

        def forward(self):
            return np.array([[[0.9, 0.1, 0.0], [0.1, 0.2, 0.7], [0.0, 0.8, 0.2]]])
    classifier = RiderClassifier.__new__(RiderClassifier)
    classifier.net = Net()
    assert classifier.bare(_scene([RIDER])) == pytest.approx(0.7)
    assert shown[0].shape == (1, 224, 224, 3) and shown[0].dtype == np.uint8


def test_a_second_model_uses_its_own_limits(monkeypatch):
    box = [100, 40, 200, 140]
    for looks, bare, clear in (((640, 1.0),), 0.2, True), (((640, 1.0),), 0.3, False):
        detector, _ = _helmet_model(monkeypatch, [[(1, box, 0.25)]])
        detector.looks, detector.bare_confidence = looks, bare
        [head_] = detector.heads(np.zeros((320, 160, 3), np.uint8))
        assert (head_['helmet'], head_['clear']) == (False, clear)


def test_the_helpers_are_loaded_only_when_set(tmp_path, monkeypatch):
    import main

    made = []

    class Fake:
        second = classifier = None

        def __init__(self, path, *settings):
            made.append((path, settings))
    monkeypatch.setattr(main, 'HelmetDetector', Fake)
    monkeypatch.setattr(main, 'RiderClassifier', Fake)
    for name in ('a.pt', 'b.pt', 'c.onnx'):
        (tmp_path / name).write_bytes(b'x')
    monkeypatch.setattr(main, 'HELMET_MODEL', 'a.pt')
    helmet, reason = main.load_helmet()
    assert (helmet.second, helmet.classifier, reason) == (None, None, None)
    monkeypatch.setattr(main, 'HELMET_SECOND_MODEL', 'b.pt')
    monkeypatch.setattr(main, 'HELMET_CLASSIFIER', 'c.onnx')
    helmet, _ = main.load_helmet()
    assert helmet.second and helmet.classifier
    assert [path for path, _ in made] == ['a.pt', 'a.pt', 'b.pt', 'c.onnx']
    monkeypatch.setattr(main, 'HELMET_SECOND_MODEL', 'gone.pt')
    assert main.load_helmet() == (None, 'The helmet model file gone.pt is missing')


# ---------- who is riding ----------

@pytest.mark.parametrize('person, riding', [
    (RIDER, True),
    ([90, 90, 170, 300], True),        # feet down while stopped
    ([210, 80, 260, 320], False),      # walking beside it
    ([180, 80, 260, 300], False),      # touching it, centred beside it
    ([90, 100, 170, 345], False),      # standing in front of it
    ([90, 215, 170, 300], False),      # low down (a child in front), head below the bars
    ([90, 40, 170, 200], False),       # far behind: feet above its wheels
])
def test_rider_or_walker(person, riding):
    assert find_riders([BIKE], [person]) == [[person] if riding else []]


def test_parked_motorcycle_has_no_rider_and_a_person_rides_only_one():
    assert find_riders([BIKE], []) == [[]]
    assert find_riders([], [RIDER]) == []
    other = shift(BIKE, 80)
    assert find_riders([BIKE, other], [RIDER, shift(RIDER, 80)]) == [
        [RIDER], [shift(RIDER, 80)]]


@pytest.mark.parametrize('plate, numbers', [
    ([150, 250, 195, 275], [None, None]),          # inside both boxes
    ([75, 250, 125, 275], ['MAG-111', None]),      # only in the left one
    ([230, 250, 265, 275], [None, 'MAG-111']),     # only in the right one
])
def test_a_plate_two_motorcycles_contain_is_read_for_neither(api, plate, numbers):
    other = [130, 180, 270, 300]
    api.gate.world = bike_world((BIKE, []), (other, []))
    marks = [(RED, [90, 110, 115, 135]), (RED, [225, 110, 250, 135]), (MAGENTA, plate)]
    body = check(api, draw(marks)).json()
    assert [m.get('license_plate', {}).get('number')
            for m in body['motorcycles']] == numbers


def test_scene_coordinates():
    frame = draw([(RED, HEAD)])
    scene = make_scene(frame, BIKE, [RIDER])
    x, y = scene.origin
    assert shift(scene.riders[0], x, y) == RIDER
    assert squares(scene.image, RED) == [shift(HEAD, -x, -y)]


# ---------- the rule table ----------

R1, R2, R3 = [0, 0, 100, 200], [100, 0, 200, 200], [200, 0, 300, 200]


def head(rider, helmet, confidence):
    return {'box': shift([35, 5, 65, 35], rider[0]), 'helmet': helmet,
            'confidence': confidence}


@pytest.mark.parametrize('riders, heads, expected, marked', [
    ([], [head(R1, False, 0.9)], ('no_vehicle', None), []),
    # a bare head is clear from 0.30, a helmet only from 0.55
    ([R1], [head(R1, False, 0.3)], (NO_HELMET_STATUS, 'no_helmet'), [0]),
    ([R1], [head(R1, False, 0.29)], ('needs_review', 'low_confidence'), [0]),
    ([R1], [head(R1, True, 0.54)], ('needs_review', 'low_confidence'), [0]),
    ([R1], [head(R1, True, 0.55)], ('helmet_found', None), []),
    ([R1], [], ('needs_review', 'helmet_not_visible'), [0]),
    ([R1, R2], [head(R1, True, 0.9), head(R2, False, 0.9)],
     (NO_HELMET_STATUS, 'no_helmet'), [1]),
    ([R1, R2], [head(R1, True, 0.9)], ('needs_review', 'helmet_not_visible'), [1]),
    ([R1, R2], [head(R1, True, 0.9), head(R2, True, 0.4)],
     ('needs_review', 'low_confidence'), [1]),
    ([R1, R2], [head(R2, False, 0.9)], (NO_HELMET_STATUS, 'no_helmet'), [1]),
    ([R1, R2, R3], [head(R1, True, 0.9), head(R2, True, 0.9), head(R3, True, 0.9)],
     ('helmet_found', None), []),
    ([R1, R2, R3], [head(R1, False, 0.9), head(R2, True, 0.9), head(R3, False, 0.8)],
     (NO_HELMET_STATUS, 'no_helmet'), [0, 2]),
    # two boxes on one head: the sure bare head wins
    ([R1], [head(R1, True, 0.9), head(R1, False, 0.6)],
     (NO_HELMET_STATUS, 'no_helmet'), [0]),
    ([R1], [head(R1, True, 0.9), head(R1, False, 0.29)], ('helmet_found', None), []),
])
def test_judge(riders, heads, expected, marked):
    verdict, reason, marks, _ = judge(riders, heads)
    assert ((verdict, reason), marks) == (expected, [riders[i] for i in marked])


def test_a_bare_head_is_not_yet_a_violation():
    assert NO_HELMET_STATUS == 'needs_review'


def test_overlapping_riders_each_get_their_own_head():
    driver, pillion = [0, 0, 100, 200], [30, 0, 130, 200]
    heads = [head([0], True, 0.9), head([30], False, 0.9)]
    heads[1]['box'] = [70, 5, 100, 35]
    assert match_heads([driver, pillion], heads) == [[heads[0]], [heads[1]]]


# ---------- photos ----------

def test_two_riders_one_without_helmet_marks_the_right_one(api, monkeypatch):
    bike = [60, 180, 240, 300]
    first, second = [70, 90, 150, 280], [150, 90, 230, 280]
    api.gate.world = bike_world((bike, [first, second]))
    drawn = []
    real = cv2.rectangle

    def rectangle(image, a, b, colour, thickness, *args):
        if thickness == 3:
            drawn.append((*a, *b))
        return real(image, a, b, colour, thickness, *args)
    image = draw([(GREEN, [95, 95, 125, 125]), (RED, [175, 95, 205, 125])])
    monkeypatch.setattr(cv2, 'rectangle', rectangle)
    body = check(api, image).json()
    assert (body['verdict'], body['reason']) == ('needs_review', 'no_helmet')
    assert body['total_persons_detected'] == 2 and body['violation_detected'] is False
    [item] = body['motorcycles']
    scene = make_scene(image, bike, [first, second])
    scale = 480 / scene.image.shape[1]
    scale = max(1.0, scale)
    assert drawn == [tuple(int(v * scale) for v in scene.riders[1])]
    [row] = rows(api)
    assert (row['check_type'], row['violation_type'], row['status'], row['source']) == (
        'helmet', 'no_helmet', 'needs_review', 'image')
    assert (api.output_dir / row['image_path']).is_file()
    assert item['violation_id'] == row['id'] and item['riders'] == 2


def test_two_motorcycles_have_their_own_results_and_plates(api):
    other, other_rider = shift(BIKE, 300), shift(RIDER, 300)
    api.gate.world = bike_world((other, [other_rider]), (BIKE, [RIDER]))
    body = check(api, draw([(RED, HEAD), (MAGENTA, PLATE_AT),
                            (RED, shift(HEAD, 300)), (CYAN, shift(PLATE_AT, 300))])).json()
    left, right = body['motorcycles']
    assert (left['n'], left['box'], right['box']) == (1, BIKE, other)
    assert [m['license_plate']['number'] for m in (left, right)] == ['MAG-111', 'CYN-222']
    # plate boxes are given in the whole picture's coordinates
    assert left['license_plate']['plate_box'] == PLATE_AT
    assert right['license_plate']['plate_box'] == shift(PLATE_AT, 300)
    saved = {r['id']: r['plate_number'] for r in rows(api)}
    assert saved == {left['violation_id']: 'MAG-111', right['violation_id']: 'CYN-222'}
    assert left['annotated_image'] != right['annotated_image']
    # each evidence picture shows only its own motorcycle
    evidence = cv2.imread(str(api.output_dir / rows(api)[-1]['image_path']))
    assert evidence.shape[1] < 640


def test_helmet_found_and_parked_and_walker_save_nothing(api):
    walker = [215, 80, 265, 320]
    api.gate.world = [('motorcycle', BIKE), ('motorcycle', shift(BIKE, 300)),
                      ('person', RIDER), ('person', walker)]
    body = check(api, draw([(GREEN, HEAD), (RED, [225, 85, 255, 115])])).json()
    assert (body['verdict'], body['reason']) == ('helmet_found', None)
    assert [(m['verdict'], m['riders']) for m in body['motorcycles']] == [
        ('helmet_found', 1), ('no_vehicle', 0)]
    assert rows(api) == [] and api.plates.calls == 0
    assert list(api.output_dir.iterdir()) == []


@pytest.mark.parametrize('world', [
    [], [('person', RIDER)], [('motorcycle', BIKE)],
    [('car', BIKE), ('person', RIDER)],
])
def test_no_rider_to_check(api, world):
    api.gate.world = world
    body = check(api, draw([])).json()
    assert (body['verdict'], body['reason']) == ('no_vehicle', None)
    assert rows(api) == []


@pytest.mark.parametrize('failure', ['unread', 'crash', 'no_image'])
def test_flagged_case_is_saved_anyway(api, monkeypatch, failure):
    api.gate.world = bike_world((BIKE, [RIDER]))
    if failure == 'crash':
        api.plates.error = RuntimeError('ocr broke')
    if failure == 'no_image':
        monkeypatch.setattr(cv2, 'imwrite', lambda path, image: False)
    [item] = check(api, draw([])).json()['motorcycles']
    [row] = rows(api)
    assert (row['id'], row['plate_number'], row['violation_type']) == (
        item['violation_id'], None, 'helmet_not_visible')
    if failure == 'crash':
        assert 'plate reader failed' in item['warning']
    if failure == 'no_image':
        assert 'could not be written' in item['warning']
        assert 'annotated_image' not in item


@pytest.mark.parametrize('reason, confidence, marks, text', [
    ('no_helmet', 0.9, [(RED, HEAD)], 'NO HELMET - CHECK'),
    ('helmet_not_visible', 0.9, [], 'HELMET NOT SEEN - CHECK'),
    ('low_confidence', 0.5, [(GREEN, HEAD)], 'HELMET UNCLEAR - CHECK'),
])
def test_evidence_text(api, monkeypatch, reason, confidence, marks, text):
    api.gate.world, api.heads.confidence = bike_world((BIKE, [RIDER])), confidence
    written = []
    real = cv2.putText
    monkeypatch.setattr(cv2, 'putText',
                        lambda img, t, *a: written.append(t) or real(img, t, *a))
    assert check(api, draw(marks)).json()['reason'] == reason
    assert written[0] == text


# ---------- API ----------

def test_seat_belt_mode_never_flags_motorcycle_riders(api):
    api.gate.world = bike_world((BIKE, [RIDER]))
    for data in ({}, {'check': 'seat_belt'}):
        body = check(api, draw([(RED, HEAD)]), data=data).json()
        assert body['verdict'] == 'no_vehicle' and 'motorcycles' not in body
    assert api.gate.calls == 2 and rows(api) == []  # one gate run for each photo


def test_check_can_be_a_query_parameter(api):
    api.gate.world = bike_world((BIKE, [RIDER]))
    body = check(api, draw([]), data={}, params={'check': 'helmet'}).json()
    assert body['check'] == 'helmet' and len(body['motorcycles']) == 1


@pytest.mark.parametrize('kwargs', [
    {'data': {'check': 'both'}}, {'data': {'check': 'mask'}},
    {'data': {}, 'params': {'check': 'Helmet'}},
    {'data': {'check': 'helmet'}, 'params': {'check': 'seat_belt'}},
])
def test_wrong_check_is_422(api, kwargs):
    assert check(api, draw([]), **kwargs).status_code == 422
    assert rows(api) == []


def test_video_check_is_validated(api):
    r = api.post('/videos', files={'file': ('a.avi', b'x')}, data={'check': 'mask'})
    assert r.status_code == 422
    assert api.get('/violations', params={'check_type': 'x'}).status_code == 422


def test_app_works_without_the_helmet_file(client):
    assert client.get('/checks').json() == {
        'seat_belt': {'available': True, 'reason': None},
        'helmet': {'available': False, 'reason': 'The helmet model file is missing. '
                                                 'Run: python scripts/download_models.py'}}
    png = cv2.imencode('.png', draw([]))[1].tobytes()
    files = {'file': ('a.png', png)}
    r = client.post('/detect', files=files, data={'check': 'helmet'})
    assert r.status_code == 503 and 'missing' in r.json()['detail']
    for name in ('helmet', 'both'):
        r = client.post('/videos', files=files, data={'check': name})
        assert r.status_code == 503
    assert client.post('/detect', files=files).status_code == 200


def test_a_broken_helmet_file_only_switches_the_check_off(tmp_path, monkeypatch):
    import main

    path = tmp_path / 'broken.pt'
    path.write_bytes(b'not a model')
    monkeypatch.setattr(main, 'HELMET_MODEL', str(path))

    def explode(model):
        raise RuntimeError('bad file')
    monkeypatch.setattr(main, 'HelmetDetector', explode)
    assert main.load_helmet() == (None, 'The helmet model file could not be loaded')


def test_filter_stats_and_exports(api):
    api.gate.world = bike_world((BIKE, [RIDER]))
    check(api, draw([(RED, HEAD)]))
    api.gate.result = {'detections': [], 'vehicle_scene': True}
    check(api, draw([]), data={})
    for name in ('helmet', 'seat_belt'):
        found = api.get('/violations', params={'check_type': name}).json()['violations']
        assert [r['check_type'] for r in found] == [name]
    assert len(api.get('/violations', params={'check_type': 'helmet',
                                              'status': 'violation'}).json()['violations']) == 0
    assert api.get('/stats').json()['needs_review'] == 2
    exported = list(csv.DictReader(io.StringIO(api.get('/export/csv').text)))
    assert list(exported[0])[-1] == 'check_type'
    assert sorted(r['check_type'] for r in exported) == ['helmet', 'seat_belt']


# ---------- database ----------

STAGE_V = '''id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT, plate_number TEXT,
    plate_confidence REAL, location TEXT, image_path TEXT, violation_type TEXT,
    processed BOOLEAN DEFAULT 0, status TEXT NOT NULL DEFAULT 'needs_review',
    source TEXT NOT NULL DEFAULT 'image', video_time REAL'''
OLD = (7, '2020-01-01T00:00:00', 'ABC123', 0.9, 'gate', 'a.jpg', 'no_seatbelt', 1,
       'violation', 'video', 2.5)


def test_stage_v_database_keeps_every_row_and_shows_seat_belt(tmp_path):
    path = str(tmp_path / 'violations.db')
    conn = sqlite3.connect(path)
    conn.execute(f'CREATE TABLE violations ({STAGE_V})')
    conn.execute(f'INSERT INTO violations VALUES ({",".join("?" * len(OLD))})', OLD)
    conn.commit()
    conn.close()
    for _ in range(2):
        tracker = ViolationTracker(path, str(tmp_path))
        [row] = tracker.get_violations()
        assert tuple(row.values()) == (*OLD, 'seat_belt')
        tracker.conn.close()


def test_tracker_rejects_an_unknown_check_type(tmp_path):
    tracker = ViolationTracker(str(tmp_path / 'violations.db'), str(tmp_path))
    with pytest.raises(ValueError):
        tracker.log_violation(None, None, check_type='mask')
    tracker.conn.close()


# ---------- video ----------

def road(tmp_path, api, items, frames=30):
    """items: (bike or car, riders, marks, frames, speed). Positions per frame."""
    path = tmp_path / 'clip.avi'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 10, (640, 360))
    for i in range(frames):
        writer.write(draw([(colour, shift(box, speed * (i - when[0])))
                           for _, _, marks, when, speed in items if i in when
                           for colour, box in marks]))
    writer.release()

    def world(sample):  # 10 fps, 5 samples a second: sample n is frame 2n
        i = 2 * sample
        present = [(kind, shift(box, speed * (i - when[0])),
                    [shift(r, speed * (i - when[0])) for r in riders(i)
                     ] if callable(riders) else
                    [shift(r, speed * (i - when[0])) for r in riders])
                   for (kind, box), riders, _, when, speed in items if i in when]
        return ([(kind, box) for kind, box, _ in present]
                + [('person', r) for _, _, own in present for r in own])
    api.gate.world, api.gate.calls = world, 0
    return path.read_bytes()


def run(api, data, check='helmet'):
    r = api.post('/videos', files={'file': ('road.avi', data)}, data={'check': check})
    assert r.status_code == 202, r.text
    job = wait(api, r.json()['job_id'])
    assert (job['state'], job['check']) == ('done', check), job
    return job


def moto(marks, riders=(RIDER,), dx=0, dy=0, when=range(30), speed=8, box=BIKE):
    return (('motorcycle', shift(box, dx, dy)),
            riders if callable(riders) else [shift(r, dx, dy) for r in riders],
            [(colour, shift(b, dx, dy)) for colour, b in marks], when, speed)


def car(marks, when=range(30), speed=8, box=(360, 40, 510, 150)):
    return (('car', list(box)), [], marks, when, speed)


@pytest.mark.parametrize('marks, verdict, reason', [
    ([(RED, HEAD), (MAGENTA, PLATE_AT)], 'needs_review', 'no_helmet'),
    ([(GREEN, HEAD), (MAGENTA, PLATE_AT)], 'helmet_found', None),
    ([(MAGENTA, PLATE_AT)], 'needs_review', 'helmet_not_visible'),
])
def test_video_uses_the_same_rules(api, tmp_path, marks, verdict, reason):
    job = run(api, road(tmp_path, api, [moto(marks)]))
    [v] = job['vehicles']
    assert (v['check'], v['verdict'], v['reason'], v['riders']) == (
        'helmet', verdict, reason, 1)
    assert api.get(v['image']).status_code == 200
    if verdict == 'helmet_found':
        assert rows(api) == [] and api.plates.calls == 0
    else:
        [row] = rows(api)
        assert (row['check_type'], row['source'], row['plate_number']) == (
            'helmet', 'video', 'MAG-111')
        assert row['violation_type'] == reason
    assert all(api.gate.asked_people)


def test_video_parked_motorcycle_and_a_walker_passing_it(api, tmp_path):
    def passing(i):
        return [shift(RIDER, 10 * (i - 12))] if i in (10, 12, 14) else []
    job = run(api, road(tmp_path, api, [moto([], passing, speed=0)]))
    [v] = job['vehicles']
    assert (v['verdict'], v['riders'], job['note']) == ('no_vehicle', 0, None)
    assert rows(api) == [] and api.plates.calls == 0


def test_video_rider_seen_too_rarely_to_tell_is_noted(api, tmp_path):
    def still(i):
        return [RIDER] if i in (10, 12, 14) else []
    job = run(api, road(tmp_path, api, [moto([], still, speed=0)]))
    assert (job['vehicles'], job['note']) == (
        [], '1 motorcycle could not be checked for a rider')
    assert rows(api) == []


def test_video_rider_seen_rarely_but_moving_with_the_motorcycle(api, tmp_path):
    def rarely(i):
        return [RIDER] if i in (0, 10, 20) else []
    job = run(api, road(tmp_path, api, [moto([(GREEN, HEAD)], rarely)]))
    [v] = job['vehicles']
    assert (v['verdict'], v['riders'], job['note']) == ('helmet_found', 1, None)


def test_video_bare_head_on_a_motorcycle_without_a_detected_rider(api, tmp_path):
    [v] = run(api, road(tmp_path, api, [moto([(RED, HEAD)], [])]))['vehicles']
    assert (v['verdict'], v['reason'], v['riders']) == ('needs_review', 'no_helmet', 0)
    assert rows(api)[0]['violation_type'] == 'no_helmet'


# ---------- F1: bare heads that no rider box explains ----------

ZONE_BIKE = [80, 180, 240, 300]
ADULTS = [[60, 90, 140, 280], [180, 90, 260, 280]]


def at(x, y, helmet=False, confidence=0.9):
    return {'box': [x - 15, y - 15, x + 15, y + 15], 'helmet': helmet,
            'confidence': confidence}


@pytest.mark.parametrize('riders, heads, expected', [
    # a child between two helmeted adults, and a small child on the tank
    (ADULTS, [at(100, 105, True), at(220, 105, True), at(160, 112)], 'no_helmet'),
    (ADULTS[:1], [at(100, 105, True), at(170, 227)], 'no_helmet'),
    ([], [at(160, 110)], 'no_helmet'),
    ([], [at(160, 110, confidence=0.2)], 'low_confidence'),
    (ADULTS[:1], [at(100, 105, True), at(200, 110, confidence=0.2)], 'low_confidence'),
    (ADULTS[:1], [at(100, 105, True), at(290, 110)], None),   # a bystander beside it
    (ADULTS[:1], [at(100, 105, True), at(160, 40)], None),    # far too high
    (ADULTS[:1], [at(100, 105, True), at(160, 280)], None),   # below the seat
])
def test_bare_head_in_the_rider_zone(riders, heads, expected):
    verdict, reason, marked, _ = judge(riders, heads, ZONE_BIKE)
    assert reason == expected
    if expected:
        assert verdict == 'needs_review' and heads[-1]['box'] in marked
    else:
        assert verdict == 'helmet_found'


def test_a_head_of_another_motorcycles_rider_is_not_taken():
    other_rider = [200, 90, 280, 280]
    assert judge([], [at(240, 105)], ZONE_BIKE, [other_rider])[0] == 'no_vehicle'


# ---------- a head that a detected non-rider explains never counts ----------

def photo(api, people, heads, bikes=(ZONE_BIKE,)):
    """heads: (colour, centre x, centre y, side)."""
    api.gate.world = ([('motorcycle', bike) for bike in bikes]
                      + [('person', person) for person in people])
    marks = [(colour, [x - side // 2, y - side // 2, x + side // 2, y + side // 2])
             for colour, x, y, side in heads]
    return check(api, draw(marks)).json()


DRIVER = [60, 90, 140, 280]
HIS_HELMET = (GREEN, 100, 110, 30)


@pytest.mark.parametrize('people, heads', [
    ([[120, 100, 200, 340]], [(RED, 160, 120, 30)]),        # a) adult in front
    ([[140, 190, 190, 330]], [(RED, 165, 208, 28)]),        # b) child in front
    ([[130, 70, 160, 170]], [(RED, 145, 85, 22)]),          # c) distant pedestrian
    ([], [(RED, 160, 120, 10)]),                            # d) too small for a head
    ([[150, 200, 170, 260]], [(RED, 160, 210, 16)]),        # f) far person, small box
])
def test_people_near_a_parked_motorcycle_are_never_flagged(api, people, heads):
    body = photo(api, people, heads)
    assert (body['verdict'], body['motorcycles'][0]['riders']) == ('no_vehicle', 0)
    assert rows(api) == []


def test_a_tiny_head_is_not_counted():
    tiny = {'box': [157, 117, 163, 123], 'helmet': False, 'confidence': 0.9}
    assert judge([], [tiny], ZONE_BIKE)[0] == 'no_vehicle'


def test_helmeted_rider_and_a_bare_headed_pedestrian_in_front(api):
    body = photo(api, [DRIVER, [120, 100, 200, 340]], [HIS_HELMET, (RED, 160, 120, 30)])
    assert (body['verdict'], body['motorcycles'][0]['riders']) == ('helmet_found', 1)


@pytest.mark.parametrize('people, heads', [
    ([DRIVER], [HIS_HELMET, (RED, 190, 115, 30)]),                  # missed pillion
    ([], [(RED, 160, 110, 30)]),                                    # nobody detected
    ([DRIVER, [180, 90, 260, 280], [140, 100, 180, 200]],           # child between
     [HIS_HELMET, (GREEN, 220, 110, 30), (RED, 160, 112, 24)]),
    ([DRIVER, [150, 215, 190, 265]], [HIS_HELMET, (RED, 170, 227, 22)]),  # on the tank
    ([DRIVER, [180, 90, 260, 280]], [HIS_HELMET, (RED, 220, 110, 30)]),   # two riders
])
def test_missed_riders_and_children_stay_flagged(api, people, heads):
    body = photo(api, people, heads)
    assert (body['verdict'], body['reason']) == ('needs_review', 'no_helmet')


@pytest.mark.parametrize('x', [215, 230])
def test_a_rider_leaning_forward_has_a_helmet(x):
    rider = [100, 110, 240, 285]
    assert judge([rider], [at(x, 140, True)], ZONE_BIKE)[0] == 'helmet_found'


def test_one_unexplained_head_between_two_motorcycles_is_one_case(api):
    left, right = [80, 180, 240, 300], [200, 180, 360, 300]
    body = photo(api, [], [(RED, 205, 120, 30)], bikes=(left, right))
    assert [m['verdict'] for m in body['motorcycles']] == ['needs_review', 'no_vehicle']
    assert len(rows(api)) == 1


def test_one_helmet_box_satisfies_only_one_rider():
    driver, pillion = [120, 90, 200, 280], [80, 90, 140, 280]
    spare = at(100, 160, True)  # in the pillion's box, far below its head
    _, reason, marked, _ = judge([driver, pillion], [at(160, 110, True), spare],
                                 ZONE_BIKE)
    assert (reason, marked) == ('helmet_not_visible', [pillion])


def test_a_helmet_just_above_a_short_rider_box_counts():
    assert judge([[120, 140, 200, 330]], [at(160, 120, True)], ZONE_BIKE)[0] == (
        'helmet_found')


def test_a_small_person_is_a_rider_only_beside_an_adult_rider():
    assert find_riders([ZONE_BIKE], [[150, 215, 190, 265]]) == [[]]
    assert find_riders([ZONE_BIKE], [[150, 200, 170, 260]]) == [[]]


@pytest.mark.parametrize('adults', [[[80, 90, 150, 280], [170, 90, 240, 280]],
                                    [[60, 90, 140, 280], [180, 90, 260, 280]]])
@pytest.mark.parametrize('child', [[140, 100, 180, 200], [150, 215, 190, 265]])
def test_children_count_as_riders(child, adults):
    assert find_riders([ZONE_BIKE], [*adults, child]) == [[*adults, child]]


def test_photo_child_and_undetected_rider_are_flagged_with_the_head_marked(api):
    api.gate.world = bike_world((BIKE, []))
    body = check(api, draw([(RED, HEAD)])).json()
    [item] = body['motorcycles']
    assert (item['verdict'], item['reason'], item['riders']) == (
        'needs_review', 'no_helmet', 0)
    assert rows(api)[0]['violation_type'] == 'no_helmet'


# ---------- F2: two vehicles in one frame are two vehicles ----------

@pytest.mark.parametrize('kind', ['motorcycles', 'cars'])
def test_video_vehicles_seen_together_are_never_merged(api, tmp_path, kind):
    if kind == 'cars':
        api.gate.result = {'detections': [], 'vehicle_scene': True}
        plate = [(MAGENTA, [400, 110, 450, 130])]
        items = [car(plate, speed=4, box=(360, 40, 510, 150)),
                 car(plate, speed=4, box=(360, 200, 510, 310))]
        items[1] = (items[1][0], [], [(MAGENTA, [400, 270, 450, 290])], range(30), 4)
    else:
        items = [moto([(RED, HEAD), (MAGENTA, PLATE_AT)], speed=4),
                 moto([(RED, HEAD), (MAGENTA, PLATE_AT)], dx=300, speed=4)]
    job = run(api, road(tmp_path, api, items), 'seat_belt' if kind == 'cars' else 'helmet')
    assert [v['plate'] for v in job['vehicles']] == ['MAG-111', 'MAG-111']
    assert len(rows(api)) == 2


# ---------- F3 ----------

@pytest.mark.parametrize('others', [
    [('helmet_found', None)], [('needs_review', 'helmet_not_visible')],
    [('needs_review', 'low_confidence'), ('helmet_found', None)],
])
def test_disagreeing_crops_with_a_bare_head_stay_no_helmet(others):
    assert video.combine([*others, ('needs_review', 'no_helmet')]) == (
        'needs_review', 'no_helmet')


def test_video_disagreeing_crops_show_the_bare_head(api, tmp_path, monkeypatch):
    answers = iter([True, False, True])
    real = api.heads.heads

    def heads(image):
        helmet = next(answers)
        return [{**h, 'helmet': helmet} for h in real(image)]
    monkeypatch.setattr(api.heads, 'heads', heads)
    written = []
    real_text = cv2.putText
    monkeypatch.setattr(cv2, 'putText',
                        lambda img, t, *a: written.append(t) or real_text(img, t, *a))
    [v] = run(api, road(tmp_path, api, [moto([(GREEN, HEAD)])]))['vehicles']
    assert (v['verdict'], v['reason']) == ('needs_review', 'no_helmet')
    assert written[0] == 'NO HELMET - CHECK'


# ---------- F7 ----------

def test_only_twenty_motorcycles_are_checked_per_photo(api):
    bikes = [[10 + 60 * (i % 10), 100 + 100 * (i // 10), 50 + 60 * (i % 10),
              140 + 100 * (i // 10)] for i in range(21)]
    bikes.append([300, 400, 500, 520])  # the biggest one is last
    api.gate.world = [('motorcycle', bike) for bike in bikes]
    body = check(api, draw([], size=(640, 560))).json()
    assert len(body['motorcycles']) == 20
    assert body['note'] == ('22 motorcycles were found; only the 20 largest '
                            'were checked')
    assert bikes[-1] in [m['box'] for m in body['motorcycles']]
    api.gate.world = [('motorcycle', bike) for bike in bikes[:20]]
    assert 'note' not in check(api, draw([], size=(640, 560))).json()


def test_video_disagreeing_crops_need_review(api, tmp_path, monkeypatch):
    answers = iter([0.9, 0.4, 0.9])
    real = api.heads.heads

    def heads(image):
        confidence = next(answers)
        return [{**h, 'confidence': confidence} for h in real(image)]
    monkeypatch.setattr(api.heads, 'heads', heads)
    [v] = run(api, road(tmp_path, api, [moto([(GREEN, HEAD)])]))['vehicles']
    assert (v['verdict'], v['reason']) == ('needs_review', 'low_confidence')
    assert rows(api)[0]['check_type'] == 'helmet'


def test_video_too_far(api, tmp_path):
    bike, rider = [60, 100, 100, 130], [68, 75, 92, 125]
    job = run(api, road(tmp_path, api, [(('motorcycle', bike), [rider], [], range(30), 8)]))
    assert job['vehicles'] == [] and rows(api) == []
    assert job['note'] == '1 vehicle was too far away to check'


@pytest.mark.parametrize('mode, checks', [
    ('seat_belt', ['seat_belt']), ('helmet', ['helmet']),
    ('both', ['helmet', 'seat_belt']),
])
def test_video_routes_each_vehicle_type(api, tmp_path, mode, checks):
    # the car and the motorcycle show the same plate: still two cases
    data = road(tmp_path, api, [moto([(RED, HEAD), (MAGENTA, PLATE_AT)]),
                                car([(MAGENTA, [400, 110, 450, 130])])])
    job = run(api, data, mode)
    assert sorted(v['check'] for v in job['vehicles']) == checks
    assert sorted(r['check_type'] for r in rows(api)) == checks
    assert {r['plate_number'] for r in rows(api)} == {'MAG-111'}


def test_video_same_motorcycle_plate_is_merged_and_keeps_the_bare_head(api, tmp_path):
    first = moto([(MAGENTA, PLATE_AT)], when=range(15))
    second = moto([(RED, HEAD), (MAGENTA, PLATE_AT)], dx=300, when=range(30, 50), speed=0)
    [v] = run(api, road(tmp_path, api, [first, second], frames=50))['vehicles']
    [row] = rows(api)
    assert (v['verdict'], v['reason']) == ('needs_review', 'no_helmet')
    assert (row['violation_type'], row['check_type']) == ('no_helmet', 'helmet')
    assert v['time'] >= 3 and row['video_time'] >= 3
    assert [p.name for p in api.output_dir.iterdir()] == [row['image_path']]


def test_video_two_motorcycles(api, tmp_path):
    data = road(tmp_path, api, [
        moto([(RED, HEAD), (MAGENTA, PLATE_AT)], speed=4),
        moto([(RED, HEAD), (CYAN, PLATE_AT)], dx=300, speed=4)])
    job = run(api, data)
    assert sorted(v['plate'] for v in job['vehicles']) == ['CYN-222', 'MAG-111']
    assert len(rows(api)) == 2


# ---------- a stored plate was read in the evidence picture ----------

def test_video_plate_of_a_look_with_another_verdict_is_not_stored(api, tmp_path):
    # one track, two motorcycles: a bare head, then a helmet with a plate
    first = moto([(RED, HEAD)], when=range(26), speed=0)
    second = moto([(GREEN, HEAD), (MAGENTA, PLATE_AT)], when=range(26, 30), speed=0)
    [v] = run(api, road(tmp_path, api, [first, second]))['vehicles']
    [row] = rows(api)
    assert (v['reason'], v['plate'], v['plate_valid']) == ('no_helmet', 'MAG-111', False)
    assert (row['plate_number'], row['violation_type']) == (None, 'no_helmet')
    picture = cv2.imread(str(api.output_dir / row['image_path']))
    assert squares(picture, RED) and not squares(picture, MAGENTA)
    assert row['video_time'] == v['time'] < 2.6


@pytest.mark.parametrize('plate_is_weaker', [True, False])
def test_video_the_look_with_the_plate_becomes_the_evidence(api, tmp_path, monkeypatch,
                                                            plate_is_weaker):
    real = api.heads.heads

    def heads(image):
        weaker = bool(squares(image, MAGENTA)) == plate_is_weaker
        return [{**h, 'confidence': 0.8 if weaker else 0.9} for h in real(image)]
    monkeypatch.setattr(api.heads, 'heads', heads)
    first = moto([(RED, HEAD)], when=range(26), speed=0)
    second = moto([(RED, HEAD), (MAGENTA, PLATE_AT)], when=range(26, 30), speed=0)
    [v] = run(api, road(tmp_path, api, [first, second]))['vehicles']
    [row] = rows(api)
    assert (v['plate'], v['plate_valid']) == ('MAG-111', True)
    assert row['plate_number'] == 'MAG-111'
    assert squares(cv2.imread(str(api.output_dir / row['image_path'])), MAGENTA)
    assert row['video_time'] == v['time'] >= 2.6


@pytest.mark.parametrize('helmet, bare', [(MAGENTA, CYAN), (CYAN, MAGENTA)])
def test_video_looks_with_the_same_verdict_are_read_first(api, tmp_path, monkeypatch,
                                                          helmet, bare):
    # one track: a sure bare head, a helmet with a plate, a bare head with a plate
    real = api.heads.heads
    monkeypatch.setattr(api.heads, 'heads', lambda image: [
        {**h, 'confidence': 0.8 if squares(image, bare) else 0.9} for h in real(image)])
    [v] = run(api, road(tmp_path, api, [
        moto([(RED, HEAD)], when=range(26), speed=0),
        moto([(GREEN, HEAD), (helmet, PLATE_AT)], when=range(26, 28), speed=0),
        moto([(RED, HEAD), (bare, PLATE_AT)], when=range(28, 30), speed=0)]))['vehicles']
    [row] = rows(api)
    assert (v['reason'], v['plate_valid'], row['video_time']) == ('no_helmet', True, 2.8)
    picture = cv2.imread(str(api.output_dir / row['image_path']))
    assert squares(picture, bare) and not squares(picture, helmet)


def test_video_an_uncertain_plate_of_another_look_is_shown_not_stored(api, tmp_path,
                                                                     monkeypatch):
    real = api.plates.recognize
    monkeypatch.setattr(api.plates, 'recognize', lambda image: (
        found := real(image)) and {**found, 'is_valid': False})
    real_heads = api.heads.heads
    monkeypatch.setattr(api.heads, 'heads', lambda image: [
        {**h, 'confidence': 0.8 if squares(image, MAGENTA) else 0.9}
        for h in real_heads(image)])
    first = moto([(RED, HEAD)], when=range(26), speed=0)
    second = moto([(RED, HEAD), (MAGENTA, PLATE_AT)], when=range(26, 30), speed=0)
    [v] = run(api, road(tmp_path, api, [first, second]))['vehicles']
    [row] = rows(api)
    assert (v['plate'], v['plate_valid']) == ('MAG-111', False)
    assert row['plate_number'] is None and row['video_time'] == v['time'] < 2.6
    assert not squares(cv2.imread(str(api.output_dir / row['image_path'])), MAGENTA)


# ---------- the job slot ----------

def test_shutting_down_during_an_upload_is_409(api, tmp_path, monkeypatch):
    import main

    jobs = main.app.state.videos

    def start(path, check):
        raise video.Busy
    monkeypatch.setattr(jobs, 'start', start)
    data = road(tmp_path, api, [])
    r = api.post('/videos', files={'file': ('road.avi', data)})
    assert r.status_code == 409
    assert list((tmp_path / 'uploads_tmp').iterdir()) == []
    jobs.reserve()  # the slot is free again
    jobs.release()


def test_a_thread_that_does_not_start_leaves_no_running_job(api, monkeypatch):
    import main

    jobs = main.app.state.videos

    def fail(thread):
        raise RuntimeError('no more threads')
    with monkeypatch.context() as patch:
        patch.setattr(threading.Thread, 'start', fail)
        with pytest.raises(RuntimeError):
            jobs.start('x.avi')
    assert jobs.job is None and jobs._thread is None
    jobs.reserve()
    jobs.release()


def test_video_crop_of_a_car_is_not_dropped_because_a_motorcycle_is_in_it(api, tmp_path):
    api.gate.result = {'detections': [], 'vehicle_scene': False, 'motorcycle_only': True}
    [v] = run(api, road(tmp_path, api, [car([])]), 'seat_belt')['vehicles']
    assert (v['verdict'], v['reason']) == ('needs_review', 'belt_not_visible')


# ---------- video: a motorcycle with no detected rider ----------

PARKED = [300, 300, 600, 500]


def parked_video(tmp_path, api, frames, visible, person=None, textured=False,
                 bare_at=(450, 260), speed=0):
    """A motorcycle, and in the frames of `visible` a bare head, with a detected
    person box if person is given."""
    path = tmp_path / 'parked.avi'
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), 5, (960, 600))
    x, y = bare_at
    noise = np.random.default_rng(0).integers(100, 200, (600, 960), np.uint8)
    for i in range(frames):
        image = draw([], size=(960, 600))
        if i in visible:
            if textured:
                x1, y1, x2, y2 = person
                image[y1:y2, x1:x2] = noise[y1:y2, x1:x2, None]
            cv2.rectangle(image, (x - 25 + speed * i, y - 25), (x + 24 + speed * i, y + 24),
                          RED, -1)
        writer.write(image)
    writer.release()

    def world(i):  # 5 fps: every frame is sampled
        bike = [('motorcycle', shift(PARKED, speed * i))]
        return bike + ([('person', person)] if person and i in visible else [])
    api.gate.world, api.gate.calls = world, 0
    return path.read_bytes()


@pytest.mark.parametrize('frames, visible, textured', [
    (40, range(7, 11), True), (40, range(10, 14), True), (40, range(20, 26), True),
    (40, range(25, 30), True), (20, range(4), False),
])
@pytest.mark.parametrize('detected', [True, False])
def test_video_a_passer_by_does_not_flag_a_parked_motorcycle(api, tmp_path, frames,
                                                             visible, textured, detected):
    # also with the gate missing the person: they are in view too briefly to count
    person = [390, 120, 510, 550]
    data = parked_video(tmp_path, api, frames, visible, person, textured,
                        bare_at=(450, 160))
    if not detected:
        world = api.gate.world
        api.gate.world = lambda i: world(i)[:1]
    [v] = run(api, data)['vehicles']
    assert (v['verdict'], rows(api)) == ('no_vehicle', [])


@pytest.mark.parametrize('visible, speed', [
    (range(40), 0), (range(40), 6), (range(20, 40), 0),
])
def test_video_a_missed_rider_is_caught(api, tmp_path, monkeypatch, visible, speed):
    calls = []
    real = api.heads.heads
    monkeypatch.setattr(api.heads, 'heads',
                        lambda image: calls.append(1) or real(image))
    data = parked_video(tmp_path, api, 40, visible, speed=speed)
    [v] = run(api, data)['vehicles']
    assert (v['verdict'], v['reason'], v['riders']) == ('needs_review', 'no_helmet', 0)
    assert len(calls) == 3


# ---------- merging ----------

def test_video_one_car_seen_as_two_overlapping_boxes_is_one_record(api, tmp_path):
    api.gate.result = {'detections': [], 'vehicle_scene': True}
    data = road(tmp_path, api, [car([(MAGENTA, [420, 110, 470, 130])], speed=4)])
    world = api.gate.world

    def twice(sample):
        found = world(sample)
        if 5 <= sample < 10:
            found = found + [('car', shift(box, 10)) for _, box in found]
        return found
    api.gate.world = twice
    job = run(api, data, 'seat_belt')
    assert [v['plate'] for v in job['vehicles']] == ['MAG-111']
    assert len(rows(api)) == 1


# ---------- riders that fail the rider test are still not bystanders ----------

UNSURE = {
    'lone rider': ([[120, 80, 200, 315]], [(RED, 160, 95, 30)]),
    'bare pillion behind the rear end': (
        [DRIVER, [205, 85, 285, 285]], [HIS_HELMET, (RED, 245, 105, 30)]),
    'front view': ([[120, 90, 200, 200]], [(RED, 160, 105, 30)]),
    'lower half hidden by a car': ([[120, 80, 200, 195]], [(RED, 160, 95, 30)]),
    'crouched lone rider': ([[125, 190, 195, 265]], [(RED, 160, 205, 24)]),
    'lone child': ([[140, 165, 185, 235]], [(RED, 162, 180, 22)]),
    'pillion with hidden legs': (
        [DRIVER, [170, 70, 250, 200]], [HIS_HELMET, (RED, 210, 88, 30)]),
    'child past the rear end': (
        [DRIVER, [225, 140, 275, 230]], [HIS_HELMET, (RED, 250, 155, 22)]),
}


@pytest.mark.parametrize('name', sorted(UNSURE))
def test_a_rider_that_fails_the_rider_test_is_flagged(api, name):
    body = photo(api, *UNSURE[name])
    assert (body['verdict'], body['reason']) == ('needs_review', 'no_helmet')
    assert len(rows(api)) == 1


@pytest.mark.parametrize('heads, verdict', [
    ([HIS_HELMET], 'helmet_found'),              # no head seen: nothing changes
    ([HIS_HELMET, (GREEN, 210, 88, 30)], 'helmet_found'),
])
def test_an_unsure_person_without_a_bare_head_changes_nothing(api, heads, verdict):
    body = photo(api, [DRIVER, [170, 70, 250, 200]], heads)
    assert body['verdict'] == verdict
    body = photo(api, [[170, 70, 250, 200]], heads[1:])
    assert body['verdict'] == 'no_vehicle'


def test_an_unsure_persons_doubtful_head_is_low_confidence(api):
    api.heads.confidence = 0.2
    body = photo(api, [[120, 80, 200, 315]], [(RED, 160, 95, 30)])
    assert (body['verdict'], body['reason']) == ('needs_review', 'low_confidence')


def test_video_rider_with_hidden_legs_on_a_moving_motorcycle(api, tmp_path):
    data = road(tmp_path, api, [moto([(RED, HEAD)], [[90, 90, 170, 195]])])
    [v] = run(api, data)['vehicles']
    assert (v['verdict'], v['reason']) == ('needs_review', 'no_helmet')
    assert [r['violation_type'] for r in rows(api)] == ['no_helmet']


def test_a_walker_does_not_take_a_riders_head(api):
    walker = [65, 100, 145, 340]  # the bare head is exactly at the walker's head place
    body = photo(api, [DRIVER, walker], [(RED, 105, 128, 30)])
    assert (body['verdict'], body['reason']) == ('needs_review', 'no_helmet')


def test_a_head_is_not_lost_to_an_unchecked_motorcycle(api):
    big = [[10 + 200 * (i % 5), 120 + 110 * (i // 5), 140 + 200 * (i % 5),
            210 + 110 * (i // 5)] for i in range(20)]
    big[0] = [80, 180, 240, 300]
    big[1] = [400, 180, 530, 270]
    small = [200, 180, 300, 260]  # the 21st, nearer to the head than big[0]
    api.gate.world = [('motorcycle', bike) for bike in [*big, small]]
    body = check(api, draw([(RED, [225, 105, 255, 135])], size=(1100, 600))).json()
    assert small not in [m['box'] for m in body['motorcycles']]
    assert body['verdict'] == 'needs_review' and len(rows(api)) == 1


def test_riderless_pictures_have_a_fixed_memory_budget(monkeypatch):
    frame = np.zeros((600, 960, 3), np.uint8)
    seen = {tuple(PARKED): ([], [], [], [], [])}  # riders, bikes, people, others, cars
    tracks = [video.MotorcycleTrack(0, PARKED, seen) for _ in range(4)]
    one = make_scene(frame, PARKED, [])
    size = one.image.nbytes + one.plate_image.nbytes
    monkeypatch.setattr(video, 'RIDERLESS_BYTES', 4 * 8 * size)
    for i in range(200):
        for track in tracks:
            track.keep_crop(i, frame, PARKED)
        video.limit_riderless(tracks)
        kept = [sample for track in tracks for sample in track.empty]
        assert len(kept) * size <= video.RIDERLESS_BYTES
    # still spread over the whole time, each picture at full size
    times = [sample[1] for sample in tracks[0].empty]
    assert len(times) >= 3 and times[0] == 0 and times[-1] >= 100
    assert tracks[0].empty[0][2].image.shape == one.image.shape


def test_video_missed_rider_is_caught_with_a_tiny_memory_budget(api, tmp_path,
                                                                monkeypatch):
    monkeypatch.setattr(video, 'RIDERLESS_BYTES', 1)
    [v] = run(api, parked_video(tmp_path, api, 40, range(40)))['vehicles']
    assert (v['verdict'], v['reason']) == ('needs_review', 'no_helmet')


# ---------- cut off at the edge of the picture ----------

@pytest.mark.parametrize('bike, person, cards, note', [
    # the head is cut off by the top edge: not "no rider"
    ([60, 0, 200, 130], [90, 0, 170, 60], [], True),
    # the motorcycle is cut off, the person touching it is not
    ([0, 100, 140, 230], [30, 105, 110, 160], [], True),
    # nothing is cut off: it has no rider
    ([60, 100, 200, 230], [90, 105, 170, 160], ['no_vehicle'], False),
    # no room above for a rider, whether or not one was detected
    ([60, 0, 200, 130], [400, 0, 480, 60], [], True),
    ([60, 60, 200, 200], [400, 0, 480, 60], [], True),
    # room for a rider, and nobody touches the motorcycle
    ([60, 80, 200, 220], [400, 0, 480, 60], ['no_vehicle'], False),
])
def test_video_a_person_cut_off_at_the_edge_is_not_no_rider(api, tmp_path, bike,
                                                            person, cards, note):
    items = [(('motorcycle', bike), [person], [], range(30), 0)]
    job = run(api, road(tmp_path, api, items))
    assert [v['verdict'] for v in job['vehicles']] == cards
    assert job['note'] == ('1 motorcycle could not be checked for a rider'
                           if note else None)


# ---------- a plate that also lies on a car ----------

BIKE_BY_CAR, ITS_CAR = [150, 150, 270, 300], [230, 150, 550, 350]
ITS_RIDER, ITS_HEAD = [180, 60, 240, 280], [195, 70, 225, 100]
ON_BOTH, ON_BIKE = [246, 270, 276, 290], [160, 270, 190, 290]


@pytest.mark.parametrize('vehicle, plate_at, number', [
    ('car', ON_BOTH, None), ('bus', ON_BOTH, None), ('truck', ON_BOTH, None),
    ('car', ON_BIKE, 'MAG-111'),
    (None, ON_BOTH, 'MAG-111'),
])
def test_a_plate_on_a_motorcycle_and_a_car_is_nobodys(api, vehicle, plate_at, number):
    api.gate.world = bike_world((BIKE_BY_CAR, [ITS_RIDER])) + (
        [(vehicle, ITS_CAR)] if vehicle else [])
    [item] = check(api, draw([(RED, ITS_HEAD), (MAGENTA, plate_at)])).json()['motorcycles']
    assert (item['verdict'], item['reason']) == ('needs_review', 'no_helmet')
    assert item.get('license_plate', {}).get('number') == number
    assert [r['plate_number'] for r in rows(api)] == [number]


def test_a_car_boxed_like_the_motorcycle_is_the_motorcycle(api):
    api.gate.world = (bike_world((BIKE_BY_CAR, [ITS_RIDER]))
                      + [('car', shift(BIKE_BY_CAR, 5))])
    [item] = check(api, draw([(RED, ITS_HEAD),
                              (MAGENTA, ON_BOTH)])).json()['motorcycles']
    assert item['license_plate']['number'] == 'MAG-111'


@pytest.mark.parametrize('mode', ['helmet', 'both'])
@pytest.mark.parametrize('plate_at, number', [(ON_BOTH, None), (ON_BIKE, 'MAG-111')])
def test_video_a_plate_on_a_motorcycle_and_a_car_is_nobodys(api, tmp_path, mode,
                                                            plate_at, number):
    items = [(('motorcycle', BIKE_BY_CAR), [ITS_RIDER],
              [(RED, ITS_HEAD), (MAGENTA, plate_at)], range(30), 0),
             (('car', ITS_CAR), [], [], range(30), 0)]
    job = run(api, road(tmp_path, api, items), mode)
    [bike] = [v for v in job['vehicles'] if v['check'] == 'helmet']
    assert (bike['verdict'], bike['reason'], bike['plate']) == (
        'needs_review', 'no_helmet', number)


@pytest.mark.parametrize('plate_at, read', [(ON_BOTH, ''), (ON_BIKE, 'MAG111')])
def test_evaluate_reads_a_motorcycle_plate_beside_a_car_like_the_app(api, plate_at,
                                                                     read):
    import evaluate

    api.gate.world = (bike_world((BIKE_BY_CAR, [ITS_RIDER]))
                      + [('car', ITS_CAR)])
    label = evaluate.Label(2, 'a.png', 'a.png', '', 'missing', 'MAG111')
    got = evaluate._read_labelled_plate(draw([(MAGENTA, plate_at)]), label)
    assert got['read'] == read

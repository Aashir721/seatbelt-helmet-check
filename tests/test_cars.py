"""Seat belt check of a photo, car by car. Fake models only.

The gate reports scripted boxes; a red square is a driver without a belt, a green
one a belt, magenta and cyan are number plates (see test_helmet).
"""
import cv2
import numpy as np
import pytest
from conftest import BASE_URL
from fastapi.testclient import TestClient
from test_helmet import (
    CYAN,
    GREEN,
    MAGENTA,
    RED,
    Gate,
    Plates,
    car,
    draw,
    road,
    run,
    squares,
)
from test_video import rows

LEFT, RIGHT = [20, 100, 220, 260], [320, 100, 520, 260]


class Cars(Gate):
    def __init__(self):
        super().__init__()
        self.looks, self.whole = [], 0

    def detect(self, image, found=None):
        self.whole += 1
        return super().detect(image)

    def check_car(self, image, box, others=()):
        self.looks.append((list(box), [list(o) for o in others]))
        x1, y1, x2, y2 = box
        found = [{'person_box': [a + x1, b + y1, c + x1, d + y1],
                 'seatbelt_status': status, 'class_name': status, 'confidence': 0.9}
                for status, colour in (('no_seatbelt', RED), ('seatbelt', GREEN))
                for a, b, c, d in squares(image[y1:y2, x1:x2], colour)]
        return (*self.assess({'detections': found, 'vehicle_scene': True}), found)


@pytest.fixture
def api(tmp_path, monkeypatch):
    import main

    gate, plates = Cars(), Plates()
    monkeypatch.setattr(main, 'DB_PATH', str(tmp_path / 'violations.db'))
    monkeypatch.setattr(main, 'OUTPUT_DIR', str(tmp_path / 'output'))
    monkeypatch.setattr(main, 'load_models', lambda: (gate, plates))
    with TestClient(main.app, base_url=BASE_URL) as client:
        client.gate, client.plates = gate, plates
        client.output_dir = tmp_path / 'output'
        yield client


def check(client, image):
    data = cv2.imencode('.png', image)[1]
    r = client.post('/detect', files={'file': ('road.png', data.tobytes())})
    assert r.status_code == 200
    return r.json()


def cars(*boxes):
    return [('car', box) for box in boxes]


TWO_CARS = draw([(GREEN, [80, 130, 110, 160]), (MAGENTA, [90, 220, 140, 240]),
                 (RED, [380, 130, 410, 160]), (CYAN, [390, 220, 440, 240])])


def test_every_car_has_its_own_verdict_case_picture_and_plate(api):
    api.gate.world = [('car', RIGHT), ('bus', LEFT), ('person', [0, 0, 30, 90])]
    body = check(api, TWO_CARS)
    assert api.gate.asked_people == [True] and api.gate.whole == 0
    left, right = body['vehicles']
    assert (left['n'], left['box'], left['verdict'], left['reason']) == (
        1, LEFT, 'belt_found', None)
    assert 'violation_id' not in left and 'license_plate' not in left
    assert (right['n'], right['verdict'], right['reason']) == (
        2, 'needs_review', 'no_seatbelt')
    assert right['license_plate'] == {
        'number': 'CYN-222', 'confidence': 0.8, 'plate_box': [390, 220, 440, 240],
        'is_valid_format': True}
    assert (body['verdict'], body['reason'], body['violation_detected']) == (
        'needs_review', 'no_seatbelt', False)
    assert body['vehicle_scene'] is True and body['total_persons_detected'] == 2
    assert [v['person_box'] for v in body['violators']] == [[380, 130, 410, 160]]
    [row] = rows(api)
    assert (row['id'], row['plate_number'], row['check_type']) == (
        right['violation_id'], 'CYN-222', 'seat_belt')
    picture = cv2.imread(str(api.output_dir / row['image_path']))
    # the car's own picture, enlarged: 240 x 192 shown 2x
    assert picture.shape[:2] == (384, 480)
    assert api.plates.calls == 1


def test_two_flagged_cars_are_two_cases(api):
    api.gate.world = cars(LEFT, RIGHT)
    body = check(api, draw([(MAGENTA, [90, 220, 140, 240]),
                            (CYAN, [390, 220, 440, 240])]))
    assert [v['license_plate']['number'] for v in body['vehicles']] == [
        'MAG-111', 'CYN-222']
    assert [v['reason'] for v in body['vehicles']] == ['belt_not_visible'] * 2
    assert len({v['violation_id'] for v in body['vehicles']}) == 2 == len(rows(api))
    assert all(v['annotated_image'] for v in body['vehicles'])


def test_a_plate_that_lies_on_another_car_is_dropped(api):
    api.gate.world = cars(LEFT, [180, 100, 380, 260])
    body = check(api, draw([(MAGENTA, [185, 220, 215, 240])]))
    assert [v.get('license_plate') for v in body['vehicles']] == [None, None]
    assert [r['plate_number'] for r in rows(api)] == [None, None]


def test_checked_cars_are_the_rivals_and_small_ones_are_counted(api):
    tiny, low = [600, 10, 640, 40], [250, 280, 500, 360]  # 30 and 80 px
    api.gate.world = cars(LEFT, tiny, RIGHT, low)
    body = check(api, draw([]))
    assert [v['box'] for v in body['vehicles']] == [LEFT, RIGHT]
    assert [others for _, others in api.gate.looks] == [[RIGHT], [LEFT]]
    assert body['note'] == '2 vehicles were too far away to check'


@pytest.mark.parametrize('gate, note', [
    ([], None), ([('motorcycle', LEFT)], None), ([('person', LEFT)], None),
    (cars([0, 0, 95, 200]), '1 vehicle was too far away to check'),
])
def test_without_a_checkable_car_the_whole_photo_is_checked(api, gate, note):
    api.gate.world = gate
    api.gate.result = {'detections': [], 'vehicle_scene': True}
    body = check(api, draw([(CYAN, [390, 220, 440, 240])]))
    assert api.gate.whole == 1 and api.gate.looks == [] and 'vehicles' not in body
    assert body.get('note') == note
    assert (body['verdict'], body['reason']) == ('needs_review', 'belt_not_visible')
    assert body['license_plate']['number'] == 'CYN-222'
    assert [r['id'] for r in rows(api)] == [body['violation_id']]


def test_only_the_twenty_largest_cars_are_checked(api):
    boxes = [[10 + 100 * i, 0, 106 + 100 * i, 96] for i in range(21)]
    boxes.append([0, 200, 300, 400])  # the biggest one is last
    api.gate.world = cars(*boxes)
    body = check(api, np.full((420, 2200, 3), 90, np.uint8))
    assert len(body['vehicles']) == 20 == len(api.gate.looks)
    assert boxes[-1] in [v['box'] for v in body['vehicles']]
    assert body['note'] == '22 vehicles were found; only the 20 largest were checked'


def test_save_false_reads_no_plate_and_saves_nothing(api):
    import main

    api.gate.world = cars(LEFT, RIGHT)
    answer = main._check_belts(TWO_CARS, save=False)
    assert (answer['verdict'], answer['reason']) == ('needs_review', 'no_seatbelt')
    assert [v['verdict'] for v in answer['vehicles']] == ['belt_found', 'needs_review']
    assert api.plates.calls == 0 and rows(api) == []
    assert list(api.output_dir.iterdir()) == []


def test_video_looks_at_the_car_inside_the_crop_with_its_rivals(api, tmp_path):
    items = [car([(RED, [80, 130, 110, 160])], speed=3, box=LEFT),
             car([(GREEN, [380, 130, 410, 160])], speed=3, box=RIGHT)]
    job = run(api, road(tmp_path, api, items), 'seat_belt')
    assert sorted(v['reason'] or v['verdict'] for v in job['vehicles']) == [
        'belt_found', 'no_seatbelt']
    for box, others in api.gate.looks:
        assert (box[2] - box[0], box[3] - box[1]) == (200, 160)
        assert box[:2] == [20, 16]  # 10% border
        [other] = others
        assert abs(other[0] - box[0]) == 300


# ---------- a motorcycle's plate never goes to a car ----------

def test_a_plate_on_a_motorcycle_is_not_the_cars(api):
    api.gate.world = [('car', LEFT), ('motorcycle', [150, 180, 230, 270])]
    body = check(api, draw([(MAGENTA, [170, 220, 210, 240])]))
    assert 'license_plate' not in body['vehicles'][0]
    assert [r['plate_number'] for r in rows(api)] == [None]


def test_video_a_plate_on_a_motorcycle_is_not_the_cars(api, tmp_path):
    bike = (('motorcycle', [150, 180, 230, 270]), [], [], range(30), 0)
    items = [car([(MAGENTA, [170, 220, 210, 240])], speed=0, box=LEFT), bike]
    job = run(api, road(tmp_path, api, items), 'seat_belt')
    assert [v['plate'] for v in job['vehicles']] == [None]


def test_video_keeps_no_full_picture_of_a_vehicle(api, tmp_path):
    import main

    run(api, road(tmp_path, api, [car([], speed=3, box=LEFT)]), 'seat_belt')
    assert [v['_case'] for v in main.app.state.videos.job.vehicles] == [None]


# ---------- a stored plate was read in the evidence picture ----------

DRIVER, NUMBER = [400, 60, 430, 90], [400, 110, 450, 130]


def test_video_plate_of_a_look_with_another_verdict_is_not_stored(api, tmp_path):
    # one track, two cars: a driver without a belt, then one with a belt and a plate
    items = [car([(RED, DRIVER)], when=range(26), speed=0),
             car([(GREEN, DRIVER), (MAGENTA, NUMBER)], when=range(26, 30), speed=0)]
    [v] = run(api, road(tmp_path, api, items), 'seat_belt')['vehicles']
    [row] = rows(api)
    assert (v['reason'], v['plate'], v['plate_valid']) == ('no_seatbelt', 'MAG-111', False)
    assert (row['plate_number'], row['violation_type']) == (None, 'no_seatbelt')
    picture = cv2.imread(str(api.output_dir / row['image_path']))
    assert squares(picture, RED) and not squares(picture, MAGENTA)
    assert row['video_time'] == v['time'] < 2.6


def test_video_the_look_with_the_plate_becomes_the_evidence(api, tmp_path, monkeypatch):
    real = api.gate.check_car

    def check_car(image, box, others=()):
        verdict, reason, found = real(image, box, others)
        if squares(image, MAGENTA):  # the weaker of the two looks
            found = [{**d, 'confidence': 0.8} for d in found]
        return verdict, reason, found
    monkeypatch.setattr(api.gate, 'check_car', check_car)
    items = [car([(RED, DRIVER)], when=range(26), speed=0),
             car([(RED, DRIVER), (MAGENTA, NUMBER)], when=range(26, 30), speed=0)]
    [v] = run(api, road(tmp_path, api, items), 'seat_belt')['vehicles']
    [row] = rows(api)
    assert (v['plate'], v['plate_valid']) == ('MAG-111', True)
    assert row['plate_number'] == 'MAG-111'
    assert squares(cv2.imread(str(api.output_dir / row['image_path'])), MAGENTA)
    assert row['video_time'] == v['time'] >= 2.6


# ---------- a smaller car in front of a larger vehicle ----------

def test_video_a_car_in_front_of_a_truck_keeps_its_plate(api, tmp_path):
    truck, front = [40, 40, 440, 300], [320, 210, 460, 330]  # 64% of the car inside
    plate = [(MAGENTA, [370, 304, 420, 324])]  # on the car, below the truck
    items = [(('truck', truck), [], [], range(30), 0),
             car(plate, speed=0, box=front)]
    job = run(api, road(tmp_path, api, items), 'seat_belt')
    assert sorted(v['plate'] or '' for v in job['vehicles']) == ['', 'MAG-111']
    assert sorted(r['plate_number'] or '' for r in rows(api)) == ['', 'MAG-111']
    # the car was the truck's rival: a belt or plate on both can be the car's
    assert any(others for box, others in api.gate.looks)


# ---------- a second car is never swallowed by the one in front ----------

PAIRS = {  # name: (front, rear); the front one is listed first, so it wins a tie
    'close behind': ([200, 105, 440, 305], [200, 40, 440, 240]),  # IoU 0.51
    'van before a bus': ([120, 130, 440, 350], [40, 30, 520, 350]),
}
UNBELTED = {'close behind': [280, 50, 310, 80], 'van before a bus': [80, 50, 110, 80]}
BELTED = {'close behind': [280, 260, 310, 290],
          'van before a bus': [200, 250, 230, 280]}


def _pair(name):
    front, rear = PAIRS[name]
    return front, rear, [(RED, UNBELTED[name]), (GREEN, BELTED[name])]


@pytest.mark.parametrize('name', PAIRS)
def test_photo_both_of_two_overlapping_vehicles_are_judged(api, name):
    front, rear, marks = _pair(name)
    api.gate.world = [('car', front), ('bus', rear)]
    body = check(api, draw(marks))
    assert sorted(v['box'] for v in body['vehicles']) == sorted([front, rear])
    assert (body['verdict'], body['reason']) == ('needs_review', 'no_seatbelt')
    assert [r['violation_type'] for r in rows(api)] == ['no_seatbelt']


@pytest.mark.parametrize('name', PAIRS)
def test_video_both_of_two_overlapping_vehicles_are_judged(api, tmp_path, name):
    front, rear, marks = _pair(name)
    items = [car(marks, speed=0, box=front), (('bus', rear), [], [], range(30), 0)]
    job = run(api, road(tmp_path, api, items), 'seat_belt')
    assert len(job['vehicles']) == 2
    assert 'no_seatbelt' in [v['reason'] for v in job['vehicles']]
    assert 'no_seatbelt' in [r['violation_type'] for r in rows(api)]

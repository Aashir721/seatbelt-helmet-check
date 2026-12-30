"""Seat belt detector rules, vehicle detection and image decoding. Fake models only."""

import os
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from src.detector import NO_BELT_STATUS, SeatBeltDetector


class _Tensor(list):
    def tolist(self):
        return list(self)


class _Box:
    def __init__(self, cls, conf=0.9):
        self.cls = [cls]
        self.conf = [conf]
        self.xyxy = [_Tensor([1, 2, 30, 40])]


def _result(boxes):
    return [SimpleNamespace(boxes=boxes)]


def _fake_yolo(names, model_boxes, gate_classes=(2,)):
    class FakeYOLO:
        def __init__(self, path):
            self.is_gate = 'gate' in path
            self.names = names

        def __call__(self, image, verbose=False, **kwargs):
            if self.is_gate:  # gate_classes are seen in any image that is not all black
                return _result([_Box(c) for c in gate_classes] if image.any() else [])
            return _result([_Box(c) for c in model_boxes])
    return FakeYOLO


def _detector(monkeypatch, names, model_boxes, gate_classes=(2,)):
    monkeypatch.setitem(sys.modules, 'ultralytics',
                        SimpleNamespace(YOLO=_fake_yolo(names, model_boxes, gate_classes)))
    return SeatBeltDetector('model.pt', gate_model_path='gate.pt')


LIGHT = np.full((20, 20, 3), 200, np.uint8)
DARK = np.zeros((20, 20, 3), np.uint8)


def test_single_class_model_missing_belt_needs_review_in_vehicle_scene(monkeypatch):
    det = _detector(monkeypatch, {0: 'seat_belt'}, [])
    result = det.detect(LIGHT)
    assert result == {'detections': [], 'vehicle_scene': True}  # no invented 1.0 box
    assert det.assess(result) == ('needs_review', 'belt_not_visible')


def test_single_class_model_empty_scene_is_not_violation(monkeypatch):
    det = _detector(monkeypatch, {0: 'seatbelt'}, [])
    result = det.detect(DARK)
    assert result == {'detections': [], 'vehicle_scene': False}


def test_single_class_model_with_belt_is_compliant(monkeypatch):
    det = _detector(monkeypatch, {0: 'seatbelt'}, [0])
    result = det.detect(LIGHT)
    assert [d['seatbelt_status'] for d in result['detections']] == ['seatbelt']


def test_two_class_model_uses_the_class_name(monkeypatch):
    det = _detector(monkeypatch, {0: 'seatbelt', 1: 'no_seatbelt'}, [1])
    result = det.detect(DARK)
    assert result['vehicle_scene'] is False
    assert [d['seatbelt_status'] for d in result['detections']] == ['no_seatbelt']
    assert det.get_violators(result['detections']) == result['detections']
    assert result['detections'][0]['person_box'] == [1, 2, 30, 40]


def test_two_class_model_adds_no_synthetic_violation(monkeypatch):
    det = _detector(monkeypatch, {0: 'seatbelt', 1: 'no_seatbelt'}, [])
    assert det.detect(LIGHT) == {'detections': [], 'vehicle_scene': True}


def test_low_confidence_is_not_a_violation(monkeypatch):
    det = _detector(monkeypatch, {0: 'seatbelt', 1: 'no_seatbelt'}, [1])
    detections = det.detect(LIGHT)['detections']
    detections[0]['confidence'] = 0.5
    assert det.get_violators(detections) == []


def test_detector_keeps_no_per_call_state(monkeypatch):
    det = _detector(monkeypatch, {0: 'seatbelt'}, [])
    assert not hasattr(det, 'last_vehicle_scene')


def test_parallel_calls_each_keep_their_own_result(monkeypatch):
    det = _detector(monkeypatch, {0: 'seatbelt'}, [])
    barrier = threading.Barrier(8)

    def run(i):
        barrier.wait()
        image = LIGHT if i % 2 == 0 else DARK
        return i, det.detect(image)

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(run, range(8)))
    for i, result in results:
        assert result['vehicle_scene'] is (i % 2 == 0)
        assert det.assess(result)[0] == ('needs_review' if i % 2 == 0 else 'no_vehicle')


def _found(status, conf):
    return {'seatbelt_status': status, 'confidence': conf}


@pytest.mark.parametrize('detections, vehicle, expected', [
    ([_found('no_seatbelt', 0.51)], False, ('needs_review', 'no_seatbelt')),
    ([_found('no_seatbelt', 0.5)], True, ('needs_review', 'low_confidence')),
    ([_found('no_seatbelt', 0.3)], False, ('needs_review', 'low_confidence')),
    ([_found('seatbelt', 0.51)], True, ('belt_found', None)),
    ([_found('seatbelt', 0.5)], True, ('needs_review', 'low_confidence')),
    ([_found('seatbelt', 0.3)], False, ('needs_review', 'low_confidence')),
    ([], True, ('needs_review', 'belt_not_visible')),
    ([], False, ('no_vehicle', None)),
    # first match wins
    ([_found('seatbelt', 0.9), _found('no_seatbelt', 0.9)], True,
     ('needs_review', 'no_seatbelt')),
    ([_found('seatbelt', 0.9), _found('no_seatbelt', 0.4)], True,
     ('needs_review', 'low_confidence')),
    ([_found('no_seatbelt', 0.4), _found('no_seatbelt', 0.8)], True,
     ('needs_review', 'no_seatbelt')),
])
def test_assess_rules(monkeypatch, detections, vehicle, expected):
    det = _detector(monkeypatch, {0: 'seatbelt'}, [])
    assert det.assess({'detections': detections, 'vehicle_scene': vehicle}) == expected


@pytest.mark.parametrize('name, status', [
    ('seat_belt', 'seatbelt'), ('seatbelt', 'seatbelt'),
    ('no_seatbelt', 'no_seatbelt'), ('no-seatbelt', 'no_seatbelt'),
    ('without_seatbelt', 'no_seatbelt'), ('unbelted', 'no_seatbelt'),
    ('unfastened', 'no_seatbelt'), ('Seatbelt_Unfastened', 'no_seatbelt'),
    ('missing_seatbelt', 'no_seatbelt'), ('noseatbelt', 'no_seatbelt'),
    ('NoSeatBelt', 'no_seatbelt'), ('No Seat Belt', 'no_seatbelt'),
    ('no_belt', 'no_seatbelt'), ('seatbelt_missing', 'no_seatbelt'),
    ('belt_normal', 'seatbelt'), ('seatbelt_notice', 'seatbelt'),
    ('nominal_seatbelt', 'seatbelt'), ('piano_belt', 'seatbelt'),
    ('notwearingseatbelt', 'no_seatbelt'), ('seatbeltnotworn', 'no_seatbelt'),
    ('seatbelt_not_worn', 'no_seatbelt'), ('seatbelt-off', 'no_seatbelt'),
    ('NotWearingSeatBelt', 'no_seatbelt'), ('beltoff', 'no_seatbelt'),
    ('seatbelt_office', 'seatbelt'),
])
def test_belt_class_names(monkeypatch, name, status):
    det = _detector(monkeypatch, {0: name}, [0])
    assert [d['seatbelt_status'] for d in det.detect(LIGHT)['detections']] == [status]


def test_classes_without_belt_in_the_name_are_skipped(monkeypatch):
    det = _detector(monkeypatch, {0: 'phone', 1: 'seat_belt'}, [0, 1])
    assert [d['class_name'] for d in det.detect(LIGHT)['detections']] == ['seat_belt']


def test_find_vehicles_returns_vehicles_but_not_people(monkeypatch):
    det = _detector(monkeypatch, {0: 'seat_belt'}, [], (0, 2, 3, 5, 7, 16))
    found = det.find_vehicles(LIGHT)
    assert [v['class_name'] for v in found] == ['car', 'motorcycle', 'bus', 'truck']
    assert [v['class_name'] for v in det.find_vehicles(LIGHT, people=True)] == [
        'person', 'car', 'motorcycle', 'bus', 'truck']
    assert found[0] == {'box': [1, 2, 30, 40], 'class_name': 'car', 'confidence': 0.9}


# COCO: 0 person, 2 car, 3 motorcycle, 5 bus, 7 truck
@pytest.mark.parametrize('gate_classes, vehicle', [
    ((3,), False), ((0, 3), False), ((0, 0, 3, 3), False),
    ((0,), True), ((2,), True), ((5,), True), ((7,), True),
    ((0, 2, 3), True), ((3, 7), True), ((), False),
])
def test_scene_gate(monkeypatch, gate_classes, vehicle):
    det = _detector(monkeypatch, {0: 'seat_belt'}, [], gate_classes)
    result = det.detect(LIGHT)
    assert result['vehicle_scene'] is vehicle
    assert det.assess(result)[0] == ('needs_review' if vehicle else 'no_vehicle')


@pytest.mark.parametrize('module', ['ultralytics', 'easyocr', 'torch'])
def test_importing_src_does_not_load_heavy_modules(tmp_path, module):
    root = Path(__file__).resolve().parent.parent
    code = ("import sys; import src.detector, src.plate_recognizer, src.utils, "
            f"src.violation_tracker; print('{module}' in sys.modules)")
    out = subprocess.run([sys.executable, '-c', code], cwd=tmp_path, check=True,
                         capture_output=True, text=True,
                         env={**os.environ, 'PYTHONPATH': str(root),
                              'PYTHONDONTWRITEBYTECODE': '1'})
    assert out.stdout.strip() == 'False'


def test_decode_image_survives_a_patched_pil_open(monkeypatch):
    """ultralytics replaces PIL.Image.open with a version that can raise
    ModuleNotFoundError (pi-heif); decode_image must not depend on it."""
    import PIL.Image

    from src.utils import decode_image

    def patched_open(*args, **kwargs):
        raise ModuleNotFoundError("No module named 'pi_heif'")
    monkeypatch.setattr(PIL.Image, 'open', patched_open)
    with pytest.raises(ValueError, match='Unable to decode image'):
        decode_image(b'not an image')


@pytest.mark.parametrize('gate_classes, verdict', [
    ((3,), 'no_vehicle'), ((0, 3), 'no_vehicle'),
    ((2, 3), 'belt_found'), ((3, 7), 'belt_found'),
    ((), 'belt_found'), ((0,), 'belt_found'),  # no motorcycle: the rule table stays
])
def test_a_motorcycle_scene_without_a_car_has_no_belt_verdict(monkeypatch,
                                                              gate_classes, verdict):
    det = _detector(monkeypatch, {0: 'seat_belt'}, [0], gate_classes)
    assert det.assess(det.detect(LIGHT))[0] == verdict


def _placed(monkeypatch, gate, model, gate_path='gate.pt'):
    """A detector whose gate and belt model see the given (class, box) pairs.
    Returns it and the list of gate runs."""
    runs = []

    def box(cls, xyxy):
        made = _Box(cls)
        made.xyxy = [_Tensor(xyxy)]
        return made

    class FakeYOLO:
        def __init__(self, path):
            self.is_gate = 'gate' in path
            self.names = {0: 'seatbelt', 1: 'no_seatbelt'}

        def __call__(self, image, verbose=False, **kwargs):
            if self.is_gate:
                runs.append(1)
            return _result([box(*b) for b in (gate if self.is_gate else model)])
    monkeypatch.setitem(sys.modules, 'ultralytics', SimpleNamespace(YOLO=FakeYOLO))
    return SeatBeltDetector('model.pt', gate_model_path=gate_path), runs


CAR, PERSON = (2, [100, 100, 300, 200]), (0, [400, 100, 500, 300])
IN_CAR, IN_PERSON = [140, 120, 180, 160], [420, 150, 480, 200]
ON_GRASS = [600, 100, 700, 200]


def _boxes(det):
    return [d['person_box'] for d in det.detect(LIGHT)['detections']]


@pytest.mark.parametrize('vehicle_class', [2, 5, 7])
@pytest.mark.parametrize('cls', [0, 1])
def test_a_box_outside_every_vehicle_is_dropped(monkeypatch, vehicle_class, cls):
    vehicle = (vehicle_class, CAR[1])
    det, runs = _placed(monkeypatch, [vehicle, PERSON],
                        [(cls, ON_GRASS), (cls, IN_CAR), (cls, IN_PERSON)])
    assert _boxes(det) == [IN_CAR]  # with a vehicle, a person box does not count
    assert len(runs) == 2  # a photo: one run at each size


def test_only_stray_boxes_leave_the_belt_not_visible(monkeypatch):
    det, _ = _placed(monkeypatch, [CAR], [(0, ON_GRASS), (1, ON_GRASS)])
    result = det.detect(LIGHT)
    assert det.assess(result) == ('needs_review', 'belt_not_visible')


@pytest.mark.parametrize('centre, kept', [
    ((91, 150), True), ((309, 150), True), ((200, 96), True), ((200, 204), True),
    ((89, 150), False), ((311, 150), False), ((200, 94), False), ((200, 206), False),
])
def test_the_margin_is_five_percent_of_the_owner_box(monkeypatch, centre, kept):
    x, y = centre
    det, _ = _placed(monkeypatch, [CAR], [(0, [x - 20, y - 20, x + 20, y + 20])])
    assert len(_boxes(det)) == kept


def test_without_a_vehicle_the_box_must_be_on_a_person(monkeypatch):
    det, _ = _placed(monkeypatch, [PERSON, (3, [600, 100, 700, 200])],
                     [(0, ON_GRASS), (0, IN_PERSON)])
    assert _boxes(det) == [IN_PERSON]


@pytest.mark.parametrize('gate', [[], [(3, CAR[1])], [(16, CAR[1])]])
def test_without_vehicle_or_person_every_box_is_kept(monkeypatch, gate):
    det, _ = _placed(monkeypatch, gate, [(0, ON_GRASS)])
    assert _boxes(det) == [ON_GRASS]


def test_without_a_gate_model_every_box_is_kept(monkeypatch):
    det, runs = _placed(monkeypatch, [CAR], [(0, ON_GRASS)], gate_path=None)
    assert _boxes(det) == [ON_GRASS]
    assert runs == []


def test_a_no_belt_box_is_not_a_violation_by_itself():
    assert NO_BELT_STATUS == 'needs_review'


# ---------- one car at a time ----------

def _car_detector(monkeypatch, names, looks):
    """looks: (class, box in the picture it is shown[, confidence]) triples for
    each look; the last one is repeated. Returns the detector and, for each look,
    (picture shape, inference size, lowest confidence asked for)."""
    seen = []

    def box(cls, xyxy, conf=0.9):
        made = _Box(cls, conf)
        made.xyxy = [_Tensor(xyxy)]
        return made

    class FakeYOLO:
        def __init__(self, path):
            self.names = names
            self.is_gate = 'gate' in path

        def __call__(self, image, verbose=False, **kwargs):
            assert not self.is_gate, 'no gate run on a cut-out car'
            found = looks[min(len(seen), len(looks) - 1)]
            seen.append((image.shape[:2], kwargs.get('imgsz'), kwargs.get('conf')))
            return _result([box(*b) for b in found])
    monkeypatch.setitem(sys.modules, 'ultralytics', SimpleNamespace(YOLO=FakeYOLO))
    return SeatBeltDetector('model.pt', gate_model_path='gate.pt'), seen


ROAD = np.full((600, 1000, 3), 90, np.uint8)
WIDE_CAR = [200, 200, 600, 400]  # with 10% border: [160, 180, 640, 420]
TWO_CLASSES = {0: 'seatbelt', 1: 'no_seatbelt'}
SEEN = [128, 91, 192, 182]  # on the car in each of the three views


def test_a_two_class_model_looks_three_times_in_the_trained_shape(monkeypatch):
    # longer side of the car once narrowed: 400 * 9/16 = 225 -> 224, 256, 288
    det, seen = _car_detector(monkeypatch, TWO_CLASSES, [[(1, SEEN)]])
    verdict, reason, [found] = det.check_car(ROAD, WIDE_CAR)
    assert seen == [((239, 269), 288, 0.05), ((273, 307), 320, 0.05),
                    ((307, 346), 352, 0.05)]
    assert (verdict, reason) == ('needs_review', 'no_seatbelt')
    assert found['seatbelt_status'] == 'no_seatbelt'
    assert found['confidence'] == pytest.approx(0.9)


def _look(no, yes):
    return ([(1, SEEN, no)] if no else []) + ([(0, SEEN, yes)] if yes else [])


@pytest.mark.parametrize('looks, verdict, reason, status', [
    # (best no-belt, best belt) of each look, averaged; more than 0.1 apart decides
    ([(0.4, 0), (0.3, 0), (0, 0)], 'needs_review', 'no_seatbelt', 'no_seatbelt'),
    ([(0, 0.4), (0, 0.3), (0, 0)], 'belt_found', None, 'seatbelt'),
    ([(0.9, 0.5), (0, 0.5), (0, 0.5)], 'belt_found', None, 'seatbelt'),
    ([(0.5, 0.45)] * 3, 'needs_review', 'low_confidence', 'no_seatbelt'),
    ([(0.3, 0.35)] * 3, 'needs_review', 'low_confidence', 'seatbelt'),
    ([(0.2, 0), (0, 0), (0, 0)], 'needs_review', 'low_confidence', 'no_seatbelt'),
    ([(0, 0)] * 3, 'needs_review', 'belt_not_visible', None),
])
def test_the_three_looks_are_averaged(monkeypatch, looks, verdict, reason, status):
    det, _ = _car_detector(monkeypatch, TWO_CLASSES, [_look(*pair) for pair in looks])
    got_verdict, got_reason, found = det.check_car(ROAD, WIDE_CAR)
    assert (got_verdict, got_reason) == (verdict, reason)
    assert [d['seatbelt_status'] for d in found] == ([status] if status else [])


def test_the_marked_box_is_the_strongest_of_the_deciding_class(monkeypatch):
    det, _ = _car_detector(monkeypatch, TWO_CLASSES, [
        [(1, SEEN, 0.4)], [(1, [140, 100, 200, 190], 0.8), (0, SEEN, 0.2)],
        [(1, SEEN, 0.5)]])
    *_, [found] = det.check_car(ROAD, WIDE_CAR)
    assert found['person_box'] == pytest.approx([378, 267, 472, 347], abs=2)
    assert found['confidence'] == pytest.approx((0.4 + 0.8 + 0.5) / 3)


def test_a_one_class_model_sees_the_plain_crop_once(monkeypatch):
    det, seen = _car_detector(monkeypatch, {0: 'seat_belt'},
                              [[(0, [100, 50, 200, 150])]])
    verdict, reason, [found] = det.check_car(ROAD, [100, 100, 300, 200])
    assert seen == [((240, 480), None, None)]  # crop 240 x 120, shown 2x
    assert (verdict, reason) == ('belt_found', None)
    assert found['person_box'] == [130, 115, 180, 165]


@pytest.mark.parametrize('others, kept', [
    ((), True),
    ([[700, 100, 900, 300]], True),   # elsewhere
    ([[350, 250, 470, 350]], False),  # also on a smaller car: that one's
    ([[0, 0, 1000, 600]], True),      # also on a larger one: still this one's
])
def test_a_belt_on_two_cars_belongs_to_the_smaller(monkeypatch, others, kept):
    # in the plain crop, which starts at (160, 180): picture box [360, 260, 460, 340]
    det, _ = _car_detector(monkeypatch, {0: 'seat_belt'},
                           [[(0, [200, 80, 300, 160])]])
    assert len(det.check_car(ROAD, WIDE_CAR, others)[2]) == kept


def test_a_box_off_the_car_is_dropped(monkeypatch):
    det, _ = _car_detector(monkeypatch, {0: 'seat_belt'}, [[(0, [0, 0, 20, 20])]])
    assert det.check_car(ROAD, WIDE_CAR) == ('needs_review', 'belt_not_visible', [])


def test_the_gate_model_looks_at_a_large_size(monkeypatch):
    sizes = []

    class FakeYOLO:
        def __init__(self, path):
            self.is_gate = 'gate' in path
            self.names = {0: 'seatbelt'}

        def __call__(self, image, verbose=False, **kwargs):
            if self.is_gate:
                sizes.append(kwargs.get('imgsz'))
            return _result([])
    monkeypatch.setitem(sys.modules, 'ultralytics', SimpleNamespace(YOLO=FakeYOLO))
    det = SeatBeltDetector('model.pt', gate_model_path='gate.pt')
    det.find_vehicles(LIGHT, people=True)  # a video frame
    assert sizes == [960]
    det.find_in_photo(LIGHT, people=True)
    det.detect(LIGHT)  # a photo too
    assert sizes == [960, 960, 640, 960, 640]


def test_detect_can_use_vehicles_already_found(monkeypatch):
    det, runs = _placed(monkeypatch, [CAR], [(0, ON_GRASS), (0, IN_CAR)])
    found = det.find_vehicles(LIGHT, people=True)
    result = det.detect(LIGHT, found=found)
    assert [d['person_box'] for d in result['detections']] == [IN_CAR]
    assert len(runs) == 1


# A photo is looked at in two sizes. COCO: 0 person, 2 car, 3 motorcycle, 7 truck
def _sized(monkeypatch, large, small):
    """A gate model that sees `large` at 960 and `small` at 640: (class, box)."""
    def box(cls, xyxy):
        made = _Box(cls)
        made.xyxy = [_Tensor(xyxy)]
        return made

    class FakeYOLO:
        def __init__(self, path):
            self.names = {0: 'seatbelt'}

        def __call__(self, image, verbose=False, imgsz=None, **kwargs):
            return _result([box(*b) for b in (large if imgsz == 960 else small)])
    monkeypatch.setitem(sys.modules, 'ultralytics', SimpleNamespace(YOLO=FakeYOLO))
    return SeatBeltDetector('model.pt', gate_model_path='gate.pt')


@pytest.mark.parametrize('small, added', [
    ((2, [400, 0, 500, 100]), True),   # only the small size sees it
    ((2, [10, 10, 90, 90]), False),    # inside the large size's car: the same
    ((7, [20, 0, 120, 100]), False),   # a truck is the same group as a car
    ((2, [15, 0, 115, 100]), False),   # nearly all of it shared: the same
    ((2, [25, 0, 125, 100]), True),    # three quarters shared: the car beside it
    ((3, [10, 10, 90, 90]), True),     # a motorcycle is not the car
    ((0, [10, 10, 90, 90]), True),     # nor is a person
    ((2, [10, 10, 60, 60]), True),     # inside but much smaller: another car
])
def test_a_photo_adds_what_only_the_usual_size_sees(monkeypatch, small, added):
    car = (2, [0, 0, 100, 100])
    det = _sized(monkeypatch, [car], [small])
    found = det.find_in_photo(LIGHT, people=True)
    assert [f['box'] for f in found] == [car[1]] + ([small[1]] if added else [])
    assert [f['box'] for f in det.find_vehicles(LIGHT, people=True)] == [car[1]]


def test_without_a_gate_model_a_photo_has_no_vehicles(monkeypatch):
    det, _ = _placed(monkeypatch, [CAR], [], gate_path=None)
    assert det.find_in_photo(LIGHT) == []


@pytest.mark.parametrize('other, car, motorcycle', [
    ([0, 0, 100, 100], True, True),
    ([10, 0, 110, 100], True, True),     # intersection over union 0.82
    ([0, 0, 100, 72], True, True),       # 0.72
    ([0, 0, 100, 69], False, True),      # 0.69: two cars; a motorcycle's shadow
    ([0, 0, 100, 30], False, True),      # inside and at least 0.3 as large
    ([0, 0, 100, 29], False, False),     # much smaller: a motorcycle beside a rickshaw
    ([0, 16, 100, 84], False, True),
    ([0, 38, 100, 138], False, False),   # close behind each other
    ([200, 0, 300, 100], False, False),
])
def test_one_vehicle_boxed_twice(other, car, motorcycle):
    from src.detector import same_vehicle

    box = [0, 0, 100, 100]
    assert same_vehicle(box, other) is same_vehicle(other, box) is car
    assert same_vehicle(box, other, motorcycle=True) is motorcycle


FRONT, REAR = [300, 295, 620, 595], [300, 200, 620, 500]  # IoU 0.52
BUS, VAN = [200, 100, 800, 700], [300, 300, 720, 700]


@pytest.mark.parametrize('cls, boxes, count', [
    ('car', [FRONT, REAR], 2), ('car', [VAN, BUS], 2),
    ('car', [FRONT, [300, 300, 620, 600]], 1),  # as car and truck
    ('motorcycle', [[0, 0, 100, 100], [0, 0, 100, 40]], 1),  # and its shadow
    ('motorcycle', [[0, 0, 100, 100]], 1),
    ('motorcycle', [[0, 0, 200, 200], [20, 20, 100, 100]], 2),  # beside a rickshaw
    ('person', [[0, 0, 100, 100], [0, 0, 100, 40]], 2),
])
def test_one_box_for_each_vehicle(cls, boxes, count):
    from src.video import vehicle_boxes

    found = [{'box': box, 'class_name': cls, 'confidence': 0.9 - i / 10}
             for i, box in enumerate(boxes)]
    assert vehicle_boxes(found, 1000, 1000, (cls,)) == boxes[:count]


@pytest.mark.parametrize('large, small, boxes', [
    # only the 640 look sees the car behind: the front one explains one box only
    ([(2, FRONT)], [(2, REAR), (2, FRONT)], [FRONT, REAR]),
    ([(2, FRONT)], [(2, FRONT), (2, [300, 300, 620, 600])], [FRONT]),  # a double
    ([(2, FRONT), (7, [300, 300, 620, 600])], [(2, FRONT)], [FRONT]),
    ([(2, REAR)], [(2, FRONT)], [REAR, FRONT]),  # each look sees another car
    ([(2, BUS)], [(2, [300, 400, 620, 700])], [BUS, [300, 400, 620, 700]]),
    # one car of a real photo: the 640 box is twice as large
    ([(2, [89, 272, 323, 425])], [(2, [37, 234, 323, 486])], [[89, 272, 323, 425]]),
    ([(3, [0, 0, 100, 100])], [(3, [0, 0, 100, 35])], [[0, 0, 100, 100]]),
    ([(2, [0, 0, 100, 100])], [(2, [0, 0, 100, 35])],
     [[0, 0, 100, 100], [0, 0, 100, 35]]),
])
def test_each_box_of_one_look_explains_one_box_of_the_other(monkeypatch, large, small,
                                                            boxes):
    det = _sized(monkeypatch, large, small)
    assert [f['box'] for f in det.find_in_photo(LIGHT, people=True)] == boxes


def test_a_box_of_half_a_person_is_not_a_second_person(monkeypatch):
    det = _sized(monkeypatch, [(0, [0, 0, 100, 200])], [(0, [0, 0, 100, 70])])
    assert [f['box'] for f in det.find_in_photo(LIGHT, people=True)] == [[0, 0, 100, 200]]

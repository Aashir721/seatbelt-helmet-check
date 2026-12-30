"""Seat belt check of one vehicle or photo, and the vehicle and person detector."""

import re

from src.helmet import Scene, _area, _expand, overlap_share
from src.plate_recognizer import LicensePlateRecognizer
from src.utils import enlarge, scaled_view

# One word of a class name that means "no belt": no, nobelt, noseatbelt, unbelted...
_NO_BELT_WORD = re.compile(
    r'(no|not|non|without|missing)((seat)?belt(ed)?)?|un(seat)?(belt|fasten|buckl)\w*'
    r'|off|notwearing\w*|(seat)?belt(notworn|off)')

# A "no belt" box is only "needs review" until it has been measured on real photos:
# its test precision is 0.74, and 0.56 on the road camera (with only 28 boxes).
# Change to 'violation' to let the app declare it by itself.
NO_BELT_STATUS = 'needs_review'
# A belt box counts for a vehicle (or person) if its centre is in that box, widened
# on every side by this share of the box's width or height
OWNER_MARGIN = 0.05
# How one car is shown to a model with a "no belt" class. Such a model was trained
# on whole 16:9 road photos squeezed to a square, where a driver is only about
# 25-50 px, so large drivers mean nothing to it: with the cut-out car enlarged it
# found 0 of 60 marked drivers on validation photos of a road camera. The car is
# therefore shown as small and as narrow as in training: width x 9/16, and the
# longer side of the car itself one of CAR_VIEW_SIDES px.
# One look is unsteady (a few pixels change its answer), so three are averaged:
# on those 60 drivers, with the car boxes shifted at random, 38.8 right and 17.0
# wrong instead of 35.2 and 18.4 for one look.
CAR_VIEW_SIDES = (224, 256, 288)
CAR_VIEW_SQUEEZE = 9 / 16
CAR_LOWEST = 0.05  # weaker boxes than usual still count in the average
CAR_DECIDES = 0.1  # the belt and "no belt" averages must differ by more than this
CAR_MARGIN = 0.1  # border kept around a cut-out car, as a share of its size
# The vehicle and person model looks at pictures this large (longer side): on a
# road video it found 19% more people and 8% more motorcycles than at its usual
# 640, for 123 instead of 65 ms a picture. It finds about 6% fewer car boxes (690
# instead of 738 in 313 frames), but no car was lost when a road video was followed.
GATE_SIZE = 960
# A photo is looked at in the usual size too: at 960 alone the model missed a large
# car close to the camera and two motorcycles of a small photo. Videos are not.
PHOTO_SIZE = 640
# Two boxes of one look are one vehicle boxed twice (as car and truck) only if their
# intersection over union is above this. On 313 frames of a real road, boxes of one
# car overlapped by 0.8 or more and boxes of different cars by 0.3 or less.
SAME_IOU = 0.7
# A motorcycle is also boxed with and without its shadow, one box inside the other.
# All 30 such boxes that lay 85% inside another one were the same motorcycle, the
# smaller at least 0.36 of the larger; a motorcycle beside a rickshaw that was
# boxed as a motorcycle was 0.16.
SHADOW_INSIDE = 0.85
SHADOW_SIZE = 0.3
# A photo's two sizes box one vehicle less alike. They are paired one to one if this
# much of the smaller box is shared and it is this large compared with the other.
# In 327 different photos and road frames the boxes of one car, bus or truck shared 0.84 or
# more (size 0.48 or more); boxes of two that are similar in size shared 0.72 or less.
# Every pair of motorcycle boxes within these limits was one motorcycle.
SEEN_SHARE = {'car': 0.8, 'motorcycle': 0.6, 'person': 0.6}
SEEN_SIZE = {'car': 0.45, 'motorcycle': 0.3}


def _inside(box, owner):
    """Is the centre of box in owner, widened by OWNER_MARGIN?"""
    x, y = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
    mx = (owner[2] - owner[0]) * OWNER_MARGIN
    my = (owner[3] - owner[1]) * OWNER_MARGIN
    return owner[0] - mx <= x <= owner[2] + mx and owner[1] - my <= y <= owner[3] + my


def car_scene(image, box, cars=(), bikes=()):
    """One car with CAR_MARGIN around it, as a helmet Scene: its picture (a copy,
    also where its plate is read), where that was cut, the car's box ("bike"), the
    other cars ("others": a belt can be theirs) and all other vehicles
    ("other_bikes": a plate can be theirs), relative to the picture."""
    height, width = image.shape[:2]
    x, y, x2, y2 = _expand(box, width, height, CAR_MARGIN, CAR_MARGIN, CAR_MARGIN)
    crop = image[y:y2, x:x2].copy()

    def inside(b):
        return [b[0] - x, b[1] - y, b[2] - x, b[3] - y]
    return Scene(crop, (x, y), [], crop, (0, 0), inside(box),
                 [inside(b) for b in cars], [inside(b) for b in (*cars, *bikes)])


def same_vehicle(a, b, motorcycle=False):
    """Are two boxes of one look one vehicle boxed twice? A wider rule would hide a
    second car that stands close behind, or a van in front of a bus."""
    if LicensePlateRecognizer._iou(a, b) > SAME_IOU:
        return True
    small, large = sorted((_area(a), _area(b)))
    return (motorcycle and overlap_share(a, b) >= SHADOW_INSIDE
            and small >= SHADOW_SIZE * large)


def _group(seen):
    return 'car' if seen['class_name'] in ('bus', 'truck') else seen['class_name']


def _vehicles_once(found):
    """One look without its double boxes; persons are left as they are."""
    kept = []
    for seen in sorted(found, key=lambda d: d['confidence'], reverse=True):
        group = _group(seen)
        if group == 'person' or not any(
                _group(other) == group
                and same_vehicle(seen['box'], other['box'], group == 'motorcycle')
                for other in kept):
            kept.append(seen)
    return kept


def _seen_in_both(a, b):
    """Can two vehicle boxes, one from each size of a photo, be one vehicle?"""
    small, large = sorted((_area(a['box']), _area(b['box'])))
    return (_group(a) == _group(b) != 'person'
            and overlap_share(a['box'], b['box']) >= SEEN_SHARE[_group(a)]
            and small >= SEEN_SIZE[_group(a)] * large)


class SeatBeltDetector:
    """Seat belt status detection using a pre-trained YOLOv8 model.

    Supports two model layouts:
    - Two-class models (e.g. Roboflow "seat-belt-detection"): classes
      'seatbelt' / 'no_seatbelt' -> status comes directly from the class.
    - Single-class models (e.g. HamzaBurney/driver-safety-monitor best3.pt):
      the model only localises the seatbelt itself, so it cannot see "no belt".
      A frame without a belt box is left for a person to review.

    Classes whose name has no "belt" are ignored. So are boxes that belong to
    nothing the gate model sees (see _gate_scene).
    """

    def __init__(self, model_path='models/seatbelt_yolov8.pt', conf_threshold=0.5,
                 gate_model_path=None):
        from ultralytics import YOLO

        self.model = YOLO(model_path)
        self.confidence_threshold = conf_threshold
        # Stage 1 gate (COCO pre-trained): only ask for a review when a car or a
        # person is actually present, not on empty or unrelated scenes.
        self.gate_model = YOLO(gate_model_path) if gate_model_path else None
        self._gate_classes = {0: 'person', 2: 'car', 3: 'motorcycle', 5: 'bus', 7: 'truck'}

    def _gate_boxes(self, image, size):
        """Yield (class name or None, box) for everything the gate model sees."""
        for r in self.gate_model(image, verbose=False, imgsz=size):
            boxes = r.boxes
            if boxes is None or len(boxes) == 0:
                continue
            for box in boxes:
                yield self._gate_classes.get(int(box.cls[0])), box

    def find_vehicles(self, image, people=False, size=GATE_SIZE):
        """Vehicles the gate model sees (motorcycles included), and with
        people=True also persons, from the same single run.

        Returns:
            list: [{'box': [x1, y1, x2, y2], 'class_name': str, 'confidence': float}]
        """
        if self.gate_model is None:
            return []
        wanted = ('car', 'motorcycle', 'bus', 'truck') + (('person',) if people else ())
        return [{'box': list(map(int, box.xyxy[0].tolist())), 'class_name': name,
                 'confidence': float(box.conf[0])}
                for name, box in self._gate_boxes(image, size)
                if name in wanted]

    def find_in_photo(self, image, people=False):
        """find_vehicles for a photo: what is seen at GATE_SIZE, and whatever only
        PHOTO_SIZE sees. Vehicles of the two sizes are paired one to one, best
        first; a person is known if any person of GATE_SIZE shares enough."""
        if self.gate_model is None:
            return []
        large = _vehicles_once(self.find_vehicles(image, people))
        small = _vehicles_once(self.find_vehicles(image, people, PHOTO_SIZE))
        pairs = sorted(((LicensePlateRecognizer._iou(a['box'], b['box']), i, j)
                        for i, a in enumerate(small) for j, b in enumerate(large)
                        if _seen_in_both(a, b)), reverse=True)
        paired, taken = set(), set()
        for _, i, j in pairs:
            if i not in paired and j not in taken:
                paired.add(i)
                taken.add(j)

        def known_person(seen):
            return seen['class_name'] == 'person' and any(
                other['class_name'] == 'person'
                and overlap_share(seen['box'], other['box']) >= SEEN_SHARE['person']
                for other in large)
        return large + [seen for i, seen in enumerate(small)
                        if i not in paired and not known_person(seen)]

    def _gate_scene(self, image, found=None):
        """(can involve a seat belt, is a motorcycle scene, owner boxes) from the
        COCO classes.

        A car, bus or truck counts. A person counts only when there is no
        motorcycle, so riders do not make a scene "vehicle"; with a motorcycle
        and no such vehicle there is no belt to judge.

        A belt box must be in one of the owner boxes: the vehicles, or without one
        the persons. None means nothing to compare with, so every box stays.

        found is what find_in_photo(image, people=True) gave, if it has run.
        """
        if self.gate_model is None:
            return True, False, None
        if found is None:
            found = self.find_in_photo(image, people=True)
        vehicles, persons, motorcycle = [], [], False
        for seen in found:
            name = seen['class_name']
            if name in ('car', 'bus', 'truck'):
                vehicles.append(seen['box'])
            elif name == 'person':
                persons.append(seen['box'])
            elif name == 'motorcycle':
                motorcycle = True
        if vehicles:
            return True, False, vehicles
        return bool(persons) and not motorcycle, motorcycle, persons or None

    def _status_for(self, name):
        # NoSeatBelt, no-seatbelt and no_seat_belt all split into words
        words = re.split('[^a-z]+', re.sub('([a-z])([A-Z])', r'\1 \2', str(name)).lower())
        if any(_NO_BELT_WORD.fullmatch(word) for word in words):
            return 'no_seatbelt'
        return 'seatbelt'

    def _belt_boxes(self, results):
        """Yield (class name, confidence, box) for every box of a belt class."""
        for r in results:
            for box in r.boxes if r.boxes is not None else []:
                cls = int(box.cls[0])
                name = self.model.names.get(cls, str(cls))
                if self._is_belt(name):
                    yield str(name), float(box.conf[0]), box.xyxy[0].tolist()

    @staticmethod
    def _is_belt(name):
        lower = str(name).lower()
        return 'belt' in lower or 'unfasten' in lower

    def _found(self, name, confidence, box):
        return {'person_box': box, 'seatbelt_status': self._status_for(name),
                'class_name': name, 'confidence': confidence}

    def _on_car(self, view, scene, box, others, **options):
        """Belt detections of the view of a car that are on this car, in image
        coordinates."""
        fx = view.shape[1] / scene.image.shape[1]
        fy = view.shape[0] / scene.image.shape[0]
        left, top = scene.origin
        found = []
        for name, confidence, (x1, y1, x2, y2) in self._belt_boxes(
                self.model(view, verbose=False, **options)):
            placed = [int(x1 / fx) + left, int(y1 / fy) + top,
                      int(x2 / fx) + left, int(y2 / fy) + top]
            on = [car for car in (box, *others) if _inside(placed, car)]
            if on and min(on, key=_area) == box:
                found.append(self._found(name, confidence, placed))
        return found

    def check_car(self, image, box, others=()):
        """(verdict, reason, detections in image coordinates) for the car in box.

        others are the boxes of the other cars: a belt box that lies on several
        cars belongs to the smallest of them. No gate run: the car is known.

        A model with a "no belt" class looks three times (see CAR_VIEW_SIDES).
        The one detection returned is the strongest box of the class that
        decides, with the average confidence of that class.
        """
        scene = car_scene(image, box)
        no_belt_class = any(self._status_for(name) == 'no_seatbelt'
                            for name in self.model.names.values() if self._is_belt(name))
        if not no_belt_class:  # a belt-only model: the plain crop, once
            found = self._on_car(enlarge(scene.image)[0], scene, box, others)
            return (*self.assess({'detections': found, 'vehicle_scene': True}), found)

        looks = []
        for side in CAR_VIEW_SIDES:
            scale = side / max(box[3] - box[1], (box[2] - box[0]) * CAR_VIEW_SQUEEZE)
            view, size = scaled_view(scene.image, scale, CAR_VIEW_SQUEEZE)
            looks.append(self._on_car(view, scene, box, others, imgsz=size,
                                      conf=CAR_LOWEST))
        best, average = {}, {}
        for status in ('no_seatbelt', 'seatbelt'):
            strongest = [max((d for d in look if d['seatbelt_status'] == status),
                             key=lambda d: d['confidence'], default=None)
                         for look in looks]
            strongest = [d for d in strongest if d]
            average[status] = sum(d['confidence'] for d in strongest) / len(looks)
            if strongest:
                best[status] = {**max(strongest, key=lambda d: d['confidence']),
                                'confidence': average[status]}
        if not best:
            return 'needs_review', 'belt_not_visible', []
        lead = average['no_seatbelt'] - average['seatbelt']
        if lead > CAR_DECIDES:
            return NO_BELT_STATUS, 'no_seatbelt', [best['no_seatbelt']]
        if lead < -CAR_DECIDES:
            return 'belt_found', None, [best['seatbelt']]
        return ('needs_review', 'low_confidence',
                [max(best.values(), key=lambda d: d['confidence'])])

    def detect(self, image, found=None):
        """Detect seat belt / no seat belt boxes in the image.

        Returns:
            dict: {'detections': [{
                'person_box': [x1, y1, x2, y2] or None,
                'seatbelt_status': 'seatbelt' | 'no_seatbelt',
                'class_name': str,
                'confidence': float
            }], 'vehicle_scene': bool}, plus 'motorcycle_only': True for a scene
            with a motorcycle and no car, bus or truck.

        found: as in _gate_scene, so that the gate model is not run twice.
        """
        results = self.model(image, verbose=False)
        detections = []
        vehicle_scene, motorcycle_only, owners = self._gate_scene(image, found)

        for name, confidence, xyxy in self._belt_boxes(results):
            placed = list(map(int, xyxy))
            if owners is None or any(_inside(placed, owner) for owner in owners):
                detections.append(self._found(name, confidence, placed))

        result = {'detections': detections, 'vehicle_scene': vehicle_scene}
        if motorcycle_only:
            result['motorcycle_only'] = True
        return result

    def assess(self, result):
        """Turn a detect() result into (verdict, reason); first match wins."""
        if result.get('motorcycle_only'):
            return 'no_vehicle', None
        for status, sure in (('no_seatbelt', (NO_BELT_STATUS, 'no_seatbelt')),
                             ('seatbelt', ('belt_found', None))):
            confs = [d['confidence'] for d in result['detections']
                     if d['seatbelt_status'] == status]
            if confs:
                if max(confs) > self.confidence_threshold:
                    return sure
                return 'needs_review', 'low_confidence'
        if result['vehicle_scene']:
            return 'needs_review', 'belt_not_visible'
        return 'no_vehicle', None

    def get_violators(self, detections):
        """Return all violators with their bounding boxes."""
        return [
            d for d in detections
            if d['seatbelt_status'] == 'no_seatbelt'
            and d['confidence'] > self.confidence_threshold
        ]

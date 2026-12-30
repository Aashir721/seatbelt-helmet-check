"""Helmet check for motorcycle riders, shared by photos and videos.

The COCO gate model finds motorcycles and people; a person sitting on a
motorcycle is a rider. The helmet model then looks at the crop of one motorcycle
with its riders, and each head it finds is matched to a rider.

For one motorcycle a detected person is a rider (needs a clear helmet), clearly a
bystander (their head never counts), or unsure: hidden legs, a child, someone
leaning off the back. A bare head of an unsure or undetected person counts if it
is where a rider's head would be, but no helmet is asked of them.

Limits of using boxes only:
- in a photo, a bare-headed person close in front of a parked motorcycle, or in
  line behind it even some metres away, can look like its rider. In a video this
  needs someone who stays there. Such a case is only ever "needs review";
- a rider who is mostly hidden, or whose foot is far below the motorcycle's box
  (from about 0.2 of its height), can be taken for a bystander and missed.
"""
import math
import re
from typing import NamedTuple

import cv2

from src.plate_recognizer import LicensePlateRecognizer
from src.utils import scaled_view

# A bare head is only "needs review" until the helmet model has been measured.
# Change to 'violation' to let the app declare it by itself.
NO_HELMET_STATUS = 'needs_review'
# A helmet model looks at a rider picture three times: (longer side in px, width
# factor). A head's confidence is its class averaged over the looks. On 112 rider
# pictures of a road camera (65 with a bare head) our trained model flagged 45 bare
# heads and passed none, with 4 false alarms; at one look of 640 px the model this
# project downloads flagged 8 and passed 10.
LOOKS = ((640, 1.0), (480, 0.75), (384, 1.0))
SAME_HEAD = 0.45  # boxes of different looks overlapping this much are one head
BARE_CONFIDENCE = 0.30    # a bare head is clear from here
HELMET_CONFIDENCE = 0.55  # a helmet only from here
# The optional second helmet model has its own looks and limits, chosen on 48 of
# those pictures. Together with the optional rider classifier 59 of the 65 bare
# heads were flagged and 1 passed, with 7 false alarms (see docs/accuracy.md).
SECOND_LOOKS = ((224, 1.0), (320, 1.0), (480, 0.75))
SECOND_BARE_CONFIDENCE = 0.20
SECOND_HELMET_CONFIDENCE = 0.35
CLASSIFIER_BARE = 0.5     # the classifier sees a bare head from here
CLASSIFIER_MARGIN = 0.15  # border around the motorcycle and riders it is shown
HELMET_REACH = 0.22  # how far a helmet may be from a rider's head, in rider heights
# Sizes compared with the height of the motorcycle's box
ADULT_HEIGHT = 0.65  # a rider's box at least this tall is an adult
HEAD_SIZE = 0.12     # a smaller bare "head" is not one of this motorcycle's riders
# Plain signs that a person is not on the motorcycle
FEET_BELOW = 0.2     # feet this far under it: standing on the ground in front
THIN_PERSON = 0.2    # narrower than this: too far away to be sitting on it

# Class names, letters only. Other classes (plate, rider, ...) are ignored.
HELMET_NAMES = {'helmet', 'withhelmet', 'wearinghelmet', 'helmeton'}
BARE_NAMES = {'nohelmet', 'withouthelmet', 'nothelmet', 'notwearinghelmet', 'helmetoff'}


def helmet_class(name):
    """True = helmet, False = bare head, None = some other class."""
    letters = re.sub('[^a-z]', '', str(name).lower())
    if letters in HELMET_NAMES:
        return True
    return False if letters in BARE_NAMES else None


class HelmetDetector:
    # Optional helpers, see check_riders
    second = None
    classifier = None

    def __init__(self, model_path='models/helmet_yolo11m.pt', looks=LOOKS,
                 bare_confidence=BARE_CONFIDENCE, helmet_confidence=HELMET_CONFIDENCE):
        from ultralytics import YOLO

        self.looks = looks
        self.bare_confidence = bare_confidence
        self.helmet_confidence = helmet_confidence
        self.model = YOLO(model_path)
        self.classes = {i: helmet_class(name) for i, name in self.model.names.items()}
        if all(kind is None for kind in self.classes.values()):
            raise ValueError(f'The model has no helmet classes: {self.model.names}')

    def _look(self, image, side, narrow):
        """(box in image coordinates, helmet?, confidence) for one look."""
        height, width = image.shape[:2]
        view, size = scaled_view(image, side / max(height, width * narrow), narrow)
        fx, fy = view.shape[1] / width, view.shape[0] / height
        for r in self.model(view, verbose=False, imgsz=size):
            for box in r.boxes if r.boxes is not None else []:
                kind = self.classes.get(int(box.cls[0]))
                if kind is not None:
                    x1, y1, x2, y2 = box.xyxy[0].tolist()
                    yield ([int(x1 / fx), int(y1 / fy), int(x2 / fx), int(y2 / fy)],
                           kind, float(box.conf[0]))

    def heads(self, image):
        """[{'box': [x1, y1, x2, y2], 'helmet': bool, 'confidence': float,
        'clear': bool}], one for each head. A head clearly seen bare counts as bare even if it was
        also seen with a helmet."""
        found = []  # (box, {(look, helmet?): best confidence})
        for number, (side, narrow) in enumerate(self.looks):
            for box, kind, confidence in self._look(image, side, narrow):
                same = max(found, key=lambda head: LicensePlateRecognizer._iou(
                    head[0], box), default=None)
                if same is None or LicensePlateRecognizer._iou(same[0], box) < SAME_HEAD:
                    same = (box, {})
                    found.append(same)
                key = number, kind
                same[1][key] = max(same[1].get(key, 0.0), confidence)
        heads = []
        for box, seen in found:
            average = {kind: sum(c for (_, k), c in seen.items() if k is kind) / len(self.looks)
                       for kind in (True, False)}
            helmet = not (average[False] >= self.bare_confidence
                          or average[False] > average[True])
            limit = self.helmet_confidence if helmet else self.bare_confidence
            heads.append({'box': box, 'helmet': helmet, 'confidence': average[helmet],
                          'clear': average[helmet] >= limit})
        return heads


class RiderClassifier:
    """Reads one picture of a motorcycle with its riders and says for each seat:
    nobody, helmet or bare head (yomaestro/motorcycle-helmet-classifier, ONNX)."""

    def __init__(self, model_path):
        self.net = cv2.dnn.readNetFromONNX(model_path)

    def bare(self, scene):
        """How sure it is that at least one rider is bare-headed, 0 to 1."""
        height, width = scene.image.shape[:2]
        x1, y1, x2, y2 = _expand(group_box(scene.bike, scene.riders), width, height,
                                 *[CLASSIFIER_MARGIN] * 3)
        crop = scene.image[y1:y2, x1:x2]
        self.net.setInput(cv2.resize(crop, (224, 224), interpolation=cv2.INTER_AREA)[None])
        return float(self.net.forward()[0][:, 2].max())  # nobody, helmet, bare head


# ---------- who is riding ----------

def _overlap(a, b):
    return (max(0, min(a[2], b[2]) - max(a[0], b[0]))
            * max(0, min(a[3], b[3]) - max(a[1], b[1])))


def _area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def overlap_share(a, b):
    """How much of the smaller box the two share, 0 to 1."""
    return _overlap(a, b) / max(1, min(_area(a), _area(b)))


def _seat_share(person, bike):
    """How much of the person's lower half lies on the motorcycle; 0 = not a rider.

    A rider is centred over the motorcycle, has the head above it, and has the
    feet or hips inside its height (a person standing in front of it has the
    feet lower down).
    """
    x1, y1, x2, y2 = person
    bx1, by1, bx2, by2 = bike
    height = by2 - by1
    if not (bx1 <= (x1 + x2) / 2 <= bx2
            and by1 + 0.2 * height <= y2 <= by2 + 0.1 * height
            and y1 <= by1 + 0.25 * height):
        return 0.0
    lower = [x1, (y1 + y2) // 2, x2, y2]
    share = _overlap(lower, bike) / max(1, _area(lower))
    return share if share >= 0.25 else 0.0


def _child_on(child, bike):
    """A small person over the motorcycle with the feet off the ground. Only
    counted on a motorcycle that has an adult rider: alone, it is someone farther
    away or standing close by."""
    x1, y1, x2, y2 = child
    bx1, by1, bx2, by2 = bike
    height = by2 - by1
    return (bx1 <= (x1 + x2) / 2 <= bx2 and y2 - y1 <= height
            and y1 >= by1 - 0.8 * height and y2 <= by2 - 0.1 * height)


def find_riders(bikes, people):
    """For each motorcycle box, the boxes of the people riding it.

    A person rides at most one motorcycle: the one under most of their legs.
    """
    riders = [[] for _ in bikes]
    others = []
    for person in people:
        shares = [_seat_share(person, bike)
                  if person[3] - person[1] > ADULT_HEIGHT * (bike[3] - bike[1]) else 0.0
                  for bike in bikes]
        if shares and max(shares) > 0:
            riders[shares.index(max(shares))].append(person)
        else:
            others.append(person)
    for child in others:
        for bike, own in zip(bikes, riders):
            if own and _child_on(child, bike):
                own.append(child)
                break
    return riders


def is_bystander(person, bike):
    """Plainly not on this motorcycle: in front of it, above it, far away or
    beside it."""
    x1, _, x2, y2 = person
    bx1, by1, bx2, by2 = bike
    width, height = bx2 - bx1, by2 - by1
    beside = (not bx1 - 0.1 * width <= (x1 + x2) / 2 <= bx2 + 0.1 * width
              and _overlap(person, bike) < 0.2 * _area(person))
    return (y2 > by2 + FEET_BELOW * height or y2 < by1
            or x2 - x1 < THIN_PERSON * height or beside)


# ---------- one motorcycle's pictures ----------

class Scene(NamedTuple):
    image: object        # crop of the motorcycle and its riders
    origin: tuple        # its top-left corner in the full picture
    riders: list         # rider boxes, relative to the crop
    plate_image: object  # the motorcycle alone, where its plate is read
    plate_offset: tuple  # that picture's top-left corner, relative to the crop
    bike: list           # the motorcycle, relative to the crop
    others: list         # bystanders and other motorcycles' riders, relative to the crop
    other_bikes: list    # other motorcycles, relative to the crop
    cars: list = ()      # cars, buses and trucks, relative to the crop (for plates)


def group_box(bike, riders):
    boxes = [bike, *riders]
    return [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes)]


def _expand(box, width, height, sides, top, bottom):
    x1, y1, x2, y2 = box
    mx = int((x2 - x1) * sides)
    return [max(0, x1 - mx), max(0, y1 - int((y2 - y1) * top)),
            min(width, x2 + mx), min(height, y2 + int((y2 - y1) * bottom))]


def rider_zone(bike):
    """Where the centre of a rider's head can be: over the motorcycle and a small
    margin, above the seat, at most one motorcycle height above it."""
    x1, y1, x2, y2 = bike
    width, height = x2 - x1, y2 - y1
    return [x1 - int(0.1 * width), y1 - height,
            x2 + int(0.1 * width), y1 + int(0.45 * height)]


def make_scene(frame, bike, riders, other_bikes=(), people=(), other_riders=(),
               cars=()):
    """Cut out one motorcycle with its riders and the room where heads can be
    (copies; the frame is not kept). people are all detected persons, cars all cars,
    buses and trucks."""
    height, width = frame.shape[:2]
    cx1, cy1, cx2, cy2 = _expand(group_box(bike, [rider_zone(bike), *riders]),
                                 width, height, 0.1, 0.15, 0.08)
    px1, py1, px2, py2 = _expand(bike, width, height, 0.08, 0.08, 0.08)

    def inside(box):
        return [box[0] - cx1, box[1] - cy1, box[2] - cx1, box[3] - cy1]
    return Scene(frame[cy1:cy2, cx1:cx2].copy(), (cx1, cy1), [inside(r) for r in riders],
                 frame[py1:py2, px1:px2].copy(), (px1 - cx1, py1 - cy1), inside(bike),
                 [inside(p) for p in people
                  if p not in riders and (p in other_riders or is_bystander(p, bike))],
                 [inside(b) for b in other_bikes],
                 # a car boxed like the motorcycle is the motorcycle seen twice
                 [inside(c) for c in cars if LicensePlateRecognizer._iou(c, bike) <= 0.7])


def plate_is_own(scene, plate_box):
    """False if the plate (a box in plate_image) lies in another vehicle's box:
    where two contain it, nobody can tell whose it is."""
    x = (plate_box[0] + plate_box[2]) / 2 + scene.plate_offset[0]
    y = (plate_box[1] + plate_box[3]) / 2 + scene.plate_offset[1]
    return not any(b[0] <= x <= b[2] and b[1] <= y <= b[3]
                   for b in (*scene.other_bikes, *scene.cars))


# ---------- the verdict ----------

def _clear(head):
    if 'clear' in head:  # by the limits of the model that saw it
        return head['clear']
    return head['confidence'] >= (HELMET_CONFIDENCE if head['helmet']
                                  else BARE_CONFIDENCE)


def _one_per_head(heads):
    """Drop double boxes on one head; a sure bare head wins over a helmet."""
    kept = []
    for head in sorted(heads, key=lambda h: (not h['helmet'] and _clear(h),
                                             h['confidence']), reverse=True):
        if all(overlap_share(head['box'], k['box']) <= 0.5 for k in kept):
            kept.append(head)
    return kept


def _head_distance(head, rider):
    """Distance from the top of the rider's box, or None if the head is elsewhere."""
    x = (head['box'][0] + head['box'][2]) / 2
    y = (head['box'][1] + head['box'][3]) / 2
    x1, y1, x2, y2 = rider
    width, height = x2 - x1, y2 - y1
    if not (x1 - 0.15 * width <= x <= x2 + 0.15 * width
            and y1 - 0.15 * height <= y <= y1 + 0.4 * height):
        return None
    return ((x - (x1 + x2) / 2) ** 2 + (y - y1 - 0.12 * height) ** 2) ** 0.5 / height


def _helmet_fits(head, rider, alone):
    """Close enough to the head's place to be this rider's helmet. Without this a
    spare helmet box would cover a second rider. A rider box can stop short of the
    head, so being higher does not count against it; and with no second rider to
    compete for the helmet, neither does leaning forward."""
    x = (head['box'][0] + head['box'][2]) / 2
    y = (head['box'][1] + head['box'][3]) / 2
    x1, y1, x2, y2 = rider
    height = y2 - y1
    sideways = 0 if alone else x - (x1 + x2) / 2
    return math.hypot(sideways, max(0, y - y1 - 0.12 * height)) <= HELMET_REACH * height


def match_heads(riders, heads):
    """The heads of each rider. Every rider gets one before any rider gets two."""
    heads = _one_per_head(heads)
    pairs = sorted((distance, h, r) for h, head in enumerate(heads)
                   for r, rider in enumerate(riders)
                   if (distance := _head_distance(head, rider)) is not None
                   and (not head['helmet']
                        or _helmet_fits(head, rider, len(riders) == 1)))
    matched = [[] for _ in riders]
    used = set()
    for only_empty in (True, False):
        for _, h, r in pairs:
            if h not in used and not (only_empty and matched[r]):
                matched[r].append(heads[h])
                used.add(h)
    return matched


def _in_zone(head, zone):
    x = (head['box'][0] + head['box'][2]) / 2
    y = (head['box'][1] + head['box'][3]) / 2
    return zone[0] <= x <= zone[2] and zone[1] <= y <= zone[3]


def _riders_own(riders, heads):
    """The head at each rider's head place, if there is one: theirs first."""
    fitting = [head for head in heads
               if any(_helmet_fits(head, rider, False) for rider in riders)]
    return [own[0] for own in match_heads(riders, fitting) if own]


def _someone_elses(head, riders, others):
    """The head fits a bystander or another motorcycle's rider better than any of
    the riders."""
    theirs = [d for p in others if (d := _head_distance(head, p)) is not None]
    ours = [d for r in riders if (d := _head_distance(head, r)) is not None]
    return bool(theirs) and min(theirs) < min(ours, default=math.inf)


def _could_be_on(head, bike):
    """Where a rider's head can be on this motorcycle, and large enough for one."""
    x1, y1, x2, y2 = head['box']
    return (_in_zone(head, rider_zone(bike))
            and max(x2 - x1, y2 - y1) >= HEAD_SIZE * (bike[3] - bike[1]))


def _nearness(head, bike):
    x = (head['box'][0] + head['box'][2]) / 2
    y = (head['box'][1] + head['box'][3]) / 2
    return math.hypot(x - (bike[0] + bike[2]) / 2, y - bike[1]), list(bike)


def judge(riders, heads, bike=None, others=(), other_bikes=()):
    """(verdict, reason, boxes to mark, how sure of a bare head); first match wins.

    others are bystanders and other motorcycles' riders: their heads never count,
    except that this motorcycle's riders get first choice of a head at their head
    place. A bare head left over (nobody's, or an unsure person's) counts for the
    nearest motorcycle on which it could be a rider's.
    """
    heads = _one_per_head(heads)
    own = _riders_own(riders, heads)
    heads = [head for head in heads
             if head in own or not _someone_elses(head, riders, others)]
    matched = match_heads(riders, heads)
    loose = [] if bike is None else [
        head for head in heads
        if not head['helmet'] and not any(head in own for own in matched)
        and _could_be_on(head, bike)
        and not any(_could_be_on(head, other)
                    and _nearness(head, other) < _nearness(head, bike)
                    for other in other_bikes)]
    if not riders and not loose:
        return 'no_vehicle', None, [], 0.0
    bare = [max((h['confidence'] for h in own if not h['helmet'] and _clear(h)),
                default=0.0)
            for own in matched]
    sure = [head for head in loose if _clear(head)]
    if any(bare) or sure:
        marked = [rider for rider, confidence in zip(riders, bare) if confidence]
        return (NO_HELMET_STATUS, 'no_helmet', marked + [head['box'] for head in sure],
                max(bare + [head['confidence'] for head in sure]))
    unclear = [i for i, own in enumerate(matched)
               if not any(h['helmet'] and _clear(h) for h in own)]
    if unclear or loose:
        unseen = any(not matched[i] for i in unclear)
        return ('needs_review', 'helmet_not_visible' if unseen else 'low_confidence',
                [riders[i] for i in unclear] + [head['box'] for head in loose], 0.0)
    return 'helmet_found', None, [], 0.0


def check_riders(detector, scene, other_bikes=()):
    """judge() for one scene, with the helpers the detector has.

    Any of the models can flag a bare head, because one the others miss is worse
    than a false alarm that a person looks at. If none does, the second model
    decides between "helmet found" and "not sure": it recognises more helmets.
    """
    def ask(model):
        return judge(scene.riders, model.heads(scene.image), scene.bike, scene.others,
                     other_bikes)
    answer = ask(detector)
    second = getattr(detector, 'second', None)
    if second is not None and answer[1] != 'no_helmet':
        answer = ask(second)
    # it always sees riders, so it is only asked where somebody rides
    classifier = getattr(detector, 'classifier', None)
    if classifier is not None and scene.riders and answer[1] != 'no_helmet':
        bare = classifier.bare(scene)
        if bare >= CLASSIFIER_BARE:
            return NO_HELMET_STATUS, 'no_helmet', list(scene.riders), bare
    return answer

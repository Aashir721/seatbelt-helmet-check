"""Decode uploaded images and draw the evidence pictures."""

import io
import math
from datetime import datetime

import cv2
import numpy as np
from PIL import Image

# Bind Pillow's own open() now: importing ultralytics later replaces
# PIL.Image.open with a version that pip-installs pi-heif on bad input.
from PIL.Image import open as _pil_open

# What was seen, by reason: (text, BGR colour). Not the review status, which can change.
EVIDENCE_LABELS = {
    'no_seatbelt': ("NO SEAT BELT - CHECK", (0, 191, 255)),
    'belt_not_visible': ("BELT NOT SEEN - CHECK", (0, 191, 255)),
    'low_confidence': ("BELT UNCLEAR - CHECK", (0, 191, 255)),
    'no_helmet': ("NO HELMET - CHECK", (0, 191, 255)),
    'helmet_not_visible': ("HELMET NOT SEEN - CHECK", (0, 191, 255)),
}
HELMET_UNCLEAR = ("HELMET UNCLEAR - CHECK", (0, 191, 255))

MIN_CROP_WIDTH = 480  # smaller crops are enlarged so the evidence is readable


def enlarge(image):
    """(image at least MIN_CROP_WIDTH wide if 4x is enough, the factor used)."""
    if image.shape[1] >= MIN_CROP_WIDTH:
        return image, 1.0
    scale = min(4.0, MIN_CROP_WIDTH / image.shape[1])
    return cv2.resize(image, None, fx=scale, fy=scale,
                      interpolation=cv2.INTER_CUBIC), scale


def scaled_view(image, scale, squeeze=1.0):
    """The picture as a model is shown it: scaled, and its width narrowed by
    squeeze. Returns (view, inference size for it)."""
    height, width = image.shape[:2]
    view = cv2.resize(image, (max(1, round(width * scale * squeeze)),
                              max(1, round(height * scale))),
                      interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC)
    return view, 32 * math.ceil(max(view.shape[:2]) / 32)


def annotate_violation(image, plate_box, plate_text, violator_box,
                       reason='no_seatbelt', check_type='seat_belt'):
    """Annotate image with what was seen, the plate (if any) and a timestamp.

    violator_box is one box, a list of boxes (several riders) or None.
    """
    annotated = image.copy()
    label, color = EVIDENCE_LABELS[reason]
    if check_type == 'helmet' and reason == 'low_confidence':
        label, color = HELMET_UNCLEAR

    label_at = (10, 60)
    if violator_box:
        boxes = violator_box if isinstance(violator_box[0], list) else [violator_box]
        for box in boxes:
            cv2.rectangle(annotated, (box[0], box[1]), (box[2], box[3]), color, 3)
        width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.7, 2)[0][0]
        label_at = (max(0, min(boxes[0][0], image.shape[1] - width)),
                    max(boxes[0][1] - 10, 55))
    cv2.putText(annotated, label, label_at, cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)

    if plate_box:
        cv2.rectangle(annotated, (plate_box[0], plate_box[1]),
                      (plate_box[2], plate_box[3]), (0, 255, 0), 2)
        cv2.putText(annotated, f"Plate: {plate_text or 'not read'}",
                    (plate_box[0], plate_box[3] + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    cv2.putText(annotated, timestamp, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

    return annotated


MAX_IMAGE_PIXELS = 25_000_000


def decode_image(data):
    """Decode uploaded image bytes into a BGR array. Raises ValueError with a
    user-facing message if the file is empty, too large or not a valid image."""
    if not data:
        raise ValueError("The uploaded file is empty")
    too_large = ValueError("Image is too large (limit 25 megapixels)")
    bad_file = ValueError("Unable to decode image. Please upload a JPG or PNG file")
    try:
        # Reading the size only parses the header, so a huge image is
        # rejected before any pixel memory is allocated.
        with _pil_open(io.BytesIO(data)) as img:
            width, height = img.size
    except Image.DecompressionBombError:
        raise too_large from None
    except (OSError, ValueError):
        raise bad_file from None
    if width * height > MAX_IMAGE_PIXELS:
        raise too_large
    try:
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error:
        raise bad_file from None
    if image is None:
        raise bad_file
    return image

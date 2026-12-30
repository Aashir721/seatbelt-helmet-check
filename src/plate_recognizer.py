"""Find number plates (YOLO) and read them (EasyOCR)."""

import itertools
import re
import threading
from collections import Counter

import cv2
import numpy as np

from src.utils import MAX_IMAGE_PIXELS

ALLOWLIST = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-"

# Arabic-Indic (٠-٩) and Persian (۰-۹) digits -> Latin
ARABIC_DIGITS = str.maketrans('٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹',
                              '01234567890123456789')

MIN_SHOWN = 4  # fewer letters and digits are never shown as a plate
# OCR confusions: letters commonly misread for digits (and vice versa).
# Only applied when the corrected text matches a valid plate format.
CONFUSIONS = {'O': '0', 'Q': '0', 'D': '0', 'I': '1', 'L': '1',
              'S': '5', 'Z': '2', 'B': '8', 'G': '6'}


class LicensePlateRecognizer:
    """Number plate detection (YOLOv8) + OCR text extraction (EasyOCR).

    Uses a multi-variant preprocessing pipeline: OCR is run on 5 variants of
    the plate crop (raw, CLAHE, OTSU, adaptive, morphological); the best
    candidate is chosen by regex validation against known plate formats.

    A chosen text is only "valid" (may be stored) if it has letters and digits,
    matches a format and at least two of the five variants read it. On 144
    generated plates this made 96% of the stored ones right instead of 79%.
    """

    def __init__(self, plate_model_path='models/plate_yolov8.pt', languages=None):
        import torch
        from ultralytics import YOLO

        self.plate_detector = YOLO(plate_model_path)
        self.languages = languages or ['en']
        self._ocr = None
        self._ocr_ar = None
        self._ocr_lock = threading.RLock()
        self.use_gpu = torch.cuda.is_available()

        # Pakistani number plate format patterns. Letter block is 2-5 chars
        # (city codes like AB / ABC, or fancy word plates like MATH/LOVE);
        # dash/space optional between letters and digits. Digits-only matches
        # Arabic-script plates whose digits are the readable part.
        self.patterns = [
            r'^[A-Z]{2,5}\s?-?\s?\d{4}$',          # AB-1234 / MATH-1234
            r'^[A-Z]{2,5}\s?-?\s?\d{3}$',          # AK-374 / LOVE-007
            r'^[A-Z]{2,5}\s?-?\s?\d{2}\s?-?\s?\d{3}$',  # PB-12-345
            r'^\d{3,4}$',                          # 447 (digits-only plates)
        ]

    @property
    def ocr(self):
        """Lazily initialised EasyOCR reader (heavy import + first-run download)."""
        if self._ocr is None:
            with self._ocr_lock:
                if self._ocr is None:
                    import easyocr
                    try:
                        self._ocr = easyocr.Reader(self.languages, gpu=self.use_gpu)
                    except Exception:  # noqa: BLE001 - any GPU start failure: use the CPU
                        self.use_gpu = False
                        self._ocr = easyocr.Reader(self.languages, gpu=False)
        return self._ocr

    @property
    def ocr_ar(self):
        """Lazily initialised Arabic-script reader (Urdu/Arabic plates).

        Used to extract Arabic-Indic digits (٠١٢٣...) that the English
        reader cannot see.
        """
        if self._ocr_ar is None:
            with self._ocr_lock:
                if self._ocr_ar is None:
                    import easyocr
                    try:
                        self._ocr_ar = easyocr.Reader(['ar'], gpu=self.use_gpu)
                    except Exception:  # noqa: BLE001 - any GPU start failure: use the CPU
                        self._ocr_ar = easyocr.Reader(['ar'], gpu=False)
        return self._ocr_ar

    def detect_plates(self, image, scales=(1.0, 3.0), conf=0.18):
        """Detect all number plates in the image.

        Multi-scale detection: small plates (distant vehicles) are caught by
        running the detector on upscaled copies of the frame; boxes are mapped
        back to the original coordinates and merged by overlap. An enlarged copy
        above MAX_IMAGE_PIXELS is skipped to bound memory use.

        Returns:
            list: [{'box': [x1, y1, x2, y2], 'confidence': float}]
        """
        h, w = image.shape[:2]
        detections = []

        for scale in scales:
            if scale == 1.0:
                resized = image
            else:
                new_w, new_h = int(w * scale), int(h * scale)
                if scale > 1.0 and new_w * new_h > MAX_IMAGE_PIXELS:
                    continue
                resized = cv2.resize(
                    image, (new_w, new_h), interpolation=cv2.INTER_CUBIC
                )
            results = self.plate_detector(resized, verbose=False, conf=conf)
            for r in results:
                boxes = r.boxes
                if boxes is None or len(boxes) == 0:
                    continue
                for box in boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    conf_val = float(box.conf[0])
                    detections.append({
                        'box': [int(x1 / scale), int(y1 / scale),
                                int(x2 / scale), int(y2 / scale)],
                        'confidence': conf_val,
                    })

        # Merge overlapping detections across scales (keep the highest conf)
        merged = []
        for d in sorted(detections, key=lambda d: d['confidence'], reverse=True):
            x1, y1, x2, y2 = d['box']
            if any(self._iou(d['box'], m['box']) > 0.3 for m in merged):
                continue
            merged.append(d)
        return merged

    @staticmethod
    def _iou(a, b):
        ax1, ay1, ax2, ay2 = a
        bx1, by1, bx2, by2 = b
        ix1, iy1 = max(ax1, bx1), max(ay1, by1)
        ix2, iy2 = min(ax2, bx2), min(ay2, by2)
        iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
        inter = iw * ih
        ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
        return inter / ua if ua > 0 else 0.0

    def _read_with_boxes(self, image):
        """OCR a single image variant -> list of dicts with box, text, conf."""
        with self._ocr_lock:
            results = self.ocr.readtext(
                image, detail=1, paragraph=False, allowlist=ALLOWLIST
            )
        out = []
        for box, text, conf in results:
            xs = [p[0] for p in box]
            ys = [p[1] for p in box]
            out.append({
                'box': [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))],
                'text': str(text),
                'conf': float(conf),
            })
        return out

    def _read_texts(self, image):
        """OCR a single image variant -> list of (text, confidence).

        Uses an alphanumeric allowlist so characters like O/0, I/1, S/5
        confusions are limited to real plate characters.
        """
        return [(r['text'], r['conf']) for r in self._read_with_boxes(image)]

    @staticmethod
    def _merge_segments(reads):
        """Join multi-box reads of one plate line into single candidates.

        EasyOCR often splits one plate into several text boxes (e.g. 'KHI'
        and '2345'); adjacent boxes on the same line are concatenated.
        """
        reads = sorted(reads, key=lambda r: r['box'][0])
        merged = []
        for r in reads:
            if merged:
                last = merged[-1]
                last_w = last['box'][2] - last['box'][0]
                gap = r['box'][0] - last['box'][2]
                y_ov = (min(last['box'][3], r['box'][3])
                        - max(last['box'][1], r['box'][1]))
                same_line = y_ov > 0.3 * min(
                    last['box'][3] - last['box'][1], r['box'][3] - r['box'][1])
                if same_line and gap < max(10, last_w * 1.2):
                    last['text'] += r['text']
                    last['conf'] = min(last['conf'], r['conf'])
                    last['box'][2] = max(last['box'][2], r['box'][2])
                    continue
            merged.append(dict(r))
        return merged

    def _read_arabic_digits(self, image):
        """Read Arabic-Indic digits (٠١٢٣...) from a plate crop.

        Returns: list of (latin_digits, confidence) with 3-4 digit runs.
        """
        try:
            with self._ocr_lock:
                results = self.ocr_ar.readtext(image, detail=1, paragraph=False)
        except Exception:  # noqa: BLE001 - optional reader; the English result stands
            return []
        out = []
        for _, text, conf in results:
            mapped = str(text).translate(ARABIC_DIGITS).replace(' ', '')
            for run in re.findall(r'\d{3,4}', mapped):
                out.append((run, float(conf)))
        return out

    def _upscale(self, crop):
        """Enlarge small plate crops - EasyOCR accuracy drops below ~150px width."""
        w = crop.shape[1]
        if w >= 400:
            return crop
        scale = min(4.0, 400.0 / max(w, 1))
        if scale <= 1.0:
            return crop
        return cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    def extract_text(self, image, box, readings=None):
        """Extract text from a cropped plate region.

        Pipeline: upscale -> 5 variants (raw, CLAHE, OTSU, adaptive,
        morphological) -> OCR with allowlist -> regex-validated pick ->
        character voting fallback. readings, a list, gets the set of texts each
        variant read, for _is_valid.
        """
        x1, y1, x2, y2 = box
        h, w = image.shape[:2]
        x1 = max(0, min(x1, w))
        y1 = max(0, min(y1, h))
        x2 = max(x1, min(x2, w))
        y2 = max(y1, min(y2, h))
        crop = image[y1:y2, x1:x2]
        if crop.size == 0:
            return ''

        raw_crop = crop
        crop = self._upscale(crop)
        raw_binary = self._binary_plate(raw_crop)
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = cv2.cvtColor(clahe.apply(gray), cv2.COLOR_GRAY2BGR)

        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thresh = cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)

        adaptive = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 11, 2
        )
        adaptive = cv2.cvtColor(adaptive, cv2.COLOR_GRAY2BGR)

        # Fancy/decorative fonts: morphological cleanup of the OTSU plate
        # (removes decorative specks, screws, borders around the glyphs)
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
        morph = cv2.morphologyEx(thresh[:, :, 0], cv2.MORPH_OPEN, kernel)
        morph = cv2.cvtColor(morph, cv2.COLOR_GRAY2BGR)

        candidates = []
        for variant in (crop, enhanced, thresh, adaptive, morph):
            texts = []
            for r in self._merge_segments(self._read_with_boxes(variant)):
                cleaned = self._clean(r['text'])
                if cleaned and r['conf'] >= 0.2:
                    candidates.append({'text': cleaned, 'conf': r['conf']})
                    texts.append(cleaned)
            if readings is not None:
                readings.append(texts)

        if not candidates:
            return ''

        # Agreement bonus: a read corroborated by several variants is more
        # trustworthy than a single high-confidence (possibly wrong) read.
        counts = Counter(c['text'] for c in candidates)
        for c in candidates:
            c['score'] = c['conf'] + 0.08 * (counts[c['text']] - 1)

        # 1. Highest-scoring candidate that matches a known plate format
        valid = [c for c in candidates if self._matches_format(c['text'])]
        if valid:
            result = max(valid, key=lambda c: c['score'])['text']
        else:
            # 2. Confusion correction (O->0, I->1, ...) until a valid format matches
            corrected = []
            for c in candidates:
                fixed = self._confusion_correct(c['text'])
                if fixed != c['text'] and self._matches_format(fixed):
                    corrected.append({'text': fixed, 'conf': c['conf']})
            if corrected:
                result = max(corrected, key=lambda c: c['conf'])['text']
            else:
                # 3. Valid-format prefix extraction: OCR sometimes appends
                #    extra text after the plate (e.g. 'NZO6276FEIRADE' ->
                #    'NZO6276'). Take the longest valid prefix.
                prefixes = []
                for c in candidates:
                    for pat in self.patterns:
                        m = re.match(pat.rstrip('$'), c['text'])
                        if m:
                            prefixes.append({'text': m.group(0), 'conf': c['conf']})
                            break
                if prefixes:
                    result = max(prefixes, key=lambda c: c['conf'])['text']
                else:
                    # 4. Character-level voting across all variants
                    voted = self._vote(candidates)
                    if voted:
                        fixed = self._confusion_correct(voted)
                        if fixed != voted and self._matches_format(fixed):
                            result = fixed
                        else:
                            result = voted
                    else:
                        # 5. Fallback: longest read
                        result = max((c['text'] for c in candidates), key=len)

        # 5. Refine ambiguous digits (4/6) via isolated character OCR -
        #    word-level OCR confuses 4/6, single centred glyphs are read reliably
        result = self._refine_digits(result, raw_binary)

        # 6. Arabic-script plates (Urdu text / Arabic-Indic digits):
        #    the English reader cannot see ٠١٢٣ digits, so ask the Arabic
        #    reader; keep the English letter block if there is one.
        if not self._matches_format(result):
            ar_digits = self._read_arabic_digits(crop)
            if ar_digits:
                digits = max(ar_digits, key=lambda x: x[1])[0]
                letters = re.match(r'^[A-Z]{1,5}', result)
                if letters:
                    cand = f"{letters.group(0)}-{digits}"
                    result = cand if self._matches_format(cand) else result
                else:
                    result = digits

        return result

    def _binary_plate(self, crop):
        """Binarize plate crop. Output is always glyph=0, background=255.

        Polarity is decided from the corners (background) rather than the
        global mean, which varies with text density.
        """
        gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
        _, thresh = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        h, w = gray.shape
        m = max(2, min(h, w) // 12)
        corners = np.concatenate([gray[:m, :m].ravel(), gray[:m, -m:].ravel(),
                                  gray[-m:, :m].ravel(), gray[-m:, -m:].ravel()])
        if np.median(corners) < 127:
            thresh = cv2.bitwise_not(thresh)
        return thresh

    @staticmethod
    def _segment_chars(binary):
        """Segment characters via vertical projection of glyph pixels.

        Normal plates split on empty columns. Plates with shadowed/3D text
        (shadows fill the gaps between glyphs) collapse into one run, so a
        relative column-threshold fallback is tried when that happens.
        """
        def runs_of(active):
            runs = []
            start = None
            for i, v in enumerate(active):
                if v and start is None:
                    start = i
                elif not v and start is not None:
                    runs.append((start, i))
                    start = None
            if start is not None:
                runs.append((start, len(active)))
            return runs

        h, w = binary.shape
        active = (binary < 128).sum(axis=0) > 0
        runs = runs_of(active)

        if len(runs) == 1 and (runs[0][1] - runs[0][0]) > 0.6 * w and h >= 20:
            # Glyphs look connected (shadows/ornaments fill the gaps):
            # drop near-solid rows, then use a relative column threshold.
            rows = (binary < 128).sum(axis=1)
            keep = rows / max(w, 1) < 0.75
            if keep.any():
                trimmed = binary[keep]
                col = (trimmed < 128).sum(axis=0)
                mx = col.max()
                if mx > 0:
                    active = col >= 0.35 * mx
                    runs = runs_of(active)
                    # drop specks and merge runs separated by tiny gaps
                    merged = []
                    for r in runs:
                        if r[1] - r[0] < 3:
                            continue
                        if merged and r[0] - merged[-1][1] < 4:
                            merged[-1][1] = r[1]
                        else:
                            merged.append([r[0], r[1]])
                    runs = [(a, b) for a, b in merged]

        if not runs:
            return []
        med = float(np.median([r[1] - r[0] for r in runs]))
        return [(x1, x2, binary[:, x1:x2]) for x1, x2 in runs
                if x2 - x1 >= max(3, med * 0.35)]

    @staticmethod
    def _pad_glyph(glyph, margin=12):
        """Pad a glyph with background so the character is centred with margin."""
        h, w = glyph.shape
        padded = np.full((h + 2 * margin, w + 2 * margin), 255, np.uint8)
        padded[margin:margin + h, margin:margin + w] = glyph
        return padded

    def _refine_digits(self, text, binary):
        """Re-OCR ambiguous digits (4/6) as isolated centred characters.

        Plates end with digits, so the trailing digit segments align with the
        trailing digit run of the OCR text even if letter/digit boundaries vary.
        A single padding/scale combo can miss a glyph (EasyOCR's detector is
        sensitive to glyph size in frame), so several combos are tried and the
        isolated reads are majority-voted. If the per-glyph pass is
        inconclusive, the whole digit strip is re-read as one image.
        """
        if not text:
            return text
        m = re.search(r'(\d+)$', text)
        if not m:
            return text
        digits = m.group(1)
        if not any(ch in '46' for ch in digits):
            return text
        segs = self._segment_chars(binary)
        if len(segs) < len(digits):
            return text
        segs = segs[-len(digits):]

        chars = list(text)
        start = m.start()
        changed = False
        run_reads = []
        for i, (_, _, glyph) in enumerate(segs):
            if i >= len(digits):
                break
            ch = digits[i]
            h, w = glyph.shape
            if h < 8 or w < 3:
                continue
            reads = []
            for pad, fx in ((12, 3), (20, 2)):
                up = cv2.resize(self._pad_glyph(glyph, pad), None, fx=fx, fy=fx,
                                interpolation=cv2.INTER_CUBIC)
                reads += [(t, c) for t, c in self._read_texts(up) if t]
                if len(reads) >= 2:
                    break
            if ch in '46':
                single = [(r, c) for r, c in reads if len(r) == 1 and r.isdigit()]
                if single:
                    # Replace only when every isolated read agrees on one digit
                    # with high confidence; wild decorative glyphs the model
                    # reads confidently wrong (e.g. Curlz 4->2) cannot corrupt.
                    digits_seen = {r for r, _ in single}
                    if len(digits_seen) == 1:
                        best = digits_seen.pop()
                        avg_conf = sum(c for r, c in single if r == best) / len(single)
                        if avg_conf >= 0.7 and best != ch:
                            chars[start + i] = best
                            changed = True
            # Multi-digit runs read from a trailing segment are evidence the
            # whole digit block was misread (e.g. shadowed plates read as a
            # group: '667' while the group reads '447').
            run_reads += [(r, c) for r, c in reads
                          if len(r) >= 3 and r.isdigit()]
        result = ''.join(chars)

        # Run-level fallback: if a trailing segment reads the whole digit run
        # with high confidence and matches the required length, use it.
        if not changed and run_reads:
            best = max((r for r in run_reads if len(r[0]) == len(digits)),
                       key=lambda r: r[1], default=None)
            if best and best[0] != digits and best[1] >= 0.7:
                cand = result[:start] + best[0]
                if self._matches_format(cand):
                    return cand
        return result

    def _confusion_correct(self, text):
        """Swap confusable letters for digits; keep only if the result matches
        a known plate format (pattern-anchored so real letters are never broken)."""
        indices = [i for i, ch in enumerate(text) if ch in CONFUSIONS]
        if not indices:
            return text
        for combo_len in (1, 2):
            for combo in itertools.combinations(indices, combo_len):
                chars = list(text)
                for i in combo:
                    chars[i] = CONFUSIONS[chars[i]]
                cand = ''.join(chars)
                if self._matches_format(cand):
                    return cand
        return text

    @staticmethod
    def _vote(candidates):
        """Majority vote per character position (ties -> highest-confidence read)."""
        ordered = sorted(candidates, key=lambda c: c['conf'], reverse=True)
        best_text = ordered[0]['text']
        chars = []
        for i in range(len(best_text)):
            counts = {}
            for c in ordered:
                if i < len(c['text']):
                    ch = c['text'][i]
                    counts[ch] = counts.get(ch, 0) + 1
            if not counts:
                chars.append(best_text[i])
                continue
            max_count = max(counts.values())
            winners = [ch for ch, cnt in counts.items() if cnt == max_count]
            winner = winners[0]
            if best_text[i] in winners:
                winner = best_text[i]
            chars.append(winner)
        return ''.join(chars)

    @staticmethod
    def _clean(text):
        return ''.join(c for c in text.upper() if c.isalnum() or c == '-')

    def _matches_format(self, text):
        """Does text look like a known Pakistani plate? Used to choose between
        readings; it does not make a plate valid (see _is_valid)."""
        if not text:
            return False
        for pattern in self.patterns:
            if re.match(pattern, text):
                return True
        return False

    def _is_valid(self, text, readings):
        """Is the chosen text certain enough to be stored? Letters and digits, a
        known format, and at least two readings give it (dashes aside), each as
        read or after the confusion correction."""
        def plain(value):
            return value.replace('-', '')
        wanted = plain(text)
        if not (re.search('[A-Z]', wanted) and re.search(r'\d', wanted)
                and self._matches_format(text)):
            return False
        return sum(any(wanted in (plain(read), plain(self._confusion_correct(read)))
                       for read in texts) for texts in readings) >= 2

    def recognize(self, image):
        """Full pipeline: detect plate -> OCR -> validate format.

        Returns:
            dict: {
                'plate_text': str,
                'plate_box': [x1, y1, x2, y2],
                'confidence': float,  # that there is a plate, not that it was read
                'is_valid': bool
            } or None if no plate found.
        """
        plates = self.detect_plates(image)
        if not plates:
            return None

        # Select highest confidence plate
        best_plate = max(plates, key=lambda p: p['confidence'])
        readings = []
        plate_text = self.extract_text(image, best_plate['box'], readings)
        if len(plate_text.replace('-', '')) < MIN_SHOWN:
            plate_text = ''

        return {
            'plate_text': plate_text,
            'plate_box': best_plate['box'],
            'confidence': best_plate['confidence'],
            'is_valid': self._is_valid(plate_text, readings),
        }

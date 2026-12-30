"""LicensePlateRecognizer with fake torch/ultralytics/easyocr (no weights)."""
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from conftest import BASE_URL
from fastapi.testclient import TestClient

from src import plate_recognizer
from src.plate_recognizer import LicensePlateRecognizer


class FakeYOLO:
    def __init__(self, path):
        self.shapes = []

    def __call__(self, image, **kwargs):
        self.shapes.append(image.shape[:2])
        return []


@pytest.fixture
def fake_libs(monkeypatch):
    """Returns a setup function; the list it gives back records each Reader's gpu."""
    def setup(cuda):
        readers = []

        def reader(languages, gpu):
            readers.append((list(languages), gpu))
            return object()

        monkeypatch.setitem(sys.modules, 'torch', SimpleNamespace(
            cuda=SimpleNamespace(is_available=lambda: cuda)))
        monkeypatch.setitem(sys.modules, 'ultralytics', SimpleNamespace(YOLO=FakeYOLO))
        monkeypatch.setitem(sys.modules, 'easyocr', SimpleNamespace(Reader=reader))
        return readers
    return setup


@pytest.mark.parametrize('cuda', [True, False])
def test_use_gpu_follows_cuda_for_both_readers(fake_libs, cuda):
    readers = fake_libs(cuda)
    recognizer = LicensePlateRecognizer('unused.pt')
    assert recognizer.use_gpu is cuda
    assert readers == []  # readers stay lazy
    assert recognizer.ocr is not None and recognizer.ocr_ar is not None
    assert readers == [(['en'], cuda), (['ar'], cuda)]
    assert recognizer.use_gpu is cuda


def test_stats_reports_cpu_without_cuda_before_and_after_ocr(fake_libs, tmp_path,
                                                             monkeypatch):
    import main
    fake_libs(False)
    recognizer = LicensePlateRecognizer('unused.pt')
    monkeypatch.setattr(main, 'DB_PATH', str(tmp_path / 'violations.db'))
    monkeypatch.setattr(main, 'OUTPUT_DIR', str(tmp_path / 'output'))
    monkeypatch.setattr(main, 'load_models', lambda: (None, recognizer))
    with TestClient(main.app, base_url=BASE_URL) as client:
        assert client.get('/stats').json()['engine'] == 'cpu'
        assert recognizer.ocr is not None
        assert client.get('/stats').json()['engine'] == 'cpu'


@pytest.mark.parametrize('limit, expected', [
    (900, [(10, 10), (30, 30)]),   # enlarged copy exactly at the limit still runs
    (899, [(10, 10)]),             # above the limit: skipped, original still runs
])
def test_enlarged_pass_respects_pixel_limit(fake_libs, monkeypatch, limit, expected):
    fake_libs(False)
    monkeypatch.setattr(plate_recognizer, 'MAX_IMAGE_PIXELS', limit)
    recognizer = LicensePlateRecognizer('unused.pt')
    assert recognizer.detect_plates(np.zeros((10, 10, 3), np.uint8)) == []
    assert recognizer.plate_detector.shapes == expected


def test_pixel_limit_is_25_megapixels(fake_libs, monkeypatch):
    fake_libs(False)
    resized = []
    monkeypatch.setattr(plate_recognizer.cv2, 'resize',
                        lambda image, size, **kw: resized.append(size) or image)
    recognizer = LicensePlateRecognizer('unused.pt')
    recognizer.detect_plates(np.zeros((1700, 1700, 3), np.uint8))  # 3x = 26.0 MP
    assert resized == []
    recognizer.detect_plates(np.zeros((1600, 1700, 3), np.uint8))  # 3x = 24.5 MP
    assert resized == [(5100, 4800)]


# ---------- what may be stored ----------

def _reader(fake_libs, monkeypatch, variants, arabic=()):
    """A recognizer that finds one plate; the five picture variants read
    `variants` (the last one repeated), the Arabic reader `arabic`."""
    fake_libs(False)
    recognizer = LicensePlateRecognizer('unused.pt')
    calls = []

    def read(image):
        text = variants[min(len(calls), len(variants) - 1)]
        calls.append(1)
        return [{'box': [0, 0, 80, 20], 'text': text, 'conf': 0.9}] if text else []
    monkeypatch.setattr(recognizer, '_read_with_boxes', read)
    monkeypatch.setattr(recognizer, '_read_arabic_digits', lambda image: list(arabic))
    monkeypatch.setattr(recognizer, 'detect_plates',
                        lambda image: [{'box': [0, 0, 200, 50], 'confidence': 0.86}])
    return recognizer


@pytest.mark.parametrize('variants, text, valid', [
    (['ABC-123', 'ABC-123', 'XX'], 'ABC-123', True),
    (['ABC-123', 'ABC123', ''], 'ABC-123', True),      # dashes do not matter
    (['ABC-123', 'ABC-I23', ''], 'ABC-123', True),     # agrees once corrected
    (['ABC-123', 'ABC-125', ''], 'ABC-123', False),    # only one reading
    (['1357', '1357', '1357'], '1357', False),         # digits alone: shown only
    (['135', '135', '135'], '', False),                # under 4: never shown
    (['U', 'U', 'U'], '', False),
    (['AB-1', 'AB-1', ''], '', False),
    (['ABCDEFG', 'ABCDEFG', ''], 'ABCDEFG', False),    # no known format
])
def test_a_plate_is_valid_only_with_letters_digits_and_two_readings(
        fake_libs, monkeypatch, variants, text, valid):
    recognizer = _reader(fake_libs, monkeypatch, [*variants, ''])
    found = recognizer.recognize(np.zeros((100, 300, 3), np.uint8))
    assert (found['plate_text'], found['is_valid']) == (text, valid)
    assert found['confidence'] == 0.86


@pytest.mark.parametrize('variants, text', [
    ([''] * 5 + ['x'], ''),
    (['ABC'] * 5, 'ABC-135'),   # letters read here, digits by the Arabic reader
    (['W?'] * 5, None),
])
def test_the_arabic_reader_alone_never_makes_a_plate_valid(fake_libs, monkeypatch,
                                                           variants, text):
    recognizer = _reader(fake_libs, monkeypatch, variants, arabic=[('135', 0.9)])
    found = recognizer.recognize(np.zeros((100, 300, 3), np.uint8))
    assert found['is_valid'] is False
    if text is not None:
        assert found['plate_text'] in (text, '')

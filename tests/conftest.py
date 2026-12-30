"""Shared fake models and fixtures: tests never open the real data or weights."""

import sqlite3

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

import src.utils  # noqa: F401  (must be imported before ultralytics, see src/utils.py)
from src.detector import SeatBeltDetector

NO_BELT = {'person_box': [1, 1, 30, 30], 'seatbelt_status': 'no_seatbelt',
           'class_name': 'no_seatbelt', 'confidence': 0.9}
# the app refuses TestClient's own host name, "testserver"
BASE_URL = 'http://localhost:8000'
PLATE = {'plate_text': 'ABC123', 'confidence': 0.8, 'plate_box': [2, 2, 20, 10],
         'is_valid': True}


class FakeDetector(SeatBeltDetector):
    """Real assess and get_violators, scripted detect(); no model loaded."""

    gate_model = None  # so find_vehicles() sees no vehicle

    def __init__(self):  # deliberately skips SeatBeltDetector.__init__
        self.confidence_threshold = 0.5
        self.result = {'detections': [], 'vehicle_scene': False}

    def find_in_photo(self, image, people=False):
        return self.find_vehicles(image, people)

    def check_car(self, image, box, others=()):
        found = self.detect(image)['detections']
        return (*self.assess({'detections': found, 'vehicle_scene': True}), found)

    def detect(self, image, found=None):
        return {'detections': list(self.result['detections']),
                'vehicle_scene': self.result['vehicle_scene']}


class FakePlates:
    def __init__(self):
        self.use_gpu = False
        self.result = None
        self.error = None
        self.calls = 0

    def recognize(self, image):
        self.calls += 1
        if self.error:
            raise self.error
        return self.result


def make_image_bytes(ext='.png', width=64, height=48):
    ok, buf = cv2.imencode(ext, np.full((height, width, 3), 120, np.uint8))
    assert ok
    return buf.tobytes()


@pytest.fixture(autouse=True)
def _isolated_cwd(tmp_path, monkeypatch):
    """Every test runs in its own empty folder, never in the project folder, and
    without the real helmet model, even if HELMET_MODEL is set on this PC."""
    import main

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(main, 'HELMET_MODEL', 'no_helmet_model.pt')
    monkeypatch.setattr(main, 'HELMET_SECOND_MODEL', '')
    monkeypatch.setattr(main, 'HELMET_CLASSIFIER', '')


@pytest.fixture(autouse=True)
def _quick_sqlite(monkeypatch):
    """Do not wait for the disk on every commit: it was most of the test time, and
    no test depends on data surviving a power cut."""
    connect = sqlite3.connect

    def quick(*args, **kwargs):
        conn = connect(*args, **kwargs)
        conn.execute('PRAGMA synchronous=OFF')
        conn.execute('PRAGMA journal_mode=MEMORY')
        return conn
    monkeypatch.setattr(sqlite3, 'connect', quick)


@pytest.fixture
def client(tmp_path, monkeypatch):
    import main

    detector, plates = FakeDetector(), FakePlates()
    monkeypatch.setattr(main, 'DB_PATH', str(tmp_path / 'violations.db'))
    monkeypatch.setattr(main, 'OUTPUT_DIR', str(tmp_path / 'output'))
    monkeypatch.setattr(main, 'load_models', lambda: (detector, plates))
    with TestClient(main.app, base_url=BASE_URL) as test_client:
        test_client.detector = detector
        test_client.plates = plates
        test_client.output_dir = tmp_path / 'output'
        yield test_client


@pytest.fixture
def violation_client(client):
    """A client whose next upload is a violation with a readable valid plate."""
    client.detector.result = {'detections': [dict(NO_BELT)], 'vehicle_scene': True}
    client.plates.result = dict(PLATE)
    return client


def upload(client, data=None, name='car.png'):
    return client.post('/detect', files={'file': (name, data or make_image_bytes())})

"""Tests with the real model weights. Run with: pytest -m real_model"""
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pytest
from conftest import BASE_URL, upload
from fastapi.testclient import TestClient

MODELS = Path(__file__).resolve().parent.parent / 'models'
SEATBELT = MODELS / 'seatbelt_yolov8.pt'
GATE = MODELS / 'yolov8n.pt'
PLATE = MODELS / 'plate_yolov8.pt'

pytestmark = [
    pytest.mark.real_model,
    pytest.mark.skipif(not all(p.is_file() for p in (SEATBELT, GATE, PLATE)),
                       reason='model weights are not in models/'),
]

BLANK = np.zeros((480, 640, 3), np.uint8)


def _bus():
    from ultralytics.utils import ASSETS
    image = cv2.imread(str(ASSETS / 'bus.jpg'))
    assert image is not None
    return image


@pytest.fixture(scope='module')
def detector():
    from src.detector import SeatBeltDetector
    return SeatBeltDetector(str(SEATBELT), gate_model_path=str(GATE))


def test_r1_real_models_through_the_api(tmp_path, monkeypatch):
    import main
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(main, 'SEATBELT_MODEL', str(SEATBELT))
    monkeypatch.setattr(main, 'PLATE_MODEL', str(PLATE))
    monkeypatch.setattr(main, 'GATE_MODEL', str(GATE))
    monkeypatch.setattr(main, 'DB_PATH', str(tmp_path / 'violations.db'))
    monkeypatch.setattr(main, 'OUTPUT_DIR', str(tmp_path / 'output'))
    ok, bus = cv2.imencode('.jpg', _bus())
    ok2, blank = cv2.imencode('.png', BLANK)
    assert ok and ok2
    with TestClient(main.app, base_url=BASE_URL) as client:
        r = upload(client, bus.tobytes(), 'bus.jpg')
        assert r.status_code == 200
        assert r.json()['vehicle_scene'] is True
        assert r.json()['verdict'] in ('needs_review', 'belt_found')
        r = upload(client, blank.tobytes(), 'blank.png')
        assert r.status_code == 200
        assert r.json()['vehicle_scene'] is False
        assert r.json()['violation_detected'] is False
        assert r.json()['verdict'] == 'no_vehicle'


def test_r2_parallel_detect_keeps_results_separate(detector):
    images = [_bus() if i % 2 == 0 else BLANK for i in range(8)]
    barrier = threading.Barrier(len(images))

    def run(i):
        barrier.wait()
        return i, detector.detect(images[i])

    with ThreadPoolExecutor(max_workers=len(images)) as pool:
        results = list(pool.map(run, range(len(images))))
    for i, result in results:
        assert result['vehicle_scene'] is (i % 2 == 0)


def test_r3_text_upload_is_400_and_installs_nothing(tmp_path, monkeypatch):
    import main
    monkeypatch.setattr(main, 'SEATBELT_MODEL', str(SEATBELT))
    monkeypatch.setattr(main, 'PLATE_MODEL', str(PLATE))
    monkeypatch.setattr(main, 'GATE_MODEL', str(GATE))
    monkeypatch.setattr(main, 'DB_PATH', str(tmp_path / 'violations.db'))
    monkeypatch.setattr(main, 'OUTPUT_DIR', str(tmp_path / 'output'))
    calls = []

    def forbidden(*args, **kwargs):
        calls.append(args)  # recorded, then fails the request, so nothing is installed
        raise RuntimeError('check_requirements must never be called')

    with TestClient(main.app, raise_server_exceptions=False, base_url=BASE_URL) as client:
        import ultralytics.utils.checks
        monkeypatch.setattr(ultralytics.utils.checks, 'check_requirements', forbidden)
        r = upload(client, b'this is not an image', 'notes.jpg')
    assert calls == []
    assert r.status_code == 400
    assert r.json()['detail'].startswith('Unable to decode image')


def test_r4_video_of_one_vehicle_through_the_api(tmp_path, monkeypatch):
    import time

    import main
    monkeypatch.chdir(tmp_path)
    for name, path in (('SEATBELT_MODEL', SEATBELT), ('PLATE_MODEL', PLATE),
                       ('GATE_MODEL', GATE), ('DB_PATH', tmp_path / 'violations.db'),
                       ('OUTPUT_DIR', tmp_path / 'output')):
        monkeypatch.setattr(main, name, str(path))
    bus = _bus()
    clip = str(tmp_path / 'bus.avi')
    writer = cv2.VideoWriter(clip, cv2.VideoWriter_fourcc(*'MJPG'), 5,
                             (bus.shape[1], bus.shape[0]))
    for _ in range(8):
        writer.write(bus)
    writer.release()
    with TestClient(main.app, base_url=BASE_URL) as client:
        r = client.post('/videos', files={'file': ('bus.avi', Path(clip).read_bytes())})
        assert r.status_code == 202
        for _ in range(600):
            job = client.get(f"/videos/{r.json()['job_id']}").json()
            if job['state'] not in ('queued', 'running'):
                break
            time.sleep(0.2)
    assert job['state'] == 'done'
    assert len(job['vehicles']) == 1
    assert job['vehicles'][0]['verdict'] in ('needs_review', 'belt_found')

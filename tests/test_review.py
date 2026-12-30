"""Verdicts, saving every case, human review and the status column."""
import csv
import io
import json
import sqlite3

import cv2
import numpy as np
import pytest
from conftest import NO_BELT, PLATE, make_image_bytes, upload

from src.utils import annotate_violation
from src.violation_tracker import ViolationTracker

BELT = {**NO_BELT, 'seatbelt_status': 'seatbelt', 'class_name': 'seat_belt'}
CASES = {
    'no_belt': ([NO_BELT], 'needs_review', 'no_seatbelt'),
    'unsure': ([{**NO_BELT, 'confidence': 0.5}], 'needs_review', 'low_confidence'),
    'not_visible': ([], 'needs_review', 'belt_not_visible'),
}
PLATES = {
    'valid': dict(PLATE),
    'invalid': {**PLATE, 'plate_text': 'ZZ', 'is_valid': False},
    'empty_text': {**PLATE, 'plate_text': '', 'is_valid': False},
    'missing': None,
    'ocr_crash': RuntimeError('ocr broke'),
}


def _scene(client, detections, vehicle=True, plate=PLATE):
    client.detector.result = {'detections': [dict(d) for d in detections],
                              'vehicle_scene': vehicle}
    if isinstance(plate, Exception):
        client.plates.error, client.plates.result = plate, None
    else:
        client.plates.error, client.plates.result = None, plate and dict(plate)


def _rows(client, **params):
    return client.get('/violations', params=params).json()['violations']


@pytest.mark.parametrize('plate', sorted(PLATES))
@pytest.mark.parametrize('case', sorted(CASES))
def test_every_case_is_saved_with_evidence(client, case, plate):
    detections, verdict, reason = CASES[case]
    _scene(client, detections, plate=PLATES[plate])
    r = upload(client)
    assert r.status_code == 200
    body = r.json()
    assert (body['verdict'], body['reason']) == (verdict, reason)
    assert body['violation_detected'] is (verdict == 'violation')

    vid = body['violation_id']
    valid = plate == 'valid'
    name = f"{'ABC123' if valid else 'unread'}_{vid}.jpg"
    assert body['annotated_image'].endswith(name)
    assert cv2.imread(str(client.output_dir / name)) is not None
    [row] = _rows(client)
    assert (row['id'], row['status'], row['violation_type'], row['image_path'],
            row['processed']) == (vid, verdict, reason, name, 0)
    assert (row['plate_number'], row['plate_confidence']) == (
        ('ABC123', 0.8) if valid else (None, None))
    assert ('license_plate' in body) is (plate in ('valid', 'invalid'))
    if plate == 'ocr_crash':
        assert body['warning'] == ('The plate reader failed; the case is saved '
                                   'without a plate')
    else:
        assert 'warning' not in body


def test_ocr_crash_is_logged(client, caplog):
    _scene(client, [], plate=RuntimeError('ocr broke'))
    upload(client)
    assert 'Plate recognition failed' in caplog.text
    assert 'ocr broke' in caplog.text


def test_ocr_crash_and_evidence_failure_keep_the_record(client, monkeypatch):
    monkeypatch.setattr(cv2, 'imwrite', lambda path, image: False)
    _scene(client, [], plate=RuntimeError('ocr broke'))
    body = upload(client).json()
    assert 'plate reader failed' in body['warning']
    assert 'evidence image could not be written' in body['warning']
    assert [r['id'] for r in _rows(client)] == [body['violation_id']]


@pytest.mark.parametrize('detections, vehicle, verdict', [
    ([BELT], True, 'belt_found'),
    ([], False, 'no_vehicle'),
])
def test_belt_found_and_no_vehicle_save_nothing(client, detections, vehicle, verdict):
    _scene(client, detections, vehicle)
    body = upload(client).json()
    assert (body['verdict'], body['reason'], body['violation_detected']) == (
        verdict, None, False)
    assert not {'violation_id', 'annotated_image', 'license_plate'} & set(body)
    assert client.plates.calls == 0
    assert _rows(client) == []
    assert list(client.output_dir.iterdir()) == []


@pytest.mark.parametrize('status', ['violation', 'dismissed', 'needs_review'])
def test_review_sets_status_and_processed_and_keeps_everything(client, status):
    _scene(client, [])
    vid = upload(client).json()['violation_id']
    [before] = _rows(client)
    r = client.patch(f'/violations/{vid}', json={'status': status})
    assert r.status_code == 200
    assert r.json() == {'success': True, 'id': vid, 'status': status}
    assert _rows(client) == [{**before, 'status': status, 'processed': 1}]
    assert (client.output_dir / before['image_path']).is_file()


def test_review_survives_a_restart(client):
    import main

    _scene(client, [])
    a, b = (upload(client).json()['violation_id'] for _ in range(2))
    client.patch(f'/violations/{a}', json={'status': 'violation'})
    client.patch(f'/violations/{b}', json={'status': 'dismissed'})
    for _ in range(2):
        tracker = ViolationTracker(main.DB_PATH, main.OUTPUT_DIR)
        rows = {r['id']: (r['status'], r['processed']) for r in tracker.get_violations()}
        tracker.conn.close()
        assert rows == {a: ('violation', 1), b: ('dismissed', 1)}
    assert len(list(client.output_dir.iterdir())) == 2


def test_review_errors(client):
    _scene(client, [])
    vid = upload(client).json()['violation_id']
    assert client.patch('/violations/999', json={'status': 'dismissed'}).status_code == 404
    huge = 2 ** 63  # does not fit in SQLite
    assert client.patch(f'/violations/{huge}', json={'status': 'dismissed'}).status_code == 422
    assert client.delete(f'/violations/{huge}').status_code == 422
    assert client.get(f'/annotated/{huge}').status_code == 422
    for body in ({'status': 'deleted'}, {'status': None}, {}, ['dismissed']):
        assert client.patch(f'/violations/{vid}', json=body).status_code == 422
    assert client.patch(f'/violations/{vid}').status_code == 422
    assert [(r['status'], r['processed']) for r in _rows(client)] == [('needs_review', 0)]


@pytest.mark.parametrize('case', ['no_belt', 'not_visible'])
def test_undo_restores_status_and_the_unreviewed_state(client, case):
    import main

    detections, verdict, _ = CASES[case]
    _scene(client, detections)
    vid = upload(client).json()['violation_id']
    [before] = _rows(client)
    assert (before['status'], before['processed']) == (verdict, 0)
    tracker = main.app.state.tracker

    client.patch(f'/violations/{vid}', json={'status': 'violation'})
    assert not tracker.revise(vid, 'low_confidence', 1.0, lambda: None)  # reviewed
    r = client.patch(f'/violations/{vid}',
                     json={'status': before['status'], 'processed': False})
    assert r.status_code == 200
    assert _rows(client) == [before]  # still waiting for a person

    # a running video job may revise it again
    assert tracker.revise(vid, 'low_confidence', 1.0, lambda: None)
    [row] = _rows(client)
    assert (row['status'], row['processed']) == ('needs_review', 0)


def test_processed_true_is_the_same_as_leaving_it_out(client):
    _scene(client, [])
    vid = upload(client).json()['violation_id']
    r = client.patch(f'/violations/{vid}', json={'status': 'dismissed', 'processed': True})
    assert r.status_code == 200
    assert [(r['status'], r['processed']) for r in _rows(client)] == [('dismissed', 1)]


@pytest.mark.parametrize('processed', [None, 0, 1, 'false', 'true', '', [], {}])
def test_processed_must_be_a_boolean(client, processed):
    _scene(client, [])
    vid = upload(client).json()['violation_id']
    r = client.patch(f'/violations/{vid}',
                     json={'status': 'dismissed', 'processed': processed})
    assert r.status_code == 422
    assert [(r['status'], r['processed']) for r in _rows(client)] == [('needs_review', 0)]


def test_stats_filter_and_exports_agree(client):
    ids = []
    for detections, plate in (([NO_BELT], PLATE), ([NO_BELT], None), ([], None), ([], PLATE)):
        _scene(client, detections, plate=plate)
        ids.append(upload(client).json()['violation_id'])
    for vid in ids[:2]:  # only a person makes a violation
        client.patch(f'/violations/{vid}', json={'status': 'violation'})
    client.patch(f'/violations/{ids[3]}', json={'status': 'dismissed'})

    expected = {'violation': [ids[1], ids[0]], 'needs_review': [ids[2]],
                'dismissed': [ids[3]]}
    for status, wanted in expected.items():
        assert [r['id'] for r in _rows(client, status=status)] == wanted
    assert len(_rows(client)) == 4
    assert [r['id'] for r in _rows(client, status='violation', limit=1)] == [ids[1]]
    stats = client.get('/stats').json()
    assert (stats['violations'], stats['needs_review'], stats['plates_read']) == (2, 1, 2)

    statuses = {r['id']: r['status'] for r in _rows(client)}
    exported = json.loads(client.get('/export').text)
    assert {r['id']: r['status'] for r in exported} == statuses
    text = client.get('/export/csv').text
    assert text.splitlines()[0].endswith(',status,source,video_time,check_type')
    assert {int(r['id']): r['status'] for r in csv.DictReader(io.StringIO(text))} == statuses


@pytest.mark.parametrize('status', ['', 'all', 'Violation', "x' OR 1=1 --"])
def test_status_filter_is_validated(client, status):
    assert client.get('/violations', params={'status': status}).status_code == 422


# ---------- old database ----------

OLD_SCHEMA = '''
    CREATE TABLE violations (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT,
        plate_number TEXT,
        plate_confidence REAL,
        location TEXT,
        image_path TEXT,
        violation_type TEXT,
        processed BOOLEAN DEFAULT 0
    )
'''
OLD_ROWS = [
    (3, '2020-01-01T00:00:00', 'ABC123', 0.9, None, 'ABC123_3.jpg', 'no_seatbelt', 0),
    (42, '2021-02-03T04:05:06', 'XY-9999', 0.25, 'gate', None, 'no_seatbelt', 1),
    (43, None, None, None, None, None, None, None),
]


def test_old_database_is_migrated_without_changing_rows(tmp_path):
    db_path = str(tmp_path / 'violations.db')
    conn = sqlite3.connect(db_path)
    conn.execute(OLD_SCHEMA)
    conn.executemany('INSERT INTO violations VALUES (?, ?, ?, ?, ?, ?, ?, ?)', OLD_ROWS)
    conn.commit()
    conn.close()

    for _ in range(2):  # two restarts
        tracker = ViolationTracker(db_path, str(tmp_path))
        assert tracker.counts() == {'violations': 0, 'needs_review': 3, 'plates_read': 2}
        tracker.conn.close()
        conn = sqlite3.connect(db_path)
        rows = conn.execute('SELECT * FROM violations ORDER BY id').fetchall()
        names = [c[1] for c in conn.execute('PRAGMA table_info(violations)')]
        conn.close()
        assert rows == [(*row, 'needs_review', 'image', None, 'seat_belt')
                        for row in OLD_ROWS]
        assert names.count('status') == 1
        assert names[-4:] == ['status', 'source', 'video_time', 'check_type']

    tracker = ViolationTracker(db_path, str(tmp_path))
    assert tracker.log_violation('ABC123', 0.8) == 44
    tracker.conn.close()


def test_tracker_rejects_an_unknown_status(tmp_path):
    tracker = ViolationTracker(str(tmp_path / 'violations.db'), str(tmp_path))
    with pytest.raises(ValueError):
        tracker.log_violation(None, None, status='maybe')
    with pytest.raises(ValueError):
        tracker.set_status(1, 'maybe')
    assert tracker.get_violations() == []
    tracker.conn.close()


# ---------- evidence image ----------

@pytest.mark.parametrize('reason, text', [
    ('no_seatbelt', 'NO SEAT BELT - CHECK'),
    ('belt_not_visible', 'BELT NOT SEEN - CHECK'),
    ('low_confidence', 'BELT UNCLEAR - CHECK'),
])
def test_evidence_says_what_was_seen_without_plate_or_box(monkeypatch, reason, text):
    written = []
    real = cv2.putText
    monkeypatch.setattr(cv2, 'putText',
                        lambda img, t, *a: written.append(t) or real(img, t, *a))
    image = np.zeros((120, 400, 3), np.uint8)
    out = annotate_violation(image, None, None, None, reason)
    assert written[0] == text and len(written) == 2  # the label and the time
    assert out.any() and not image.any()


def test_evidence_for_an_unread_plate_box(monkeypatch):
    written = []
    monkeypatch.setattr(cv2, 'putText', lambda img, t, *a: written.append(t))
    annotate_violation(cv2.imdecode(np.frombuffer(make_image_bytes(), np.uint8), 1),
                       [2, 2, 20, 10], None, [1, 1, 30, 30])
    assert 'Plate: not read' in written


def test_a_no_belt_case_marks_that_box_and_a_person_can_confirm_it(client, monkeypatch):
    drawn = []
    real = cv2.rectangle
    monkeypatch.setattr(cv2, 'rectangle',
                        lambda img, a, b, *rest: drawn.append((a, b)) or real(img, a, b, *rest))
    _scene(client, [{**BELT, 'person_box': [40, 5, 60, 25], 'confidence': 0.99}, NO_BELT],
           plate=None)
    body = upload(client).json()
    assert (body['verdict'], body['reason']) == ('needs_review', 'no_seatbelt')
    assert body['violation_detected'] is False
    assert drawn == [((1, 1), (30, 30))]
    vid = body['violation_id']
    stats = client.get('/stats').json()
    assert (stats['violations'], stats['needs_review']) == (0, 1)
    assert client.patch(f'/violations/{vid}', json={'status': 'violation'}).status_code == 200
    [row] = _rows(client)
    assert (row['status'], row['violation_type'], row['processed']) == (
        'violation', 'no_seatbelt', 1)
    assert client.get('/stats').json()['violations'] == 1

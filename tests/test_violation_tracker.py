"""Case storage (SQLite) and CSV export."""

import sqlite3

import pytest

from src.violation_tracker import ViolationTracker

HEADER = 'id,time,plate,confidence,location,violation_type,processed,image_name'
CSV_CASES = {
    'missing': None,
    'blank_crlf': b'\r\n',
    'header_only': (HEADER + '\r\n').encode(),
    'other_rows': (HEADER + '\r\n7,2020-01-01T00:00:00,XYZ789,0.9,,no_seatbelt,0,\r\n').encode(),
}


def _seed(tmp_path):
    """Create a DB holding record 42 with an evidence image; return paths."""
    db_path = str(tmp_path / 'violations.db')
    output_dir = tmp_path / 'output'
    output_dir.mkdir()
    ViolationTracker(db_path, str(output_dir)).conn.close()
    conn = sqlite3.connect(db_path)
    conn.execute(
        "INSERT INTO violations (id, timestamp, plate_number, plate_confidence, "
        "image_path, violation_type) VALUES (42, '2020-01-01T00:00:00', 'ABC123', "
        "0.9, 'ABC123.jpg', 'no_seatbelt')")
    conn.commit()
    conn.close()
    image = output_dir / 'ABC123.jpg'
    image.write_bytes(b'evidence-bytes')
    return db_path, output_dir, image


@pytest.mark.parametrize('case', sorted(CSV_CASES))
def test_csv_cannot_delete_records(tmp_path, case):
    db_path, output_dir, image = _seed(tmp_path)
    csv_path = tmp_path / 'violations.csv'
    content = CSV_CASES[case]
    if content is not None:
        csv_path.write_bytes(content)

    for _ in range(2):  # two restarts
        tracker = ViolationTracker(db_path, str(output_dir))
        rows = tracker.get_violations()
        tracker.conn.close()
        assert [r['id'] for r in rows] == [42]
        assert rows[0]['plate_number'] == 'ABC123'
        assert rows[0]['image_path'] == 'ABC123.jpg'

    assert image.read_bytes() == b'evidence-bytes'
    if content is None:
        assert not csv_path.exists()
    else:
        assert csv_path.read_bytes() == content


def test_logging_works_with_blank_csv(tmp_path):
    db_path = str(tmp_path / 'violations.db')
    output_dir = tmp_path / 'output'
    output_dir.mkdir()
    csv_path = tmp_path / 'violations.csv'
    csv_path.write_bytes(b'\r\n')

    tracker = ViolationTracker(db_path, str(output_dir))
    violation_id = tracker.log_violation('XYZ789', 0.8)
    tracker.set_image_name(violation_id, f'XYZ789_{violation_id}.jpg')
    tracker.conn.close()

    tracker = ViolationTracker(db_path, str(output_dir))
    rows = tracker.get_violations()
    tracker.conn.close()
    assert len(rows) == 1
    assert rows[0]['id'] == violation_id
    assert rows[0]['plate_number'] == 'XYZ789'
    assert rows[0]['image_path'] == f'XYZ789_{violation_id}.jpg'
    assert csv_path.read_bytes() == b'\r\n'

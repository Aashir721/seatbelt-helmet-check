"""Store the cases in SQLite and remove their evidence pictures."""

import csv
import io
import os
import sqlite3
import threading
from datetime import datetime

CSV_FIELDS = ['id', 'time', 'plate', 'confidence', 'location',
              'violation_type', 'processed', 'image_name', 'status', 'source',
              'video_time', 'check_type']
STATUSES = ('violation', 'needs_review', 'dismissed')
CHECK_TYPES = ('seat_belt', 'helmet')
# Columns added after the first release. Old rows get the default value.
ADDED_COLUMNS = [('status', "TEXT NOT NULL DEFAULT 'needs_review'"),
                 ('source', "TEXT NOT NULL DEFAULT 'image'"),  # image or video
                 ('video_time', 'REAL'),  # seconds into the video, NULL for images
                 ('check_type', "TEXT NOT NULL DEFAULT 'seat_belt'")]  # or helmet


class ViolationTracker:
    """SQLite-backed storage for seat belt violation records.

    The database is the only store. CSV is only produced on request by
    export_csv(); no CSV file is ever read or written.
    """

    def __init__(self, db_path, output_dir):
        self._lock = threading.Lock()
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._output_dir = output_dir
        self._create_table()

    def _create_table(self):
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS violations (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp TEXT,
                    plate_number TEXT,
                    plate_confidence REAL,
                    location TEXT,
                    image_path TEXT,
                    violation_type TEXT,
                    processed BOOLEAN DEFAULT 0
                )
            ''')
            existing = {row['name'] for row in
                        cursor.execute('PRAGMA table_info(violations)')}
            for name, definition in ADDED_COLUMNS:
                if name not in existing:
                    cursor.execute(f'ALTER TABLE violations ADD COLUMN {name} {definition}')
            self.conn.commit()

    def _remove_evidence(self, violation_id, image_path):
        candidates = []
        if image_path:
            candidates.append(os.path.join(self._output_dir,
                                           os.path.basename(image_path)))
        candidates.append(os.path.join(self._output_dir,
                                       f'violation_{violation_id}.jpg'))
        for p in candidates:
            if os.path.exists(p):
                try:
                    os.remove(p)
                except OSError:
                    pass

    # ---------- Records ----------

    def log_violation(self, plate_number: str, confidence: float,
                      violation_type: str = 'no_seatbelt',
                      status: str = 'needs_review', source: str = 'image',
                      video_time: float | None = None, check_type: str = 'seat_belt'):
        """Log a case to the database. Returns the new record id.

        violation_type holds the reason; status is one of STATUSES.
        """
        if status not in STATUSES:
            raise ValueError(f'Unknown status: {status}')
        if check_type not in CHECK_TYPES:
            raise ValueError(f'Unknown check type: {check_type}')
        with self._lock:
            cursor = self.conn.cursor()
            timestamp = datetime.now().isoformat()
            cursor.execute('''
                INSERT INTO violations (timestamp, plate_number, plate_confidence,
                                       violation_type, status, source, video_time,
                                       check_type)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ''', (timestamp, plate_number, confidence, violation_type, status, source,
                  video_time, check_type))
            self.conn.commit()
            return cursor.lastrowid

    def set_image_name(self, violation_id: int, image_name: str):
        """Record the evidence image filename for a violation."""
        with self._lock:
            self.conn.execute('UPDATE violations SET image_path = ? WHERE id = ?',
                              (image_name, violation_id))
            self.conn.commit()

    def revise(self, violation_id: int, violation_type: str, video_time: float,
               write_evidence):
        """Turn an unreviewed case into needs_review, keeping its id.

        write_evidence() writes the new image and returns its name, or None to
        keep the old one; it must not call this tracker. It runs under the lock,
        so a review or delete cannot come in between. Returns False, changing
        nothing, if the case was reviewed or deleted.
        """
        with self._lock:
            if not self.conn.execute(
                    'SELECT 1 FROM violations WHERE id = ? AND processed = 0',
                    (violation_id,)).fetchone():
                return False
            self.conn.execute(
                "UPDATE violations SET status = 'needs_review', violation_type = ?, "
                'video_time = ?, image_path = COALESCE(?, image_path) WHERE id = ?',
                (violation_type, video_time, write_evidence(), violation_id))
            self.conn.commit()
            return True

    def set_status(self, violation_id: int, status: str, processed: bool = True):
        """Record a person's review. Returns False if the id does not exist.

        processed=False takes a review back: the case counts as unreviewed again.
        """
        if status not in STATUSES:
            raise ValueError(f'Unknown status: {status}')
        with self._lock:
            cursor = self.conn.execute(
                'UPDATE violations SET status = ?, processed = ? WHERE id = ?',
                (status, int(processed), violation_id))
            self.conn.commit()
            return cursor.rowcount > 0

    def get_by_id(self, violation_id: int):
        """Fetch a single violation record or None."""
        with self._lock:
            row = self.conn.execute('SELECT * FROM violations WHERE id = ?',
                                    (violation_id,)).fetchone()
            return dict(row) if row else None

    def get_violations(self, limit: int = 100, status=None, check_type=None):
        """Retrieve recent cases (newest first). A negative limit means all;
        status and check_type, if given, keep only those cases."""
        with self._lock:
            cursor = self.conn.cursor()
            cursor.execute('''
                SELECT * FROM violations
                WHERE (? IS NULL OR status = ?) AND (? IS NULL OR check_type = ?)
                ORDER BY timestamp DESC, id DESC
                LIMIT ?
            ''', (status, status, check_type, check_type, limit))
            return [dict(row) for row in cursor.fetchall()]

    def counts(self):
        """Return counts: status 'violation', status 'needs_review' and records
        with a plate."""
        with self._lock:
            row = self.conn.execute('''
                SELECT COUNT(CASE WHEN status = 'violation' THEN 1 END) AS violations,
                       COUNT(CASE WHEN status = 'needs_review' THEN 1 END) AS needs_review,
                       COUNT(NULLIF(plate_number, '')) AS plates_read
                FROM violations
            ''').fetchone()
            return dict(row)

    def delete_by_id(self, violation_id: int):
        """Delete a violation and its evidence image."""
        with self._lock:
            row = self.conn.execute('SELECT id, image_path FROM violations WHERE id = ?',
                                    (violation_id,)).fetchone()
            if not row:
                return False
            self.conn.execute('DELETE FROM violations WHERE id = ?', (violation_id,))
            self.conn.commit()
            self._remove_evidence(violation_id, row['image_path'])
            return True

    def delete_all(self):
        """Delete all violations and all evidence images."""
        with self._lock:
            rows = self.conn.execute('SELECT id, image_path FROM violations').fetchall()
            self.conn.execute('DELETE FROM violations')
            self.conn.commit()
            removed = 0
            for r in rows:
                self._remove_evidence(r['id'], r['image_path'])
                removed += 1
            return removed

    def export_csv(self):
        """Return all violations as CSV text (built in memory, nothing is written).

        Text starting with =, +, -, @, tab or CR is prefixed with ' so
        spreadsheet programs do not run it as a formula.
        """
        def safe(value):
            if value is None:
                return ''
            if isinstance(value, str) and value.startswith(('=', '+', '-', '@', '\t', '\r')):
                return "'" + value
            return value

        out = io.StringIO()
        writer = csv.DictWriter(out, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for r in self.get_violations(limit=-1):
            writer.writerow({
                'id': r['id'],
                'time': safe(r['timestamp']),
                'plate': safe(r['plate_number']),
                'confidence': safe(r['plate_confidence']),
                'location': safe(r['location']),
                'violation_type': safe(r['violation_type']),
                'processed': int(r['processed'] or 0),
                'image_name': safe(r['image_path']),
                'status': safe(r['status']),
                'source': safe(r['source']),
                'video_time': safe(r['video_time']),
                'check_type': safe(r['check_type']),
            })
        return out.getvalue()

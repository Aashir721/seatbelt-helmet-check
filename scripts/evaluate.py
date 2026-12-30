"""How often is the app right? Run the checks on your own labelled photos.

1. Put photos in datasets/eval (that folder is not in git).
2. python scripts/evaluate.py --make-labels    (writes datasets/eval/labels.csv)
3. Fill in the table in Excel and save it as CSV.
4. python scripts/evaluate.py

The verdicts come from the same functions as POST /detect (main.py). Nothing is
saved: no case, no evidence image, no database row. See python scripts/evaluate.py -h.
"""
import argparse
import contextlib
import csv
import hashlib
import io
import json
import logging
import math
import os
import subprocess
import sys
import tempfile
import time
import warnings
from datetime import date
from functools import partial
from typing import NamedTuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import main
from src.detector import NO_BELT_STATUS, car_scene
from src.helmet import NO_HELMET_STATUS, make_scene
from src.utils import decode_image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA = os.path.join(ROOT, 'datasets', 'eval')
LABELS_NAME = 'labels.csv'
COLUMNS = ('file', 'belt', 'helmet', 'plate')
IMAGE_TYPES = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
VALUES = {'belt': ('worn', 'not_worn', 'not_visible', 'no_vehicle'),
          'helmet': ('all', 'missing', 'not_visible', 'no_rider')}
CHECKS = {'seat_belt': 'belt', 'helmet': 'helmet'}  # check -> label column
CHECK_NAMES = {'seat_belt': 'Seat belt', 'helmet': 'Helmet'}
VERDICTS = {
    'seat_belt': ('belt_found', 'no_vehicle', 'needs_review', 'violation'),
    'helmet': ('helmet_found', 'no_vehicle', 'needs_review', 'violation'),
}
# The results that are not listed as mistakes, for each label
ACCEPTED = {
    'seat_belt': {'worn': ('belt_found',), 'not_worn': ('violation', 'needs_review'),
                  'not_visible': ('needs_review',), 'no_vehicle': ('no_vehicle',)},
    'helmet': {'all': ('helmet_found',), 'missing': ('violation', 'needs_review'),
               'not_visible': ('needs_review',), 'no_rider': ('no_vehicle',)},
}
MOTORCYCLE_LABELS = ('all', 'missing', 'not_visible')  # helmet labels with a rider
MISTAKES_HEADER = ['file', 'check', 'expected', 'got']
FORMULA_STARTS = ('=', '+', '-', '@', '\t')  # Excel would run such a cell
RENAME = ('its name starts or ends with a space, or starts with = + - @ '
          '(Excel would read that as a formula)')
FEW = 30
Z = 1.96  # 95%
CLOSING = (
    'These numbers describe only these photos.',
    'Photos from one video or one place are not independent of each other.',
    'Never tune the app on the photos you test it with.',
)


class Problem(Exception):
    """A mistake the user can fix; the message says how."""


class Label(NamedTuple):
    row: int      # as Excel numbers it (the column titles are row 1)
    name: str     # the file cell
    path: str
    belt: str
    helmet: str
    plate: str    # '', 'unreadable' or the plate without spaces and dashes


# ---------- the table ----------

def _plate_key(text):
    return ''.join((text or '').upper().split()).replace('-', '')


def _file_key(data_dir, name):
    """The same file written two ways gives the same key."""
    return os.path.normcase(os.path.realpath(os.path.join(data_dir, name)))


def _inside(path, folder):
    path, folder = (os.path.normcase(os.path.realpath(p)) for p in (path, folder))
    return path == folder or path.startswith(folder.rstrip(os.sep) + os.sep)


def _read_table(data):
    """(column titles, delimiter, [(row number, cells)]) from the file's bytes."""
    try:
        text = data.decode('utf-8-sig')
    except UnicodeDecodeError:
        raise Problem(f'{LABELS_NAME} is not UTF-8 text. In Excel use "Save As" and '
                      'choose "CSV UTF-8".') from None
    first = next(iter(text.splitlines()), '')
    delimiter = ';' if first.count(';') > first.count(',') else ','
    try:
        records = list(csv.reader(io.StringIO(text, newline=''), delimiter=delimiter,
                                  strict=True))
    except csv.Error:
        raise Problem(f'{LABELS_NAME} could not be read as a table. Open it in Excel '
                      'and save it again as CSV.') from None
    header = [cell.strip().lower() for cell in records[0]] if records else []
    missing = [name for name in COLUMNS if header.count(name) != 1]
    if missing:
        raise Problem(f'{LABELS_NAME}, row 1: each of these column titles is needed '
                      f'once: {", ".join(missing)}')
    return header, delimiter, [(number, cells) for number, cells in enumerate(records[1:], 2)
                               if any(cell.strip() for cell in cells)]


def _needs_renaming(name):
    return (name.startswith(FORMULA_STARTS)
            or any(part != part.strip() for part in name.split('/')))


def load_labels(data_dir):
    """The rows of labels.csv. Every bad row is named before anything is run."""
    try:
        with open(os.path.join(data_dir, LABELS_NAME), 'rb') as handle:
            data = handle.read()
    except FileNotFoundError:
        raise Problem(f'There is no {LABELS_NAME} in the photo folder. '
                      'Run: python scripts/evaluate.py --make-labels') from None
    header, _, rows = _read_table(data)
    labels, errors, seen = [], [], {}
    for number, cells in rows:
        def bad(message, number=number):
            errors.append(f'Row {number}: {message}')

        raw = dict(zip(header, cells)).get('file', '')
        cells = [c.strip() for c in cells]
        if any(cells[len(header):]):
            bad('there are more cells than column titles')
        cell = dict(zip(header, cells + [''] * len(header)))
        values = {}
        for column, allowed in VALUES.items():
            value = '_'.join(cell.get(column, '').lower().replace('-', ' ').split())
            if value and value not in allowed:
                bad(f'unknown value in column "{column}". Use one of: '
                    f'{", ".join(allowed)}, or leave it empty')
            values[column] = value
        plate = cell.get('plate', '')
        if plate:
            plate = 'unreadable' if plate.lower() == 'unreadable' else _plate_key(plate)
            if not plate:
                bad('the plate cell has no letters or numbers')
        name = cell.get('file', '')
        if not name:
            bad('the file cell is empty')
            continue
        # spaces typed around a name are ignored; spaces that are part of it are not
        if (raw != name and not os.path.exists(os.path.join(data_dir, name))
                and os.path.isfile(os.path.join(data_dir, raw))):
            name = raw
        if _needs_renaming(name):
            bad(f'rename this photo: {RENAME}')
            continue
        path = os.path.join(data_dir, name)
        try:
            key = _file_key(data_dir, name)
            if not _inside(path, data_dir):
                bad('the file is outside the photo folder')
                continue
            if not os.path.isfile(path):
                bad('the file in column "file" is not in the photo folder')
                continue
        except (OSError, ValueError):
            bad('the file cell is not a usable file name')
            continue
        if key in seen:
            bad(f'the same photo is already in row {seen[key]}')
        seen.setdefault(key, number)
        labels.append(Label(number, name, path, values['belt'], values['helmet'], plate))
    if errors:
        raise Problem('\n'.join([f'Please fix {LABELS_NAME}:', *errors]))
    return labels


def _list_images(data_dir):
    """(photos as paths relative to the folder, number of other files, number of
    photos that must be renamed first). Folder links are not followed."""
    images, others, awkward, seen = [], 0, 0, set()
    for folder, subfolders, files in os.walk(data_dir):
        subfolders[:] = sorted(
            name for name in subfolders
            if not os.path.islink(os.path.join(folder, name))
            and not os.path.isjunction(os.path.join(folder, name)))
        for name in sorted(files):
            path = os.path.join(folder, name)
            relative = os.path.relpath(path, data_dir).replace(os.sep, '/')
            if name.lower().endswith(IMAGE_TYPES) and _inside(path, data_dir):
                key = _file_key(data_dir, relative)
                if _needs_renaming(relative):
                    awkward += 1
                elif key not in seen:
                    images.append(relative)
                seen.add(key)
            elif relative != LABELS_NAME:
                others += 1
    return images, others, awkward


def make_labels(data_dir):
    """Add a row for every new photo. Existing bytes are never rewritten."""
    if not os.path.isdir(data_dir):
        raise Problem(f'The photo folder does not exist: {data_dir}\n'
                      'Create it, put your photos in it and run this again.')
    path = os.path.join(data_dir, LABELS_NAME)
    try:
        with open(path, 'rb') as handle:
            data = handle.read()
    except FileNotFoundError:
        data = None
    empty = data is None or not data.removeprefix(b'\xef\xbb\xbf').strip()
    header, delimiter, rows = list(COLUMNS), ',', []
    if not empty:
        header, delimiter, rows = _read_table(data)
    column = header.index('file')
    listed = {_file_key(data_dir, cells[column].strip()) for _, cells in rows
              if column < len(cells) and cells[column].strip()}
    images, others, awkward = _list_images(data_dir)
    new = [name for name in images if _file_key(data_dir, name) not in listed]

    out = io.StringIO()
    writer = csv.writer(out, delimiter=delimiter)
    if empty:
        writer.writerow(header)
    elif new and not data.endswith((b'\n', b'\r')):
        out.write('\r\n')
    for name in new:
        writer.writerow([name if title == 'file' else '' for title in header])
    if empty or new:
        # 'x' never replaces a file, 'a' only adds at the end
        mode = 'xb' if data is None else 'wb' if empty else 'ab'
        with open(path, mode) as handle:
            handle.write(out.getvalue().encode('utf-8-sig' if empty else 'utf-8'))
    print(f'Photos found: {len(images)}. Rows added to {LABELS_NAME}: {len(new)}. '
          f'Rows already there: {len(rows)}.')
    if awkward:
        print(f'{awkward} photo(s) were not added. Rename them and run this again: '
              f'{RENAME}. Such names usually sort first in the folder.')
    if others:
        print(f'{others} other file(s) were not listed (photos must be '
              f'{", ".join(IMAGE_TYPES)}).')


# ---------- where results may be written ----------

def _git_ignores(path):
    """True only if git says the project's ignore rules cover this path.

    An empty repository made for this question reads the project's .gitignore
    files without opening its .git folder or needing any git setting.
    """
    root = os.path.realpath(ROOT)
    try:
        with tempfile.TemporaryDirectory(prefix='.ignorecheck-',
                                         dir=os.path.dirname(path)) as repo:
            subprocess.run(['git', 'init', '-q', '--bare', '--template=', repo],
                           check=True, capture_output=True)
            answer = subprocess.run(
                ['git', f'--git-dir={repo}', f'--work-tree={root}', '-c', 'core.bare=false',
                 'check-ignore', '-q', '--no-index', '--', os.path.relpath(path, root)],
                cwd=root, capture_output=True, check=False)
    except (OSError, subprocess.SubprocessError):
        return False
    return answer.returncode == 0


def _our_file(path, kind):
    """Was this file written by evaluate.py (so it may be replaced)?"""
    try:
        with open(path, encoding='utf-8-sig', newline='') as handle:
            if kind == 'json':
                return json.load(handle).get('tool') == 'evaluate.py'
            return next(csv.reader(handle), None) == MISTAKES_HEADER
    except (OSError, ValueError, AttributeError, csv.Error):
        return False


def _temp_beside(path):
    """A new file in the target's folder; its name ends like the target's, so the
    same ignore rules cover it."""
    return tempfile.mkstemp(prefix='.writing-', suffix='-' + os.path.basename(path),
                            dir=os.path.dirname(path))


def _write_whole(path, text, encoding):
    """Write beside the target, then swap: an earlier file survives until then."""
    handle, temp = _temp_beside(path)
    try:
        with open(handle, 'w', encoding=encoding, newline='') as out:
            out.write(text)
        os.replace(temp, path)
    finally:
        with contextlib.suppress(FileNotFoundError):
            os.remove(temp)


def check_output(path, kind):
    """Refuse, before any work, a place where results must not be written."""
    option = f'--{kind}'
    if ':' in os.path.splitdrive(os.path.abspath(path))[1]:
        raise Problem(f'{option}: the file name must not contain ":"')
    path = os.path.realpath(path)
    endings = ('.json',) if kind == 'json' else ('.csv', '.txt')
    if not path.lower().endswith(endings):
        raise Problem(f'{option}: the file name must end in {" or ".join(endings)}')
    name = os.path.basename(path).lower()
    protected = [os.path.join(base, folder) for base in (ROOT, os.getcwd())
                 for folder in (main.OUTPUT_DIR, main.UPLOAD_DIR)]
    if (name == LABELS_NAME or name.startswith('violations.')
            or any(_inside(path, folder) for folder in protected)):
        raise Problem(f'{option}: that file or folder belongs to the app or to your '
                      'labels. Choose another name.')
    if not os.path.isdir(os.path.dirname(path)):
        raise Problem(f'{option}: the folder for that file does not exist')
    try:  # now, not after a long run
        if os.path.exists(path):
            with open(path, 'ab'):  # adds nothing
                pass
        handle, probe = _temp_beside(path)
        os.close(handle)
        os.remove(probe)
    except OSError:
        raise Problem(f'{option}: that file cannot be written. Close it in Excel and '
                      'try again.') from None
    if os.path.exists(path) and not _our_file(path, kind):
        raise Problem(f'{option}: that file exists and was not written by evaluate.py. '
                      'Choose another name.')
    if kind == 'mistakes' and _inside(path, ROOT) and not _git_ignores(path):
        raise Problem('--mistakes: git would not ignore that file, and it lists your '
                      'photo names. Save it in datasets/ or outside the project.')
    return path


# ---------- running the checks ----------

def _load_photo(path):
    """The picture as /detect would decode it; ValueError if the app would refuse it."""
    if os.path.getsize(path) > main.MAX_UPLOAD_MB * 1024 * 1024:
        raise ValueError('too large for the app')
    with open(path, 'rb') as handle:
        return decode_image(handle.read())


@contextlib.contextmanager
def _quiet():
    """Libraries and the app print tracebacks, warnings and paths; the report says
    what failed in its own words."""
    previous = logging.root.manager.disable
    with warnings.catch_warnings(), contextlib.redirect_stderr(io.StringIO()):
        warnings.simplefilter('ignore')
        logging.disable(logging.CRITICAL)
        try:
            yield
        finally:
            logging.disable(previous)


def _motorcycle_scene(image):
    """Motorcycles and no car, bus or truck."""
    with main.MODEL_LOCK:
        found = main.app.state.detector.find_in_photo(image)
    names = {vehicle['class_name'] for vehicle in found}
    return 'motorcycle' in names and not names & {'car', 'bus', 'truck'}


def _read_labelled_plate(image, label):
    """Read the plate the way the app would for this kind of photo."""
    motorcycle = label.belt in ('', 'no_vehicle') and (
        label.helmet in MOTORCYCLE_LABELS
        or (not label.helmet and _motorcycle_scene(image)))
    if motorcycle:
        way = 'motorcycle'
        bikes, people, riders, cars = main._find_motorcycles(image)
        if len(bikes) > 1:
            return {'left_out': True}
        info, warnings = None, []
        if bikes:
            info, warnings = main._read_own_plate(
                make_scene(image, bikes[0], riders[0], [], people, [], cars))
    else:
        _, cars, checked, bikes = main._find_cars(image)
        if len(checked) > 1:
            return {'left_out': True, 'of': 'cars'}
        way = 'car' if checked else 'whole'
        if checked:
            info, warnings = main._read_own_plate(car_scene(
                image, checked[0], [c for c in cars if c != checked[0]], bikes))
        else:
            info, warnings = main._read_plate(image)
    stored = main._plate_text(info)  # what the database would get
    return {'left_out': False, 'way': way,
            'read': _plate_key(stored), 'failed': bool(warnings),
            'shown_only': not stored and bool((info or {}).get('plate_text'))}


def _verdict(image, check):
    decide = main._check_belts if check == 'seat_belt' else main._check_helmets
    answer = decide(image, save=False)
    return answer['verdict'], answer['reason']


def _check_photo(image, label, checks):
    """One answer per labelled check; a crash in one keeps the others."""
    jobs = {check: partial(_verdict, image, check) for check in checks
            if getattr(label, CHECKS[check])}
    if label.plate:
        jobs['plate'] = partial(_read_labelled_plate, image, label)
    result = {}
    for name, job in jobs.items():
        try:
            with _quiet():
                result[name] = job()
        except Exception as error:  # noqa: BLE001 - keep the other answers
            result.setdefault('failed', []).append(name)
            print(f'  Row {label.row}: the check failed ({type(error).__name__}): {name}')
    if result.get('plate', {}).get('failed'):
        print(f'  Row {label.row}: the plate reader crashed')
    return result


def run_photos(labels, checks):
    """([(label, result)], interrupted). A result holds the answers (and under
    'failed' the checks that crashed), or {'error': 'unreadable'}."""
    done = []
    try:
        for number, label in enumerate(labels, 1):
            print(f'Photo {number} of {len(labels)}', flush=True)
            start = time.perf_counter()
            try:
                image = _load_photo(label.path)
            except (OSError, ValueError):
                print(f'  Row {label.row}: this photo could not be read')
                done.append((label, {'error': 'unreadable'}))
                continue
            result = _check_photo(image, label, checks)
            if 'failed' not in result:
                result['seconds'] = time.perf_counter() - start
            done.append((label, result))
    except KeyboardInterrupt:
        print('Stopped by you.')
        return done, True
    return done, False


# ---------- the numbers ----------

def wilson(x, n):
    """The 95% Wilson interval for x of n, as two fractions."""
    share, z2 = x / n, Z * Z
    centre = share + z2 / (2 * n)
    spread = Z * math.sqrt(share * (1 - share) / n + z2 / (4 * n * n))
    return (max(0.0, (centre - spread) / (1 + z2 / n)),
            min(1.0, (centre + spread) / (1 + z2 / n)))


def rate(x, n):
    if not n:
        return {'x': x, 'n': n, 'percent': None, 'low': None, 'high': None,
                'note': 'no photos with this label'}
    low, high = wilson(x, n)
    return {'x': x, 'n': n, 'percent': round(100 * x / n, 1),
            'low': round(100 * low, 1), 'high': round(100 * high, 1),
            'note': 'too few photos to trust this number' if n < FEW else None}


def summarise_check(check, done):
    """(table of label x result, the headline rates)."""
    column = CHECKS[check]
    table = {expected: dict.fromkeys(VERDICTS[check], 0) for expected in VALUES[column]}
    for label, result in done:
        if check in result:
            table[getattr(label, column)][result[check][0]] += 1
    found = VERDICTS[check][0]
    passed = 'belt found' if check == 'seat_belt' else 'helmet found'
    bad, good = ('not_worn', 'worn') if check == 'seat_belt' else ('missing', 'all')
    headline, unchecked = {}, {}
    for key, value, names in (
            ('without', bad, (('not_flagged_at_all', (found, 'no_vehicle')),
                              (f'passed_as_{found}', (found,)),
                              ('said_nothing_to_check', ('no_vehicle',)),
                              ('sent_to_a_person', ('needs_review',)),
                              ('marked_violation', ('violation',)))),
            ('wearing', good, (('false_alarm_marked_violation', ('violation',)),
                               ('extra_work_sent_to_a_person', ('needs_review',)),
                               ('said_nothing_to_check', ('no_vehicle',)),
                               (found, (found,))))):
        total = sum(table[value].values())
        headline[key] = {name: rate(sum(table[value][v] for v in verdicts), total)
                         for name, verdicts in names}
        unchecked[key] = sum(getattr(label, column) == value and check not in result
                             for label, result in done)
    note = None
    if check == 'seat_belt':
        note = ('A photo gets the answer of its most serious vehicle, and one clear '
                'belt makes a vehicle "belt found". The detections do not say whose '
                'it was, so passes caused by another person\'s belt cannot be '
                'counted apart. Vehicles too far away to check are not judged.')
        if NO_BELT_STATUS == 'needs_review':
            note += (' The app does not mark a seat belt violation by itself: a "no '
                     'belt" box is sent to a person.')
    elif NO_HELMET_STATUS == 'needs_review':
        note = ('The app does not mark a helmet violation by itself: a bare head is '
                'sent to a person.')
    return {'table': table, 'passed_word': passed, 'results': headline,
            'could_not_check': unchecked, 'note': note}


def summarise_plates(done):
    plates = [(label, result['plate']) for label, result in done if 'plate' in result]
    readable = [(label.plate, p) for label, p in plates
                if not p['left_out'] and label.plate != 'unreadable']
    unreadable = [p for label, p in plates
                  if not p['left_out'] and label.plate == 'unreadable']
    n = len(readable)
    ways = [p['way'] for _, p in plates if not p['left_out']]
    return {
        'read_from_a_motorcycle': ways.count('motorcycle'),
        'read_from_one_car': ways.count('car'),
        'read_from_the_whole_picture': ways.count('whole'),
        'could_not_check': sum(bool(label.plate) and 'plate' not in result
                               for label, result in done),
        'readable': {
            'exactly_right': rate(sum(p['read'] == want for want, p in readable), n),
            'read_wrong': rate(sum(bool(p['read']) and p['read'] != want
                                   for want, p in readable), n),
            'not_read': rate(sum(not p['read'] for _, p in readable), n),
        },
        'unreadable': {'invented_text': rate(sum(bool(p['read']) for p in unreadable),
                                             len(unreadable))},
        'left_out_several_motorcycles': sum(p['left_out'] and 'of' not in p
                                            for _, p in plates),
        'left_out_several_cars': sum(p.get('of') == 'cars' for _, p in plates),
        'shown_but_not_stored': sum(p.get('shown_only', False) for _, p in plates),
        'reader_failed': sum(p.get('failed', False) for _, p in plates),
    }


def find_mistakes(done, checks):
    """Rows for --mistakes: never any plate text."""
    rows = []
    for label, result in done:
        if 'error' in result:
            rows.append([label.name, 'photo', 'a result', 'could not be read'])
            continue
        for name in result.get('failed', []):
            if name == 'plate':
                expected = 'unreadable' if label.plate == 'unreadable' else 'readable'
            else:
                expected = getattr(label, CHECKS[name])
            rows.append([label.name, name, expected, 'the check failed'])
        for check in checks:
            expected = getattr(label, CHECKS[check])
            if check not in result:
                continue
            verdict, reason = result[check]
            if verdict not in ACCEPTED[check][expected]:
                got = f'{verdict} ({reason})' if reason else verdict
                rows.append([label.name, check, expected, got])
        plate = result.get('plate')
        if not plate or plate['left_out']:
            continue
        if label.plate == 'unreadable':
            if plate['read']:
                rows.append([label.name, 'plate', 'unreadable', 'invented text'])
        elif plate['read'] != label.plate:
            rows.append([label.name, 'plate', 'readable',
                         'read wrong' if plate['read'] else 'not read'])
    return rows


def label_counts(labels):
    counts = {column: {value: sum(getattr(label, column) == value for label in labels)
                       for value in values}
              for column, values in VALUES.items()}
    unreadable = sum(label.plate == 'unreadable' for label in labels)
    counts['plate'] = {'readable': sum(bool(label.plate) for label in labels) - unreadable,
                       'unreadable': unreadable}
    return counts


def model_info(path):
    info = {'file': os.path.basename(path), 'sha256': None, 'size_bytes': None}
    if os.path.isfile(path):
        digest = hashlib.sha256()
        with open(path, 'rb') as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b''):
                digest.update(chunk)
        info.update(sha256=digest.hexdigest()[:12], size_bytes=os.path.getsize(path))
    return info


# ---------- the report ----------

def _rate_text(r):
    if not r['n']:
        return r['note']

    def pct(value):
        return '100%' if value == 100 else f'{value:.1f}%'
    text = (f'{r["x"]} of {r["n"]}, {pct(r["percent"])} '
            f'(95% range {pct(r["low"])} to {pct(r["high"])})')
    return f'{text} - {r["note"]}' if r['note'] else text


def _headline(rates, which, unchecked):
    total = next(iter(rates.values()))['n']
    more = f' ({unchecked} more could not be checked)' if unchecked else ''
    return f'Of {total} photos {which}{more}:'


def format_report(report):
    out = []
    add = out.append
    if not report['complete']:
        add(f'*** INCOMPLETE: stopped after {report["photos_done"]} of '
            f'{report["photos_total"]} photos. These are not the full results. ***')
    add('')
    add(f'ACCURACY REPORT, {report["date"]}')
    add('')
    add('Models used:')
    for role, info in report['models'].items():
        details = (f'SHA-256 {info["sha256"]}, {info["size_bytes"]} bytes'
                   if info['sha256'] else 'file not found')
        add(f'  {role}: {info["file"]}, {details}')
    add('')
    add('Photos per label:')
    for column, counts in report['label_counts'].items():
        add(f'  {column}: ' + ', '.join(f'{name} {n}' for name, n in counts.items()))
    for note in report['notes']:
        add(f'Note: {note}')

    for check in report['checks']:
        summary = report[check]
        verdicts = VERDICTS[check]
        add('')
        add(f'{CHECK_NAMES[check].upper()}: what you labelled (down) and what the app '
            'said (across)')
        add(' ' * 14 + ''.join(f'{v:>14}' for v in verdicts))
        for expected, row in summary['table'].items():
            add(f'{expected:<14}' + ''.join(f'{row[v]:>14}' for v in verdicts))
        thing = 'belt' if check == 'seat_belt' else 'helmet'
        results = summary['results']
        without = results['without']
        add('')
        add(_headline(without, f'with someone without a {thing}',
                      summary['could_not_check']['without']))
        for name, value in without.items():
            key = ('   <-- KEY NUMBER: passed as fine'
                   if name == 'not_flagged_at_all' else '')
            part = name.startswith(('passed_as_', 'said_nothing'))
            words = (f'passed as "{summary["passed_word"]}"'
                     if name.startswith('passed_as_') else name.replace('_', ' '))
            add(f'{"    " if part else "  "}{words}: {_rate_text(value)}{key}')
        add(_headline(results['wearing'], 'where all wear one',
                      summary['could_not_check']['wearing']))
        for name, value in results['wearing'].items():
            words = (summary['passed_word'] if name.endswith('_found')
                     else name.replace('_', ' '))
            add(f'  {words}: {_rate_text(value)}')
        if summary['note']:
            add(summary['note'])

    plates = report['plates']
    add('')
    add('PLATES (every labelled plate is read here; the app reads plates only for '
        'flagged cases)')
    add(f'Read from a motorcycle: {plates["read_from_a_motorcycle"]}. Read from one '
        f'car: {plates["read_from_one_car"]}. Read from the whole picture: '
        f'{plates["read_from_the_whole_picture"]}.')
    if plates['could_not_check']:
        add(f'{plates["could_not_check"]} more labelled plate(s) could not be checked.')
    add(f'Of {plates["readable"]["exactly_right"]["n"]} readable plates:')
    for name, value in plates['readable'].items():
        add(f'  {name.replace("_", " ")}: {_rate_text(value)}')
    add(f'Of {plates["unreadable"]["invented_text"]["n"]} unreadable plates:')
    add(f'  invented text: {_rate_text(plates["unreadable"]["invented_text"])}')
    add('Right and wrong are judged on what the app would store: spaces and dashes are '
        'ignored, and text that is not certain enough to be stored counts as not read.')
    if plates['shown_but_not_stored']:
        add(f'On {plates["shown_but_not_stored"]} photo(s) the app would still show '
            'such uncertain text on screen.')
    if plates['left_out_several_motorcycles']:
        add(f'{plates["left_out_several_motorcycles"]} plate label(s) left out: the '
            'photo has several motorcycles, so it is not known which plate was meant.')
    if plates['left_out_several_cars']:
        add(f'{plates["left_out_several_cars"]} plate label(s) left out: the photo has '
            'several cars, buses or trucks, so it is not known which plate was meant.')
    if plates['reader_failed']:
        add(f'The plate reader crashed on {plates["reader_failed"]} photo(s).')

    add('')
    timing = report['time']
    if timing['photos']:
        add(f'Time per photo: average {timing["average_seconds"]} s, slowest '
            f'{timing["slowest_seconds"]} s ({timing["photos"]} photos, including plate '
            'reading; the first one can include starting the text reader).')
    else:
        add('Time per photo: no photo was checked.')
    errors = report['could_not_check']
    add(f'Photos that could not be read: {errors["unreadable_image"]}. Photos where the '
        f'check failed: {errors["check_failed"]}. The missing answers are left out of the '
        'numbers.')
    add('')
    out.extend(CLOSING)
    return '\n'.join(out)


def build_report(labels, todo, done, interrupted, checks, models, notes):
    seconds = [result['seconds'] for _, result in done if 'seconds' in result]
    report = {
        'tool': 'evaluate.py',
        'date': date.today().isoformat(),
        'complete': not interrupted,
        'photos_done': len(done),
        'photos_total': len(todo),
        'checks': checks,
        'models': models,
        'label_counts': label_counts(labels),
        'notes': notes,
        **{check: summarise_check(check, done) for check in checks},
        'plates': summarise_plates(done),
        'time': {'photos': len(seconds),
                 'average_seconds': (round(sum(seconds) / len(seconds), 2)
                                     if seconds else None),
                 'slowest_seconds': round(max(seconds), 2) if seconds else None},
        'could_not_check': {
            'unreadable_image': sum(r.get('error') == 'unreadable' for _, r in done),
            'check_failed': sum('failed' in r for _, r in done)},
        'limits': list(CLOSING),
    }
    return report


def evaluate(data_dir, check=None, json_path=None, mistakes_path=None):
    """Run the checks and print the report. Returns the exit code."""
    if json_path:
        json_path = check_output(json_path, 'json')
    if mistakes_path:
        mistakes_path = check_output(mistakes_path, 'mistakes')
    labels = load_labels(data_dir)
    if not any(label.belt or label.helmet or label.plate for label in labels):
        raise Problem(f'No labels are filled in yet. Open {LABELS_NAME} in Excel, fill '
                      'the belt, helmet or plate columns and save it.')
    if check is None:
        checks = [name for name, column in CHECKS.items()
                  if any(getattr(label, column) for label in labels)]
    else:
        checks = list(CHECKS) if check == 'both' else [check]

    print('Loading the models...', flush=True)
    notes = []
    try:
        with _quiet(), contextlib.redirect_stdout(io.StringIO()):  # prints model paths
            detector, plates = main.load_models()
            helmet, reason = (main.load_helmet() if 'helmet' in checks
                              else (None, None))
    except FileNotFoundError:  # main's own "model not found" message
        raise
    except Exception as error:  # noqa: BLE001 - no traceback for the user
        raise Problem('The models could not be loaded '
                      f'({type(error).__name__}).') from None
    if 'helmet' in checks and helmet is None:
        if check == 'helmet':
            raise Problem(f'The helmet check cannot run. {reason}')
        checks.remove('helmet')
        notes.append(f'The helmet check was not run. {reason}')
        print(notes[-1])
    main.app.state.detector, main.app.state.plates = detector, plates
    main.app.state.helmet, main.app.state.helmet_reason = helmet, reason

    models = {'seat belt': model_info(main.SEATBELT_MODEL),
              'plate': model_info(main.PLATE_MODEL),
              'vehicles': model_info(main.GATE_MODEL)}
    if helmet is not None:
        models['helmet'] = model_info(main.HELMET_MODEL)
        for name, path in (('second helmet', main.HELMET_SECOND_MODEL),
                           ('rider classifier', main.HELMET_CLASSIFIER)):
            if path:
                models[name] = model_info(path)

    todo = [label for label in labels
            if label.plate or any(getattr(label, CHECKS[c]) for c in checks)]
    images, _, awkward = _list_images(data_dir)
    if awkward:
        notes.append(f'{awkward} photo(s) in the folder were not checked. Rename them: '
                     f'{RENAME}.')
    unlisted = ({_file_key(data_dir, name) for name in images}
                - {_file_key(data_dir, label.name) for label in labels})
    if unlisted:
        notes.append(f'{len(unlisted)} photo(s) in the folder are not in {LABELS_NAME} '
                     'and were not checked. Run --make-labels to add them.')
    done, interrupted = run_photos(todo, checks)

    report = build_report(labels, todo, done, interrupted, checks, models, notes)
    print(format_report(report))
    if json_path:
        _write_whole(json_path, json.dumps(report, indent=2), 'utf-8')
        print('Totals written to the --json file.')
    if mistakes_path:
        out = io.StringIO()
        writer = csv.writer(out)
        writer.writerow(MISTAKES_HEADER)
        writer.writerows(find_mistakes(done, checks))
        if interrupted:
            writer.writerow(['', 'INCOMPLETE', 'the run was stopped', ''])
        _write_whole(mistakes_path, out.getvalue(), 'utf-8-sig')
        print('Mistakes written to the --mistakes file. It names your photos: '
              'do not share it.')
    return 1 if interrupted or report['could_not_check']['check_failed'] else 0


def cli(argv=None):
    parser = argparse.ArgumentParser(description='Measure the app on your own photos.')
    parser.add_argument('--make-labels', action='store_true',
                        help=f'add the photos to {LABELS_NAME} (nothing is overwritten)')
    parser.add_argument('--data', default=DEFAULT_DATA,
                        help='photo folder (default: datasets/eval)')
    parser.add_argument('--check', choices=('seat_belt', 'helmet', 'both'),
                        help='default: the label columns that are filled in')
    parser.add_argument('--json', metavar='FILE', help='also write the totals')
    parser.add_argument('--mistakes', metavar='FILE',
                        help='also list the wrong photos (file name, expected, got)')
    try:
        args = parser.parse_args(argv)
    except SystemExit as stop:  # exit code 1, not argparse's 2
        return 1 if stop.code else 0
    try:
        if args.make_labels:
            make_labels(args.data)
            return 0
        return evaluate(args.data, args.check, args.json, args.mistakes)
    except Problem as error:
        print(error, file=sys.stderr)
    except PermissionError:
        print('A file could not be opened or written. Close it in Excel and try again.',
              file=sys.stderr)
    except FileNotFoundError as error:  # a missing model file
        print(f'Error: {error}', file=sys.stderr)
    except OSError as error:
        print(f'A file could not be read or written ({type(error).__name__}).',
              file=sys.stderr)
    except KeyboardInterrupt:
        print('INCOMPLETE: stopped before the results were ready.', file=sys.stderr)
    except Exception as error:  # noqa: BLE001 - no traceback for the user
        print(f'Something went wrong ({type(error).__name__}).', file=sys.stderr)
    return 1


if __name__ == '__main__':
    sys.exit(cli())

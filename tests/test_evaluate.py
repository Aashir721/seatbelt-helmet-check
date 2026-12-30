"""The accuracy checker (evaluate.py). Fake models only.

A photo's top-left pixels script the answers: pixel 0 is what the belt check will
see, pixel 1 what the plate reader will read.
"""
import csv
import io
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import evaluate
import numpy as np
import pytest
import test_helmet
from conftest import FakeDetector, FakePlates, make_image_bytes
from test_helmet import (
    BIKE,
    CYAN,
    GREEN,
    MAGENTA,
    RED,
    RIDER,
    Gate,
    Heads,
    Plates,
    bike_world,
    check,
    draw,
    shift,
)

import main

api = test_helmet.api  # the fixture: a client with fake helmet models
PROJECT = Path(__file__).resolve().parent.parent
FOUND, BARE, UNSURE, EMPTY = 10, 20, 30, 40
READS = {1: ('AB-1234', True), 2: ('XY-999', True), 3: ('??', False), 0: None}


def belt_result(code):
    status = {FOUND: 'seatbelt', BARE: 'no_seatbelt'}.get(code)
    detections = [] if status is None else [
        {'person_box': [1, 1, 30, 30], 'seatbelt_status': status,
         'class_name': status, 'confidence': 0.9}]
    return {'detections': detections, 'vehicle_scene': code != EMPTY}


class Scripted(FakeDetector):
    def __init__(self, interrupt_at=None):
        super().__init__()
        self.seen, self.interrupt_at = 0, interrupt_at
        self.gate_model = None  # sees no vehicles

    def detect(self, image, found=None):
        self.seen += 1
        if self.seen == self.interrupt_at:
            raise KeyboardInterrupt
        return belt_result(int(image[0, 0, 0]))


class ScriptedPlates(FakePlates):
    def recognize(self, image):
        self.calls += 1
        read = READS[int(image[0, 1, 0])]
        return read and {'plate_text': read[0], 'is_valid': read[1],
                         'confidence': 0.8, 'plate_box': [2, 2, 20, 10]}


def photo(folder, name, code=EMPTY, read=0):
    image = np.full((48, 64, 3), 120, np.uint8)
    image[0, 0], image[0, 1] = code, read
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(cv2.imencode('.png', image)[1].tobytes())


def table(folder, *rows, encoding='utf-8', delimiter=',',
          header=('file', 'belt', 'helmet', 'plate')):
    out = io.StringIO()
    writer = csv.writer(out, delimiter=delimiter)
    writer.writerow(header)
    writer.writerows(rows)
    folder.mkdir(exist_ok=True)
    (folder / 'labels.csv').write_bytes(out.getvalue().encode(encoding))


def install(monkeypatch, detector=None, plates=None, helmet=None):
    detector = detector or Scripted()
    plates = plates or ScriptedPlates()
    monkeypatch.setattr(main, 'load_models', lambda: (detector, plates))
    if helmet:
        monkeypatch.setattr(main, 'load_helmet', lambda: (helmet, None))
    return detector, plates


def no_models(monkeypatch):
    def loaded():
        raise AssertionError('the models must not be loaded')
    monkeypatch.setattr(main, 'load_models', loaded)


def files(folder):
    return {p.relative_to(folder).as_posix(): p.read_bytes()
            for p in folder.rglob('*') if p.is_file()}


def run(data, *args):
    return evaluate.cli(['--data', str(data), *args])


def shown(r):
    return r['x'], r['n'], r['percent'], r['low'], r['high']


# ---------- counts and intervals (hand calculated) ----------

@pytest.mark.parametrize('x, low, high', [
    (0, 0.0, 27.8), (5, 23.7, 76.3), (10, 72.2, 100.0)])
def test_wilson_check_values(x, low, high):
    r = evaluate.rate(x, 10)
    assert (r['low'], r['high']) == (low, high)


def test_rate_words():
    assert evaluate._rate_text(evaluate.rate(0, 0)) == 'no photos with this label'
    assert evaluate._rate_text(evaluate.rate(10, 10)) == (
        '10 of 10, 100% (95% range 72.2% to 100%) - too few photos to trust this number')
    assert evaluate._rate_text(evaluate.rate(0, 30)) == (
        '0 of 30, 0.0% (95% range 0.0% to 11.4%)')
    assert evaluate.rate(0, 29)['note'] and not evaluate.rate(0, 30)['note']


def test_every_count_on_a_hand_calculated_set(tmp_path, monkeypatch, capsys):
    data = tmp_path / 'photos'
    data.mkdir()
    rows = []

    def add(belt, code, plate='', read=0):
        name = f'p{len(rows)}.png'
        photo(data, name, code, read)
        rows.append((name, belt, '', plate))

    # not_worn: 5 passed, 1 nothing to check, 4 to a person
    for code in [FOUND] * 5 + [EMPTY] + [UNSURE] * 2 + [BARE] * 2:
        add('not_worn', code)
    # worn: 1 false alarm, 1 extra work, 2 belt found
    for code in (BARE, UNSURE, FOUND, FOUND):
        add('worn', code)
    add('not_visible', UNSURE)
    add('no_vehicle', EMPTY)
    add('', EMPTY, 'ab 1234', 1)     # exactly right, however it is typed
    add('', EMPTY, 'AB1234', 1)      # exactly right
    add('', EMPTY, 'AB-1234', 2)     # wrong
    add('', EMPTY, 'AB-1234', 3)     # unknown format: the app stores nothing
    add('', EMPTY, 'Unreadable', 2)  # invented
    add('', EMPTY, 'unreadable', 0)
    (data / 'broken.jpg').write_bytes(b'not a picture')
    rows.append(('broken.jpg', 'worn', '', ''))
    rows.append(('p0.png.txt', '', '', ''))
    (data / 'p0.png.txt').write_text('a row with no labels')
    table(data, *rows)
    ticks = iter(range(1000))
    monkeypatch.setattr(evaluate.time, 'perf_counter', lambda: next(ticks) * 0.5)
    install(monkeypatch)

    assert run(data, '--json', 'totals.json', '--mistakes', str(tmp_path / 'm.csv')) == 0
    totals = json.loads((tmp_path / 'totals.json').read_text())
    belt = totals['seat_belt']
    assert belt['table'] == {
        'worn': {'belt_found': 2, 'no_vehicle': 0, 'needs_review': 2, 'violation': 0},
        'not_worn': {'belt_found': 5, 'no_vehicle': 1, 'needs_review': 4, 'violation': 0},
        'not_visible': {'belt_found': 0, 'no_vehicle': 0, 'needs_review': 1,
                        'violation': 0},
        'no_vehicle': {'belt_found': 0, 'no_vehicle': 1, 'needs_review': 0,
                       'violation': 0}}
    without = belt['results']['without']
    assert shown(without['passed_as_belt_found']) == (5, 10, 50.0, 23.7, 76.3)
    assert shown(without['said_nothing_to_check']) == (1, 10, 10.0, 1.8, 40.4)
    assert shown(without['sent_to_a_person']) == (4, 10, 40.0, 16.8, 68.7)
    assert shown(without['marked_violation']) == (0, 10, 0.0, 0.0, 27.8)
    assert 'does not mark a seat belt violation by itself' in belt['note']
    wearing = belt['results']['wearing']
    assert shown(wearing['false_alarm_marked_violation']) == (0, 4, 0.0, 0.0, 49.0)
    assert shown(wearing['extra_work_sent_to_a_person']) == (2, 4, 50.0, 15.0, 85.0)
    assert shown(wearing['said_nothing_to_check']) == (0, 4, 0.0, 0.0, 49.0)
    assert shown(wearing['belt_found']) == (2, 4, 50.0, 15.0, 85.0)
    plates = totals['plates']
    assert {k: (v['x'], v['n']) for k, v in plates['readable'].items()} == {
        'exactly_right': (2, 4), 'read_wrong': (1, 4), 'not_read': (1, 4)}
    assert shown(plates['unreadable']['invented_text']) == (1, 2, 50.0, 9.5, 90.5)
    assert plates['shown_but_not_stored'] == 1
    assert totals['label_counts'] == {
        'belt': {'worn': 5, 'not_worn': 10, 'not_visible': 1, 'no_vehicle': 1},
        'helmet': {'all': 0, 'missing': 0, 'not_visible': 0, 'no_rider': 0},
        'plate': {'readable': 4, 'unreadable': 2}}
    assert totals['could_not_check'] == {'unreadable_image': 1, 'check_failed': 0}
    assert (totals['photos_done'], totals['photos_total']) == (23, 23)
    # each of the 22 readable photos took one tick
    assert totals['time'] == {'photos': 22, 'average_seconds': 0.5,
                              'slowest_seconds': 0.5}
    assert totals['complete'] is True
    assert totals['checks'] == ['seat_belt']

    out = capsys.readouterr().out
    assert ('not flagged at all: 6 of 10, 60.0% (95% range 31.3% to 83.2%) - too '
            'few photos to trust this number   <-- KEY NUMBER') in out
    assert 'passed as "belt found": 5 of 10, 50.0% (95% range 23.7% to 76.3%)' in out
    assert shown(without['not_flagged_at_all']) == (6, 10, 60.0, 31.3, 83.2)
    assert 'Photo 23 of 23' in out
    assert 'do not say whose it was' in out
    assert all(line in out for line in evaluate.CLOSING)

    with open(tmp_path / 'm.csv', encoding='utf-8-sig', newline='') as handle:
        mistakes = list(csv.reader(handle))
    assert mistakes[0] == ['file', 'check', 'expected', 'got']
    assert ['p0.png', 'seat_belt', 'not_worn', 'belt_found'] in mistakes
    assert ['p5.png', 'seat_belt', 'not_worn', 'no_vehicle'] in mistakes
    assert ['p11.png', 'seat_belt', 'worn', 'needs_review (belt_not_visible)'] in mistakes
    assert ['p18.png', 'plate', 'readable', 'read wrong'] in mistakes
    assert ['p19.png', 'plate', 'readable', 'not read'] in mistakes
    assert ['p20.png', 'plate', 'unreadable', 'invented text'] in mistakes
    assert ['broken.jpg', 'photo', 'a result', 'could not be read'] in mistakes
    assert len(mistakes) == 1 + 5 + 1 + 2 + 3 + 1


# ---------- the same verdicts as POST /detect ----------

@pytest.mark.parametrize('result', [
    belt_result(FOUND), belt_result(BARE), belt_result(UNSURE), belt_result(EMPTY),
    {'detections': [dict(belt_result(BARE)['detections'][0], confidence=0.3)],
     'vehicle_scene': True},
])
def test_same_belt_verdict_as_detect_and_nothing_saved(client, result):
    client.detector.result = result
    data = make_image_bytes()
    body = client.post('/detect', files={'file': ('a.png', data)}).json()
    before = client.get('/violations').json()
    pictures = files(client.output_dir)
    calls = client.plates.calls

    image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    label = evaluate.Label(2, 'a.png', 'a.png', 'worn', '', '')
    got = evaluate._check_photo(image, label, ['seat_belt'])

    assert got == {'seat_belt': (body['verdict'], body['reason'])}
    assert client.get('/violations').json() == before
    assert files(client.output_dir) == pictures
    assert client.plates.calls == calls


@pytest.mark.parametrize('world, marks', [
    (bike_world((BIKE, [RIDER])), [(RED, [115, 95, 145, 125])]),
    (bike_world((BIKE, [RIDER])), [(GREEN, [115, 95, 145, 125])]),
    (bike_world((BIKE, [RIDER])), []),
    (bike_world((BIKE, [])), []),
    ([], []),
    (bike_world((BIKE, [RIDER]), (shift(BIKE, 300), [shift(RIDER, 300)])),
     [(GREEN, [115, 95, 145, 125]), (RED, [415, 95, 445, 125])]),
])
def test_same_helmet_verdict_as_detect_and_nothing_saved(api, world, marks):
    api.gate.world = world
    image = draw(marks)
    body = check(api, image).json()
    before = api.get('/violations').json()
    pictures = files(api.output_dir)
    calls = api.plates.calls

    label = evaluate.Label(2, 'a.png', 'a.png', '', 'all', '')
    got = evaluate._check_photo(image, label, ['helmet'])

    assert got == {'helmet': (body['verdict'], body['reason'])}
    assert api.get('/violations').json() == before
    assert files(api.output_dir) == pictures
    assert api.plates.calls == calls


@pytest.mark.parametrize('plate, read', [
    ([75, 250, 125, 275], 'MAG111'),
    ([150, 250, 195, 275], ''),  # inside two motorcycle boxes: nobody's
])
def test_motorcycle_plate_is_read_like_the_app(api, plate, read):
    other = [130, 180, 270, 300]
    # two motorcycles: the label cannot be matched to one of them
    api.gate.world = (bike_world((BIKE, [RIDER])) if read
                      else bike_world((BIKE, []), (other, [])))
    image = draw([(MAGENTA, plate)])
    label = evaluate.Label(2, 'a.png', 'a.png', '', 'missing', 'MAG111')
    got = evaluate._read_labelled_plate(image, label)
    if read:
        number = check(api, image).json()['motorcycles'][0]['license_plate']['number']
        assert got['read'] == read == number.replace('-', '')
    else:
        assert got == {'left_out': True}


def test_a_car_photo_reads_the_plate_from_the_whole_picture(api):
    api.gate.world = []
    image = draw([(CYAN, [400, 20, 460, 45])])
    label = evaluate.Label(2, 'a.png', 'a.png', 'worn', 'no_rider', 'CYN222')
    assert evaluate._read_labelled_plate(image, label)['read'] == 'CYN222'


@pytest.mark.parametrize('cars, plate_at, expected', [
    (1, [400, 110, 450, 130], {'left_out': False, 'way': 'car', 'read': 'CYN222'}),
    (1, [20, 20, 70, 40], {'left_out': False, 'way': 'car', 'read': ''}),  # elsewhere
    (2, [400, 110, 450, 130], {'left_out': True, 'of': 'cars'}),
])
def test_a_car_plate_is_read_from_the_one_checked_car(api, cars, plate_at, expected):
    boxes = [[360, 40, 510, 150], [360, 200, 510, 310]]
    api.gate.world = [('car', box) for box in boxes[:cars]]
    label = evaluate.Label(2, 'a.png', 'a.png', 'worn', '', 'CYN222')
    got = evaluate._read_labelled_plate(draw([(CYAN, plate_at)]), label)
    assert {key: got[key] for key in expected} == expected
    summary = evaluate.summarise_plates([(label, {'plate': got})])
    assert (summary['read_from_one_car'], summary['left_out_several_cars'],
            summary['left_out_several_motorcycles']) == (
        int(cars == 1), int(cars == 2), 0)


def test_helmet_photos_end_to_end(tmp_path, monkeypatch):
    data = tmp_path / 'photos'
    data.mkdir()
    gate, plates, heads = Gate(), Plates(), Heads()
    # one gate run for the verdict and one for the plate of each photo
    one = bike_world((BIKE, [RIDER]))
    two = bike_world((BIKE, [RIDER]), (shift(BIKE, 300), [shift(RIDER, 300)]))
    gate.world = lambda n: one if n < 2 else two
    for name, marks in (('a.png', [(RED, [115, 95, 145, 125]),
                                   (MAGENTA, [75, 250, 125, 275])]),
                        ('b.png', [(GREEN, [115, 95, 145, 125]),
                                   (GREEN, [415, 95, 445, 125])])):
        cv2.imwrite(str(data / name), draw(marks))
    table(data, ('a.png', '', 'missing', 'MAG-111'), ('b.png', '', 'all', 'CYN-222'))
    install(monkeypatch, gate, plates, heads)

    assert run(data, '--json', 'h.json') == 0
    totals = json.loads((tmp_path / 'h.json').read_text())
    assert totals['checks'] == ['helmet']
    assert 'seat_belt' not in totals
    assert totals['helmet']['table']['missing']['needs_review'] == 1
    assert totals['helmet']['table']['all']['helmet_found'] == 1
    assert totals['helmet']['results']['without']['passed_as_helmet_found']['x'] == 0
    assert totals['plates']['left_out_several_motorcycles'] == 1
    assert shown(totals['plates']['readable']['exactly_right'])[:2] == (1, 1)


# ---------- nothing else written, nothing private shown ----------

def test_only_the_asked_files_are_written_and_nothing_private_shown(
        tmp_path, monkeypatch, capsys):
    data = tmp_path / 'photos'
    data.mkdir()
    photo(data, 'secretname.png', BARE, 1)
    photo(data, 'other.png', BARE, 2)
    table(data, ('secretname.png', 'not_worn', '', 'AB-1234'),
          ('other.png', 'worn', '', 'unreadable'))
    install(monkeypatch)

    def tracker(*args):
        raise AssertionError('the database must not be opened')
    monkeypatch.setattr(main, 'ViolationTracker', tracker)
    before = files(tmp_path)

    assert run(data, '--json', 'totals.json') == 0

    after = files(tmp_path)
    assert set(after) - set(before) == {'totals.json'}
    assert all(after[name] == before[name] for name in before)
    assert not any((tmp_path / name).exists()
                   for name in ('output', 'uploads_tmp', 'violations.db'))
    captured = capsys.readouterr()
    text = captured.out + captured.err + after['totals.json'].decode()
    for private in ('AB-1234', 'AB1234', 'XY-999', 'XY999', 'secretname', 'other.png',
                    str(tmp_path), 'labels.csv'):
        assert private not in text, private


def test_importing_has_no_side_effects(tmp_path):
    done = subprocess.run(
        [sys.executable, '-c', 'import evaluate'], cwd=tmp_path, capture_output=True, check=False,
        env={**os.environ, 'PYTHONPATH': os.pathsep.join([str(PROJECT), str(PROJECT / 'scripts')]), 'PYTHONDONTWRITEBYTECODE': '1'})
    assert done.returncode == 0, done.stderr
    assert list(tmp_path.iterdir()) == []


def test_models_are_named_by_file_hash_and_size(tmp_path):
    (tmp_path / 'm.pt').write_bytes(b'abc')
    assert evaluate.model_info(str(tmp_path / 'm.pt')) == {
        'file': 'm.pt', 'sha256': 'ba7816bf8f01', 'size_bytes': 3}
    assert evaluate.model_info('absent.pt')['sha256'] is None


# ---------- what Excel saves, and label errors ----------

@pytest.mark.parametrize('encoding', ['utf-8', 'utf-8-sig'])
@pytest.mark.parametrize('delimiter', [',', ';'])
def test_excel_variants(tmp_path, encoding, delimiter):
    data = tmp_path / 'photos'
    photo(data, 'my car é.png')
    photo(data, 'sub/two.png')
    table(data, (' my car é.png ', ' Not_Worn ', 'NO_RIDER', ' ab - 12 34 '),
          ('', '', '', ''), ('sub/two.png', 'Not Visible', '', 'UNREADABLE'),
          encoding=encoding, delimiter=delimiter,
          header=(' File', 'BELT ', 'Helmet', 'plate'))
    first, second = evaluate.load_labels(str(data))
    assert (first.row, first.belt, first.helmet, first.plate) == (
        2, 'not_worn', 'no_rider', 'AB1234')
    assert (second.row, second.belt, second.plate) == (4, 'not_visible', 'unreadable')


@pytest.mark.parametrize('rows, message', [
    ([('a.png', 'yes', '', '')], 'Row 2: unknown value in column "belt"'),
    ([('a.png', '', 'worn', '')], 'Row 2: unknown value in column "helmet"'),
    ([('a.png', '', '', ' - ')], 'Row 2: the plate cell'),
    ([('gone.png', 'worn', '', '')], 'Row 2: the file in column "file" is not'),
    ([('a.png', '', '', ''), ('./a.png', 'worn', '', '')], 'Row 3: the same photo'),
    ([('../outside.png', 'worn', '', '')], 'Row 2: the file is outside'),
    ([('', 'worn', '', '')], 'Row 2: the file cell is empty'),
    ([('a.png', 'worn', '', '', 'extra')], 'Row 2: there are more cells'),
])
def test_label_errors_name_the_row_and_stop_before_the_models(
        tmp_path, monkeypatch, capsys, rows, message):
    data = tmp_path / 'photos'
    photo(data, 'a.png')
    photo(tmp_path, 'outside.png')
    table(data, *rows)
    no_models(monkeypatch)
    assert run(data) == 1
    error = capsys.readouterr().err
    assert message in error
    assert 'gone.png' not in error and 'outside.png' not in error


@pytest.mark.parametrize('content, message', [
    (None, '--make-labels'),
    (b'file,belt,plate\n', 'row 1'),
    ('file,belt,helmet,plate\né.png,worn,,\n'.encode('cp1252'), 'CSV UTF-8'),
    (b'file,belt,helmet,plate\n"a.png,worn,,\n', 'could not be read'),
    (b'file,belt,helmet,plate\n', 'No labels are filled in'),
])
def test_unusable_table(tmp_path, monkeypatch, capsys, content, message):
    data = tmp_path / 'photos'
    data.mkdir()
    if content is not None:
        (data / 'labels.csv').write_bytes(content)
    no_models(monkeypatch)
    assert run(data) == 1
    assert message in capsys.readouterr().err


def test_wrong_option_is_exit_1_and_help_is_0(capsys):
    assert evaluate.cli(['--check', 'brakes']) == 1
    assert evaluate.cli(['--help']) == 0


# ---------- --make-labels never loses data ----------

def test_make_labels_new_then_only_adds(tmp_path, monkeypatch, capsys):
    no_models(monkeypatch)
    data = tmp_path / 'photos'
    photo(data, 'b.png')
    photo(data, 'sub/a.png')
    (data / 'notes.heic').write_bytes(b'x')
    assert run(data, '--make-labels') == 0
    table_path = data / 'labels.csv'
    assert table_path.read_bytes() == (
        b'\xef\xbb\xbffile,belt,helmet,plate\r\nb.png,,,\r\nsub/a.png,,,\r\n')
    assert '1 other file(s)' in capsys.readouterr().out

    assert run(data, '--make-labels') == 0  # nothing new: not touched at all
    assert table_path.read_bytes().count(b'b.png') == 1

    # filled in by hand, saved with semicolons, another column order, a note column,
    # a row whose photo is gone, and no newline at the end
    filled = ('\ufeffBelt;File;helmet;plate;Notes\r\nworn;B.PNG;;AB-1;keep me\r\n'
              ';sub\\a.png;;;\r\nnot_worn;gone.png;all;;x')
    if os.name != 'nt':
        filled = filled.replace('B.PNG', 'b.png').replace('sub\\a', 'sub/a')
    table_path.write_bytes(filled.encode('utf-8'))
    photo(data, 'c.png')
    assert run(data, '--make-labels') == 0
    assert table_path.read_bytes() == filled.encode('utf-8') + b'\r\n;c.png;;;\r\n'


@pytest.mark.parametrize('content', [
    'file,belt,helmet,plate\né.png,worn,,\n'.encode('cp1252'),
    b'name,belt\nb.png,worn\n',
    b'file,belt,helmet,plate\n"b.png,worn,,\n',
])
def test_make_labels_leaves_a_table_it_cannot_read(tmp_path, content):
    data = tmp_path / 'photos'
    photo(data, 'b.png')
    (data / 'labels.csv').write_bytes(content)
    assert run(data, '--make-labels') == 1
    assert (data / 'labels.csv').read_bytes() == content


@pytest.mark.parametrize('content', [b'', b'\xef\xbb\xbf', b'\r\n'])
def test_make_labels_fills_an_empty_table(tmp_path, content):
    data = tmp_path / 'photos'
    photo(data, 'b.png')
    (data / 'labels.csv').write_bytes(content)
    assert run(data, '--make-labels') == 0
    assert len(evaluate.load_labels(str(data))) == 1


def test_make_labels_without_the_folder(tmp_path, capsys):
    assert run(tmp_path / 'nothing', '--make-labels') == 1
    assert not (tmp_path / 'nothing').exists()


def test_an_open_table_is_explained(tmp_path, monkeypatch, capsys):
    def locked(data_dir):
        raise PermissionError
    monkeypatch.setattr(evaluate, 'make_labels', locked)
    assert run(tmp_path, '--make-labels') == 1
    assert 'Excel' in capsys.readouterr().err


# ---------- no helmet model, n = 0, failures ----------

def both_labelled(tmp_path):
    data = tmp_path / 'photos'
    data.mkdir()
    photo(data, 'a.png', FOUND)
    table(data, ('a.png', 'worn', 'no_rider', ''))
    return data


def test_without_the_helmet_model_belts_are_still_checked(tmp_path, monkeypatch, capsys):
    data = both_labelled(tmp_path)
    install(monkeypatch)
    assert run(data, '--json', 't.json') == 0
    out = capsys.readouterr().out
    assert 'The helmet check was not run. The helmet model file is missing' in out
    assert 'no photos with this label' in out  # nobody without a belt, no plates
    assert 'HELMET:' not in out
    totals = json.loads((tmp_path / 't.json').read_text())
    assert totals['checks'] == ['seat_belt']
    assert 'helmet' not in totals['models']
    assert totals['seat_belt']['results']['without']['passed_as_belt_found'] == {
        'x': 0, 'n': 0, 'percent': None, 'low': None, 'high': None,
        'note': 'no photos with this label'}

    assert run(data, '--check', 'helmet') == 1
    assert 'helmet model file is missing' in capsys.readouterr().err


def test_a_check_with_no_labels_and_a_motorcycle_plate_without_the_model(
        tmp_path, monkeypatch, capsys):
    data = tmp_path / 'photos'
    data.mkdir()
    photo(data, 'a.png', FOUND, 1)
    table(data, ('a.png', '', 'all', 'AB1234'))
    detector = Scripted()
    detector.find_vehicles = lambda image, people=False: [
        {'class_name': 'motorcycle', 'box': [5, 5, 40, 40], 'confidence': 0.9}]
    install(monkeypatch, detector)
    assert run(data, '--check', 'seat_belt', '--json', 't.json') == 0
    totals = json.loads((tmp_path / 't.json').read_text())
    assert totals['seat_belt']['results']['without']['passed_as_belt_found']['n'] == 0
    assert totals['plates']['readable']['exactly_right']['n'] == 1
    assert detector.seen == 0


def test_a_failing_check_is_counted_and_is_an_error(tmp_path, monkeypatch, capsys):
    data = both_labelled(tmp_path)
    detector = Scripted()

    def broken(image, found=None):
        raise RuntimeError('boom')
    detector.detect = broken
    install(monkeypatch, detector)
    assert run(data) == 1
    out = capsys.readouterr().out
    assert 'Row 2: the check failed (RuntimeError)' in out
    assert 'Photos where the check failed: 1' in out


def test_a_missing_seat_belt_model_is_explained(tmp_path, monkeypatch, capsys):
    data = both_labelled(tmp_path)
    monkeypatch.setattr(main, 'SEATBELT_MODEL', 'absent.pt')
    assert run(data) == 1
    assert 'Model not found: absent.pt' in capsys.readouterr().err


# ---------- interrupted ----------

def test_interrupted_run_is_marked_incomplete(tmp_path, monkeypatch, capsys):
    data = tmp_path / 'photos'
    data.mkdir()
    for n in range(4):
        photo(data, f'{n}.png', FOUND)
    table(data, *[(f'{n}.png', 'not_worn', '', '') for n in range(4)])
    install(monkeypatch, Scripted(interrupt_at=3))
    assert run(data, '--json', 't.json', '--mistakes', str(tmp_path / 'm.csv')) == 1
    out = capsys.readouterr().out
    assert 'INCOMPLETE: stopped after 2 of 4 photos' in out
    assert 'passed as "belt found": 2 of 2' in out
    totals = json.loads((tmp_path / 't.json').read_text())
    assert (totals['complete'], totals['photos_done'], totals['photos_total']) == (
        False, 2, 4)
    assert 'INCOMPLETE' in (tmp_path / 'm.csv').read_text(encoding='utf-8-sig')


def test_interrupted_while_loading(tmp_path, monkeypatch, capsys):
    data = both_labelled(tmp_path)

    def stop():
        raise KeyboardInterrupt
    monkeypatch.setattr(main, 'load_models', stop)
    assert run(data) == 1
    assert 'INCOMPLETE' in capsys.readouterr().err


# ---------- where results may be written ----------

@pytest.fixture
def project(tmp_path, monkeypatch):
    if not shutil.which('git'):
        pytest.skip('git is not installed')
    root = tmp_path / 'project'
    (root / 'datasets').mkdir(parents=True)
    (root / '.gitignore').write_text('datasets/\n*.private.csv\n')
    monkeypatch.setattr(evaluate, 'ROOT', str(root))
    return root


@pytest.mark.parametrize('target', ['datasets/m.csv', 'm.private.csv', '../m.csv'])
def test_mistakes_may_go_where_git_ignores_or_outside(project, target):
    path = str(project / target)
    assert evaluate.check_output(path, 'mistakes') == os.path.realpath(path)
    assert not list(project.rglob('.ignorecheck-*'))


@pytest.mark.parametrize('option, target, message', [
    ('mistakes', 'm.csv', 'git would not ignore'),
    ('mistakes', 'datasets/m.xlsx', 'must end in'),
    ('mistakes', 'datasets/labels.csv', 'belongs to the app'),
    ('mistakes', 'violations.csv', 'belongs to the app'),
    ('mistakes', 'output/m.csv', 'belongs to the app'),
    ('mistakes', 'datasets/no/m.csv', 'does not exist'),
    ('mistakes', 'datasets/mine.csv', 'was not written by evaluate.py'),
    ('json', 'violations.db', 'must end in'),
    ('json', 'datasets/mine.json', 'was not written by evaluate.py'),
])
def test_refused_output(project, monkeypatch, capsys, option, target, message):
    (project / 'datasets' / 'mine.csv').write_text('my,own\n')
    (project / 'datasets' / 'mine.json').write_text('[1]')
    before = files(project)
    no_models(monkeypatch)
    assert run(project / 'datasets', f'--{option}', str(project / target)) == 1
    assert message in capsys.readouterr().err
    assert files(project) == before


def test_mistakes_refused_when_git_cannot_answer(project, monkeypatch):
    def missing(*args, **kwargs):
        raise FileNotFoundError('git')
    monkeypatch.setattr(evaluate.subprocess, 'run', missing)
    with pytest.raises(evaluate.Problem):
        evaluate.check_output(str(project / 'datasets' / 'm.csv'), 'mistakes')


def test_own_report_files_can_be_replaced(tmp_path, monkeypatch):
    data = both_labelled(tmp_path)
    install(monkeypatch)
    for _ in range(2):
        assert run(data, '--json', 't.json', '--mistakes', str(tmp_path / 'm.csv')) == 0


# ---------- the real models, on a blank picture ----------

@pytest.mark.real_model
def test_real_models_on_a_blank_photo(tmp_path, monkeypatch, capsys):
    weights = [PROJECT / main.SEATBELT_MODEL, PROJECT / main.PLATE_MODEL,
               PROJECT / main.GATE_MODEL]
    if not all(path.is_file() for path in weights):
        pytest.skip('model files are absent')
    for name, path in zip(('SEATBELT_MODEL', 'PLATE_MODEL', 'GATE_MODEL'), weights):
        monkeypatch.setattr(main, name, str(path))
    helmet = os.environ.get('HELMET_MODEL')
    if helmet:  # conftest hides it from the other tests
        monkeypatch.setattr(main, 'HELMET_MODEL', helmet)
    data = tmp_path / 'photos'
    data.mkdir()
    cv2.imwrite(str(data / 'blank.png'), np.zeros((480, 640, 3), np.uint8))
    table(data, ('blank.png', 'no_vehicle', 'no_rider', 'unreadable'))

    assert run(data, '--json', 't.json') == 0

    totals = json.loads((tmp_path / 't.json').read_text())
    assert totals['seat_belt']['table']['no_vehicle']['no_vehicle'] == 1
    if helmet:
        assert totals['helmet']['table']['no_rider']['no_vehicle'] == 1
    assert totals['plates']['unreadable']['invented_text']['x'] == 0
    assert totals['models']['vehicles']['sha256']
    assert not (tmp_path / 'violations.db').exists()


# ---------- review fixes ----------

def labelled(tmp_path, *photos):
    """photos: (name, code, read, belt, helmet, plate)"""
    data = tmp_path / 'photos'
    data.mkdir()
    for name, code, read, *_ in photos:
        photo(data, name, code, read)
    table(data, *[(name, *labels) for name, _, _, *labels in photos])
    return data


def totals_of(data, *args):
    code = run(data, '--json', 't.json', *args)
    return code, json.loads(Path('t.json').read_text())


def test_key_number_counts_everything_not_flagged(tmp_path, monkeypatch, capsys):
    data = labelled(tmp_path, ('a.png', EMPTY, 0, 'not_worn', '', ''),
                    ('b.png', EMPTY, 0, 'not_worn', '', ''),
                    ('c.png', FOUND, 0, 'not_worn', '', ''),
                    ('d.png', BARE, 0, 'not_worn', '', ''))
    install(monkeypatch)
    _, totals = totals_of(data)
    without = totals['seat_belt']['results']['without']
    assert list(without)[:3] == [
        'not_flagged_at_all', 'passed_as_belt_found', 'said_nothing_to_check']
    assert shown(without['not_flagged_at_all'])[:3] == (3, 4, 75.0)
    lines = capsys.readouterr().out.splitlines()
    key = next(i for i, line in enumerate(lines) if 'KEY NUMBER' in line)
    assert lines[key].startswith('  not flagged at all: 3 of 4, 75.0%')
    assert lines[key + 1].startswith('    passed as "belt found": 1 of 4')
    assert lines[key + 2].startswith('    said nothing to check: 2 of 4')


def test_key_number_for_helmets(tmp_path, monkeypatch):
    data = labelled(tmp_path, ('a.png', EMPTY, 0, '', 'missing', ''))
    install(monkeypatch, Gate(), Plates(), Heads())  # the gate sees no motorcycle
    _, totals = totals_of(data)
    without = totals['helmet']['results']['without']
    assert shown(without['not_flagged_at_all'])[:2] == (1, 1)
    assert shown(without['passed_as_helmet_found'])[:2] == (0, 1)


@pytest.mark.parametrize('belt', ['', 'no_vehicle'])
@pytest.mark.parametrize('vehicles, way, number', [
    (['motorcycle'], 'motorcycle', 'MAG111'),
    (['motorcycle', 'motorcycle'], 'left out', None),
    (['motorcycle', 'car'], 'car', 'MAG111'),
    ([], 'whole', 'MAG111'),
])
def test_plate_only_labels_follow_the_scene(api, belt, vehicles, way, number):
    boxes = [BIKE, shift(BIKE, 300)]
    api.gate.world = [(name, boxes[i]) for i, name in enumerate(vehicles)]
    plate = [75, 250, 125, 275]
    image = draw([(MAGENTA, shift(plate, 300) if way == 'car' else plate)])
    got = evaluate._read_labelled_plate(
        image, evaluate.Label(2, 'a.png', 'a.png', belt, '', 'MAG111'))
    if way == 'left out':
        assert got == {'left_out': True}
    else:
        assert (got['way'], got['read']) == (way, number)


def test_report_says_how_each_plate_was_read(tmp_path, monkeypatch, capsys):
    data = labelled(tmp_path, ('a.png', EMPTY, 1, '', '', 'AB1234'))
    install(monkeypatch)
    _, totals = totals_of(data)
    assert totals['plates']['read_from_the_whole_picture'] == 1
    assert totals['plates']['read_from_a_motorcycle'] == 0
    assert 'whole picture: 1' in capsys.readouterr().out


@pytest.mark.parametrize('name', [
    ' lead.png', '=1+1.png', '+a.png', '-a.png', '@a.png', 'sub /a.png'])
def test_awkward_names_are_refused_not_repeated(tmp_path, monkeypatch, capsys, name):
    data = tmp_path / 'photos'
    photo(data, 'good.png')
    if name.startswith('sub ') and os.name == 'nt':
        pytest.skip('Windows cannot make a folder name ending in a space')
    photo(data, name)
    no_models(monkeypatch)
    for _ in range(2):
        assert run(data, '--make-labels') == 0
        assert 'Rename' in capsys.readouterr().out
    assert [label.name for label in evaluate.load_labels(str(data))] == ['good.png']
    table(data, (name, 'worn', '', ''))  # typed or added by hand
    assert run(data) == 1
    assert 'Row 2: rename this photo' in capsys.readouterr().err


def test_padding_typed_around_a_name_is_still_fine(tmp_path):
    data = tmp_path / 'photos'
    photo(data, 'a.png')
    table(data, ('  a.png  ', 'worn', '', ''))
    assert evaluate.load_labels(str(data))[0].name == 'a.png'


@pytest.mark.parametrize('kind, name', [('json', 't.json'), ('mistakes', 'm.csv')])
def test_an_interrupted_write_keeps_the_earlier_file(tmp_path, monkeypatch, kind, name):
    data = both_labelled(tmp_path)
    install(monkeypatch)
    out = tmp_path / 'out'
    out.mkdir()
    assert run(data, f'--{kind}', str(out / name)) == 0
    good = (out / name).read_bytes()

    def stopped(source, target):
        raise KeyboardInterrupt
    monkeypatch.setattr(evaluate.os, 'replace', stopped)
    assert run(data, f'--{kind}', str(out / name)) == 1
    assert files(out) == {name: good}


@pytest.mark.parametrize('kind, name', [('json', 't.json'), ('mistakes', 'm.csv')])
def test_a_locked_target_is_refused_before_the_models(
        tmp_path, monkeypatch, capsys, kind, name):
    data = both_labelled(tmp_path)
    install(monkeypatch)
    assert run(data, f'--{kind}', str(tmp_path / name)) == 0
    no_models(monkeypatch)

    def locked(path, mode='r', *args, **kwargs):
        if Path(path).name == name and mode != 'r':
            raise PermissionError
        return open(path, mode, *args, **kwargs)
    monkeypatch.setattr(evaluate, 'open', locked, raising=False)
    assert run(data, f'--{kind}', str(tmp_path / name)) == 1
    assert 'cannot be written' in capsys.readouterr().err


def noisy(*args, **kwargs):
    import logging
    import warnings

    logging.getLogger('main').error('PRIVATE-LOG C:/secret')
    warnings.warn('PRIVATE-WARNING', stacklevel=1)
    print('PRIVATE-STDERR', file=sys.stderr)
    raise RuntimeError('PRIVATE-ERROR C:/secret')


def test_a_crashing_plate_reader_leaves_one_plain_line(tmp_path, monkeypatch, capfd):
    data = labelled(tmp_path, ('a.png', FOUND, 1, 'worn', '', 'AB1234'))
    plates = ScriptedPlates()
    plates.recognize = noisy
    install(monkeypatch, plates=plates)
    code, totals = totals_of(data)
    out, err = capfd.readouterr()
    assert code == 0
    assert 'PRIVATE' not in out + err and 'Traceback' not in err
    assert out.count('Row 2: the plate reader crashed') == 1
    assert totals['plates']['reader_failed'] == 1


@pytest.mark.parametrize('where', ['detect', 'load_models'])
def test_a_crash_shows_no_exception_text(tmp_path, monkeypatch, capfd, where):
    data = both_labelled(tmp_path)
    detector, _ = install(monkeypatch)
    if where == 'detect':
        detector.detect = noisy
    else:
        monkeypatch.setattr(main, 'load_models', noisy)
    assert run(data) == 1
    out, err = capfd.readouterr()
    assert 'PRIVATE' not in out + err and 'Traceback' not in err
    assert 'RuntimeError' in out + err


def test_one_crash_keeps_the_other_answers(tmp_path, monkeypatch, capsys):
    data = labelled(tmp_path, ('a.png', FOUND, 1, 'not_worn', 'missing', 'AB1234'),
                    ('b.png', FOUND, 0, 'not_worn', '', ''))
    (data / 'c.png').write_bytes(b'not a picture')
    table(data, ('a.png', 'not_worn', 'missing', 'AB1234'), ('b.png', 'not_worn', '', ''),
          ('c.png', 'not_worn', 'missing', 'AB1234'))
    gate = Scripted()  # it has no gate model, so the helmet check finds nothing
    install(monkeypatch, gate, helmet=Heads())
    monkeypatch.setattr(main, '_check_helmets', noisy)
    code, totals = totals_of(data, '--mistakes', str(tmp_path / 'm.csv'))
    assert code == 1
    assert totals['seat_belt']['table']['not_worn']['belt_found'] == 2
    assert totals['plates']['readable']['exactly_right']['x'] == 1
    assert totals['could_not_check'] == {'unreadable_image': 1, 'check_failed': 1}
    assert totals['seat_belt']['could_not_check'] == {'without': 1, 'wearing': 0}
    assert totals['helmet']['could_not_check'] == {'without': 2, 'wearing': 0}
    assert totals['plates']['could_not_check'] == 1
    out = capsys.readouterr().out
    assert 'Of 2 photos with someone without a belt (1 more could not be checked):' in out
    assert 'Of 0 photos with someone without a helmet (2 more could not be checked):' in out
    mistakes = (tmp_path / 'm.csv').read_text(encoding='utf-8-sig')
    assert 'a.png,helmet,missing,the check failed' in mistakes


def test_a_folder_link_loop_lists_each_photo_once(tmp_path):
    data = tmp_path / 'photos'
    photo(data, 'a.png')
    link = data / 'loop'
    if os.name == 'nt':
        import _winapi
        _winapi.CreateJunction(str(data), str(link))
    else:
        link.symlink_to(data, target_is_directory=True)
    try:
        assert run(data, '--make-labels') == 0
        assert [label.name for label in evaluate.load_labels(str(data))] == ['a.png']
    finally:
        os.rmdir(link) if os.name == 'nt' else link.unlink()


@pytest.mark.parametrize('kind, name', [('json', 't.txt:s.json'),
                                        ('mistakes', 'm.txt:s.csv')])
def test_a_stream_name_is_refused(tmp_path, monkeypatch, capsys, kind, name):
    data = both_labelled(tmp_path)
    no_models(monkeypatch)
    assert run(data, f'--{kind}', str(tmp_path / name)) == 1
    assert '":"' in capsys.readouterr().err
    assert not (tmp_path / name.split(':')[0]).exists()

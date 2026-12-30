"""The web API: uploads, answers, cases, settings and refusals. Fake models only."""

import asyncio
import csv
import io
import json
import os
import runpy
import sqlite3
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from conftest import BASE_URL, make_image_bytes, upload
from fastapi.testclient import TestClient

import main

ROOT = Path(__file__).resolve().parent.parent
DETECT_KEYS = {'success', 'timestamp', 'verdict', 'reason', 'violation_detected',
               'vehicle_scene', 'total_persons_detected', 'violators',
               'processing_time'}


# ---------- import / startup ----------

def test_import_main_creates_nothing_and_loads_no_heavy_modules(tmp_path):
    work = tmp_path / 'empty'
    work.mkdir()
    code = ("import sys, main; "
            "print(sorted(m for m in ('ultralytics', 'easyocr', 'torch') if m in sys.modules))")
    out = subprocess.run([sys.executable, '-c', code], cwd=work, check=True,
                         capture_output=True, text=True,
                         env={**os.environ, 'PYTHONPATH': str(ROOT),
                              'PYTHONDONTWRITEBYTECODE': '1'})
    assert out.stdout.strip() == '[]'
    assert list(work.iterdir()) == []


def test_models_missing_creates_no_files(tmp_path, monkeypatch):
    monkeypatch.setattr(main, 'SEATBELT_MODEL', str(tmp_path / 'missing.pt'))
    monkeypatch.setattr(main, 'DB_PATH', str(tmp_path / 'violations.db'))
    monkeypatch.setattr(main, 'OUTPUT_DIR', str(tmp_path / 'output'))
    with pytest.raises(FileNotFoundError), TestClient(main.app, base_url=BASE_URL):
        pass
    assert not (tmp_path / 'violations.db').exists()
    assert not (tmp_path / 'output').exists()


@pytest.mark.parametrize('env_host, expected', [(None, '127.0.0.1'), ('', '127.0.0.1'), ('0.0.0.0', '0.0.0.0')])
def test_main_binds_loopback_unless_host_is_set(monkeypatch, env_host, expected):
    calls = []
    monkeypatch.setattr('uvicorn.run', lambda app, **kw: calls.append(kw))
    monkeypatch.delenv('SEATBELT_HOST', raising=False)
    if env_host is not None:
        monkeypatch.setenv('SEATBELT_HOST', env_host)
    runpy.run_path(str(ROOT / 'main.py'), run_name='__main__')
    assert calls == [{'host': expected, 'port': 8000}]


@pytest.mark.parametrize('env_hint, expected', [
    (None, 'python scripts/download_models.py'),
    ('docker compose -f docker/compose.yaml run --rm download-models',
     'docker compose -f docker/compose.yaml run --rm download-models')])
def test_missing_model_messages_say_how_to_download(monkeypatch, env_hint, expected):
    monkeypatch.delenv('SEATBELT_DOWNLOAD_HINT', raising=False)
    if env_hint:
        monkeypatch.setenv('SEATBELT_DOWNLOAD_HINT', env_hint)
    app = runpy.run_path(str(ROOT / 'main.py'))  # reads the variable afresh
    with pytest.raises(FileNotFoundError) as missing:
        app['_require_model']('absent.pt')
    assert str(missing.value) == f'Model not found: absent.pt\nDownload it first: {expected}'
    app['load_helmet'].__globals__['HELMET_MODEL'] = 'absent.pt'
    assert app['load_helmet']() == (
        None, f'The helmet model file is missing. Run: {expected}')


# ---------- static / health / stats ----------

def test_dashboard_page(client):
    r = client.get('/')
    assert r.status_code == 200
    assert r.headers['cache-control'] == 'no-store, max-age=0'
    assert '<html' in r.text.lower()


def test_static_file(client):
    r = client.get('/static/app.js')
    assert r.status_code == 200
    assert r.headers['cache-control'] == 'no-store, max-age=0'


def test_health(client):
    assert client.get('/health').json() == {'status': 'healthy', 'models_loaded': True}


def test_stats_empty_and_after_activity(violation_client):
    c = violation_client
    first = c.get('/stats').json()
    assert set(first) == {'analyses', 'violations', 'needs_review', 'plates_read',
                          'avg_time', 'engine', 'uptime'}
    assert (first['analyses'], first['violations'], first['plates_read'],
            first['avg_time'], first['engine']) == (0, 0, 0, None, 'cpu')
    assert upload(c).status_code == 200
    second = c.get('/stats').json()
    assert (second['analyses'], second['violations'], second['needs_review'],
            second['plates_read']) == (1, 0, 1, 1)
    assert second['avg_time'] is not None


# ---------- /detect ----------

def test_detect_compliant(client):
    r = upload(client)
    assert r.status_code == 200
    body = r.json()
    assert set(body) == DETECT_KEYS
    assert body['violation_detected'] is False
    assert client.plates.calls == 0
    assert client.get('/violations').json()['violations'] == []


def test_detect_violation_is_logged_with_evidence(violation_client):
    c = violation_client
    body = upload(c).json()
    assert set(body) == DETECT_KEYS | {'license_plate', 'violation_id', 'annotated_image'}
    assert set(body['license_plate']) == {'number', 'confidence', 'plate_box',
                                          'is_valid_format'}
    assert body['license_plate']['number'] == 'ABC123'
    vid = body['violation_id']
    assert body['annotated_image'].endswith(f'ABC123_{vid}.jpg')
    assert (c.output_dir / f'ABC123_{vid}.jpg').is_file()
    rows = c.get('/violations').json()['violations']
    assert [r['id'] for r in rows] == [vid]
    assert rows[0]['image_path'] == f'ABC123_{vid}.jpg'
    assert rows[0]['plate_number'] == 'ABC123'


def test_detect_same_plate_twice_gives_two_files(violation_client):
    c = violation_client
    ids = [upload(c).json()['violation_id'] for _ in range(2)]
    assert ids[0] != ids[1]
    assert sorted(p.name for p in c.output_dir.iterdir()) == [
        f'ABC123_{ids[0]}.jpg', f'ABC123_{ids[1]}.jpg']


def test_detect_missing_file_field_is_422(client):
    assert client.post('/detect').status_code == 422
    assert client.post('/detect', files={'other': ('a.png', make_image_bytes())}
                       ).status_code == 422


# T6
def test_detect_too_many_bytes_is_413_json(client):
    big = b'0' * (21 * 1024 * 1024)
    r = client.post('/detect', files={'file': ('big.png', big)})
    assert r.status_code == 413
    assert r.json() == {'detail': 'File is too large (limit 20 MB)'}


def test_detect_too_many_bytes_chunked_is_413_json(client):
    def chunks():
        for _ in range(21):
            yield b'0' * (1024 * 1024)
    r = client.post('/detect', content=chunks(),
                    headers={'Content-Type': 'multipart/form-data; boundary=x'})
    assert 'content-length' not in r.request.headers
    assert r.status_code == 413
    assert r.json() == {'detail': 'File is too large (limit 20 MB)'}


# T7
def _truncated_png():
    data = make_image_bytes('.png', 400, 300)
    return data[:len(data) // 2]


def _huge_png():
    ok, buf = cv2.imencode('.png', np.zeros((5001, 5000, 3), np.uint8))
    assert ok
    return buf.tobytes()


@pytest.mark.parametrize('name, data, detail', [
    ('empty', lambda: b'', 'The uploaded file is empty'),
    ('text', lambda: b'this is not an image', 'Unable to decode image'),
    ('truncated', _truncated_png, 'Unable to decode image'),
    ('huge', _huge_png, 'Image is too large (limit 25 megapixels)'),
])
def test_detect_bad_files_are_400_and_not_counted(violation_client, name, data, detail):
    c = violation_client
    r = c.post('/detect', files={'file': (f'{name}.png', data())})
    assert r.status_code == 400
    assert r.json()['detail'].startswith(detail)
    stats = c.get('/stats').json()
    assert (stats['analyses'], stats['violations']) == (0, 0)
    assert c.get('/violations').json()['violations'] == []
    assert list(c.output_dir.iterdir()) == []


# T8
@pytest.mark.parametrize('failure', ['returns_false', 'raises'])
def test_failed_evidence_write_keeps_the_record(violation_client, monkeypatch, failure):
    def fake_imwrite(path, image):
        if failure == 'raises':
            raise cv2.error('boom')
        return False
    monkeypatch.setattr(main.cv2, 'imwrite', fake_imwrite)
    c = violation_client
    r = upload(c)
    assert r.status_code == 200
    body = r.json()
    assert body['warning'] == 'Case saved, but the evidence image could not be written'
    assert 'annotated_image' not in body
    rows = c.get('/violations').json()['violations']
    assert [x['id'] for x in rows] == [body['violation_id']]
    assert not rows[0]['image_path']
    assert list(c.output_dir.iterdir()) == []


# ---------- /violations ----------

def test_violations_shape_and_newest_first(violation_client):
    c = violation_client
    ids = [upload(c).json()['violation_id'] for _ in range(3)]
    body = c.get('/violations').json()
    assert body['success'] is True
    assert [r['id'] for r in body['violations']] == ids[::-1]
    assert set(body['violations'][0]) == {'id', 'timestamp', 'plate_number',
                                          'plate_confidence', 'location', 'image_path',
                                          'violation_type', 'processed', 'status',
                                          'source', 'video_time', 'check_type'}
    assert len(c.get('/violations', params={'limit': 2}).json()['violations']) == 2


@pytest.mark.parametrize('limit', ['-1', '0', '1001', 'abc'])
def test_violations_limit_validation(client, limit):
    assert client.get('/violations', params={'limit': limit}).status_code == 422


@pytest.mark.parametrize('limit', ['1', '1000'])
def test_violations_limit_bounds_are_accepted(client, limit):
    assert client.get('/violations', params={'limit': limit}).status_code == 200


# ---------- /annotated ----------

def test_annotated_image(violation_client):
    c = violation_client
    vid = upload(c).json()['violation_id']
    r = c.get(f'/annotated/{vid}')
    assert r.status_code == 200
    assert r.headers['content-type'] == 'image/jpeg'
    assert r.content == (c.output_dir / f'ABC123_{vid}.jpg').read_bytes()


def test_annotated_unknown_and_missing_file_are_404(violation_client):
    c = violation_client
    assert c.get('/annotated/999').status_code == 404
    vid = upload(c).json()['violation_id']
    (c.output_dir / f'ABC123_{vid}.jpg').unlink()
    assert c.get(f'/annotated/{vid}').status_code == 404


# ---------- delete ----------

def test_delete_one_removes_only_that_record_and_image(violation_client):
    c = violation_client
    a, b = (upload(c).json()['violation_id'] for _ in range(2))
    r = c.delete(f'/violations/{a}')
    assert r.status_code == 200
    assert r.json() == {'success': True, 'deleted': a}
    assert [x['id'] for x in c.get('/violations').json()['violations']] == [b]
    assert [p.name for p in c.output_dir.iterdir()] == [f'ABC123_{b}.jpg']


def test_delete_unknown_is_404(client):
    assert client.delete('/violations/999').status_code == 404


def test_clear_all_removes_records_and_images_but_not_the_csv(violation_client, tmp_path):
    c = violation_client
    csv_file = tmp_path / 'violations.csv'
    csv_file.write_bytes(b'old,log\r\n')
    for _ in range(2):
        upload(c)
    r = c.delete('/violations')
    assert r.json() == {'success': True, 'cleared': 2}
    assert c.get('/violations').json()['violations'] == []
    assert list(c.output_dir.iterdir()) == []
    assert csv_file.read_bytes() == b'old,log\r\n'


# ---------- exports (T9) ----------

def _tree(path):
    return sorted(p.relative_to(path).as_posix() for p in path.rglob('*'))


def test_export_json_has_every_record_and_writes_nothing(violation_client, tmp_path):
    c = violation_client
    for _ in range(3):
        upload(c)
    before = _tree(tmp_path)
    r = c.get('/export')
    assert r.status_code == 200
    assert r.headers['content-type'].startswith('application/json')
    assert 'violations_report.json' in r.headers['content-disposition']
    assert 'attachment' in r.headers['content-disposition']
    data = json.loads(r.text)
    assert len(data) == 3
    assert set(data[0]) == {'id', 'timestamp', 'plate_number', 'plate_confidence',
                            'location', 'image_path', 'violation_type', 'processed',
                            'status', 'source', 'video_time', 'check_type'}
    assert _tree(tmp_path) == before


def test_export_empty_database(client):
    assert json.loads(client.get('/export').text) == []
    r = client.get('/export/csv')
    assert r.status_code == 200
    assert r.text.strip() == ('id,time,plate,confidence,location,violation_type,processed,'
                              'image_name,status,source,video_time,check_type')


def test_export_includes_more_than_1000_rows(client, tmp_path):
    conn = sqlite3.connect(main.DB_PATH)
    conn.executemany(
        "INSERT INTO violations (timestamp, plate_number, plate_confidence, "
        "violation_type) VALUES (?, 'ABC123', 0.9, 'no_seatbelt')",
        [(f'2020-01-01T00:00:{i % 60:02d}',) for i in range(1205)])
    conn.commit()
    conn.close()
    assert len(json.loads(client.get('/export').text)) == 1205
    rows = list(csv.DictReader(io.StringIO(client.get('/export/csv').text)))
    assert len(rows) == 1205
    stats = client.get('/stats').json()
    # rows written without a status default to needs_review
    assert (stats['violations'], stats['needs_review']) == (0, 1205)


def test_export_csv_columns_headers_and_formula_neutralising(client, tmp_path):
    conn = sqlite3.connect(main.DB_PATH)
    conn.execute(
        "INSERT INTO violations (timestamp, plate_number, plate_confidence, location, "
        "image_path, violation_type) VALUES ('2020-01-01T00:00:00', '=1+1', 0.9, "
        "'@home', NULL, '-x')")
    conn.commit()
    conn.close()
    before = _tree(tmp_path)
    r = client.get('/export/csv')
    assert r.headers['content-type'].startswith('text/csv')
    assert 'attachment' in r.headers['content-disposition']
    assert 'violations.csv' in r.headers['content-disposition']
    rows = list(csv.DictReader(io.StringIO(r.text)))
    assert rows == [{'id': '1', 'time': '2020-01-01T00:00:00', 'plate': "'=1+1",
                     'confidence': '0.9', 'location': "'@home",
                     'violation_type': "'-x", 'processed': '0', 'image_name': '',
                     'status': 'needs_review', 'source': 'image', 'video_time': '',
                     'check_type': 'seat_belt'}]
    assert _tree(tmp_path) == before


# ---------- requests from other websites ----------

CHANGES = [('post', '/detect'), ('post', '/videos'), ('patch', '/violations/1'),
           ('delete', '/violations/1'), ('delete', '/violations'), ('delete', '/videos/x')]
FOREIGN = [{'Origin': 'http://evil.example'},
           {'Origin': 'http://localhost:3000'},  # same name, another port
           {'Origin': 'null'},
           {'Origin': 'http://[broken'},
           {'Sec-Fetch-Site': 'cross-site'}]


@pytest.mark.parametrize('method, path', CHANGES)
@pytest.mark.parametrize('headers', FOREIGN)
def test_other_websites_cannot_change_anything(violation_client, method, path, headers):
    upload(violation_client)
    response = violation_client.request(method, path, headers=headers)
    assert response.status_code == 403
    assert 'another website' in response.json()['detail']
    [row] = violation_client.get('/violations').json()['violations']
    assert row['processed'] == 0


@pytest.mark.parametrize('headers', [
    {},  # curl and scripts
    {'Origin': 'http://localhost:8000', 'Sec-Fetch-Site': 'same-origin'},  # the console
    {'Origin': 'https://LocalHost:8000'},  # the scheme is not compared
    {'Sec-Fetch-Site': 'none'},
])
def test_own_requests_still_work(violation_client, headers):
    files = {'file': ('car.png', make_image_bytes())}
    assert violation_client.post('/detect', files=files, headers=headers).status_code == 200
    assert violation_client.delete('/violations', headers=headers).json()['cleared'] == 1


@pytest.mark.parametrize('host', ['192.168.1.20:8000', 'localhost:8000', '[::1]:8000'])
def test_console_origin_matching_its_host_is_accepted(client, host):
    headers = {'Host': host, 'Origin': f'http://{host}'}
    assert client.delete('/violations', headers=headers).status_code == 200


def test_reading_is_not_blocked_by_origin(client):
    headers = {'Origin': 'http://evil.example', 'Sec-Fetch-Site': 'cross-site'}
    assert client.get('/health', headers=headers).status_code == 200


def test_a_foreign_upload_is_refused_before_its_body_is_read(client):
    sent, reads = [], []

    async def receive():
        reads.append(1)
        return {'type': 'http.request', 'body': b'x', 'more_body': False}

    async def send(message):
        sent.append(message)

    scope = {'type': 'http', 'http_version': '1.1', 'method': 'POST', 'scheme': 'http',
             'path': '/videos', 'raw_path': b'/videos', 'query_string': b'', 'root_path': '',
             'server': ('127.0.0.1', 8000), 'client': ('127.0.0.1', 50000),
             'headers': [(b'host', b'127.0.0.1:8000'), (b'origin', b'http://evil.example'),
                         (b'content-type', b'multipart/form-data; boundary=x'),
                         (b'content-length', b'1000000')]}
    asyncio.run(main.app(scope, receive, send))
    assert sent[0]['status'] == 403
    assert not reads


# A DNS name made to point at this app matches its own Origin, so every request
# must be addressed to localhost, an IP address or the name in SEATBELT_HOST.

def call(method, path, host, server='127.0.0.1', origin=None):
    """Status and body of one request with exactly this Host (None = no header),
    arriving on this server address."""
    headers = [] if host is None else [(b'host', host.encode('latin-1'))]
    if origin:
        headers.append((b'origin', origin.encode('latin-1')))
    sent = []

    async def receive():
        return {'type': 'http.request', 'body': b'', 'more_body': False}

    async def send(message):
        sent.append(message)

    scope = {'type': 'http', 'http_version': '1.1', 'method': method, 'scheme': 'http',
             'path': path, 'raw_path': path.encode(), 'query_string': b'', 'root_path': '',
             'server': (server, 8000), 'client': (server, 50000), 'headers': headers}
    asyncio.run(main.app(scope, receive, send))
    return sent[0]['status'], b''.join(m.get('body', b'') for m in sent[1:])


# loopback, IPv4-mapped loopback, LAN, Docker
SERVERS = ['127.0.0.1', '::ffff:127.0.0.1', '192.168.1.20', '172.18.0.2']


@pytest.mark.parametrize('server', SERVERS)
@pytest.mark.parametrize('method, path', [('GET', '/violations'), ('GET', '/'),
                                          ('DELETE', '/violations')])
def test_a_foreign_name_is_refused_on_every_connection(violation_client, server,
                                                       method, path):
    upload(violation_client)
    status, body = call(method, path, 'evil.example:8000', server,
                        origin='http://evil.example:8000')
    assert status == 403
    assert b'localhost or its IP address' in body
    assert len(violation_client.get('/violations').json()['violations']) == 1


@pytest.mark.parametrize('host', [
    None, '', 'evil.example', 'my-pc:8000', 'testserver', '127.1', '2130706433',
    '0x7f.0.0.1', '127.000.000.001', '::1', '[127.0.0.1]', '[broken', '[::1]evil',
    'evil@localhost', 'localhost.evil.example', '127.0.0.1.evil.example',
])
def test_other_host_values_are_refused(client, host):
    assert call('GET', '/health', host)[0] == 403


@pytest.mark.parametrize('host', [
    'localhost', 'localhost:8000', 'LocalHost.:8000', '127.0.0.1:8000',  # HEALTHCHECK, curl
    '192.168.1.20:8000', '10.0.0.5', '[::1]:8000', '[fd00::5]:8000',  # phone by IP
])
@pytest.mark.parametrize('server', SERVERS)
def test_localhost_and_ip_addresses_are_accepted(client, host, server):
    assert call('GET', '/health', host, server)[0] == 200


@pytest.mark.parametrize('setting, host, status', [
    ('My-PC', 'my-pc:8000', 200), ('my-pc.local', 'MY-PC.LOCAL', 200),
    ('my-pc', 'other-pc:8000', 403), ('my-pc', 'my-pc.evil.example', 403),
])
def test_the_name_in_seatbelt_host_is_accepted(monkeypatch, client, setting, host, status):
    monkeypatch.setattr(main, 'HOST', setting)
    assert call('GET', '/health', host)[0] == status


@pytest.mark.parametrize('origin, host, status', [
    ('http://localhost:80', 'localhost', 200), ('http://localhost', 'localhost:80', 200),
    ('https://localhost:443', 'localhost', 200), ('https://localhost', 'localhost:443', 200),
    ('http://localhost', 'localhost:443', 403), ('https://localhost', 'localhost:80', 403),
    ('http://localhost:8080', 'localhost', 403),
])
def test_an_implied_default_port_is_the_same_port(client, origin, host, status):
    assert call('DELETE', '/violations', host, origin=origin)[0] == status


# ---------- which address the browser opens ----------

@pytest.mark.parametrize('host, url', [
    ('127.0.0.1', 'http://localhost:8000'), ('0.0.0.0', 'http://localhost:8000'),
    ('::', 'http://localhost:8000'), ('192.168.1.20', 'http://192.168.1.20:8000'),
    ('fd00::5', 'http://[fd00::5]:8000'),
])
def test_browser_opens_the_address_the_server_listens_on(monkeypatch, client, host, url):
    opened = []

    class Now:
        def __init__(self, delay, function, args):
            self.start = lambda: function(*args)

    monkeypatch.setattr(main, 'HOST', host)
    monkeypatch.setattr(main.threading, 'Timer', Now)
    monkeypatch.setattr(main.webbrowser, 'open', opened.append)
    monkeypatch.setattr(main.app.state, 'open_browser', True, raising=False)
    with TestClient(main.app, base_url=BASE_URL):
        pass
    assert opened == [url]

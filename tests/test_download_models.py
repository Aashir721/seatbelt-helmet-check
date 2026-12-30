"""download_models with a fake urlopen: no network, temp folder only."""
import hashlib
import importlib

import download_models
import pytest

PAYLOAD = b'fake model weights' * 100
GOOD_HASH = hashlib.sha256(PAYLOAD).hexdigest()


class FakeResponse:
    def __init__(self, chunks, error=None):
        self.chunks = list(chunks)
        self.error = error
        self.headers = {'Content-Length': str(len(PAYLOAD))}

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def read(self, size):
        if self.chunks:
            return self.chunks.pop(0)
        if self.error:
            raise self.error
        return b''


def serve(monkeypatch, chunks, error=None):
    calls = []

    def fake_urlopen(request, timeout=None):
        calls.append(timeout)
        return FakeResponse(chunks, error)
    monkeypatch.setattr(download_models.urllib.request, 'urlopen', fake_urlopen)
    return calls


def run(sha256=GOOD_HASH):
    download_models.download('http://test.invalid/m.pt', 'models/m.pt', 'test', sha256)


def test_success_leaves_only_the_final_file(tmp_path, monkeypatch):
    calls = serve(monkeypatch, [PAYLOAD[:500], PAYLOAD[500:]])
    run()
    assert (tmp_path / 'models' / 'm.pt').read_bytes() == PAYLOAD
    assert [p.name for p in (tmp_path / 'models').iterdir()] == ['m.pt']
    assert calls == [download_models.TIMEOUT_SECONDS]


@pytest.mark.parametrize('error', [TimeoutError('slow'), KeyboardInterrupt()])
def test_interrupted_download_leaves_nothing(tmp_path, monkeypatch, error):
    serve(monkeypatch, [PAYLOAD[:500]], error)
    with pytest.raises(type(error)):
        run()
    assert list((tmp_path / 'models').iterdir()) == []


@pytest.mark.parametrize('chunks', [[b'not the model'], [PAYLOAD[:500]]],
                         ids=['wrong-content', 'short-read'])
def test_wrong_hash_leaves_nothing(tmp_path, monkeypatch, chunks):
    serve(monkeypatch, chunks)
    with pytest.raises(ValueError, match='SHA-256 mismatch'):
        run()
    assert list((tmp_path / 'models').iterdir()) == []


def test_main_exits_1_on_bad_download(tmp_path, monkeypatch):
    serve(monkeypatch, [b'not the model'])
    with pytest.raises(SystemExit) as exit_info:
        download_models.main()
    assert exit_info.value.code == 1
    assert list((tmp_path / 'models').iterdir()) == []


def test_a_failed_optional_model_does_not_fail_the_run(tmp_path, monkeypatch):
    monkeypatch.setattr(download_models, 'MODELS', {
        'models/m.pt': ('http://test.invalid/m.pt', 'required', GOOD_HASH)})
    monkeypatch.setattr(download_models, 'OPTIONAL_MODELS', {
        'models/h.pt': ('http://test.invalid/h.pt', 'optional', 'wrong')})
    serve(monkeypatch, [PAYLOAD])
    download_models.main()
    assert [p.name for p in (tmp_path / 'models').iterdir()] == ['m.pt']


def test_custom_model_paths_are_where_the_downloads_go(monkeypatch):
    names = ('SEATBELT_MODEL', 'PLATE_MODEL', 'GATE_MODEL')
    try:
        with monkeypatch.context() as patch:
            for name in names:
                patch.setenv(name, f'weights/{name}.pt')
            importlib.reload(download_models)
            assert list(download_models.MODELS) == [f'weights/{n}.pt' for n in names]
    finally:
        importlib.reload(download_models)


def test_manual_placement_message_names_every_required_model(monkeypatch, capsys):
    serve(monkeypatch, [b'not the model'])
    with pytest.raises(SystemExit):
        download_models.main()
    output = capsys.readouterr().out
    for dest in download_models.MODELS:
        assert dest in output


def test_custom_helmet_path_is_honoured_and_existing_files_are_kept(tmp_path, monkeypatch):
    names = ('SEATBELT_MODEL', 'PLATE_MODEL', 'GATE_MODEL', 'HELMET_MODEL')
    own = tmp_path / 'own'
    own.mkdir()
    try:
        with monkeypatch.context() as patch:
            for name in names:
                patch.setenv(name, f'own/{name}.pt')
            importlib.reload(download_models)
            assert list(download_models.OPTIONAL_MODELS) == ['own/HELMET_MODEL.pt']
            for name in names[1:]:  # one is missing, so the downloader does run
                (own / f'{name}.pt').write_bytes(b'mine')
            calls = serve(patch, [b'not the model'])
            with pytest.raises(SystemExit):
                download_models.main()
            assert len(calls) == 1
            assert {p.name: p.read_bytes() for p in own.iterdir()} == {
                f'{name}.pt': b'mine' for name in names[1:]}
    finally:
        importlib.reload(download_models)

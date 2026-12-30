"""The web console's static files: served, self-contained, and matching each other."""
import re
import shutil
import subprocess
from pathlib import Path

import pytest

STATIC = Path(__file__).resolve().parent.parent / 'static'
PAGE = (STATIC / 'index.html').read_text(encoding='utf-8')
SCRIPT = (STATIC / 'app.js').read_text(encoding='utf-8')
PAGE_IDS = re.findall(r'\bid="([^"]+)"', PAGE)


def test_page_and_the_files_it_names_are_served(client):
    page = client.get('/').text
    assets = re.findall(r'(?:href|src)="(/static/[^"]+)"', page)
    assert [a.split('?')[0] for a in assets] == ['/static/style.css', '/static/app.js']
    for asset in assets:
        assert client.get(asset).status_code == 200


def test_script_behaviour_in_node():
    node = shutil.which('node')
    if not node:
        pytest.skip('Node.js is not installed, so static/app.js cannot be run')
    script = Path(__file__).with_name('ui_behaviour.js')
    result = subprocess.run([node, str(script)], capture_output=True, text=True,
                            encoding='utf-8', timeout=60, check=False)
    assert result.returncode == 0, result.stdout + result.stderr
    assert 'behaviour checks passed' in result.stdout


def test_every_id_the_script_looks_up_is_in_the_page():
    wanted = set(re.findall(r'(?:\$|setText|showText|show)\("([\w-]+)"', SCRIPT))
    assert {'case-img', 'desk-case', 'history-body', 'ask'} <= wanted
    assert wanted <= set(PAGE_IDS)
    # these two are looked up through a list
    assert {'confirm-btn', 'dismiss-btn'} <= set(PAGE_IDS)


def test_ids_are_unique():
    assert len(PAGE_IDS) == len(set(PAGE_IDS))


@pytest.mark.parametrize('name', sorted(p.name for p in STATIC.iterdir()))
def test_static_files_load_nothing_from_other_places(name):
    text = (STATIC / name).read_text(encoding='utf-8')
    assert not re.findall(r'https?:|@import|["\'(]//\w', text)


def test_the_page_has_its_own_icon():
    # without one, every browser asks for /favicon.ico and gets 404
    assert re.search(r'<link rel="icon" href="data:image/svg\+xml,<svg ', PAGE)

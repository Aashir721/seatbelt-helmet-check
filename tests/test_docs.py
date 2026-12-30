"""The documents, the folder layout and the limits and names written in two places."""
import json
import os
import re
import runpy
from pathlib import Path
from typing import get_args

import pytest

import main
from src.utils import EVIDENCE_LABELS
from src.video import MAX_SECONDS
from src.violation_tracker import CHECK_TYPES, STATUSES

ROOT = Path(__file__).resolve().parent.parent
DOCS = [ROOT / 'README.md', ROOT / 'models' / 'README.md', *(ROOT / 'docs').rglob('*.md')]
# not published: see .gitignore
PRIVATE_DIRS = {'.git', '.idea', '__pycache__', 'output', 'uploads_tmp',
                'backups', 'datasets', 'runs', 'htmlcov'}
PRIVATE_FILES = re.compile(r'start_local\.ps1|.*\.local\.md|\.env.*|\.coverage|'
                           r'violations.*\.(csv|json)|.*\.(db.*|pt|onnx|pyc|part)')


def read(path):
    return path.read_text(encoding='utf-8')


def prose(path):
    """A document without its code blocks, where # is a comment and not a heading."""
    return re.sub(r'^ *```.*?^ *```', '', read(path), flags=re.MULTILINE | re.DOTALL)


def exists_exactly(path):
    """Is the path there with this exact case? GitHub and Linux care, Windows not."""
    path = Path(os.path.normpath(path))
    if not path.is_relative_to(ROOT):
        return False
    folder = ROOT
    for part in path.relative_to(ROOT).parts:
        if not folder.is_dir() or part not in os.listdir(folder):
            return False
        folder = folder / part
    return True


def anchors(path):
    """The heading addresses GitHub makes for a document."""
    found = []
    for title in re.findall(r'^#{1,6} +(.+?) *$', prose(path), flags=re.MULTILINE):
        slug = re.sub(r'[^\w\- ]', '', title.lower()).replace(' ', '-')
        repeats = sum(a == slug or re.fullmatch(re.escape(slug) + r'-\d+', a) is not None
                      for a in found)
        found.append(f'{slug}-{repeats}' if repeats else slug)
    return found


@pytest.mark.parametrize('doc', DOCS, ids=lambda d: d.relative_to(ROOT).as_posix())
def test_links_pictures_and_anchors_exist(doc):
    text = prose(doc)
    links = re.findall(r'\]\(([^)\s]+)\)', text) + re.findall(r'(?:src|href)="([^"]+)"', text)
    broken = []
    for link in links:
        if re.match(r'[a-z]+:', link):  # another website
            continue
        name, _, anchor = link.partition('#')
        target = doc.parent / name if name else doc
        if not exists_exactly(target) or (anchor and anchor not in anchors(target)):
            broken.append(link)
    assert not broken


def test_the_notebook_has_no_relative_links():
    """Opened in Colab, the notebook is alone: such a link leads nowhere."""
    cells = json.loads(read(ROOT / 'notebooks' / 'train_models.ipynb'))['cells']
    text = ''.join(''.join(c['source']) for c in cells if c['cell_type'] == 'markdown')
    links = re.findall(r'\]\(([^)\s]+)\)', text) + re.findall(r'(?:src|href)="([^"]+)"', text)
    assert [link for link in links if not re.match(r'[a-z]+:', link)] == []


def test_every_path_of_the_readme_layout_exists():
    block = re.search(r'## Project layout\n+```\n(.*?)```', read(ROOT / 'README.md'), re.DOTALL)
    paths = []
    for line in block.group(1).splitlines():
        names = re.split(r' {2,}', line)[0]  # two or more spaces start the description
        paths += [name.strip() for name in names.split(',')]
    assert len(paths) > 15
    assert [p for p in paths if not exists_exactly(ROOT / p)] == []


def published_files():
    for folder, dirs, files in os.walk(ROOT):
        dirs[:] = [d for d in dirs if d not in PRIVATE_DIRS
                   and not d.startswith(('.venv', '.pytest', '.ruff'))]
        for name in files:
            if not PRIVATE_FILES.fullmatch(name):
                yield Path(folder, name)


def test_published_files_hold_no_private_path_or_address():
    patterns = [r'(?<![A-Za-z\\])[A-Z]:(?:\\{1,2}|/)(?!secret\b)[A-Za-z]',  # a drive path
                r'[\\/]Users[\\/]\w',
                r'/home/(?!app\b|runner\b)\w+/',
                r'[\w.+-]+@(?!users\.noreply)[A-Za-z][\w-]*\.[A-Za-z]{2,}\b']
    bad = []
    for path in published_files():
        data = path.read_bytes()
        if b'\0' in data[:8000]:  # pictures
            continue
        text = data.decode('utf-8')
        bad += [f'{path.relative_to(ROOT)}: {found.group()}'
                for pattern in patterns for found in re.finditer(pattern, text)]
    assert bad == []


def test_app_and_downloader_name_the_same_default_models(monkeypatch):
    for name in ('SEATBELT_MODEL', 'PLATE_MODEL', 'GATE_MODEL', 'HELMET_MODEL'):
        monkeypatch.delenv(name, raising=False)
    app = runpy.run_path(str(ROOT / 'main.py'))  # reads the variables afresh
    downloads = runpy.run_path(str(ROOT / 'scripts' / 'download_models.py'))
    assert list(downloads['MODELS']) == [app['SEATBELT_MODEL'], app['PLATE_MODEL'],
                                         app['GATE_MODEL']]
    assert list(downloads['OPTIONAL_MODELS']) == [app['HELMET_MODEL']]


def test_api_names_are_the_stored_names():
    assert get_args(main.Status) == STATUSES
    assert get_args(main.CheckType) == CHECK_TYPES


def test_the_page_states_the_real_limits():
    page = read(ROOT / 'static' / 'index.html')
    assert f'JPG or PNG up to {main.MAX_UPLOAD_MB} MB' in page
    assert f'Video up to {MAX_SECONDS // 60} minutes and {main.MAX_VIDEO_MB} MB' in page


def test_every_reason_on_a_picture_has_a_text_in_the_console():
    reasons = re.search(r'const REASONS = \{(.*?)\n\};', read(ROOT / 'static' / 'app.js'), re.DOTALL)
    assert set(EVIDENCE_LABELS) <= set(re.findall(r'^ +(\w+):', reasons.group(1), re.MULTILINE))

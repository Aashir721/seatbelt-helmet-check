"""The real helmet model. Run with: pytest -m real_model (skips without the file)."""
import hashlib
import os
from pathlib import Path

import download_models
import numpy as np
import pytest

import src.utils  # noqa: F401  (must be imported before ultralytics, see src/utils.py)
from src.helmet import HelmetDetector

PATH = Path(os.environ.get('HELMET_MODEL') or
            Path(__file__).resolve().parent.parent / 'models' / 'helmet_yolo11m.pt')

pytestmark = [
    pytest.mark.real_model,
    pytest.mark.skipif(not PATH.is_file(), reason='the helmet model file is absent'),
]


def test_real_helmet_model_loads_with_the_expected_file_and_classes():
    [(_, _, expected)] = download_models.OPTIONAL_MODELS.values()
    # an own model given by HELMET_MODEL has another name and another hash
    if PATH.name == 'helmet_yolo11m.pt':
        assert hashlib.sha256(PATH.read_bytes()).hexdigest() == expected
    detector = HelmetDetector(str(PATH))
    assert set(detector.classes.values()) == {True, False}
    assert detector.heads(np.zeros((480, 640, 3), np.uint8)) == []

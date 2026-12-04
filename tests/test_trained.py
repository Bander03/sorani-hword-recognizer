"""Tests with the trained weights. Skipped unless all three weight files are in weights/.

The expected readings of the example images (all from adult writers) pin the whole pipeline: if preprocessing or
decoding changes by accident, these tests fail.
"""
import json
from pathlib import Path

import pytest

from conftest import HAS_TRAINED, ROOT, TRAINED
from sorani_hwr.preprocess import read_image

pytestmark = pytest.mark.skipif(not HAS_TRAINED, reason="trained weights not installed (run sorani-hwr-weights)")
EXPECTED = Path(__file__).resolve().parent / "data" / "expected_examples.json"


@pytest.fixture(scope="module")
def trained():
    from sorani_hwr.recognizer import Recognizer
    return Recognizer(TRAINED, device="cpu")


def test_weights_have_correct_checksums():
    from sorani_hwr.weights import check
    assert set(check(TRAINED).values()) == {"ok"}


@pytest.mark.skipif(not EXPECTED.is_file(), reason="no expected readings recorded")
def test_example_readings(trained):
    exp = json.loads(EXPECTED.read_text(encoding="utf-8"))
    for name, want in exp.items():
        r = trained.recognize([read_image(ROOT / "examples" / name)])[0]
        assert r["text"] == want["ensemble"], name
        assert r["greedy"] == want["greedy"], name

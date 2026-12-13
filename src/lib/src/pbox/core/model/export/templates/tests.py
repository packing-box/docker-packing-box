# -*- coding: UTF-8 -*-
""" Tests of $title against the values recorded at export time by the Packing Box (tests/data/expected.json):
     - the model, on feature vectors of the training dataset (predictions identical, probabilities within 1e-9) ;
     - the feature extraction, on the executables checked at export time, if they are available: set SAMPLES to a
        folder holding them (they are matched by SHA256 ; they are not distributed with the tool).
"""
import hashlib
import json
import os
from pathlib import Path

import pytest

import $package
from $package.portable.runtime import predict as _predict
from $package import model as _M

EXPECTED = json.loads(Path(__file__).parent.joinpath("data", "expected.json").read_text())


@pytest.mark.parametrize("row", EXPECTED['model'], ids=lambda r: r['id'])
def test_model(row):
    cls, proba = _predict(_M.MODEL, row['x'])
    assert str(cls) == str(row['class'])
    if row['probability'] is not None:
        assert all(abs(proba[c] - p) <= 1e-9 for c, p in zip(_M.MODEL['steps'][-1]['classes'], row['probability']))


def _samples():
    folder = os.environ.get("SAMPLES")
    if not folder:
        return {}
    found = {}
    for f in Path(folder).rglob("*"):
        if f.is_file():
            found.setdefault(hashlib.sha256(f.read_bytes()).hexdigest(), f)
    return found


@pytest.mark.skipif(not os.environ.get("SAMPLES"), reason="set SAMPLES to a folder with the executables")
def test_features():
    samples, checked = _samples(), 0
    for sha256, exp in EXPECTED['files'].items():
        if sha256 not in samples:
            continue
        r = $package.predict(samples[sha256], with_features=True)
        assert r['format'] == exp['format']
        assert $package.vector(r['features']) == exp['x']
        assert str(r['class']) == str(exp['class'])
        checked += 1
    assert checked > 0, "none of the expected executables was found in SAMPLES"


def test_not_an_executable(tmp_path):
    from $package.__main__ import main
    f = tmp_path / "file.txt"
    f.write_text("not an executable")
    assert main([str(f)]) == 1

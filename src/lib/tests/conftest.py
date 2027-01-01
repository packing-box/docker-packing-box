# -*- coding: UTF-8 -*-
""" Shared setup of the unit tests.

pbox computes its workspace (~/.packing-box) when it is imported and creates folders in there ; hence, before any
 import, HOME is set to a temporary folder holding the configuration and the data of the repository (src/conf, src/data).
 The tests therefore need neither the box nor its tools, and never touch the workspace of the user.

The features of PE files rely on a tool of the box, pefeats ; it is replaced with its port to Python (pbox.portable),
 whose output is the same (see test_portable.py), even if the tool is installed, so that results are the same everywhere.
"""
import atexit
import os
import shutil
import struct
import sys
import tempfile
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1].joinpath("src")
REPO = Path(__file__).resolve().parents[3]
SAMPLES = REPO.joinpath("tests", "samples")

HOME = Path(tempfile.mkdtemp(prefix="pbox-tests-"))
atexit.register(shutil.rmtree, HOME, ignore_errors=True)
os.environ['HOME'] = str(HOME)
os.environ['MPLBACKEND'] = "Agg"
# temporary files go there too, especially the backups of datasets (see Dataset.backup), not to mix with those of the user
tempfile.tempdir = os.environ['TMPDIR'] = str(HOME.joinpath("tmp"))
HOME.joinpath("tmp").mkdir()
WORKSPACE = HOME.joinpath(".packing-box")
WORKSPACE.mkdir()
shutil.copytree(REPO.joinpath("src", "conf"), WORKSPACE.joinpath("conf"))
shutil.copytree(REPO.joinpath("src", "data"), WORKSPACE.joinpath("data"))
# the default folder of the experiments (/mnt/packing-box/experiments) only exists in the box
WORKSPACE.joinpath("experiments.env").write_text(str(HOME.joinpath("experiments")))
sys.path.insert(0, str(SRC))
PEFEATS = HOME.joinpath("bin", "pefeats")
PEFEATS.parent.mkdir()
PEFEATS.write_text(f'''#!{sys.executable}
import sys
sys.path.insert(0, {str(SRC.joinpath("pbox"))!r})  # (not to import pbox itself, which is slower)
from portable.extractors.pefeats import pefeats, PefeatsError
try:
    print(",".join([sys.argv[1]] + pefeats(sys.argv[1])))
except PefeatsError as e:
    sys.exit(f"pefeats: {{e}}")
''')
PEFEATS.chmod(0o755)
os.environ['PATH'] = f"{PEFEATS.parent}{os.pathsep}{os.environ.get('PATH', os.defpath)}"


def make_elf64(code):
    """ Make the smallest ELF64 executable running the given x86-64 code: a header, one segment and no section. """
    base, offset = 0x400000, 0x78
    size = offset + len(code)
    header = b"\x7fELF" + bytes([2, 1, 1]) + b"\0" * 9
    header += struct.pack("<HHIQQQIHHHHHH", 2, 62, 1, base + offset, 64, 0, 0, 64, 56, 1, 64, 0, 0)
    return header + struct.pack("<IIQQQQQQ", 1, 5, 0, base, base, size, size, 0x1000) + code


@pytest.fixture
def elf(tmp_path):
    """ An ELF64 whose control flow graph is known: a test, its two branches and the end that they share. """
    path = tmp_path.joinpath("branches")
    path.write_bytes(make_elf64(bytes.fromhex("85ff"            # 400078  test edi, edi
                                              "7407"            # 40007a  je   400083
                                              "b801000000"      # 40007c  mov  eax, 1
                                              "eb05"            # 400081  jmp  400088
                                              "b802000000"      # 400083  mov  eax, 2
                                              "f4")))           # 400088  hlt
    return path


@pytest.fixture
def sample():
    """ A function giving the path of a PE sample of the repository from its name. """
    return lambda name: next(SAMPLES.rglob(name))


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    """ An empty workspace, used by pbox for the duration of a test. """
    pytest.importorskip("pbox")
    from pbox.helpers import entities
    path = tmp_path.joinpath("workspace")
    path.mkdir()
    previous = config['workspace']
    config['workspace'] = path
    monkeypatch.setattr(entities, "_CACHE", {})
    monkeypatch.chdir(tmp_path)
    yield path
    config['workspace'] = previous


@pytest.fixture
def labels():
    """ The labels of the PE samples of the repository, per hash. """
    from pbox import Executable
    return {Executable(str(p)).hash: "-" if "not-packed" in p.parts else p.parent.name.lower()
            for p in SAMPLES.rglob("*.exe")}


@pytest.fixture
def dataset(workspace, labels):
    """ A dataset with the PE samples of the repository. """
    from pbox import Dataset
    ds = Dataset("samples")
    ds.update(str(SAMPLES), labels=labels, silent=True)
    return ds


@pytest.fixture
def fileless(workspace):
    """ A fileless dataset of 60 made-up samples ; 'entropy' tells the packed ones, 'noise' tells nothing, 'constant'
         has no variance. """
    import random
    import pandas as pd
    from pbox import Dataset
    rnd, rows = random.Random(42), []
    for i in range(60):
        packed = i % 2
        rows.append({'hash': f"{i:064x}", 'realpath': f"/samples/{i}.exe", 'format': ["PE32", "PE64"][i % 4 > 1],
                     'signature': "PE32 executable", 'size': 20000 + 1000 * i, 'ctime': "2025-01-01 00:00:00",
                     'mtime': "2025-01-02 00:00:00", 'entropy': (5., 7.5)[packed] + rnd.random() / 2,
                     'noise': rnd.random(), 'constant': 1, 'label': ["-", "upx", "-", "mew"][i % 4]})
    folder = workspace.joinpath("datasets", "fake")
    folder.mkdir(parents=True)
    pd.DataFrame(rows).to_csv(folder.joinpath("data.csv"), sep=";", index=False)
    import json
    folder.joinpath("features.json").write_text(json.dumps({'entropy': "Entropy", 'noise': "Noise", 'constant': "One"}))
    folder.joinpath("metadata.json").write_text(json.dumps({
        'formats': ["PE32", "PE64"], 'executables': 60, 'counts': {'-': 30, 'upx': 15, 'mew': 15}, 'sources': []}))
    return Dataset.load("fake")

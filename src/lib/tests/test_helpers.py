# -*- coding: UTF-8 -*-
""" Tests for the helpers (pbox.helpers): formats, files, archives, data, arguments, YAML configuration. """
import math

import pytest

pytest.importorskip("pbox")
from pbox.helpers import args, files, formats, items, utils  # noqa: E402


# ------------------------------------------------------ formats -------------------------------------------------------
def test_expand_and_collapse_formats():
    assert formats.expand_formats("PE") == [".NET", "MSDOS", "PE32", "PE64"]
    assert formats.expand_formats("ELF", "PE32") == ["ELF32", "ELF64", "PE32"]
    assert len(formats.expand_formats("All")) == 9
    assert formats.expand_formats("unknown") == []
    assert formats.collapse_formats("ELF32", "ELF64") == ["ELF"]
    assert sorted(formats.collapse_formats("ELF32", "ELF64", "PE32")) == ["ELF", "PE32"]
    assert formats.collapse_formats(*formats.expand_formats("All")) == ["All"]
    assert formats.collapse_formats(None) == []


def test_format_group():
    assert formats.get_format_group("PE64") == "PE"
    assert formats.get_format_group("Mach-Ou", True) == "macho"
    for bad in (None, "unknown"):
        with pytest.raises(ValueError):
            formats.get_format_group(bad)


def test_exe_format_dict():
    d = formats.ExeFormatDict({'All': {'a': 1}, 'PE': {'b': 2}, 'PE32': {'c': 3}})
    assert d['PE32'] == {'a': 1, 'b': 2, 'c': 3}
    with pytest.raises(ValueError):
        d['unknown']


def test_exe_format_dict_does_not_mix_formats():
    """ Reading the values of a format shall not add them to those of the others. """
    d = formats.ExeFormatDict({'All': {'a': 1}, 'PE': {'b': 2}})
    assert d['PE32'] == {'a': 1, 'b': 2}
    assert d['ELF32'] == {'a': 1}


# ------------------------------------------------------- utils --------------------------------------------------------
def test_entropy():
    assert utils.entropy(b"") == 0.
    assert utils.entropy(b"A" * 100) == 0.
    assert utils.entropy(bytes(range(256))) == pytest.approx(8.)
    assert utils.entropy(b"AB" * 50) == pytest.approx(1.)
    with pytest.raises(ValueError):
        utils.entropy(b"AB", k=257)


def test_get_strings():
    strings = utils.get_strings(b"\x00\x01hello world\x00ab\x00\x00" + "windows".encode("utf-16le"))
    assert "hello world" in strings and "windows" in strings and "ab" not in strings


@pytest.mark.parametrize("name,expected", [("upx-3.96", "upx"), ("upx", "upx"), ("my-packer", "my-packer"),
                                           ("fsg-1.0b2", "fsg")])
def test_strip_version(name, expected):
    assert utils.strip_version(name) == expected


def test_shorten_str():
    assert utils.shorten_str("short") == "short"
    assert len(utils.shorten_str("x" * 100)) == 80
    s = utils.shorten_str(",".join(["packer"] * 20), 40)
    assert s.endswith("...") and len(s) <= 40


def test_labels():
    assert [utils.bin_label(l) for l in ("-", "?", "upx", "True", "False")] == [0, -1, 1, 1, 0]
    metadata = {'counts': {'-': 2, '?': 1, 'upx': 3}}
    assert utils.get_counts(metadata) == {'upx': 3}
    assert utils.get_counts(metadata, False) == {'-': 2, 'upx': 3}


def test_benchmark():
    result, duration = utils.benchmark(lambda x: x + 1)(1)
    assert result == 2 and duration >= 0.


# ------------------------------------------------------ arguments -----------------------------------------------------
def test_expand_parameters():
    assert args.expand_parameters("a=1,b=text", "c=[1;2]".replace(";", "|")) == {'a': 1, 'b': "text", 'c': "[1|2]"}
    assert args.expand_parameters("a=(1,2);b=.5", sep=";") == {'a': (1, 2), 'b': .5}


def test_percentage():
    assert args.percentage("50") == .5 and args.percentage2("50") == 50.
    for f in (args.percentage, args.percentage2):
        with pytest.raises(ValueError):
            f("101")


def test_legend_location():
    assert args.legend_location("upper-left") == "upper left"
    with pytest.raises(ValueError):
        args.legend_location("middle-left")


def test_exe_format():
    assert args.exe_format("PE32") == "PE32"
    with pytest.raises(ValueError):
        args.exe_format("unknown")


def test_existing_entities(dataset):
    assert args.dataset_exists()("samples") == "samples" and args.dataset_exists()("all") == "all"
    for check in (args.dataset_exists(), args.model_exists(), args.experiment_exists()):
        with pytest.raises(ValueError):
            check("missing")
    assert args.dataset_exists(True)("missing") == "missing"


# ------------------------------------------------- files and archives -------------------------------------------------
def test_locator(workspace, dataset):
    assert files.Locator("dataset://samples").basename == "samples"
    workspace.joinpath("conf").mkdir()
    workspace.joinpath("conf", "features.yml").write_text("")
    assert str(files.Locator("conf://features")) == str(workspace.joinpath("conf", "features.yml"))
    with pytest.raises(Exception, match="not a valid scheme"):
        files.Locator("unknown://x")
    h = dataset._data.hash.iloc[0]
    assert files.Locator(f"executable://{h}").hash == h


def test_find_files_in_folder(tmp_path):
    for name in ("a1.txt", "a2.txt", "b.txt"):
        tmp_path.joinpath(name).touch()
    found = files.find_files_in_folder(str(tmp_path.joinpath(r"a\d")))
    assert sorted(p.basename for p in found) == ["a1.txt", "a2.txt"]


@pytest.mark.parametrize("extension", ["zip"])
def test_archive(tmp_path, extension):
    from pbox.helpers import is_archive, read_archive, write_archive
    source, out = tmp_path.joinpath("source"), tmp_path.joinpath(f"out.{extension}")
    source.joinpath("sub").mkdir(parents=True)
    source.joinpath("one.txt").write_text("1")
    source.joinpath("sub", "two.txt").write_text("2")
    write_archive(out, source)
    assert is_archive(out) and not is_archive(source.joinpath("one.txt"))
    content = {p.basename: p.read_text() for p in read_archive(out, tmp_path.joinpath("dst"), keep_files=True)}
    assert content == {'one.txt': "1", 'two.txt': "2"}


# ----------------------------------------------------- fuzzy hashes ---------------------------------------------------
@pytest.mark.parametrize("algorithm", ["ssdeep", "tlsh"])
def test_fuzzy_hashes(sample, algorithm):
    from pbox.helpers import fuzzhash
    f = getattr(fuzzhash, algorithm)
    h1, h2 = f(sample("calc.exe")), f(sample("upx_calc.exe"))
    assert h1 != h2 and fuzzhash._hash_format(h1) == fuzzhash._hash_format(h2) == algorithm
    same, different = fuzzhash.compare_fuzzy_hashes(h1, h1), fuzzhash.compare_fuzzy_hashes(h1, h2)
    # ssdeep gives a similarity, tlsh a distance
    assert (same == 100 and different < 100) if algorithm == "ssdeep" else (same == 0 and different > 0)


def test_fuzzy_hashes_of_different_algorithms(sample):
    from pbox.helpers import fuzzhash
    p = sample("calc.exe")
    with pytest.raises(ValueError):
        fuzzhash.compare_fuzzy_hashes(fuzzhash.ssdeep(p), fuzzhash.tlsh(p))


# ------------------------------------------------------- data ---------------------------------------------------------
def test_filter_data():
    import pandas as pd
    from pbox.helpers import filter_data, filter_data_iter
    df = pd.DataFrame({'hash': list("abcd"), 'size': [1, 2, 3, 4], 'label': ["-", "upx", "-", "upx"]})
    assert list(filter_data(df, "size > 2").hash) == ["c", "d"]
    assert len(filter_data(df)) == len(filter_data(df, "ALL")) == 4
    assert filter_data(df, "unknown > 2") is None and filter_data(df, "size >") is None
    assert [r.hash for r in filter_data_iter(df, "label == 'upx'", progress=False)] == ["b", "d"]
    assert len(list(filter_data_iter(df, limit=3, progress=False))) == 3


def test_get_data():
    from pbox.helpers import get_data
    data = get_data("PE32")
    assert ".text" in data['STANDARD_SECTION_NAMES'] and "UPX0" in data['COMMON_PACKER_SECTION_NAMES']
    assert any(k.lower() == "kernel32.dll" for k in data['COMMON_DLL_IMPORTS'])


def test_reduce_data():
    import numpy as np
    import pandas as pd
    from pbox.helpers import reduce_data
    X = pd.DataFrame(np.random.default_rng(42).random((40, 6)))
    assert reduce_data(X, n_components=2).shape == (40, 2)


# --------------------------------------------------------- YAML -------------------------------------------------------
def test_yaml_defaults(tmp_path):
    from pbox.helpers import load_yaml_config, Path
    p = Path(str(tmp_path.joinpath("items.yml")))
    p.write_text("defaults:\n  keep: false\n  source: none\none:\n  keep: true\ntwo:\n  source: here\n")
    assert dict(load_yaml_config(p)) == {'one': {'keep': True, 'source': "none"},
                                       'two': {'keep': False, 'source': "here"}}
    with pytest.raises(ValueError):
        dict(load_yaml_config(p, no_defaults=("source", )))


def test_yaml_defaults_by_pattern(tmp_path):
    from pbox.helpers import load_yaml_config, Path
    p = Path(str(tmp_path.joinpath("items.yml")))
    p.write_text("defaults:\n  keep:\n    match:\n      - ^is_\n    value: false\nis_a: {}\nb: {}\n")
    assert {k: v['keep'] for k, v in load_yaml_config(p)} == {'is_a': False, 'b': True}


def test_yaml_folder(tmp_path):
    from pbox.helpers import load_yaml_config, Path
    tmp_path.joinpath("sub").mkdir()
    tmp_path.joinpath("defaults.yml").write_text("level: 1\n")
    tmp_path.joinpath("a.yml").write_text("one: {}\n")
    tmp_path.joinpath("sub", "b.yml").write_text("defaults:\n  level: 2\ntwo: {}\n")
    assert {k: v['level'] for k, v in load_yaml_config(Path(str(tmp_path)))} == {'one': 1, 'two': 2}


def test_expression():
    d = items.dict2({'name': "ratio", 'result': "a / b"})
    assert d({'a': 1, 'b': 2}) == .5
    with pytest.raises(NameError):
        d({'a': 1}, silent=True)
    with pytest.raises(Exception):  # no access to the builtins
        items.dict2({'name': "bad", 'result': "__import__('os').system('true')"})({}, silent=True)
    assert math.isclose(items.dict2({'name': "max", 'result': "max(x)"})({'x': [1, 2.5]}), 2.5)


def test_filter_archive(tmp_path, sample):
    """ Similar files are left out of the archive. """
    import shutil
    from pbox.helpers import filter_archive, read_archive, write_archive
    source = tmp_path.joinpath("source")
    source.mkdir()
    for src, dst in (("calc.exe", "a.exe"), ("calc.exe", "b.exe"), ("cmd.exe", "c.exe")):
        shutil.copy(sample(src), source.joinpath(dst))
    write_archive(tmp_path.joinpath("in.zip"), source)
    filter_archive(str(tmp_path.joinpath("in.zip")), str(tmp_path.joinpath("out.zip")), similarity_algorithm="ssdeep",
                   similarity_threshold=100)
    assert len(list(read_archive(tmp_path.joinpath("out.zip"), tmp_path.joinpath("dst"), keep_files=True))) == 2


def test_identifiers():
    from pbox.helpers import args
    assert args.alteration_identifier("add_common_api_import") == "add_common_api_import"
    assert args.feature_identifier("entropy") == args.characteristic_identifier("entropy") == "entropy"
    assert args.characteristic_identifier("label") == "label"
    for check in (args.alteration_identifier, args.feature_identifier, args.characteristic_identifier):
        with pytest.raises(ValueError):
            check("does-not-exist")

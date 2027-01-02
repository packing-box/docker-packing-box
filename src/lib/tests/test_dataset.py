# -*- coding: UTF-8 -*-
""" Tests for the datasets (pbox.core.dataset): with files (the PE samples of the repository) and without. """
import json
import shutil

import pytest

pytest.importorskip("pbox")
from conftest import SAMPLES  # noqa: E402
from pbox import Dataset, Executable, FilelessDataset  # noqa: E402


def _reload(name):
    """ Load a dataset from its files, not from the cache. """
    from pbox.helpers import entities
    entities._CACHE.clear()
    return Dataset.load(name)


# ------------------------------------------------------- make ---------------------------------------------------------
def test_update(dataset, labels):
    assert len(dataset) == 11 and dict(zip(dataset._data.hash, dataset._data.label)) == labels
    assert {p.basename for p in dataset.files.listdir()} == set(labels)
    ds = _reload("samples")
    assert type(ds) is Dataset and len(ds) == 11 and ds.labelling == 100.
    assert ds._metadata['formats'] == ["PE32"] and ds._metadata['counts']['upx'] == 3


def test_update_twice(dataset, labels):
    dataset.update(str(SAMPLES), labels=labels, silent=True)
    assert len(dataset) == 11


def test_update_without_labels(workspace):
    ds = Dataset("unlabelled")
    ds.update(str(SAMPLES), silent=True)
    assert set(ds._data.label) == {"?"} and ds.labelling == 0.


def test_update_limited(workspace):
    ds = Dataset("limited")
    ds.update(str(SAMPLES), n=3, silent=True)
    assert len(ds) == 3


def test_update_other_format(workspace):
    ds = Dataset("elf")
    ds.update(str(SAMPLES), formats=["ELF"], silent=True)
    assert len(ds) == 0


def test_update_from_archive(workspace, sample, tmp_path):
    from pbox import write_archive
    for d in ("source", "archives"):
        tmp_path.joinpath(d).mkdir()
    shutil.copy(sample("upx_calc.exe"), tmp_path.joinpath("source", "a.exe"))
    write_archive(tmp_path.joinpath("archives", "a.zip"), tmp_path.joinpath("source"))
    ds = Dataset("archived")
    ds.update(str(tmp_path.joinpath("archives")), silent=True)
    assert list(ds._data.hash) == [Executable(str(sample("upx_calc.exe"))).hash]


def test_ingest(workspace, tmp_path, labels):
    shutil.copytree(SAMPLES.joinpath("packed"), tmp_path.joinpath("packed"))
    Dataset("dummy", load=False).ingest(str(tmp_path.joinpath("packed")), min_samples=2, prefix="in-")
    assert sorted(Dataset.names) == ["in-aspack", "in-pecompact", "in-upx"]  # (NSPack has a single sample)
    assert len(Dataset.load("in-upx")) == 3


@pytest.mark.parametrize("parent", [".hidden", "excluded"])
def test_ingest_from_hidden_folder(workspace, tmp_path, parent):
    """ Only the subfolders of the target folder can be hidden or excluded, not its parents. """
    target = tmp_path.joinpath(parent, "packed")
    for source, name in (("UPX", "UPX"), ("ASPack", ".ASPack"), ("PECompact", "excluded")):
        shutil.copytree(SAMPLES.joinpath("packed", source), target.joinpath(name))
    Dataset("dummy", load=False).ingest(str(target), prefix="in-", exclude=["excluded"])
    assert Dataset.names == ["in-upx"] and len(Dataset.load("in-upx")) == 3


@pytest.mark.parametrize("packs", [True, False])
def test_make(workspace, packs):
    """ A packer that works gives packed samples, one that fails gives no sample labelled as packed. """
    from pbox import Packer
    packer = Packer.get("upx")
    saved = {k: packer.__dict__.get(k) for k in ("check", "_check", "pack")}
    def _pack(exe, **kw):
        if not packs:
            return
        exe.chmod(0o600)
        with open(str(exe), "ab") as f:
            f.write(b"packed")
        return "upx"
    packer.check, packer._check, packer.pack = lambda *a, **k: True, lambda *a, **k: True, _pack
    try:
        ds = Dataset("made", source_dir=[str(SAMPLES.joinpath("not-packed"))])
        ds.make(n=2, formats=["PE"], packer=[packer], pack_all=True)
    finally:
        for k, v in saved.items():
            packer.__dict__.pop(k) if v is None else setattr(packer, k, v)
    assert list(ds._data.label) == ["upx"] * 2 if packs else len(ds) == 0


# ------------------------------------------------------ content -------------------------------------------------------
def test_access(dataset, sample):
    e = Executable(str(sample("upx_calc.exe")))
    assert e in dataset and dataset[e.hash, True]['label'] == "upx" and dataset[e.hash][-1] == "upx"
    with pytest.raises(KeyError):
        dataset["0" * 64]
    assert {x.hash for x in dataset} == set(dataset._data.hash) and all(x.exists() for x in dataset)


def test_bound_executable(dataset, sample):
    h = Executable(str(sample("upx_calc.exe"))).hash
    by_hash, by_path = Executable(hash=h, dataset=dataset), Executable(str(dataset.files.joinpath(h)))
    for e in (by_hash, by_path):
        assert e.label == "upx" and e.hash == h and e.realpath == str(sample("upx_calc.exe"))


def test_delete(dataset, sample):
    h = Executable(str(sample("upx_calc.exe"))).hash
    del dataset[h]
    assert len(dataset) == 10 and h not in set(dataset._data.hash) and not dataset.files.joinpath(h).exists()


def test_get(dataset):
    assert {e.label for e in dataset.get("label == 'aspack'")} == {"aspack"}


def test_remove_then_revert(dataset):
    dataset = _reload("samples")
    dataset.remove("label == 'upx'")
    assert len(dataset) == 8 and len(list(dataset.files.listdir())) == 8
    assert len(_reload("samples")) == 8
    dataset.revert()
    ds = _reload("samples")
    assert len(ds) == 11 and len(list(ds.files.listdir())) == 11


@pytest.mark.parametrize("split,left", [(False, 11), (True, 8)])
def test_select(dataset, split, left):
    dataset.select("only-upx", "label == 'upx'", split=split)
    ds = _reload("only-upx")
    assert len(ds) == 3 and set(ds._data.label) == {"upx"} and len(list(ds.files.listdir())) == 3
    assert len(_reload("samples")) == left


def test_rename(dataset):
    dataset.rename("renamed")
    assert Dataset.names == ["renamed"] and len(_reload("renamed")) == 11


def test_purge(dataset):
    Dataset.purge("samples")
    assert Dataset.names == []


def test_alter(dataset, sample):
    hashes = set(dataset._data.hash)
    dataset.alter(percentage=1., alteration=["add_data_section"])
    assert set(dataset._alterations) == {"add_data_section"} and set(dataset._alterations['add_data_section']) <= hashes
    assert dataset._metadata['altered'] > .5


# ------------------------------------------------------ fileless ------------------------------------------------------
def test_convert(dataset, workspace):
    """ The features are computed, then the files are removed. """
    dataset.convert()
    ds = _reload("samples")
    assert type(ds) is FilelessDataset and len(ds) == 11
    assert not workspace.joinpath("datasets", "samples", "files").exists()
    assert "entropy" in ds._features and set(ds._features) <= set(ds._data.columns)
    assert ds._data.entropy.notna().all()


def test_fileless(fileless):
    assert len(fileless) == 60 and sorted(fileless._features) == ["constant", "entropy", "noise"]
    e = next(iter(fileless))
    assert e.label == "-" and e.data['constant'] == 1
    with pytest.raises(AttributeError):
        fileless.files


def test_match_features(fileless, workspace):
    """ The features are rebuilt when features.json does not match the data (see issue #171). """
    p = workspace.joinpath("datasets", "fake", "features.json")
    p.write_text(json.dumps({'entropy': "Entropy", 'gone': "Gone"}))
    ds = _reload("fake")
    assert ds._match_features() is True and sorted(ds._features) == ["constant", "entropy", "noise"]
    assert ds._match_features() is False


def test_fileless_operations(fileless):
    fileless.select("upx", "label == 'upx'")
    ds = _reload("upx")
    assert type(ds) is FilelessDataset and len(ds) == 15 and sorted(ds._features) == ["constant", "entropy", "noise"]
    ds.remove("size > 40000")
    assert 0 < len(_reload("upx")) < 15


def test_merge_fileless(fileless):
    for label in ("upx", "mew"):
        fileless.select(label, f"label == '{label}'")
    Dataset.load("upx").merge("mew", "both", silent=True)
    ds = _reload("both")
    assert type(ds) is FilelessDataset and len(ds) == 30 and ds._metadata['counts'] == {'upx': 15, 'mew': 15}
    assert len(_reload("upx")) == 15


def test_merge_with_files(dataset):
    for label in ("upx", "aspack"):
        dataset.select(label, f"label == '{label}'")
    Dataset.load("upx").merge("aspack", silent=True)
    ds = _reload("upx")
    assert type(ds) is Dataset and len(ds) == 6 and len(list(ds.files.listdir())) == 6


# ------------------------------------------------------- export -------------------------------------------------------
def test_export_import(dataset, tmp_path):
    out = tmp_path.joinpath("out.zip")
    dataset.export(str(out))
    dataset.import_(str(out), "imported")
    ds = _reload("imported")
    assert type(ds) is Dataset and len(ds) == 11 and len(list(ds.files.listdir())) == 11


@pytest.mark.parametrize("fmt", ["arff", "csv", "dsff"])
def test_export_formats(fileless, tmp_path, fmt):
    out = tmp_path.joinpath(f"out.{fmt}")
    fileless.export(str(out), format=fmt)
    assert out.stat().st_size > 0
    if fmt == "csv":
        import pandas as pd
        df = pd.read_csv(out, sep=None, engine="python")
        assert len(df) == 60 and {"entropy", "label", "hash"} <= set(df.columns)


def test_export_packed_samples(dataset, tmp_path):
    out = tmp_path.joinpath("packed")
    dataset.export(str(out), packed_samples=True, n=4)
    assert len(list(out.iterdir())) == 4 and all(p.name.split("_")[0] != "-" for p in out.iterdir())


# ------------------------------------------------------ quality -------------------------------------------------------
def test_scores(dataset, fileless):
    s = dataset.scores.scores
    assert all(0. <= v <= 1. for v in s.values()) and s['uniqueness'] == s['consistency'] == s['completeness'] == 1.
    assert 0. < dataset.scores.overall <= 1.
    s = fileless.scores.scores
    assert "portability" not in s and s['label_balance'] > .9


def test_outliers(fileless):
    fileless._data.loc[0, 'noise'] = 1000.
    assert fileless.scores.outlier_samples == [f"{0:064x}"]


def test_fix(dataset, sample):
    """ A file that is missing in the folder is removed from the data. """
    h = Executable(str(sample("upx_calc.exe"))).hash
    dataset.files.joinpath(h).remove()
    dataset.fix()
    assert h not in set(_reload("samples")._data.hash)


def test_assess(dataset, capsys):
    dataset.assess()
    assert "Dataset quality" in capsys.readouterr().out


# ------------------------------------------------------- display ------------------------------------------------------
def test_display(dataset, fileless, capsys):
    dataset.show()
    dataset.view("label == 'upx'")
    out = capsys.readouterr().out
    for text in ("Dataset characteristics", "Executables per size", "upx_calc.exe"):
        assert text in out
    fileless.show()
    assert "Features" in capsys.readouterr().out
    Dataset.list()
    out = capsys.readouterr().out
    assert "samples" in out and "fake" in out


def test_plot_labels(dataset, tmp_path):
    dataset.plot("labels")
    assert list(tmp_path.glob("*labels.png"))


@pytest.mark.parametrize("content", ['{"a": "upx", "b": ""}', "hash;label\na;upx\n"])
def test_labels_from_file(tmp_path, content):
    p = tmp_path.joinpath("labels.json" if content[0] == "{" else "labels.csv")
    p.write_text(content)
    labels = Dataset.labels_from_file(str(p))
    assert labels == ({'a': "upx", 'b': "-"} if content[0] == "{" else {'a': "upx"})

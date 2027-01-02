# -*- coding: UTF-8 -*-
""" Tests for the executables (pbox.core.executable): format, parsing, features, alterations. """
import hashlib
import shutil

import pytest

pytest.importorskip("pbox")
from conftest import SAMPLES  # noqa: E402
from pbox import Alterations, Executable, Features  # noqa: E402


@pytest.fixture
def exe(sample, tmp_path):
    """ A writable copy of a PE sample. """
    return Executable(str(shutil.copy(sample("calc.exe"), tmp_path.joinpath("calc.exe"))))


# ------------------------------------------------------- format -------------------------------------------------------
def test_formats(sample, elf, tmp_path):
    e = Executable(str(sample("calc.exe")))
    assert (e.format, e.group, e.shortgroup) == ("PE32", "PE", "pe") and e.is_valid()
    e = Executable(str(elf))
    assert (e.format, e.group, e.shortgroup) == ("ELF64", "ELF", "elf") and e.is_valid()
    text = tmp_path.joinpath("text.exe")
    text.write_text("not an executable")
    assert Executable(str(text)).format is None and not Executable(str(text)).is_valid()


def test_format_functions(sample, elf):
    from pbox import is_elf, is_exe, is_macho, is_pe
    pe, elf = str(sample("calc.exe")), str(elf)
    assert is_exe(pe) and is_pe(pe) and not is_elf(pe) and not is_macho(pe)
    assert is_exe(elf) and is_elf(elf) and not is_pe(elf)


def test_missing_file(tmp_path):
    with pytest.raises(OSError):
        Executable(str(tmp_path.joinpath("missing.exe"))).format


def test_metadata(sample):
    e, path = Executable(str(sample("upx_calc.exe"))), sample("upx_calc.exe")
    assert e.hash == hashlib.sha256(path.read_bytes()).hexdigest() and e.size == path.stat().st_size
    assert set(e.metadata) == {"realpath", "format", "signature", "size", "ctime", "mtime"}
    assert e.label == "?" and e.num_label == -1 and Executable(str(path), label="upx").num_label == 1


# ------------------------------------------------------- content ------------------------------------------------------
def test_entropy(sample):
    original, packed = Executable(str(sample("calc.exe"))), Executable(str(sample("upx_calc.exe")))
    assert 0. < original.entropy < packed.entropy < 8.
    blocks, average = packed.block_entropy(256)
    assert len(blocks) == -(-packed.size // 256) and 0. < average < 8.


@pytest.mark.parametrize("heuristic", ["first", "ordered_smallest", "smallest", "trunk"])
def test_sliding_window_randomness(sample, heuristic):
    e = Executable(str(sample("upx_calc.exe")))
    profile = e.sliding_window_randomness(pruning_size=50, pruning_heuristic=heuristic)
    assert len(profile) in (50, 51) and all(0. <= x <= 1. for x in profile)  # ('trunk' gives one more)


def test_image(sample):
    e = Executable(str(sample("aspack_cmd.exe")))
    for grayscale, mode in ((False, "RGB"), (True, "L")):
        image = e.image(grayscale)
        assert image.mode == mode and image.width == image.height


def test_compare(sample):
    a, b = Executable(str(sample("calc.exe"))), Executable(str(sample("cmd.exe")))
    assert a.compare(a) == 100 and a.compare(b) < 100


def test_diff(sample):
    a, b = Executable(str(sample("calc.exe"))), Executable(str(sample("upx_calc.exe")))
    assert a.diff(a) == "" and "UPX0" in a.diff(b)


# ------------------------------------------------------- parsing ------------------------------------------------------
@pytest.mark.parametrize("parser", ["lief", "portable"])
def test_parse(sample, parser):
    parsed = Executable(str(sample("upx_calc.exe"))).parse(parser)
    assert [s.name for s in parsed][:2] == ["UPX0", "UPX1"]
    assert parsed.entrypoint_section.name == "UPX1" and parsed.parser == parser
    original = Executable(str(sample("calc.exe"))).parse(parser)
    assert original.entrypoint_section.name == ".text" and ".text" in [s.name for s in original]


def test_bad_parser(sample):
    with pytest.raises(Exception):
        Executable(str(sample("calc.exe"))).parse("unknown")


def test_show(sample, capsys):
    Executable(str(sample("upx_calc.exe"))).show()
    out = capsys.readouterr().out
    for text in ("Hash", "Entry point", "Block entropy", "UPX0", "Sections"):
        assert text in out


# ------------------------------------------------------- features -----------------------------------------------------
@pytest.mark.parametrize("path", sorted(SAMPLES.rglob("*.exe")), ids=lambda p: p.stem)
def test_features(path):
    """ Every feature of the configuration is computed for every sample. """
    e = Executable(str(path))
    features = Features(e)
    assert set(features) == {n for n, f in Features.registry[e.format].items() if f.keep}
    assert all(isinstance(v, bool) for n, v in features.items() if n.startswith(("is_", "has_")))


def test_entropy_features(elf):
    e = Executable(str(elf))
    assert Features(e)['entropy'] == pytest.approx(e.entropy)


def test_selected_features(sample):
    e = Executable(str(sample("upx_calc.exe")))
    assert set(Features(e, feature_names=["entropy"])) == {"entropy"}


def test_features_tell_packed(sample):
    name = "is_ep_not_in_standard_section"
    assert Features(Executable(str(sample("upx_calc.exe"))), feature_names=[name])[name] is True
    assert Features(Executable(str(sample("calc.exe"))), feature_names=[name])[name] is False


def test_features_of_bad_format(tmp_path):
    p = tmp_path.joinpath("text")
    p.write_text("not an executable")
    with pytest.raises(OSError):
        Features(Executable(str(p)))


def test_custom_features(elf, tmp_path):
    """ A feature can rely on another one, whatever their order ; a division by zero gives no value. """
    from pbox.helpers import Path
    p = Path(str(tmp_path.joinpath("features.yml")))
    p.write_text("double:\n  description: d\n  result: 2 * size_of_file\nsize_of_file:\n  description: s\n"
                 "  keep: false\n  result: binary['size']\nundefined:\n  description: u\n  result: size_of_file / 0\n")
    previous = Features.config
    try:
        Features.config = p
        features = Features(Executable(str(elf)))
        assert dict(features) == {'double': 2 * elf.stat().st_size, 'undefined': None}
    finally:
        Features.config = previous


# ------------------------------------------------------ alterations ---------------------------------------------------
def _sections(path):
    return [s.name for s in Executable(str(path)).parse("lief")]


@pytest.mark.parametrize("name", ["add_common_api_import", "add_5_common_api_imports", "add_data_section",
                                  "add_low_entropy_text_section", "add_random_text_section",
                                  "move_entrypoint_to_new_low_entropy_section", "rename_random_section_to_random_bytes",
                                  "rename_text_section_to_null_bytes"])
def test_alterations(exe, name):
    """ An alteration changes the file, which remains a valid executable. """
    before, sections = exe.read_bytes(), _sections(exe)
    assert list(Alterations(exe, [name])) == [name]
    assert exe.read_bytes() != before and Executable(str(exe)).parse("lief").entrypoint > 0
    after = _sections(exe)
    if "section" in name and "rename" not in name:
        assert len(after) == len(sections) + 1
    elif "rename" in name:
        assert len(after) == len(sections) and after != sections


def test_alteration_resets_hash(exe):
    h = exe.hash
    exe.alter("add_data_section")
    assert exe.hash == hashlib.sha256(exe.read_bytes()).hexdigest() != h


def test_unknown_alteration(exe):
    before = exe.read_bytes()
    with pytest.raises(ValueError):
        Alterations(exe, ["unknown"])
    assert exe.read_bytes() == before


def _pe(path):
    """ Parse an executable with pefile, that is, independently from the parser used for altering it. """
    import pefile
    return pefile.PE(str(path))


def _resources(path):
    def _walk(directory, parents=()):
        for e in directory.entries:
            p = parents + (str(e.name or e.id), )
            if hasattr(e, "directory"):
                yield from _walk(e.directory, p)
            else:
                yield p, pe.get_data(e.data.struct.OffsetToData, e.data.struct.Size)
    pe = _pe(path)
    return list(_walk(pe.DIRECTORY_ENTRY_RESOURCE))


@pytest.mark.parametrize("name", ["calc.exe", "upx_calc.exe", "nspack_calc.exe", "pecompact_du.exe", "aspack_calc.exe"])
def test_alteration_keeps_resources(sample, tmp_path, name):
    """ Resources shall not be rebuilt, otherwise a second .rsrc section can be added and resources lost. """
    path = shutil.copy(sample(name), tmp_path.joinpath("sample.exe"))
    before = len(_pe(path).sections)
    Alterations(Executable(str(path)), ["add_data_section"])
    assert len(_pe(path).sections) == before + 1
    assert _resources(path) == _resources(sample(name))


@pytest.mark.parametrize("name", ["calc.exe", "upx_calc.exe", "pecompact_du.exe"])  # the last one has an overlay
def test_recompute_checksum(sample, tmp_path, name):
    path = shutil.copy(sample(name), tmp_path.joinpath("sample.exe"))
    applied = Alterations(Executable(str(path)), ["recompute_checksum", "add_data_section"])
    assert list(applied) == ["add_data_section", "recompute_checksum"]
    pe = _pe(path)
    assert pe.OPTIONAL_HEADER.CheckSum == pe.generate_checksum() != _pe(sample(name)).OPTIONAL_HEADER.CheckSum


def test_rename_packer_sections(sample, tmp_path):
    from pbox import get_data
    e = Executable(str(shutil.copy(sample("aspack_cmd.exe"), tmp_path.joinpath("aspack.exe"))))
    data, before = get_data("PE32"), _sections(e)
    assert list(Alterations(e, ["rename_packer_sections_2"])) == ["rename_packer_sections_2"]
    after = _sections(e)
    assert before[4:] == [".aspack", ".adata"] and len(after) == len(before) and after[:4] == before[:4]
    assert all(s in data['STANDARD_SECTION_NAMES'] and s not in data['COMMON_PACKER_SECTION_NAMES'] for s in after[4:])


# -------------------------------------------------- control flow graph ------------------------------------------------
@pytest.fixture(params=["emulated", "fast"])
def cfg(elf, request):
    pytest.importorskip("angr")
    previous = config['extract_algorithm']
    config['extract_algorithm'] = request.param
    yield Executable(str(elf)).cfg
    config['extract_algorithm'] = previous


def test_cfg(cfg):
    """ See https://github.com/packing-box/docker-packing-box/issues/203 """
    nodes = {n.addr: n for n in cfg.graph.nodes}
    assert sorted(nodes) == [0x400078, 0x40007c, 0x400083, 0x400088]
    edges = {(a.addr, b.addr) for a, b in cfg.graph.edges}
    assert edges == {(0x400078, 0x40007c), (0x400078, 0x400083), (0x40007c, 0x400088), (0x400083, 0x400088)}


def test_cfg_features(cfg):
    """ See https://github.com/packing-box/docker-packing-box/issues/203 """
    g = cfg['acyclic_graph']
    assert len(list(g['nodes'])) == 4
    assert sum(g['num_neighbors'](n)[0] for n in g['nodes']) / 4 == 1.

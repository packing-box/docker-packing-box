# -*- coding: UTF-8 -*-
""" Tests for the configuration (pbox.helpers.config) and the definitions of the repository (src/conf). """
import configparser

import sys

import pytest

pytest.importorskip("pbox")
from conftest import HOME, WORKSPACE  # noqa: E402


@pytest.fixture
def option():
    """ Restore the options changed by a test. """
    changed = {}
    def _set(name, value):
        changed.setdefault(name, config[name])
        config[name] = value
    yield _set
    for name, value in changed.items():
        config[name] = value


def test_isolated():
    """ The tests shall never use the workspace of the user. """
    assert str(config['workspace']) == str(WORKSPACE) and str(config['experiments']).startswith(str(HOME))


def test_defaults():
    assert config['backup_copies'] == 3 and config['hash_algorithm'] == "sha256"
    assert config['extract_algorithm'] == "Emulated"
    assert config['pe_parser'] == config['default_parser'] == "lief"


def test_set_get(option):
    option('backup_copies', 5)
    assert config['backup_copies'] == 5 and config.default('backup_copies') == 3
    option('default_parser', "portable")
    assert config['pe_parser'] == "portable"  # no parser set for PE: that of any format


@pytest.mark.parametrize("name,value", [('backup_copies', "-1"), ('hash_algorithm', "unknown"),
                                        ('angr_engine', "unknown"),
                                        ('extract_algorithm', "unknown"), ('temperature', "3"),
                                        ('wine_errors', "maybe"),
                                        ('label_balance_margin', ".6"), ('img_format', "exe")])
def test_bad_value(name, value):
    previous = config[name]
    with pytest.raises(ValueError):
        config[name] = value
    assert config[name] == previous


def test_unknown_option():
    assert config.get("unknown") is None and config.get("unknown", 1) == 1
    with pytest.raises(KeyError):
        config['unknown']
    with pytest.raises(KeyError):
        config['unknown'] = 1
    with pytest.raises(ValueError):
        config.get("backup_copies", sections="unknown")


def test_save(option):
    option('exec_timeout', 30)
    config.save()
    saved = configparser.ConfigParser()
    saved.read(HOME.joinpath(".packing-box.conf"))
    assert dict(saved['main']) == {'exec_timeout': "30"}  # only what differs from the defaults
    option('exec_timeout', 20)
    config.save()


@pytest.mark.parametrize("name,valid", [("my-dataset", True), ("ds01", True), ("1abc", False), ("a b", False),
                                        ("backup_copies", False), ("ALL", False)])
def test_names(name, valid):
    assert config.check(name, raise_error=False) is valid


# ------------------------------------------------ definitions of src/conf ---------------------------------------------
def test_definitions_loaded():
    from pbox import Algorithm, Alterations, Detector, Features, Packer, Scenario
    Alterations(), Features()
    for cls in (Algorithm, Detector, Packer, Scenario):
        assert len(cls.registry) > 0
    assert len(Features.names) > 100 and "entropy" in Features.names and len(Alterations.names) >= 10


def test_algorithms():
    from pbox import Algorithm
    for algo in Algorithm.registry:
        assert algo.labelling in ("full", "partial", "none") and set(algo.parameters) == {'cv', 'static'}
        assert algo.description
    with pytest.raises(ValueError):
        Algorithm.get("unknown")


def test_unavailable_algorithm(tmp_path):
    """ An algorithm whose class cannot be imported is skipped, with the reason ; the other ones are kept. """
    from pbox import Algorithm
    from pbox.helpers import Path
    tmp_path.joinpath("broken_package.py").write_text("assert False, 'missing file'")
    p = Path(str(tmp_path.joinpath("algorithms.yml")))
    p.write_text("Supervised:\n"
                 "  DT:\n    base: !!python/name:sklearn.tree.DecisionTreeClassifier\n    description: d\n"
                 "  A:\n    base: !!python/name:broken_package.A\n    description: a\n"
                 "  B:\n    base: !!python/name:not_installed.B\n    description: b\n")
    previous = Algorithm.config
    sys.path.insert(0, str(tmp_path))
    try:
        Algorithm.config = p
        assert [a.name for a in Algorithm.registry] == ["dt"] and not Algorithm.get("dt").is_weka()
        for name, reason in (("A", "missing file"), ("b", "not_installed")):
            with pytest.raises(ValueError, match=f"not available.*{reason}"):
                Algorithm.get(name)
        with pytest.raises(ValueError, match="not defined"):
            Algorithm.get("C")
        assert Algorithm.get("a", error=False) is None
    finally:
        sys.path.remove(str(tmp_path))
        Algorithm.config = previous
    assert len(Algorithm.registry) > 20


def test_features_of_every_format():
    from pbox import Features
    Features()
    for fmt, features in Features.registry.items():
        for name, feature in features.items():
            assert feature.description, f"{name} ({fmt}) has no description"
            assert feature.boolean == name.startswith(("is_", "has_"))

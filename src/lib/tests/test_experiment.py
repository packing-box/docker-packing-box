# -*- coding: UTF-8 -*-
""" Tests for the experiments (pbox.core.experiment) and for the base class of datasets, models and experiments. """
import pytest

pytest.importorskip("pbox")
from pbox import Dataset, Experiment, Model  # noqa: E402


@pytest.fixture
def experiments(workspace, tmp_path):
    """ An empty folder of experiments ; an experiment left open by a test is closed. """
    from conftest import WORKSPACE
    previous = WORKSPACE.joinpath("experiments.env").read_text()
    config['experiments'] = tmp_path.joinpath("experiments")
    yield tmp_path.joinpath("experiments")
    WORKSPACE.joinpath("experiments.env").write_text(previous)
    WORKSPACE.joinpath("experiment.env").unlink(missing_ok=True)


@pytest.fixture
def experiment(experiments):
    Experiment("exp01").open()
    return Experiment("exp01")


def test_open_close(experiment, experiments):
    folder = experiments.joinpath("exp01")
    assert {p.name for p in folder.iterdir()} >= {"conf", "datasets", "models", "README.md"}
    assert str(config['experiment']) == str(config['workspace']) == str(folder)
    assert str(config['datasets']) == str(folder.joinpath("datasets"))
    experiment.close()
    assert config.get("experiment") is None


def test_content(experiment):
    assert experiment.datasets == experiment.models == []
    assert str(experiment['features']).endswith("conf/features.yml")
    with pytest.raises(KeyError):
        experiment['missing']


def test_import_and_remove_config(experiment, experiments, tmp_path):
    p = tmp_path.joinpath("features.yml")
    p.write_text("one:\n  description: One\n  result: 1\n")
    experiment._import("config", str(p))
    assert experiment.configs == ["features"]
    features = str(experiments.joinpath("exp01", "conf", "features.yml"))
    assert str(experiment['features']) == str(config['features']) == features
    experiment.remove("config", "features.yml")
    assert experiment.configs == [] and str(config['features']) != features


def test_import_bad_config(experiment, tmp_path):
    p = tmp_path.joinpath("unknown.yml")
    p.write_text("")
    experiment._import("config", str(p))
    assert experiment.configs == []


def test_import_script(experiment, experiments, tmp_path):
    p = tmp_path.joinpath("run.sh")
    p.write_text("true")
    experiment._import("script", str(p))
    script = experiments.joinpath("exp01", "scripts", "run.sh")
    assert script.exists() and script.stat().st_mode & 0o100
    with pytest.raises(ValueError):
        experiment._import("unknown", str(p))


def test_commit(experiment, experiments):
    from conftest import HOME
    history = HOME.joinpath(".bash_history")
    history.write_text("dataset show test\nls\n")
    experiment.commit("any", force=True)
    assert experiments.joinpath("exp01", "commands.rc").read_text().strip() == "dataset show test"
    experiment.commit("any", force=True)  # not twice
    assert experiment.commands == ["dataset show test"]


def test_list(experiment, capsys):
    experiment.close()
    Experiment.list()
    assert "exp01" in capsys.readouterr().out


def test_purge(experiment, experiments):
    Experiment.purge("exp01")
    assert not experiments.joinpath("exp01").exists() and config.get("experiment") is None


# -------------------------------------------------------- base --------------------------------------------------------
def test_entities(workspace, fileless):
    assert Dataset.entity == "dataset" and Model.entity == "model"
    assert Dataset.load("fake").is_valid() and not Dataset.load("fake").is_empty()
    with pytest.raises(ValueError):
        Dataset.load("missing")
    with pytest.raises(ValueError):
        Dataset("bad name")
    workspace.joinpath("datasets", "incomplete").mkdir()
    assert not Dataset.check("incomplete")


def test_purge_pattern(fileless):
    """ Only the items matching the pattern are purged. """
    from pbox import FilelessDataset
    for label in ("upx", "mew"):
        fileless.select(f"only-{label}", f"label == '{label}'")
    Dataset.purge("only-*")
    assert FilelessDataset.names == ["fake"]


@pytest.mark.parametrize("name", ["all", "ALL"])
def test_purge_all(fileless, name):
    from pbox import FilelessDataset
    Dataset.purge(name)
    assert FilelessDataset.names == []


def test_scenarios():
    from pbox import Scenario
    assert all(s.name and s.objective and s.steps for s in Scenario.registry)

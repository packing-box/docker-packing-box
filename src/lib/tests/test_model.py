# -*- coding: UTF-8 -*-
""" Tests for the models (pbox.core.model): training, testing, comparison, metrics, pipeline. """
import pytest

pytest.importorskip("pbox")
from pbox import Algorithm, Dataset, Model  # noqa: E402


def _train(dataset, algorithm, **kw):
    m = Model()
    m.train(algorithm=algorithm, dataset=dataset, cv=2, n_jobs=1, **kw)
    return m


def _reload(name):
    """ Load a model from its files, not from the cache. """
    from pbox.helpers import entities
    entities._CACHE.clear()
    return Model.load(name)


@pytest.fixture
def model(fileless):
    return _train(fileless, "dt")


# ------------------------------------------------------- train --------------------------------------------------------
@pytest.mark.parametrize("algorithm", ["ab", "bn", "d", "dt", "gb", "gnb", "knn", "lr", "lsvc", "mlp", "mnb",
                                       "rf", "svm"])
def test_train_supervised(fileless, algorithm, monkeypatch):
    """ Each algorithm learns to tell the packed samples (but 'D', a dummy one) ; only one value is kept for each of the
         parameters to be searched, to save time. """
    algo = Algorithm.get(algorithm)
    monkeypatch.setitem(algo.parameters, 'cv', {k: list(v)[:1] for k, v in algo.parameters['cv'].items()})
    m = _train(fileless, algorithm)
    assert Model.names == [m.name] and m.name.startswith("fake_")
    assert m._metadata['algorithm']['name'] == algo.__class__.__name__
    assert "constant" not in m._features  # no variance
    if algorithm not in ("bn", "d", "mlp", "mnb"):  # (these need more samples or other parameters)
        assert (m._test.predict == m._test.target.values.ravel()).mean() >= .9


@pytest.mark.parametrize("algorithm", ["ac", "birch", "dbscan", "kmeans", "mbkmeans", "ms", "optics", "sc"])
def test_train_unsupervised(fileless, algorithm):
    m = _train(fileless, algorithm)
    assert Model.names == [m.name] and len(m._train.data) == 60 and len(m._test.data) == 0


def test_train_with_grid_search(fileless):
    m = _train(fileless, "dt")
    grid = Algorithm.get("dt").parameters['cv']
    assert grid and all(m._metadata['algorithm']['parameters'][k] in list(v) for k, v in grid.items())


def test_train_on_subset_only(fileless):
    """ The samples used for the evaluation are not used for learning. """
    m = _train(fileless, "dt")
    assert len(m._train.data) == 48 and len(m._test.data) == 12
    assert not set(m._train.data.index) & set(m._test.data.index)


def test_train_with_parameters(fileless):
    m = _train(fileless, "rf", param={'n_estimators': 3, 'max_depth': 2, 'criterion': "gini"})
    assert m.classifier.n_estimators == 3 and m.classifier.max_depth == 2


@pytest.mark.parametrize("preprocessor", ["MA", "MM", "Norm", "PT-yj", "QT-uniform", "Rob", "Std", "PCA"])
def test_train_with_preprocessor(fileless, preprocessor):
    m = _train(fileless, "gnb", preprocessor=[preprocessor])
    assert len(m) == 2 and m._metadata['algorithm']['preprocessors'] == [preprocessor]


def test_train_multiclass(fileless):
    m = _train(fileless, "dt", multiclass=True)
    assert set(m._target['label']) == {"-", "upx", "mew"} and m._metadata['algorithm']['multiclass'] is True


def test_train_with_best_features(fileless):
    m = _train(fileless, "dt", mi_select=True, mi_kbest=1)
    assert list(m._features) == ["entropy"]
    dropped = m._metadata['dataset']['dropped-features']
    assert dropped == {'zero-variance': ["constant"], 'mutual-information': ["noise"]}


def test_train_on_files(dataset, monkeypatch):
    """ The features are computed when the dataset has files ; those of a sample shall go with its own label. """
    m = _train(dataset, "dt", split_size=.3)
    assert Model.names == [m.name] and len(m._data) == 11
    packed = {e.hash: e.label != "-" for e in dataset}
    from pbox import Executable
    names = list(m._data.columns)
    expected = {h: Executable(hash=h, dataset=dataset).data for h in packed}
    for i in range(11):
        row = m._data.iloc[i].to_dict()
        value = lambda d, n: float(-1 if d.get(n) is None else d[n])
        h = [h for h, d in expected.items() if all(value(d, n) == pytest.approx(float(row[n])) for n in names)]
        assert len(h) == 1 and packed[h[0]] == bool(m._target.iloc[i]['label'])


def test_no_training(fileless):
    for kw in ({'algorithm': "unknown"}, {'algorithm': "dt", 'dataset': "missing"}):
        m = Model()
        m.train(**{'dataset': fileless, **kw}) if kw['algorithm'] == "unknown" else m._prepare(dataset="missing")
        assert Model.names == []


def test_no_retraining(fileless, model):
    """ A model is read-only once trained, unless it is reset. """
    before = model.path.joinpath("dump.joblib").stat().st_mtime_ns
    _train(fileless, "dt")
    assert model.path.joinpath("dump.joblib").stat().st_mtime_ns == before
    _train(fileless, "dt", reset=True)
    assert model.path.joinpath("dump.joblib").stat().st_mtime_ns != before


def test_unlabelled(workspace, fileless):
    fileless._data['label'] = "?"
    fileless._metadata['counts'] = {'?': 60}
    _train(fileless, "dt")
    assert Model.names == []


def test_models_share_nothing(fileless):
    a, b = _train(fileless, "dt"), _train(fileless, "gnb")
    assert a.pipeline.pipeline is not b.pipeline.pipeline and a._metadata is not b._metadata and len(a) == len(b)


# -------------------------------------------------------- use ---------------------------------------------------------
def test_reload(model):
    m = _reload(model.name)
    assert m._features == model._features and m._metadata == model._metadata and m.classifier.__class__.__name__ == \
           model.classifier.__class__.__name__


def test_test(model, fileless, capsys):
    m = _reload(model.name)
    m.test(fileless)
    assert "Classification metrics" in capsys.readouterr().out
    perf = _reload(model.name)._performance
    assert len(perf) == 1 and float(perf.iloc[0]['Accuracy'].rstrip('%')) >= 95.


def test_test_by_name(model):
    m = _reload(model.name)
    m.test("fake")
    assert len(m._performance) == 1


def test_test_single_file(dataset, sample):
    m = _train(dataset, "dt", split_size=.3)
    m = _reload(m.name)
    m.test(str(sample("upx_calc.exe")), ignore_labels=True)
    assert len(m._data) == 1


def test_untrained(workspace, fileless):
    m = Model()
    m.test(fileless)
    assert len(m._performance) == 0


def test_compare(model, fileless, capsys):
    other = _train(fileless, "gnb")
    for m in (model, other):
        m.test(fileless)
    capsys.readouterr()
    model.compare(model=[other])
    out = "".join(capsys.readouterr().out.split())
    assert "Accuracy" in out and "_dt_" in out and "_gnb_" in out


def test_display(model, capsys):
    model.show()
    Model.list()
    out = capsys.readouterr().out
    assert "Model characteristics" in out and "Reference dataset" in out and "Models (1)" in out
    model.visualize()
    assert "entropy" in capsys.readouterr().out


def test_rename_and_purge(model):
    model.rename("renamed")
    assert Model.names == ["renamed"]
    Model.purge("renamed")
    assert Model.names == []


def test_explain(model, fileless):
    values = model.explain(fileless, plots=[], export=False, max_samples=10)
    assert values['shap_values'].shape[1] == 2 and abs(values['shap_values']).mean() > 0


def test_fuzz(model, fileless, tmp_path):
    model.fuzz(fileless, export=False, output_dir=str(tmp_path.joinpath("fuzz")))
    assert {e['name'] for e in model._fuzz_results['details']} == {"entropy", "noise"}


# ------------------------------------------------------- metrics ------------------------------------------------------
def test_classification_metrics():
    import numpy as np
    from pbox import classification_metrics
    yt, yp = np.array([0, 0, 1, 1]), np.array([0, 1, 1, 1])
    values, headers = classification_metrics(None, yp, y_true=yt, y_proba=np.array([.1, .6, .7, .9]))
    d = dict(zip(headers, values))
    assert d['Accuracy'] == .75 and d['AUC'] == 1. and d['MCC'] == pytest.approx(.57735, abs=1e-4)


def test_metrics_of_packed_class():
    """ With two classes, metrics are those of the packed samples, whether labels are integers or names. """
    import numpy as np
    from pbox import classification_metrics
    for yp, yt in (([0, 1, 1, 1], [0, 0, 1, 1]), (["-", "upx", "upx", "upx"], ["-", "-", "upx", "upx"])):
        values, headers = classification_metrics(None, np.array(yp), y_true=np.array(yt))
        d = dict(zip(headers, values))
        assert d['Precision'] == pytest.approx(2 / 3) and d['Recall'] == 1. and d['F-Measure'] == pytest.approx(.8)


def test_metrics_worse_than_chance():
    import numpy as np
    from pbox import classification_metrics
    values, headers = classification_metrics(None, np.array([1, 1, 0, 0, 1]), y_true=np.array([0, 0, 1, 1, 1]))
    d = dict(zip(headers, values))
    assert d['Accuracy'] == .2 and d['Precision'] == d['Recall'] == pytest.approx(1 / 3) and d['MCC'] < 0


def test_classification_metrics_without_prediction():
    import numpy as np
    from pbox import classification_metrics
    assert classification_metrics(None, np.array([-1, -1]), y_true=np.array([0, 1])) is None


def test_multiclass_metrics():
    import numpy as np
    from pbox import classification_metrics
    yt, yp = np.array(["-", "upx", "mew", "upx", "?"]), np.array(["-", "upx", "mew", "mew", "upx"])
    values, headers = classification_metrics(None, yp, y_true=yt)
    d = dict(zip(headers, values))  # averages weighted by the size of the classes mew (1) and upx (2)
    assert d['Accuracy'] == .75 and d['Precision'] == pytest.approx(5 / 6) and d['Recall'] == pytest.approx(2 / 3)


def test_clustering_metrics():
    import numpy as np
    from pbox import clustering_metrics
    X, y = np.array([[0., 0.], [0., .1], [1., 1.], [1., .9]]), np.array([0, 0, 1, 1])
    values, headers = clustering_metrics(X, y, y_true=y)
    assert values[0] == 1. and len(values) == len(headers) == 8
    values, headers = clustering_metrics(X, y, ignore_labels=True)
    assert len(values) == len(headers) == 3


def test_regression_metrics():
    import numpy as np
    from pbox import regression_metrics
    values, headers = regression_metrics(None, np.array([1, 0, 1, 1]), y_true=np.array([1, 0, 0, 1]))
    assert values == [.25, .25] and list(headers) == ["MSE", "MAE"]


def test_highlight_best():
    from pbox import highlight_best
    rows = highlight_best([["a", .5, 1], ["b", .7, 1]], ["Model", "X", "Time"], formats=None)
    assert rows[0][1] == .5 and "0.7" in rows[1][1] and rows[1][1] != .7


def test_make_test_dataset():
    from pbox import make_test_dataset
    X, y, Xt, yt = make_test_dataset(3)
    assert X.shape == (75, 3) and Xt.shape == (25, 3) and set(y) == {0, 1}

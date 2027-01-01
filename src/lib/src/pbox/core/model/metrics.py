# -*- coding: UTF-8 -*-
from tinyscript import code, functools, re

from ...helpers import *


def __init_skm(*a):
    # add -1 to zero_division possible values
    code.replace(skm._classification._check_zero_division,
                 "elif isinstance(zero_division, (int, float)) and zero_division in [0, 1]:",
                 "elif isinstance(zero_division, (int, float)) and zero_division in [0, 1, -1]:")
lazy_load_module("sklearn.metrics", alias="skm", postload=__init_skm)


__all__ = ["classification_metrics", "clustering_metrics", "regression_metrics", "highlight_best", "metric_headers"]


_METRIC_CATEGORIES = ["classification", "clustering", "regression"]
_METRIC_DISPLAYS = {}
for k in _METRIC_CATEGORIES:
    for m, v in METRIC_DISPLAY[k].items():
        _METRIC_DISPLAYS[m] = METRIC_DISPLAY.get(v, v)
_N_LAB = 30


def _convert_output(f):
    @functools.wraps(f)
    def _wrapper(X, yp, *a, **kw):
        l, pt = kw.get('logger', null_logger), kw.get('proctime')
        kw['proctime'] = pt is not None
        if all(x == LABELS_BACK_CONV[NOT_LABELLED] for x in yp):
            l.warning("No prediction (returned values mean 'not labelled'), hence no " \
                      f"{f.__name__.split('_')[0]} metric")
            return
        r = f(X, yp, *a, **kw)
        if isinstance(r, (list, tuple)):
            v = list(map(lambda x: NO_METRIC_VALUE if x == -1 else x, r[0]))
            if pt is not None:
                v.append(pt)
            return (v, ) + [(), r[1:]][len(r) > 1]
        return r
    return _wrapper


def _labels_to_integers(array, transdict=None, not_labelled_idx=None):
    labels = np.unique(array).tolist()
    def __rm(v):
        try:
            labels.remove(v)
        except ValueError:
            pass
    # if the array contains floats (i.e. a vector of prediction probabilities), do nothing
    if any(isinstance(x, float) for x in labels):
        return array, transdict, not_labelled_idx
    # if the array only contains integers already, update the list of indices for not labelled samples
    if all(isinstance(x, int) for x in labels):
        not_labelled_idx = list(set((not_labelled_idx or []) + list(np.where(array == -1)[0])))
        return array, transdict, not_labelled_idx
    # if no translation dictionary was provided, compute it based on the collected labels
    if not transdict:
        transdict = {NOT_LABELLED: -1, NOT_PACKED: 0}
        for v in transdict.keys():
            __rm(v)
        for i, v in enumerate(labels, 1):
            transdict[v] = i
    # now complete eventually missing labels
    for v in transdict.keys():
        __rm(v)
    if len(labels) > 0:
        for i, v in enumerate(labels, max(transdict.values()) + 1):
            transdict[v] = i
    # map the values from the translation dictionary to the input array
    new_array = np.array([transdict[x] for x in np.asarray(array).tolist()])
    return new_array, transdict, list(set((not_labelled_idx or []) + list(np.where(new_array == -1)[0])))


def _map_values_to_integers(*arrays, **kwargs):
    """ Map values from the given arrays to integers. """
    l = kwargs.get('logger', null_logger)
    out_arrays, d, r = [], {}, []
    l.debug("> filtering out not labelled samples...")
    for i, array in enumerate(arrays):
        if array is None:
            out_array = None
        else:
            out_array, d, r = _labels_to_integers(array, d, r)
        out_arrays.append(out_array)
    if len(r) > 0:
        out_arrays = [a if a is None else np.delete(a, r) for a in out_arrays]
    out_arrays.append(d)
    binary = len([k for k in d.keys() if k != NOT_LABELLED]) <= 2
    kw = {k: v for k, v in kwargs.items() if k in ["sample_weight", "labels", "samplewise"]}
    for i, matrix in enumerate(skm.multilabel_confusion_matrix(*arrays[:2], **kw)):
        if binary and i == 0:
            continue
        tn, fp, fn, tp = matrix.ravel()
        #FIXME: counts in each class are wrong when using a clustering algorithm due to the issue of assigning clusters
        #        to the right labels, but computation of metrics is correct
        l.debug(f"> {[f'[{i}] ',''][binary]}TN: {tn} ; TP: {tp} ; FN: {fn} ; FP: {fp}")
    for i, y in enumerate(out_arrays[:2]):
        n = min(_N_LAB, len(y))
        l.debug(f"> {n} first {['true','predicted'][i]} labels: {['     ',''][i]}{y[:n]}")
    return out_arrays


def _skip_if_labels_ignored(f):
    @functools.wraps(f)
    def _wrapper(*a, **kw):
        l, ignore = kw.get('logger', null_logger), kw.get('ignore_labels', False)
        if ignore:
            l.debug(f"> labels ignored, skipping {f.__name__.split('_')[0]} metrics...")
            return
        return f(*a, **kw)
    return _wrapper


def highlight_best(data, headers=None, exclude_cols=[0, -1], formats=_METRIC_DISPLAYS):
    """ Highlight the highest values in the given table. """
    if len(data[0]) != len(headers):
        raise ValueError("headers and row lengths mismatch")
    ndata, exc_cols = [], [x % len(headers) for x in exclude_cols]
    maxs = [None if i in exc_cols else 0 for i, _ in enumerate(headers)]
    # note: the values from the saved performance data are already formatted (e.g. "98.50%" or "1.250ms")
    fl = lambda f: -1. if f == "-" else float(f.rstrip("%ms") if isinstance(f, str) else f)
    fmt = lambda k, v: v if isinstance(v, str) else (formats or {}).get(k, lambda x: x)(v)
    # search for best values
    for d in data:
        for i, v in enumerate(d):
            if maxs[i] is None:
                continue
            maxs[i] = max(maxs[i], fl(v))
    # reformat the table, setting bold text for best values
    for d in data:
        ndata.append([bold(fmt(k, v)) if maxs[i] and fl(v) == maxs[i] else fmt(k, v) \
                      for i, (k, v) in enumerate(zip(headers, d))])
    return ndata


def metric_headers(metrics, **kw):
    """ Select the list of headers, including the processing time if specified. """
    selection = {}
    try:
        category = METRIC_DISPLAY[metrics]
    except KeyError:
        raise ValueError(f"Bad metrics category ; should be one of: {'|'.join(_METRIC_CATEGORIES)}")
    for name, func in category.items():
        selection[name] = METRIC_DISPLAY.get(func, func)
    patterns = kw.get('include')
    if patterns:
        selection = {n: m for n, m in selection.items() if any(re.match(p, n) for p in patterns)}
    if kw.get('proctime', False):
        selection['Processing Time'] = METRIC_DISPLAY['ms']
    return selection


@_convert_output
@_skip_if_labels_ignored
def classification_metrics(X, y_pred, y_true=None, y_proba=None, labels=None, sample_weight=None, **kw):
    """ Compute some classification metrics based on the true and predicted values. """
    binary = len(set([k for k in y_pred if k != NOT_LABELLED])) <= 2 and \
             len(set([k for k in y_true if k != NOT_LABELLED])) <= 2
    # samples predicted as unknown (-1, e.g. by an LLM) are left out like not labelled ones ; tell how many
    if y_true is not None:
        n = sum(t not in [-1, NOT_LABELLED] for t in y_true)
        if n > 0 and (u := sum(p == -1 and t not in [-1, NOT_LABELLED] for p, t in zip(y_pred, y_true))) > 0:
            kw.get('logger', null_logger).warning(f"{u} of the {n} labelled samples predicted as unknown were left out "
                                                  f"of the metrics (coverage: {1 - u / n:.1%})")
    # get the true and predicted values without the not-labelled ones and as integers
    yt, yp, ypr, d = _map_values_to_integers(y_true, y_pred, y_proba, **kw)
    mcc = skm.matthews_corrcoef(yt, yp)
    if mcc < 0 and set(x for x in yt if x != -1) == {0, 1}:
        if y_true is not None:
            y_true = y_true.__class__([1, 0][x] for x in y_true)
        if y_proba is not None:
            y_proba = y_proba.__class__(1 - x for x in y_proba)
        yt, yp, ypr, d = _map_values_to_integers(y_true, y_pred, y_proba, **kw)
        mcc = skm.matthews_corrcoef(yt, yp)
    if labels is None and d is not None:
        labels = [v for k, v in d.items() if k not in [NOT_LABELLED, NOT_PACKED]]
    accuracy = skm.accuracy_score(yt, yp, sample_weight=sample_weight)
    precision, recall, fmeasure, _ = skm.precision_recall_fscore_support(yt, yp, labels=labels or None,
                                                                         average=["weighted", None][binary],
                                                                         sample_weight=sample_weight)
    if binary:
        precision, recall, fmeasure = precision[0], recall[0], fmeasure[0]
    try:
        auc = skm.roc_auc_score(yt, ypr)
    except (TypeError, ValueError):
        auc = -1
    return [accuracy, precision, recall, fmeasure, mcc, auc], metric_headers("classification", **kw)


@_convert_output
def clustering_metrics(X, y_pred, y_true=None, ignore_labels=False, **kw):
    """ Compute clustering-related metrics based on the input data and the true and predicted values. """
    from sklearn.preprocessing import MinMaxScaler
    from sklearn.preprocessing import LabelEncoder
    l = kw.get('logger', null_logger)
    X = MinMaxScaler().fit_transform(X)
    # labels not known: no mapping to integers and filtering of not-labelled values as we only consider predicted ones
    if ignore_labels or y_true is None or all(y == NOT_LABELLED for y in y_true):
        if ignore_labels:
            l.debug("> labels ignored, skipping label-dependent clustering metrics...")
        return [skm.silhouette_score(X, y_pred, metric="euclidean"), skm.calinski_harabasz_score(X, y_pred), \
                skm.davies_bouldin_score(X, y_pred)], metric_headers("clustering",
                                                                     include=["Silhouette", "Calinski", "Davies"], **kw)
    if np.array_equal(np.unique(y_true), [0, 1]):
        yt, yp = y_true, y_pred
    else: 
        label_encoder = LabelEncoder()
        yt, yp = label_encoder.fit_transform(y_true), y_pred
    homogeneity, completeness, v_measure = skm.homogeneity_completeness_v_measure(yt, yp)
    return [skm.rand_score(yt, yp), skm.adjusted_mutual_info_score(yt, yp), homogeneity, completeness, v_measure, \
            skm.silhouette_score(X, y_pred, metric="euclidean"), skm.calinski_harabasz_score(X, y_pred), \
            skm.davies_bouldin_score(X, y_pred)], metric_headers("clustering", **kw)


@_convert_output
@_skip_if_labels_ignored
def regression_metrics(X, y_pred, y_true=None, **kw):
    """ Compute regression metrics (MSE, MAE) based on the true and predicted values. """
    # get the true and predicted values without the not-labelled ones and as integers
    yt, yp, _ = _map_values_to_integers(y_true, y_pred, **kw)
    return [skm.mean_squared_error(yt, yp), skm.mean_absolute_error(yt, yp)], metric_headers("regression", **kw)


# -*- coding: UTF-8 -*-
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils._param_validation import Integral, Interval, StrOptions


class SunClassifier(ClassifierMixin, BaseEstimator):
    """Sun's classifier.

    This model is based on the randomness profile of Sun et al. (2010), that is, the output of a refined version of the
     sliding window randomness test of Ebringer et al. (2008), pruned with the Trunk method, fed to a statistical
     classifier from Weka. Note that, unlike most of the other custom classifiers, this model is designed for packer
     classification (multiclass) and not only for packing detection (binary).

    Attributes
    ----------
    classes_ : np.array
        The class labels seen during fit (i.e. "not-packed" and/or packer names, or 0/1 for packing detection).

    Constants
    ---------
    _feature_names : [f"randomness_profile_value_{i}" for i in range(pruning_size)]

    Parameters
    ----------
    algorithm : {"BFTree", "IBk", "NB", "SMO"}, default="IBk"
        The Weka classifier to be used. The study finds that IBk (kNN) with K=1 performs best, followed by BFTree
         (Best-First decision tree), SMO (Sequential Minimal Optimization) and NB (Naive Bayes).

    pruning_size : int, default=50
        The number of values kept from the randomness profile (that is, the number of input features). The study
         evaluates 30 to 50 values, with 50 yielding the best results.

    options : dict, default=None
        Weka options of the selected algorithm (e.g. {'K': 1} for IBk, which is the default for this algorithm).
         Options may also be given as keyword arguments.

    Notes
    -----
    The randomness profile is computed with a window size and a skip size of 32 bytes (no overlap between windows):
     each byte is weighted by the length of its Huffman code (computed on the whole file), the values of each window
     are summed, the resulting profile is rescaled to [0,1] and pruned with the Trunk method (the first and last
     pruning_size/2 values are kept).

    References
    ----------
    Li Sun, Steven Versteeg, Serdar Boztas, Trevor Yann
    "Pattern Recognition Techniques for the Classification of Malware Packers",
    Information Security and Privacy (ACISP), 2010.

    Examples
    --------
    >>> from pbox.core.model.algorithm.custom.sun import SunClassifier
    >>> from pbox.helpers import make_test_dataset
    >>> X_train, y_train, X_test, y_test = make_test_dataset(50)
    >>> clf = SunClassifier().fit(X_train, y_train)
    >>> clf.predict(X_test[:5, :])
    array([1, 1, 1, 0, 1])
    >>> clf.score(X_test, y_test)
    0.64
    """
    _parameter_constraints = {
        'algorithm':    [StrOptions({"BFTree", "IBk", "NB", "SMO"})],
        'options':      [dict, None],
        'pruning_size': [Interval(Integral, 1, None, closed="left")],
    }

    def __init__(self, algorithm="IBk", pruning_size=50, options=None, **kwargs):
        self.algorithm = algorithm
        # keep the input object when no keyword argument is given (required by sklearn.base.clone)
        self.options = {**(options or {}), **kwargs} if kwargs else options
        self.pruning_size = pruning_size
        self._validate_params()

    @property
    def _feature_names(self):
        # computed from the current parameters so that it follows set_params(...) (e.g. within a grid search)
        return [f"randomness_profile_value_{i}" for i in range(self.pruning_size)]

    def _build(self):
        """ Build the underlying Weka classifier from the current parameters. """
        from pbox.core.model.algorithm.weka import BFTree, IBk, NaiveBayes, SMO
        self._validate_params()
        opts = dict(self.options or {})
        if self.algorithm == "IBk":
            opts.setdefault('K', 1)
        self.__clf = {'BFTree': BFTree, 'IBk': IBk, 'NB': NaiveBayes, 'SMO': SMO}[self.algorithm](**opts)
        self.__clf._feature_names = self._feature_names

    def __getattr__(self, name):
        # only called when the normal lookup fails ; forward to the underlying Weka classifier
        clf = self.__dict__.get("_SunClassifier__clf")
        if clf is None or name.startswith("__"):
            raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{name}'")
        return getattr(clf, name)

    def fit(self, X, y):
        """
        Fit the model according to the given training data.

        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, pruning_size)
            Training vectors (randomness profile values), where `n_samples` is the number of samples.

        y : array-like of shape (n_samples,)
            Target values (class labels, i.e. packer names or 0/1).

        Returns
        -------
        self : object
            Fitted estimator.
        """
        # (re)build the Weka classifier here and not in __init__, so that parameters changed with set_params(...) apply
        self._build()
        self.classes_, y_idx = np.unique(np.asarray(y), return_inverse=True)
        # Weka is given class indices (labels such as packer names may not be parsed back from Weka's output) and works
        #  with labels as strings sorted alphabetically ; keep the mapping to the original labels
        self.__clf.fit(X, y_idx)
        self._labels = self.classes_[[int(l) for l in self.__clf.labels]]
        return self

    def predict(self, X):
        """
        Perform classification on samples in X.

        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, pruning_size)
            Testing vectors, where `n_samples` is the number of samples.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            Class labels for samples in X.
        """
        return self._labels[np.asarray(self.__clf.predict(X), dtype=int)]

    def predict_proba(self, X):
        """
        Predict class probabilities for X.

        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, pruning_size)
            The input samples.

        Returns
        -------
        proba : array of shape (n_samples, n_classes)
            The class probabilities of the input samples, ordered as in classes_. Note that, with more than two classes,
             only the probability of the predicted class is reliable as the Weka binding only gets this one.
        """
        proba = np.asarray(self.__clf.predict_proba(X))
        # reorder columns from Weka's label order to classes_ order
        return proba[:, [list(self._labels).index(c) for c in self.classes_]]


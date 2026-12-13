# -*- coding: UTF-8 -*-
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils._param_validation import Integral, Interval, StrOptions
from sklearn.utils.validation import check_is_fitted

from . import SelfSelectingFeaturesMixin


class BurgessClassifier(SelfSelectingFeaturesMixin, ClassifierMixin, BaseEstimator):
    """Burgess's classifier.
    
    This model is based on a heuristic using an average of the per-section entropies for the selected K most occuring
     bytes of Burgess et al. (2014).
    
    Attributes
    ----------
    classes_ : np.array([0, 1])
        0 is not packed, 1 is packed
    
    Constants
    ---------
    _feature_names : ["average_per_section_top_{K}_bytes_entropy"]
    
    Parameters
    ----------
    K : int belonging to ]0,256], default=100
        The number of top bytes to be kept in the Shanon entropy computation of each binary's section.
    
    algorithm : {"KStar", "SMO"}, default="SMO"
        The Weka classifier to be used.
    
    feature_names : list of str, default=None
        The names of the input columns, in order. When given, the classifier selects its own column by name, so that
         X may hold more columns (e.g. those of all the K values during a grid search over K).
    
    options : dict, default=None
        Weka options of the selected algorithm. Options may also be given as keyword arguments.
    
    References
    ----------
    Colin Burgess, Sakir Sezer, Kieran McLaughlin, Eul Gyu Im,
    "Feature set reduction for the detection of packed executables",
    ISSC/CIICT, 2014.
    
    Examples
    --------
    >>> from pbox.core.model.algorithm.custom.burgess import BurgessClassifier
    >>> from pbox.helpers import make_test_dataset
    >>> X_train, y_train, X_test, y_test = make_test_dataset(1)
    >>> clf = BurgessClassifier().fit(X_train, y_train)
    >>> clf.predict(X_test[:5, :])
    array([1, 0, 1, 0, 0])
    >>> clf.score(X_test, y_test)
    0.76
    """
    classes_ = np.array([0, 1])
    _parameter_constraints = {
        'K':         [Interval(Integral, 0, 256, closed="right")],
        'algorithm': [StrOptions({"KStar", "SMO"})],
        'feature_names': ["array-like", None],
        'options':   [dict, None],
    }
    
    def __init__(self, K=100, algorithm="SMO", options=None, feature_names=None, **kwargs):
        self.algorithm = algorithm
        self.K = K
        self.feature_names = feature_names
        # keep the input object when no keyword argument is given (required by sklearn.base.clone)
        self.options = {**(options or {}), **kwargs} if kwargs else options
        self._validate_params()
    
    @property
    def _feature_names(self):
        # computed from the current parameters so that it follows set_params(...)
        return [f"average_per_section_top_{self.K}_bytes_entropy"]
    
    def _build(self):
        """ Build the underlying Weka classifier from the current parameters. """
        from pbox.core.model.algorithm.weka import KStar, SMO
        self._validate_params()
        self.__clf = {'KStar': KStar, 'SMO': SMO}[self.algorithm](**(self.options or {}))
        self.__clf._feature_names = self._feature_names
    
    def __getattr__(self, name):
        # only called when the normal lookup fails ; forward to the underlying Weka classifier
        clf = self.__dict__.get("_BurgessClassifier__clf")
        if clf is None or name.startswith("__"):
            raise AttributeError(f"'{self.__class__.__name__}' object has no attribute '{name}'")
        return getattr(clf, name)
    
    def fit(self, X, y):
        """
        Fit the model according to the given training data.
        
        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, 1)
            Training vectors, where `n_samples` is the number of samples
        
        y : array-like of shape (n_samples,)
            Target values (class labels in classification, real numbers in regression).
        
        Returns
        -------
        self : object
            Fitted estimator.
        """
        # (re)build the Weka classifier here and not in __init__, so that parameters changed with set_params(...) apply
        self._build()
        self.classes_, y_idx = np.unique(np.asarray(y).ravel(), return_inverse=True)
        # Weka is given class indices and works with labels as strings sorted alphabetically ; keep the mapping
        self.__clf.fit(self._select_columns(X), y_idx)
        self._labels = self.classes_[[int(l) for l in self.__clf.labels]]
        return self
    
    def predict(self, X):
        """
        Perform classification on samples in X.
        
        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, 1)
            Testing vectors, where `n_samples` is the number of samples
        
        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            Class labels for samples in X.
        """
        check_is_fitted(self, attributes=["_labels"])
        return self._labels[np.asarray(self.__clf.predict(self._select_columns(X)), dtype=int)]
    
    def predict_proba(self, X):
        """
        Predict the probability of each sample in X with the entropy score.
        
        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, 1)
            The input samples. Each sample shall have 1 column: "average_per_section_top_{K}_bytes_entropy".
        
        Returns
        -------
        probabilities : array, shape (n_samples, 2)
            Returns an array where each row represents the probabilities of the sample being below and above the
            threshold, respectively.
        """
        check_is_fitted(self, attributes=["_labels"])
        # reorder columns from Weka's label order to classes_ order
        proba = np.asarray(self.__clf.predict_proba(self._select_columns(X)))
        return proba[:, [list(self._labels).index(c) for c in self.classes_]]


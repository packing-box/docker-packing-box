# -*- coding: UTF-8 -*-
import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils._param_validation import ArrayOfLengthN, DictOfLengthAtLeastN, Interval, RealNotInt
from sklearn.utils.validation import check_is_fitted


DEFAULT_WEIGHTS   = np.array([6,  6, 12, 50, 20, 100, 35, 100])
RISK_COEFFICIENTS = np.array([10, 1, 5,  10, 5,  10,  10, 10])
THRESHOLD_FROM_STUDY = 3.


class TreadwellClassifier(ClassifierMixin, BaseEstimator):
    """Treadwell's classifier.
    
    This model is based on the static analysis approach of Treadwell et al. using risk scoring (2009).
    
    Attributes
    ----------
    classes_ : np.array([0, 1])
        0 is not packed, 1 is packed
    
    threshold_ : float, pre-fitted to 3.
        The threshold of the risk score computed with the 8 features, weights and risk coefficients.
    
    Constants
    ---------
    _feature_names : [
            "is_iat_malformed",                 # Abnormal_ordinals   (risk 10, weight 6)
            "has_non_standard_section",         # Nonstd_name         (risk 1,  weight 6)
            "is_ep_not_in_text_section",        # In_code             (risk 5,  weight 12)
            "has_tls_data_directory_entry",     # TLSsection          (risk 10, weight 50)
            "has_dll_with_no_export",           # DLL_no_export       (risk 5,  weight 20)
            "has_known_packer_section_names",   # Flagged Section Name(risk 10, weight 100)
            "is_import_functions_count<=2",     # Low function Call   (risk 10, weight 35)
            "has_bad_pe_format",                # Other_badPEformat   (risk 10, weight 100)
        ]
    
    Parameters
    ----------
    confidence : float, default=.99
        The confidence level for computing the threshold of the risk score, based on the not-packed label.
    
    risk_coefficients : {array-like, dictionary} of length 8 with numbers, default=np.array([10,1,5,10,5,10,10,10])
        The list of risk coefficients for the 8 features. By default, this is set to the values found by the
         authors of this method.
    
    weights : {array-like, dictionary} of length 8 with numbers, default=np.array([6,6,12,50,20,100,35,100])
        The list of weights for the 8 features. By default, this is set to the values found by the authors of this
         method.
    
    References
    ----------
    Scott Treadwell, Mian Zhou,
    "A Heuristic Approach for Detection of Obfuscated Malware",
    IEEE International Conference on Intelligence and Security Informatics, 2009.
    URL: https://ieeexplore.ieee.org/document/5137328
    
    Examples
    --------
    >>> from pbox.core.model.algorithm.custom.treadwell import TreadwellClassifier
    >>> from pbox.helpers import make_test_dataset
    >>> X_train, y_train, X_test, y_test = make_test_dataset(8)
    >>> clf = TreadwellClassifier().fit(X_train, y_train)
    >>> clf.predict(X_test[:5, :])
    array([1, 0, 1, 0, 1])
    >>> clf.score(X_test, y_test)
    0.76
    """
    classes_ = np.array([0, 1])
    # features, in the order specified in the paper to match to the weights and risk coefficients
    _feature_names = [
        "is_iat_malformed",
        "has_non_standard_section",
        "is_ep_not_in_text_section",
        "has_tls_data_directory_entry",
        "has_dll_with_no_export",
        "has_known_packer_section_names",
        "is_import_functions_count<=2",
        "has_bad_pe_format",
    ]
    _parameter_constraints = {
        'confidence':        [Interval(RealNotInt, 0., 1., closed="both")],
        'risk_coefficients': [ArrayOfLengthN(8), DictOfLengthAtLeastN(8), None],
        'weights':           [ArrayOfLengthN(8), DictOfLengthAtLeastN(8), None],
    }
    
    def __init__(self, confidence=.99, weights=None, risk_coefficients=None):
        # NB: parameters are kept as they are input (required by sklearn.base.clone) ; see _array(...)
        self.confidence = confidence
        self.weights = weights
        self.risk_coefficients = risk_coefficients
        self._validate_params()
        self.threshold_ = THRESHOLD_FROM_STUDY
    
    def _array(self, value, default):
        """ Turn a weights or risk coefficients parameter into an array in the order of the features. """
        if value is None:
            return default
        if isinstance(value, dict):
            return np.array([value[f] for f in self._feature_names], dtype="float")
        return np.array(value, dtype="float")
    
    def _compute_scores(self, X):
        """ Risk computation method: R = sum(w_i * r_i * x_i) / sum(w_i). """
        w, r = self._array(self.weights, DEFAULT_WEIGHTS), self._array(self.risk_coefficients, RISK_COEFFICIENTS)
        return np.sum(np.array(X, dtype="float") * w * r, axis=1) / np.sum(w)
    
    def fit(self, X, y):
        """
        Fit the model to the data X by computing the risk score.
        
        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, 8)
            The training input samples, with the eight columns of _feature_names (in this order).
        
        y : array-like of shape (n_samples,)
            The target values (class labels in classification).
        
        Returns
        -------
        self : object
            Fitted estimator.
        """
        y = np.asarray(y).ravel()
        # (1) compute the risk score for each sample
        scores = self._compute_scores(X)
        # (2) select the minimal value from the computed risk score given the confidence parameter
        self.threshold_ = np.quantile(scores[y == 0], self.confidence)
        self.score_range_y0_ = (float(min(scores[y == 0])), float(max(scores[y == 0])))
        self.score_range_y1_ = (float(min(scores[y == 1])), float(max(scores[y == 1]))) if np.any(y == 1) else None
        return self
    
    def predict(self, X):
        """
        Predict the target for the input data X based on the risk score given the threshold computed with the fit()
         method.
        
        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, 8)
            The training input samples, with the eight columns of _feature_names (in this order).
        
        Returns
        -------
        y_pred : array of shape (n_samples,)
            The predicted labels (0 or 1).
        """
        check_is_fitted(self, attributes=["threshold_"])
        return np.where(self._compute_scores(X) >= self.threshold_, 1, 0)
    
    def predict_proba(self, X):
        """
        Predict the probability of each sample in X being above or below the threshold.

        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, 8)
            The input samples, with the eight columns of _feature_names (in this order).
        
        Returns
        -------
        probabilities : array, shape (n_samples, 2)
            Returns an array where each row represents the probabilities of the sample being below and above the
            threshold, respectively.
        """
        check_is_fitted(self, attributes=["threshold_"])
        # sigmoid function centered on the threshold for probability estimation (0.5 at the threshold)
        proba = expit(self._compute_scores(X) - self.threshold_)
        return np.vstack((1 - proba, proba)).T


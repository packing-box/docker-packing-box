# -*- coding: UTF-8 -*-
import numpy as np
from scipy.special import expit
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils._param_validation import Interval, RealNotInt
from sklearn.utils.validation import check_is_fitted


THRESHOLD_FROM_STUDY = 6.85


class REMINDerClassifier(ClassifierMixin, BaseEstimator):
    """Classifier based on Han's REMINDer tool for malware forensics.
    
    This model is based on REMINDer heuristic of Han et al. using EP section executable flag and entropy (2009).
    
    Attributes
    ----------
    classes_ : np.array([0, 1])
        0 is not packed, 1 is packed
    
    entropy_threshold_ : float, pre-fitted to 6.85
        The threshold of the entropy of the entry point section.
    
    Constants
    ---------
    _feature_names : ["is_ep_in_w_section", "entropy_ep_section"]
    
    Parameters
    ----------
    confidence : float, default=.99
        The confidence level for computing the threshold for the entropy of the entry point section: the threshold is
         the lower bound of the (empirical) interval holding this proportion of the entry point section entropies of
         packed samples, as in the study (99%: 6.85 to 7.99, which is not symmetric around the mean of 7.68).
    
    References
    ----------
    Seungwon Han, Keungi Lee, Sangjin Lee,
    "Packed PE File Detection for Malware Forensics",
    2nd International Conference on Computer Science and its Applications, 2009.
    URL: https://ieeexplore.ieee.org/document/5404211
    
    Examples
    --------
    >>> from pbox.core.model.algorithm.custom.reminder import REMINDerClassifier
    >>> from pbox.helpers import make_test_dataset
    >>> X_train, y_train, X_test, y_test = make_test_dataset(2)
    >>> clf = REMINDerClassifier().fit(X_train, y_train)
    >>> clf.predict(X_test[:5, :])
    array([1, 1, 1, 0, 1])
    >>> clf.score(X_test, y_test)
    1.0
    """
    classes_ = np.array([0, 1])
    _feature_names = [
        "is_ep_in_w_section",
        "entropy_ep_section",
    ]
    _parameter_constraints = {
        'confidence':  [Interval(RealNotInt, 0., 1., closed="both")],
    }
    
    def __init__(self, confidence=.99):
        self.confidence = confidence
        self._validate_params()
        self.entropy_threshold_ = THRESHOLD_FROM_STUDY
    
    def fit(self, X, y):
        """
        Fit the model to the data X by computing the entropy threshold.
        
        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, 2)
            The training input samples. Each sample shall have two columns:
            "is_ep_in_w_section" and "entropy_ep_section".
        
        y : array-like of shape (n_samples,)
            The target values (class labels in classification).
        
        Returns
        -------
        self : object
            Fitted estimator.
        """
        X, y = np.asarray(X, dtype="float"), np.asarray(y).ravel()
        # as in the study, the entropies of the entry point sections of all the packed samples are considered
        entropies = X[y == 1][:, 1]
        entropies = entropies[~np.isnan(entropies)]
        if len(entropies) == 0:
            raise ValueError("REMINDer requires packed samples (label 1) for computing its threshold")
        self.entropy_threshold_ = float(np.quantile(entropies, (1 - self.confidence) / 2))
        return self
    
    def predict(self, X):
        """
        Predict the target for the input data X based on the entropy thresholds.
        
        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, 2)
            The training input samples. Each sample shall have two columns:
            "is_ep_in_w_section" and "entropy_ep_section".
        
        Returns
        -------
        y_pred : array of shape (n_samples,)
            The predicted labels (0 or 1).
        """
        check_is_fitted(self, attributes=["entropy_threshold_"])
        X = np.asarray(X, dtype="float")
        is_ep_in_w_section, entropy_ep_section = X[:, 0], X[:, 1]
        y_pred = (is_ep_in_w_section > 0) & (entropy_ep_section >= self.entropy_threshold_)
        return y_pred.astype(int)
    
    def predict_proba(self, X):
        """
        Predict the probability of each sample in X being packed: 0 if the entry point section is not writable,
         otherwise a sigmoid of the entropy of the entry point section centered on the threshold (0.5 at the threshold).
        
        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, 2)
            The input samples. Each sample shall have two columns: "is_ep_in_w_section" and "entropy_ep_section".
        
        Returns
        -------
        probabilities : array, shape (n_samples, 2)
            The probabilities of the samples being not packed and packed, respectively.
        """
        check_is_fitted(self, attributes=["entropy_threshold_"])
        X = np.asarray(X, dtype="float")
        proba = (X[:, 0] > 0) * expit(X[:, 1] - self.entropy_threshold_)
        return np.vstack((1 - proba, proba)).T


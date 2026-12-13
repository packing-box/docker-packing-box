# -*- coding: UTF-8 -*-
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils._param_validation import ArrayOfLengthN, DictOfLengthAtLeastN, StrOptions
from sklearn.utils.validation import check_is_fitted


# weights and risks of Table VI of the reference paper, in the order of _feature_names
DEFAULT_WEIGHTS   = np.array([5, 1, 3, 4, 3, 4])
RISK_COEFFICIENTS = np.array([3, 1, 2, 3, 1, 2])
THRESHOLD_FROM_STUDY = 11.2
IAT_THRESHOLD, FUNCTIONS_THRESHOLD = 20, 12


class MalEVEClassifier(ClassifierMixin, BaseEstimator):
    """Lim's Mal-EVE classifier.

    This model is based on the packing detection module of Mal-EVE of Lim et al. (2015), a simplification of the
     heuristics-based approach of Arora et al. (2013) with only six boolean features combined using the power distance:

        score = sqrt( sum_i x_i * W_i ^ R_i )

     where x_i is the (boolean) value, W_i the weight and R_i the risk of the i-th feature. A sample is packed if its
     score is greater than or equal to the threshold.

    Attributes
    ----------
    classes_ : np.array([0, 1])
        0 is not packed, 1 is packed

    threshold_ : float, pre-fitted to 11.2
        The threshold of the power distance score.

    Constants
    ---------
    _feature_names : [
            "is_packer_signature_matched",
            "has_non_standard_section",
            "is_entropy>6.801",
            "is_highest_per_section_entropy>6.801",
            "number_addresses_in_iat",
            "number_functions_imported",
        ]

    Parameters
    ----------
    metric : {"accuracy", "f1"}, default="accuracy"
        The metric maximized on the training data when selecting the threshold in fit() (the study selects the
         threshold among candidates based on accuracy, precision, recall and FP rate, the selected value maximizing
         both accuracy and F-measure).

    risk_coefficients : {array-like, dictionary} of length 6 with numbers, default=np.array([3,1,2,3,1,2])
        The list of risk coefficients for the 6 features. By default, this is set to the values found by the authors.

    weights : {array-like, dictionary} of length 6 with numbers, default=np.array([5,1,3,4,3,4])
        The list of weights for the 6 features. By default, this is set to the values found by the authors.

    Notes
    -----
    - The first feature relies on PEiD signatures (4445 signatures in the study) ; matches of compiler signatures are
       not considered (NB: has_signatures is about Authenticode signatures, not packer signatures).
    - The last two features are the raw counts, respectively compared to 20 (number of IAT entries) and 12 (number of
       functions) as in the study.
    - The weight of the "number of IAT" feature is 2 in Table V but 3 in Table VI (final values) of the paper ;
       the value of Table VI is used.
    - The study also detects anti-debugging and anti-VM features ; these are out of the scope of packing detection.

    References
    ----------
    Charles Lim, Nicsen,
    "Mal-EVE: Static detection model for evasive malware",
    10th International Conference on Communications and Networking in China (ChinaCom), 2015.

    Examples
    --------
    >>> from pbox.core.model.algorithm.custom.maleve import MalEVEClassifier
    >>> import numpy as np
    >>> X = np.array([[1, 1, 1, 1, 30, 5], [0, 1, 1, 1, 5, 5], [1, 1, 0, 0, 30, 50], [1, 0, 0, 0, 30, 50]])
    >>> MalEVEClassifier().predict(X)
    array([1, 0, 1, 0])
    """
    classes_ = np.array([0, 1])
    _feature_names = [
        "is_packer_signature_matched",
        "has_non_standard_section",
        "is_entropy>6.801",
        "is_highest_per_section_entropy>6.801",
        "number_addresses_in_iat",
        "number_functions_imported",
    ]
    _parameter_constraints = {
        'metric':            [StrOptions({"accuracy", "f1"})],
        'risk_coefficients': [ArrayOfLengthN(6), DictOfLengthAtLeastN(6), None],
        'weights':           [ArrayOfLengthN(6), DictOfLengthAtLeastN(6), None],
    }

    def __init__(self, metric="accuracy", weights=None, risk_coefficients=None):
        self.metric = metric
        self.weights = DEFAULT_WEIGHTS if weights is None else weights
        self.risk_coefficients = RISK_COEFFICIENTS if risk_coefficients is None else risk_coefficients
        self._validate_params()
        self.threshold_ = THRESHOLD_FROM_STUDY

    def _vector(self, v):
        return np.array([v[f] for f in self._feature_names] if isinstance(v, dict) else v, dtype="float")

    def _compute_scores(self, X):
        """ Power distance computation method. """
        X = np.asarray(X, dtype="float")
        if X.ndim != 2 or X.shape[1] != 6:
            raise ValueError(f"X shall have 6 columns ({', '.join(self._feature_names)})")
        w, r = self._vector(self.weights), self._vector(self.risk_coefficients)
        # the last two features are counts, turned into booleans with the thresholds of the study
        B = np.hstack([X[:, :4] > 0, X[:, 4:5] < IAT_THRESHOLD, X[:, 5:6] < FUNCTIONS_THRESHOLD])
        return np.sqrt(np.sum(B * w ** r, axis=1))

    def fit(self, X, y):
        """
        Fit the model to the data X by selecting the threshold that maximizes the chosen metric on the training data.

        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, 6)
            The training input samples, with the columns of _feature_names (4 booleans, 2 counts).

        y : array-like of shape (n_samples,)
            The target values (class labels in classification).

        Returns
        -------
        self : object
            Fitted estimator.
        """
        from sklearn.metrics import accuracy_score, f1_score
        y, scores = np.asarray(y), self._compute_scores(X)
        metric = {'accuracy': accuracy_score, 'f1': lambda t, p: f1_score(t, p, zero_division=0)}[self.metric]
        # candidate thresholds: the distinct scores (as the score is a step function of the threshold)
        candidates = np.unique(scores)
        values = [metric(y, (scores >= t).astype(int)) for t in candidates]
        # among the best candidates, keep the highest threshold (the most conservative regarding false positives)
        self.threshold_ = float(candidates[np.flatnonzero(np.isclose(values, max(values)))[-1]])
        self.score_range_y0_ = (float(scores[y == 0].min()), float(scores[y == 0].max())) if (y == 0).any() else None
        self.score_range_y1_ = (float(scores[y == 1].min()), float(scores[y == 1].max())) if (y == 1).any() else None
        return self

    def predict(self, X):
        """
        Predict the target for the input data X based on the power distance score given the threshold.

        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, 6)
            The input samples, with the columns of _feature_names (4 booleans, 2 counts).

        Returns
        -------
        y_pred : array of shape (n_samples,)
            The predicted labels (0 or 1).
        """
        check_is_fitted(self, attributes=["threshold_"])
        return (self._compute_scores(X) >= self.threshold_).astype(int)

    def predict_proba(self, X):
        """
        Predict the probability of each sample in X being packed with a sigmoid of the distance to the threshold.

        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, 6)
            The input samples, with the columns of _feature_names (4 booleans, 2 counts).

        Returns
        -------
        probabilities : array, shape (n_samples, 2)
            Returns an array where each row represents the probabilities of the sample being not packed and packed.
        """
        check_is_fitted(self, attributes=["threshold_"])
        proba = 1 / (1 + np.exp(-(self._compute_scores(X) - self.threshold_)))
        return np.vstack((1 - proba, proba)).T

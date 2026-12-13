# -*- coding: UTF-8 -*-
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.utils._param_validation import Interval, RealNotInt
from sklearn.utils.validation import check_is_fitted


# value ranges observed on the 250 clean (not packed) files of Windows XP 32-bit (Table I of the reference paper), in
#  the order of the first four features of _feature_names
RANGES_FROM_STUDY = np.array([
    [0.0260047,   0.254545],  # sink vertices ratio
    [0.000544839, 0.884181],  # referenced instructions ratio
    [2.3125,      19.6357],   # average number of instructions per basic block
    [3.38,        5.61],      # entropy of referenced instructions (opcodes)
])
N_RANGE_FEATURES, N_INSTRUCTION_FEATURES = 4, 6


class SalehClassifier(ClassifierMixin, BaseEstimator):
    """Saleh's classifier.

    This model is based on the instructions-based heuristics of Saleh et al. (2014), relying on the Control Flow Graph
     (CFG) extracted with a recursive traversal disassembler, optionally combined with structural heuristics. A sample
     is classified as packed (obfuscated) as soon as one of the criteria holds:

     1. one of the four statistical CFG features lies outside the range observed for not-packed samples ;
     2. the code holds one or more anti-disassembly tricks (interleaving/overlapping instructions) ;
     3. the code references one or more unknown opcodes ;
     4. (if use_structural_features) one of the seven structural (boolean) features is set.

    Attributes
    ----------
    classes_ : np.array([0, 1])
        0 is not packed, 1 is packed

    ranges_ : np.array of shape (4, 2), pre-fitted to the ranges of Table I of the reference paper
        The [min, max] range of each of the four statistical CFG features for not-packed samples.

    Constants
    ---------
    _feature_names : [
            "ratio_zero_successor_nodes",
            "ratio_referenced_instructions_size_to_section_size",
            "average_number_instructions_per_basic_block",
            "entropy_referenced_instructions_opcodes",
            "ratio_overlapping_nodes",
            "number_unknown_opcodes",
        ] + (if use_structural_features) [
            "is_ep_in_header",
            "has_no_text_section",
            "is_ep_in_last_section_not_text_or_code",
            "has_section_raw_size_0_and_virtual_size_not_0",
            "is_sum_of_all_sections>file_size",
            "has_overlapping_sections",
            "has_no_import_or_corrupted_import_table",
        ]

    Parameters
    ----------
    margin : float, default=0.
        Relative tolerance applied to the bounds of the ranges (e.g. .05 widens each range by 5% of its width on both
         sides), which allows to trade detection rate for a lower false positive rate.

    use_structural_features : bool, default=True
        Whether the seven structural features are expected after the six instructions-based features (the study
         reports that combining both sets yields the best results).

    Notes
    -----
    Feature names follow the feature book where an equivalent exists: ratio_zero_successor_nodes (sink vertices ratio),
     ratio_overlapping_nodes (anti-disassembly tricks, i.e. interleaving instructions ; only its nullity matters) and
     has_no_text_section (the study also accepts a section named CODE). The instruction-based features only consider
     the instructions reachable from the entry point in the CFG (referenced instructions) ; unknown opcodes are counted
     as the blocks that cannot be fully disassembled.
    
    The study also mentions an additional criterion based on the entropy of the entry point section (> 6.5), which
     achieved 0% false negatives at the price of ~14% false positives ; it is therefore not included.

    References
    ----------
    Mohamed Saleh, E. Paul Ratazzi, Shouhuai Xu,
    "Instructions-Based Detection of Sophisticated Obfuscation and Packing",
    IEEE Military Communications Conference (MILCOM), 2014.

    Examples
    --------
    >>> from pbox.core.model.algorithm.custom.saleh import SalehClassifier
    >>> from pbox.helpers import make_test_dataset
    >>> X_train, y_train, X_test, y_test = make_test_dataset(13)
    >>> clf = SalehClassifier().fit(X_train, y_train)
    >>> clf.predict(X_test[:5, :])
    array([1, 1, 1, 1, 1])
    """
    classes_ = np.array([0, 1])
    _parameter_constraints = {
        'margin':                  [Interval(RealNotInt, 0., None, closed="left")],
        'use_structural_features': ["boolean"],
    }

    def __init__(self, margin=0., use_structural_features=True):
        self.margin = margin
        self.use_structural_features = use_structural_features
        self._validate_params()
        # pre-fitting with the values from the reference paper
        self.ranges_ = RANGES_FROM_STUDY.copy()

    @property
    def _feature_names(self):
        # computed from the current parameters so that it follows set_params(...)
        return [
            "ratio_zero_successor_nodes",
            "ratio_referenced_instructions_size_to_section_size",
            "average_number_instructions_per_basic_block",
            "entropy_referenced_instructions_opcodes",
            "ratio_overlapping_nodes",
            "number_unknown_opcodes",
        ] + [
            "is_ep_in_header",
            "has_no_text_section",
            "is_ep_in_last_section_not_text_or_code",
            "has_section_raw_size_0_and_virtual_size_not_0",
            "is_sum_of_all_sections>file_size",
            "has_overlapping_sections",
            "has_no_import_or_corrupted_import_table",
        ][:7 * self.use_structural_features]

    def _criteria(self, X):
        """ Compute the boolean matrix of criteria, one column per criterion. """
        X = np.asarray(X, dtype="float")
        if X.ndim != 2 or X.shape[1] != (n := len(self._feature_names)):
            raise ValueError(f"X shall have {n} columns ({', '.join(self._feature_names)})")
        lo, hi = self.ranges_[:, 0], self.ranges_[:, 1]
        tol = self.margin * (hi - lo)
        stats = X[:, :N_RANGE_FEATURES]
        # NaN (e.g. no CFG could be built) is not considered as out of range, hence not flagged as packed
        out_of_range = (stats < lo - tol) | (stats > hi + tol)
        flags = X[:, N_RANGE_FEATURES:] > 0
        return np.hstack([out_of_range, flags])

    def fit(self, X, y):
        """
        Fit the model to the data X by computing the range of each statistical CFG feature for not-packed samples.

        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, 6 or 13)
            The training input samples, with the columns of _feature_names.

        y : array-like of shape (n_samples,)
            The target values (class labels in classification).

        Returns
        -------
        self : object
            Fitted estimator.
        """
        X, y = np.asarray(X, dtype="float"), np.asarray(y)
        X0 = X[y == 0][:, :N_RANGE_FEATURES]
        if len(X0) == 0:
            raise ValueError("at least one not-packed sample (label 0) is required to compute the ranges")
        self.ranges_ = np.vstack([np.nanmin(X0, axis=0), np.nanmax(X0, axis=0)]).T
        # for information, compute the proportion of samples of each class flagged by each criterion
        c = self._criteria(X)
        self.criteria_rates_y0_ = c[y == 0].mean(axis=0) if (y == 0).any() else None
        self.criteria_rates_y1_ = c[y == 1].mean(axis=0) if (y == 1).any() else None
        return self

    def predict(self, X):
        """
        Predict the target for the input data X: a sample is packed if at least one criterion holds.

        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, 6 or 13)
            The input samples, with the columns of _feature_names.

        Returns
        -------
        y_pred : array of shape (n_samples,)
            The predicted labels (0 or 1).
        """
        check_is_fitted(self, attributes=["ranges_"])
        return self._criteria(X).any(axis=1).astype(int)

    def predict_proba(self, X):
        """
        Predict the probability of each sample in X being packed as the proportion of criteria that hold, with any
         holding criterion yielding a probability of at least .5 (consistently with predict).

        Parameters
        ----------
        X : {array-like, sparse matrix} of shape (n_samples, 6 or 13)
            The input samples, with the columns of _feature_names.

        Returns
        -------
        probabilities : array, shape (n_samples, 2)
            Returns an array where each row represents the probabilities of the sample being not packed and packed.
        """
        check_is_fitted(self, attributes=["ranges_"])
        c = self._criteria(X)
        p = np.where(c.any(axis=1), .5 + .5 * c.mean(axis=1), 0.)
        return np.vstack((1 - p, p)).T


# -*- coding: UTF-8 -*-
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.decomposition import PCA
from sklearn.tree import DecisionTreeClassifier
from sklearn.utils import check_random_state
from sklearn.utils._param_validation import Integral, Interval, RealNotInt, StrOptions
from sklearn.utils.validation import check_is_fitted


_FEATURES = {
    'f1':  "entropy_header_fragment",
    'f2':  "entropy_trailer_fragment",
    'f3':  "entropy_fragment_1",
    'f4':  "entropy_fragment_3",
    'f5':  "entropy_fragment_5",
    'f6':  "entropy_fragment_7",
    'f7':  "entropy_lrc_fragment_1",
    'f8':  "entropy_lrc_fragment_3",
    'f9':  "entropy_lrc_fragment_5",
    'f10': "entropy_lrc_fragment_7",
    'f11': "min_similarity_distance",
    'f12': "max_similarity_distance",
    'f13': "average_similarity_distance",
    'f14': "min_similarity_distance_lrc",
    'f15': "max_similarity_distance_lrc",
    'f16': "average_similarity_distance_lrc",
}
# feature sets as of Tables 1 and 5 of the reference paper ; "no_sd" excludes the Similarity Distance (SD) features
FEATURE_SETS = {
    'all':            [f"f{i}" for i in range(1, 17)],
    'header_trailer': ["f1", "f2"],
    'no_sd':          [f"f{i}" for i in range(1, 11)],
    'subset1':        ["f3", "f4", "f5", "f6"],
    'subset2':        ["f3", "f7", "f4", "f8", "f5", "f9", "f6", "f10"],
    'subset3':        ["f11", "f12", "f13"],
}


class RotationForestClassifier(ClassifierMixin, BaseEstimator):
    """Rotation Forest classifier.

    Ensemble of decision trees, each trained on a rotated feature space obtained by splitting the features into random
     groups and applying a Principal Component Analysis (PCA) on each group, computed on a random subset of the classes
     and a random subsample of the instances (Rodriguez et al., 2006). Defaults follow Weka's RotationForest (10
     iterations, groups of 3 features, 50% of the instances removed, J48-like base trees using the information gain).

    Parameters
    ----------
    n_estimators : int, default=10
        The number of trees.

    group_size : int, default=3
        The number of features per group (the last group may be smaller).

    sample_fraction : float in ]0,1], default=.5
        The fraction of instances (among those of the selected classes) used to compute each PCA.

    random_state : int, RandomState instance or None, default=None
        Controls the randomness of the feature groups, class subsets, subsamples and trees.

    References
    ----------
    Juan J. Rodriguez, Ludmila I. Kuncheva, Carlos J. Alonso,
    "Rotation Forest: A New Classifier Ensemble Method",
    IEEE Transactions on Pattern Analysis and Machine Intelligence, 2006.
    """
    _parameter_constraints = {
        'group_size':      [Interval(Integral, 1, None, closed="left")],
        'n_estimators':    [Interval(Integral, 1, None, closed="left")],
        'random_state':    ["random_state"],
        'sample_fraction': [Interval(RealNotInt, 0., 1., closed="right")],
    }

    def __init__(self, n_estimators=10, group_size=3, sample_fraction=.5, random_state=None):
        self.group_size = group_size
        self.n_estimators = n_estimators
        self.random_state = random_state
        self.sample_fraction = sample_fraction

    def _rotate(self, X, rotation):
        return np.hstack([((X[:, g] - mu) / sd) @ comp.T for g, mu, sd, comp in rotation])

    def fit(self, X, y):
        """
        Build the Rotation Forest from the training set (X, y).

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The training input samples.

        y : array-like of shape (n_samples,)
            The target values (class labels).

        Returns
        -------
        self : object
            Fitted estimator.
        """
        self._validate_params()
        X, y = np.asarray(X, dtype="float"), np.asarray(y)
        rs = check_random_state(self.random_state)
        self.classes_ = np.unique(y)
        self.n_features_in_ = n = X.shape[1]
        self.estimators_ = []
        for _ in range(self.n_estimators):
            perm = rs.permutation(n)
            groups, rotation = [perm[i:i+self.group_size] for i in range(0, n, self.group_size)], []
            for g in groups:
                # random non-empty subset of the classes, then random subsample of their instances
                classes = rs.choice(self.classes_, rs.randint(1, len(self.classes_) + 1), replace=False)
                idx = np.flatnonzero(np.isin(y, classes))
                idx = rs.choice(idx, max(1, int(round(self.sample_fraction * len(idx)))), replace=False)
                Xg = X[idx][:, g]
                mu, sd = Xg.mean(axis=0), Xg.std(axis=0)
                sd[sd == 0] = 1.
                comp = np.eye(len(g))
                if len(idx) > 1:
                    pca = PCA(random_state=rs.randint(2**31 - 1)).fit((Xg - mu) / sd)
                    # keep all the components ; if the subsample is too small to get them all, keep the axes
                    if pca.components_.shape[0] == len(g) and np.all(np.isfinite(pca.components_)):
                        comp = pca.components_
                rotation.append((g, mu, sd, comp))
            tree = DecisionTreeClassifier(criterion="entropy", random_state=rs.randint(2**31 - 1))
            tree.fit(self._rotate(X, rotation), y)
            self.estimators_.append((rotation, tree))
        return self

    def predict_proba(self, X):
        """
        Predict class probabilities for X as the average of the probabilities of the trees.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input samples.

        Returns
        -------
        proba : array of shape (n_samples, n_classes)
            The class probabilities of the input samples, ordered as in classes_.
        """
        check_is_fitted(self, attributes=["estimators_"])
        X = np.asarray(X, dtype="float")
        proba = np.zeros((X.shape[0], len(self.classes_)))
        for rotation, tree in self.estimators_:
            p = tree.predict_proba(self._rotate(X, rotation))
            proba[:, np.searchsorted(self.classes_, tree.classes_)] += p
        return proba / len(self.estimators_)

    def predict(self, X):
        """
        Predict class labels for X.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            The input samples.

        Returns
        -------
        y_pred : ndarray of shape (n_samples,)
            The predicted classes.
        """
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class RaphelClassifier(RotationForestClassifier):
    """Raphel's classifier.

    This model is based on the information theoretic method of Raphel et al. (2015), that is, a Rotation Forest (the
     best of the evaluated classifiers, before AdaBoostM1 and Random Forest, all with J48 trees) trained on entropy
     features of fixed-size fragments of the executable. Fragments are 1024 bytes long and taken from the executable
     excluding its header and trailer. For each fragment, the entropy is computed on 2-byte bytegrams (sliding window)
     and on LRC (Longitudinal Redundancy Check) words of two consecutive bytes. The original approach is multiclass
     (native benign, native malware, packers, encoders).

    Attributes
    ----------
    classes_ : np.array
        The class labels seen during fit.

    estimators_ : list of (rotation, DecisionTreeClassifier)
        The fitted trees with their feature rotations.

    Constants
    ---------
    _feature_names : the features of the selected feature_set among (Table 1 of the reference paper):
        f1  entropy_header_fragment          f9  entropy_lrc_fragment_5
        f2  entropy_trailer_fragment         f10 entropy_lrc_fragment_7
        f3  entropy_fragment_1               f11 min_similarity_distance
        f4  entropy_fragment_3               f12 max_similarity_distance
        f5  entropy_fragment_5               f13 average_similarity_distance
        f6  entropy_fragment_7               f14 min_similarity_distance_lrc
        f7  entropy_lrc_fragment_1           f15 max_similarity_distance_lrc
        f8  entropy_lrc_fragment_3           f16 average_similarity_distance_lrc

    Parameters
    ----------
    feature_set : {"all", "header_trailer", "no_sd", "subset1", "subset2", "subset3"}, default="no_sd"
        The set of features to be used: all 16 features, f1-f2, f1-f10 (no Similarity Distance feature), or the feature
         subsets 1 to 3 of Table 5 of the reference paper.

    n_estimators, group_size, sample_fraction, random_state : see RotationForestClassifier

    Notes
    -----
    The Similarity Distance (SD) features (f11-f16) are computed between the fragments of a file and the fragments of
     the other files *of the same category*, i.e. with knowledge of the label. They cannot be computed for an unlabeled
     sample, which is why the default feature set excludes them.

    References
    ----------
    Jithu Raphel, P. Vinod,
    "Information Theoretic Method for Classification of Packed and Encoded Files",
    8th International Conference on Security of Information and Networks (SIN), 2015.

    Examples
    --------
    >>> from pbox.core.model.algorithm.custom.raphel import RaphelClassifier
    >>> from pbox.helpers import make_test_dataset
    >>> X_train, y_train, X_test, y_test = make_test_dataset(10)
    >>> clf = RaphelClassifier(random_state=42).fit(X_train, y_train)
    >>> clf.score(X_test, y_test)
    0.96
    """
    _parameter_constraints = {
        **RotationForestClassifier._parameter_constraints,
        'feature_set': [StrOptions(set(FEATURE_SETS.keys()))],
    }

    def __init__(self, feature_set="no_sd", n_estimators=10, group_size=3, sample_fraction=.5, random_state=None):
        super().__init__(n_estimators=n_estimators, group_size=group_size, sample_fraction=sample_fraction,
                         random_state=random_state)
        self.feature_set = feature_set
        self._validate_params()
        self._feature_names = [_FEATURES[f] for f in FEATURE_SETS[feature_set]]

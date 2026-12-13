# -*- coding: UTF-8 -*-
import numpy as np
from sklearn.tree import DecisionTreeClassifier as DT


class OneRClassifier(DT):
    """D'hooge's classifier.
    
    This model is based on a decision tree with a maximum depth of 1, as of D'hooge et al. (2023).
    
    Attributes
    ----------
    classes_ : np.array([0, 1])
        0 is not packed, 1 is packed
    
    See the documentation of Scikit-Learn ; API Reference > sklearn.tree > DecisionTreeClassifier
    URL: https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html
    
    Constants
    ---------
    max_depth : 1
    
    Parameters
    ----------
    feature_name : str, default=None
        The name of the feature to be considered. If None, every input feature is considered and the decision stump
         selects the best one (One Rule).
    
    See the documentation of Scikit-Learn ; API Reference > sklearn.neural_network > MLPClassifier
    URL: https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html
    
    References
    ----------
    Laurens D'hooge, Miel Verkerken, Tim Wauters, Filip De Turck, Bruno Volckaert,
    "Castles Built on Sand: Observations from Classifying Academic Cybersecurity Datasets with Minimalist Methods",
    IoTBDS, 2023.
    URL: https://biblio.ugent.be/publication/01GZDZT436A4ZTH93KBT5D7W87
    
    Examples
    --------
    >>> from pbox.core.model.algorithm.custom.oner import OneRClassifier
    >>> from pbox.helpers import make_test_dataset
    >>> X_train, y_train, X_test, y_test = make_test_dataset(1)
    >>> clf = OneRClassifier(random_state=0).fit(X_train, y_train)
    >>> clf.predict(X_test[:5, :])
    array([1, 0, 0, 0, 0])
    >>> clf.score(X_test, y_test)
    0.72
    """
    classes_ = np.array([0, 1])
    
    # NB: the parameters of DecisionTreeClassifier are listed explicitly (except max_depth, fixed to 1), as sklearn
    #      introspects the signature of __init__ (e.g. for cloning the estimator within a grid search)
    def __init__(self, feature_name=None, *, criterion="gini", splitter="best", min_samples_split=2,
                 min_samples_leaf=1, min_weight_fraction_leaf=0., max_features=None, random_state=None,
                 max_leaf_nodes=None, min_impurity_decrease=0., class_weight=None, ccp_alpha=0., monotonic_cst=None):
        super().__init__(max_depth=1, criterion=criterion, splitter=splitter, min_samples_split=min_samples_split,
                         min_samples_leaf=min_samples_leaf, min_weight_fraction_leaf=min_weight_fraction_leaf,
                         max_features=max_features, random_state=random_state, max_leaf_nodes=max_leaf_nodes,
                         min_impurity_decrease=min_impurity_decrease, class_weight=class_weight, ccp_alpha=ccp_alpha,
                         monotonic_cst=monotonic_cst)
        self.feature_name = feature_name
    
    @property
    def _feature_names(self):
        # when no feature name is given, the attribute does not exist so that all the features are kept and the
        #  decision stump selects the best one (One Rule)
        if self.feature_name is None:
            raise AttributeError("_feature_names")
        return [self.feature_name]
    
    def fit(self, X, y):
        return super().fit(X, y)
    fit.__doc__ = DT.fit.__doc__.replace("n_features", "1")
    
    def predict(self, X):
        return super().predict(X).astype(int)
    predict.__doc__ = DT.predict.__doc__.replace("n_classes", "1").replace("n_features", "1")
    
    def predict_proba(self, X):
        return super().predict_proba(X)
    predict_proba.__doc__ = DT.predict_proba.__doc__.replace("n_classes", "2").replace("n_features", "1")


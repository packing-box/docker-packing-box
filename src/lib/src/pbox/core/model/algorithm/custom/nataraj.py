# -*- coding: UTF-8 -*-
import numpy as np
from scipy.special import expit
from sklearn.svm import SVC


class NatarajClassifier(SVC):
    """Nataraj's classifier.
    
    This model is based on the Support Vector Machine (SVM) with a Radial Basis Function (RBF) kernel as of the
     technique of Nataraj et al. (2010).
    
    Attributes
    ----------
    classes_ : np.array([0, 1])
        0 is not packed, 1 is packed
    
    See the documentation of Scikit-Learn ; API Reference > sklearn.svm > SVC
    URL: https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html
    
    Constants
    ---------
    kernel : 'rbf'
    
    _feature_names : [f"histogram_bigram_{i}" for i in range(5000)]
    
    Parameters
    ----------
    See the documentation of Scikit-Learn ; API Reference > sklearn.svm > SVC
    URL: https://scikit-learn.org/stable/modules/generated/sklearn.svm.SVC.html
    
    References
    ----------
    Lakshmanan Nataraj, Grégoire Jacob, B.S. Manjunath,
    "Detecting packed executables based on raw binary data",
    Technical report, 2010.
    URL: https://api.semanticscholar.org/CorpusID:5876296
    
    Examples
    --------
    >>> from pbox.core.model.algorithm.custom.nataraj import NatarajClassifier
    >>> from pbox.helpers import make_test_dataset
    >>> X_train, y_train, X_test, y_test = make_test_dataset(5000)
    >>> clf = NatarajClassifier().fit(X_train, y_train)
    >>> clf.predict(X_test[:5, :])
    array([1, 1, 1, 1, 1])
    >>> clf.score(X_test, y_test)
    0.48
    """
    classes_ = np.array([0, 1])
    _feature_names = [f"histogram_bigram_{i}" for i in range(5000)]
    
    # NB: the parameters of SVC are listed explicitly (except kernel, fixed to RBF as of the study, and probability,
    #      deprecated since sklearn 1.9 ; see predict_proba), as sklearn introspects the signature of __init__ (e.g. for
    #      cloning within a grid search)
    def __init__(self, *, C=1., degree=3, gamma="scale", coef0=0., shrinking=True, tol=.001, cache_size=200,
                 class_weight=None, verbose=False, max_iter=-1, decision_function_shape="ovr", break_ties=False,
                 random_state=None):
        super().__init__(kernel="rbf", C=C, degree=degree, gamma=gamma, coef0=coef0, shrinking=shrinking, tol=tol,
                         cache_size=cache_size, class_weight=class_weight, verbose=verbose, max_iter=max_iter,
                         decision_function_shape=decision_function_shape, break_ties=break_ties,
                         random_state=random_state)
    
    def fit(self, X, y):
        return super().fit(X, y)
    fit.__doc__ = SVC.fit.__doc__.replace("n_features", "5000")
    
    def predict(self, X):
        return super().predict(X).astype(int)
    predict.__doc__ = SVC.predict.__doc__.replace("n_classes", "2").replace("n_features", "5000")
    
    def predict_proba(self, X):
        """ Compute probabilities of possible outcomes for samples in X.
        
        NB: SVC's probability estimates (Platt scaling with an internal cross-validation) are deprecated since sklearn
             1.9 ; probabilities are therefore estimated with a sigmoid of the decision function (0.5 on the
             separating hyperplane), which preserves the ranking of samples (e.g. for ROC curves).
        
        Parameters
        ----------
        X : array-like of shape (n_samples, 5000)
        
        Returns
        -------
        T : ndarray of shape (n_samples, 2)
            Returns the probability of the sample for each class in the model, ordered as in classes_.
        """
        proba = expit(self.decision_function(X))
        return np.vstack((1 - proba, proba)).T


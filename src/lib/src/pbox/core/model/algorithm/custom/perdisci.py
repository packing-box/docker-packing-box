# -*- coding: UTF-8 -*-
import numpy as np
from sklearn.neural_network import MLPClassifier


class PerdisciClassifier(MLPClassifier):
    """Perdisci's classifier.
    
    This model is based on the Multi-layer Perceptron as of the technique of Perdisci et al. (2008).
    
    Attributes
    ----------
    classes_ : np.array([0, 1])
        0 is not packed, 1 is packed
    
    See the documentation of Scikit-Learn ; API Reference > sklearn.neural_network > MLPClassifier
    URL: https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html
    
    Constants
    ---------
    hidden_layer_sizes : (5, )
    
    activation : 'logistic'
    
    _feature_names : [
            "number_standard_sections",
            "number_non_standard_sections",
            "number_x_sections",
            "number_rwx_sections",
            "number_addresses_in_iat",
            "entropy_pe_header",
            "entropy_code_section",
            "entropy_data_sections",
            "entropy",
        ]
    
    Parameters
    ----------
    See the documentation of Scikit-Learn ; API Reference > sklearn.neural_network > MLPClassifier
    URL: https://scikit-learn.org/stable/modules/generated/sklearn.neural_network.MLPClassifier.html
    
    References
    ----------
    Roberto Perdisci, Andrea Lanzi, Wenke Lee,
    "Classification of packed executables for accurate computer virus detection",
    Pattern Recognition Letters, 2008.
    URL: http://www.sciencedirect.com/science/article/pii/S0167865508002110
    
    M. Zubair Shafiq, S. Momina Tabish, Muddassar Farooq,
    "PE-Probe: Leveraging Packer Detection and Structural Information to Detect Malicious Portable Executables",
    Proceedings of the Virus Bulletin Conference (VB), 2009.
    URL: https://www.semanticscholar.org/paper/PE-Probe%3A-Leveraging-Packer-Detection-and-to-Detect-Shafiq-Tabish/9811ec751f2b5bb41ee46c0ee2a3b6eccc39bb9a
    
    Examples
    --------
    >>> from pbox.core.model.algorithm.custom.perdisci import PerdisciClassifier
    >>> from pbox.helpers import make_test_dataset
    >>> X_train, y_train, X_test, y_test = make_test_dataset(9)
    >>> clf = PerdisciClassifier(random_state=0).fit(X_train, y_train)
    >>> clf.predict(X_test[:5, :])
    array([1, 0, 0, 0, 1])
    >>> clf.score(X_test, y_test)
    0.64
    """
    classes_ = np.array([0, 1])
    _feature_names = [
        "number_standard_sections",
        "number_non_standard_sections",
        "number_x_sections",
        "number_rwx_sections",
        "number_addresses_in_iat",
        "entropy_pe_header",
        "entropy_code_section",
        "entropy_data_sections",
        "entropy",
    ]
    
    # NB: the parameters of MLPClassifier are listed explicitly (except hidden_layer_sizes and activation, fixed as of
    #      the study), as sklearn introspects the signature of __init__ (e.g. for cloning within a grid search)
    def __init__(self, *, solver="adam", alpha=.0001, batch_size="auto", learning_rate="constant",
                 learning_rate_init=.001, power_t=.5, max_iter=200, shuffle=True, random_state=None, tol=.0001,
                 verbose=False, warm_start=False, momentum=.9, nesterovs_momentum=True, early_stopping=False,
                 validation_fraction=.1, beta_1=.9, beta_2=.999, epsilon=1e-08, n_iter_no_change=10, max_fun=15000):
        super().__init__(hidden_layer_sizes=(5, ), activation="logistic", solver=solver, alpha=alpha,
                         batch_size=batch_size, learning_rate=learning_rate, learning_rate_init=learning_rate_init,
                         power_t=power_t, max_iter=max_iter, shuffle=shuffle, random_state=random_state, tol=tol,
                         verbose=verbose, warm_start=warm_start, momentum=momentum,
                         nesterovs_momentum=nesterovs_momentum, early_stopping=early_stopping,
                         validation_fraction=validation_fraction, beta_1=beta_1, beta_2=beta_2, epsilon=epsilon,
                         n_iter_no_change=n_iter_no_change, max_fun=max_fun)
    
    def fit(self, X, y):
        return super().fit(X, y)
    fit.__doc__ = MLPClassifier.fit.__doc__.replace("n_features", "9")
    
    def predict(self, X):
        return super().predict(X).astype(int)
    predict.__doc__ = MLPClassifier.predict.__doc__.replace("n_classes", "2").replace("n_features", "9")
    
    def predict_proba(self, X):
        return super().predict_proba(X)
    predict_proba.__doc__ = MLPClassifier.predict_proba.__doc__.replace("n_classes", "2").replace("n_features", "9")


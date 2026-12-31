# -*- coding: UTF-8 -*-
from tinyscript import json, itertools
from tinyscript.helpers import human_readable_size, is_generator, Path, TempPath
from tinyscript.report import *

from .algorithm import *
from .algorithm import __all__ as _algo
from .explain import *
from .explain import __all__ as _explain
from .fuzz import *
from .fuzz import __all__ as _fuzz
from .metrics import *
from .metrics import __all__ as _metrics
from ..dataset import *
from ..executable import *
from ..pipeline import *
from ...helpers import *
from ..items.detector import Detector
from collections import defaultdict

lazy_load_module("joblib")


__all__ = ["DumpedModel", "Model"] + _algo + _explain + _fuzz + _metrics


FLOAT_FORMAT = "%.6f"


class BaseModel(Entity):
    """ Base class for a model. """
    DEFAULTS = {
        '_features': {},
        '_metadata': {},
        '_performance': lazy_object(lambda: pd.DataFrame()),
        'pipeline': lazy_object(lambda: DebugPipeline()),
    }
    
    def __len__(self):
        """ Get the length of model's pipeline. """
        return len(self.pipeline.steps)
    
    def _metrics(self, data, prediction, target=None, proba=None, metrics="classification", proctime=None,
                 ignore_labels=False):
        """ Metrics computation method. """
        l, mfunc = self.logger, f"{metrics}_metrics"
        if mfunc not in globals():
            l.error(f"Bad metrics type '{metrics}'")
            return
        m = globals()[mfunc]
        l.debug(f"Computing {metrics} metrics...")
        df2np = lambda df: df.to_numpy() if isinstance(df, pd.DataFrame) else df
        fix = lambda v: df2np(v) if getattr(df2np(v), "ndim", 1) == 1 else df2np(v).transpose()[0]
        values, headers = m(data, fix(prediction), y_true=fix(target), y_proba=fix(proba), proctime=proctime,
                            ignore_labels=ignore_labels, logger=self.logger)
        return [f(v) for v, f in zip(values, headers.values())], list(headers.keys())
    
    def _prepare(self, dataset=None, preprocessor=None, multiclass=False, labels=None, data_only=False,
             unlabelled=False, mi_select=False, mi_kbest=None, true_class=None, surrogate=None, param=None, grid=None,
             **kw):
        """ Prepare the Model instance based on the given Dataset/FilelessDataset/CSV/other instance.
        NB: after preparation,
             (1) input data is prepared (NOT preprocessed yet as this is part of the pipeline), according to 4 use cases
                  - FilelessDataset (features already computed)
                  - Dataset (features to be computed yet)
                  - CSV file (assumes features from this model are present)
                  - Others (single executable or folder)
             (2) if training, the learning pipeline is created (with preprocessing steps only),
                 otherwise it will be loaded via self._load() from the model (including the selected model)
             (3) if training, model's metadata is populated AND training/test subsets are established
        IMPORTANT: data_only is necessary as self._load() occurs AFTER self._prepare(...) ; this is due to the fact that
                    self.name includes the number of features, which requires data preparation """
        from ast import literal_eval
        ds, l, labels = dataset, self.logger, labels or {}
        # if not only the data shall be prepared, then the only supported input format is a valid dataset ;
        #  i.e. when preparing data for the train() method
        if not data_only:
            if not getattr(ds, "is_valid", lambda: False)():
                l.error(f"{dataset} is not a valid input dataset")
                return False
            # copy relevant information from the input dataset (which is the reference one for the trained model)
            l.debug("Preparing dataset...")
            self._metadata['dataset'] = {'name': ds.path.stem, 'path': str(ds.path)}
            self._metadata['dataset'].update({k: v for k, v in ds._metadata.items()})
        # if using data only (thus not training), this could be for preprocessing and visualizing features ; then the
        #  model's reference dataset is to be used
        elif ds is None:
            ds = self._metadata['dataset']['name']
        # at this point, we may either have a valid dataset or another source format ; if string, this shall be a path
        if isinstance(ds, str):
            ds = Path(ds)
            if not ds.is_absolute():
                try:
                    ds = Dataset.load(ds)
                except ValueError:
                    pass
            if not ds.exists():
                l.error(f"Bad input dataset ({ds})")
                return False
        self._dataset = ds
        l.info(f"{kw.get('ds_type', ['Reference','Test'][data_only])} dataset:  {ds}")
        self._data, self._target = pd.DataFrame(), pd.DataFrame(columns=["label"])
        Features.boolean_only = self.algorithm.boolean
        # start input dataset parsing
        def __parse(exes, label=True):
            l.info("Computing features...")
            if not isinstance(exes, list) and not is_generator(exes):
                exes = [exes]
            exes, cnt = itertools.tee(exes)
            n = sum(1 for _ in cnt)
            with progress_bar(silent=n <= 1) as p:
                task = p.add_task("", total=n)
                for exe in exes:
                    if not isinstance(exe, Executable):
                        exe = Executable(str(exe))
                    if not data_only:
                        self._features.update(exe.features)
                    self._data = pd.concat([self._data, pd.DataFrame.from_records([exe.data])], ignore_index=True)
                    if label:
                        d = {'label': labels.get(exe.hash)}
                        self._target = pd.concat([self._target, pd.DataFrame.from_records([d])], ignore_index=True)
                    p.update(task, advance=1.)
        # case 1: fileless dataset (where features are already computed)
        if isinstance(ds, FilelessDataset):
            l.info("Loading features...")
            # NB: features.json may not match the data, e.g. if the dataset was converted by a former version of pbox
            if ds._match_features():
                l.warning("features.json does not match data.csv ; using the feature columns of data.csv instead")
            if not data_only:
                self._features.update(ds._features)
            self._data = ds._data[list(ds._features.keys())]
            self._target = ds._data.loc[:, ds._data.columns == "label"]
        # case 2: normal dataset (features shall still be computed)
        elif isinstance(ds, Dataset):
            __parse(ds.files.listdir(is_exe), False)
            self._target = ds._data.loc[:, ds._data.columns == "label"]
        # case 3: CSV file (assumed to contain the computed features)
        elif ds.extension == ".csv":
            l.info("Loading features...")
            try:
                d, n = pd.read_csv(str(ds), sep=kw.pop('sep', ",")), Path(ds).filename
                self._data, self._target = d.loc[:, d.columns != "label"], d.loc[:, d.columns == "label"]
                if not data_only:
                    self._features = {k: "" for k in self._data.columns}
            except AttributeError:  # 'DataFrame' object has no attribute 'label'
                l.error(d.columns)
                l.warning("This error may be caused by a bad CSV separator ; you can set it with --sep")
                raise
        # case 4: other data, either single executable or folder (only valid when not training)
        elif data_only and (is_exe(ds) or ds.is_dir()):
            self._data, self._target = pd.DataFrame(), pd.DataFrame()
            __parse([ds] if is_exe(ds) else ds.listdir(is_exe))
        # this shall not occur
        else:
            raise ValueError("Unsupported input format")
        # if training a surrogate, replace ground truth labels with detector predictions or provided labels
        if surrogate and not data_only:
            if isinstance(surrogate, (str, Path)) and (p := Path(surrogate)).is_file():
                l.info(f"Loading surrogate labels from '{surrogate}'...")
                label_df = pd.read_csv(str(p))
                self._target = label_df[['label']].astype('int')
                if len(self._target) != len(self._data):
                    l.error(f"Label count ({len(self._target)}) != sample count ({len(self._data)})")
                    return False
                packed, npacked = (self._target['label'] == 1).sum(), (self._target['label'] == 0).sum()
                l.info(f"Loaded labels: {packed} packed, {npacked} not-packed")
                self._metadata['surrogate'] = p.stem
            else:
                l.info(f"Labelling with detector '{surrogate}' for surrogate training...")
                det = None
                for detector in Detector.registry:
                    if detector.__class__.__name__.lower() == surrogate.lower():
                        det = detector
                        break
                if det is None:
                    l.error(f"Detector '{surrogate}' not found in registry")
                    return False
                surrogate_labels, skipped, exe_list = [], 0, list(ds.files.listdir(is_exe))
                with progress_bar(silent=len(exe_list) <= 1) as p:
                    task = p.add_task("", total=len(exe_list))
                    for exe_path in exe_list:
                        try:
                            result = list(det.detect(Executable(str(exe_path)), multiclass=False))
                            if result and result[0] is not None:
                                _, label, _ = result[0]
                                if label in [NOT_LABELLED, '?']:
                                    surrogate_labels.append(np.nan)
                                    skipped += 1
                                elif label in [NOT_PACKED, False]:
                                    surrogate_labels.append(0)
                                else:
                                    surrogate_labels.append(1)
                            else:
                                surrogate_labels.append(np.nan)
                                skipped += 1
                        except Exception as e:
                            l.warning(f"Detector failed on {exe_path}: {e}")
                            surrogate_labels.append(np.nan)
                            skipped += 1
                        p.update(task, advance=1.)
                self._target = pd.DataFrame({'label': surrogate_labels})
                valid_mask = self._target['label'].notna()
                self._data = self._data[valid_mask].reset_index(drop=True)
                self._target = self._target[valid_mask].reset_index(drop=True)
                self._target = self._target.astype('int')
                valid = [x for x in surrogate_labels if x == x]
                packed, npacked = sum(1 for x in valid if x == 1), sum(1 for x in valid if x == 0)
                l.info(f"Detector labels: {packed} packed, {npacked} not-packed, {skipped} skipped" if skipped else "")
                self._metadata['surrogate'] = surrogate
        if len(self._data) == 0:
            l.warning("No data")
            return False
        if len(self._features) == 0:
            l.warning("No selectable feature ; this may be due to the input model relying on no feature from the "
                      "current registry")
            return False
        # ensure features are sorted and data has its columns sorted too
        self._features = {k: v for k, v in sorted(self._features.items()) if v != ""}
        try:
            self._data = self._data[sorted(self._features.keys())]
        except KeyError as e:
            missing_cols = literal_eval(e.args[0].replace("not in index", ""))
            for col in missing_cols:
                self._features[col] = np.nan
            self._data = self._data.reindex(columns=sorted(self._features.keys()))
        cls = self.algorithm
        params = cls.parameters.get('static', cls.parameters if cls.labelling == "none" else {})
        # need to initiate the classifier at this point, just before checking for the '_feature_names' attribute, as
        #  some classifiers have dynamic feature names (e.g. BintropyClassifier) ; user-defined parameters shall then be
        #  applied too (e.g. blocksize for BintropyClassifier), as they may change the feature names
        # when using a trained model, its own classifier holds the parameters it was trained with (e.g. the blocksize
        #  selected by the grid search), hence the features it requires
        trained = data_only and len(getattr(self.pipeline, "steps", None) or []) > 0
        classifier = self.classifier if trained else cls.base(**{**params, **(param or {})})
        # if the associated algorithm imposes feature names, filter out unneeded features
        if has_fnames := hasattr(classifier, "_feature_names"):
            fnames = list(classifier._feature_names)
            # when the grid search covers parameters that define the features (e.g. blocksize), keep the features of
            #  all the candidates ; the selected classifier is then restricted to its own features in train()
            if not trained:
                fnames += [f for f in self._candidate_features(cls, {**params, **(param or {})}, grid or {})
                           if f not in fnames]
            if len(missing := [f for f in fnames if f not in self._data.columns]) > 0:
                l.error(f"Missing features in the input dataset:\n- {'\n- '.join(missing)}")
                return False
            self._data = self._data[fnames]
            self._features = {k: v for k, v in self._features.items() if k in fnames}
        # if data has to be unlabelled, force values for column 'label'
        if unlabelled:
            self._target['label'] = NOT_LABELLED
        # fill missing values
        self._data, self._target = self._data.fillna(-1), self._target.fillna(NOT_LABELLED)
        # convert to binary class
        if not multiclass and not surrogate:
            self._target = (self._target['label'] == true_class).astype('int') if true_class is not None else \
                           self._target.map(lambda x: LABELS_BACK_CONV.get(x, 1)).astype('int')
        # create the pipeline if it does not exist (i.e. while training)
        if not data_only:
            l.info("Making pipeline...")
            make_pipeline(self.pipeline, preprocessor, self.logger)
        # if only data is to be processed (i.e. while testing), stop here, the rest is for training the model
        else:
            return True
        # split the samples into train and test subsets BEFORE any feature selection, so that the selections below (and
        #  the cross-validation in train()) only see the training samples ; the test subset is held out for evaluation
        # if unsupervised learning, the split is not applicable and the test subset can be empty ; except for an LLM
        #  that sees labels (few-shot examples or calibration), as its evaluation then requires samples it did not see
        p = {**params, **(param or {})}
        sees_labels = cls.category == "llm" and (p.get('few_shots', 0) > 0 or p.get('calibration') is not None)
        if (no_split := self.algorithm.labelling == "none" and not sees_labels):
            train_idx = list(range(len(self._data)))
        # when supervised or semi-supervised, use a default split of 80% training and 20% testing
        else:
            from sklearn.model_selection import train_test_split
            # NB: the split only depends on the number of samples and on the target, hence splitting row positions
            #      gives the same subsets as splitting the data itself ; positions are given as a list, as an array
            #      made with pbox's lazy 'np' alias would make sklearn use this alias as its array namespace
            train_idx, test_idx = train_test_split(list(range(len(self._data))), test_size=kw.get('split_size', .2),
                                                   random_state=42, stratify=self._target)
        # feature selection (1) based on variance ; apply variance threshold of 0.0 to remove useless features
        from sklearn.feature_selection import VarianceThreshold
        l.debug("> feature selection: remove 0-variance features")
        selector = VarianceThreshold()
        selector.fit(self._data.iloc[train_idx])
        kept_features = self._data.columns[selector.get_support(indices=True)]
        no_variance = sorted([f for f in self._features.keys() if f not in kept_features])
        if len(no_variance) > 0:
            if has_fnames:
                self.logger.warning("> features with no variance:\n- %s" % "\n- ".join(no_variance))
            else:
                self.logger.debug("> features removed (zero-variance):\n- %s" % "\n- ".join(no_variance))
                self._data = self._data[kept_features]
                self._features = {k: v for k, v in self._features.items() if k in self._data.columns}
                self._metadata['dataset'].setdefault('dropped-features', {})
                self._metadata['dataset']['dropped-features']['zero-variance'] = no_variance
        # feature selection (2) based on mutual information ; keep only the k best features
        if mi_select:
            from sklearn.feature_selection import SelectKBest, mutual_info_classif
            l.debug("> feature selection: keep k best features using mutual information")
            if mi_kbest >= 1:
                k = int(mi_kbest)
            elif mi_kbest > 0. and mi_kbest < 1.:
                k = int(len(self._data.columns) * mi_kbest + .5)
            else:
                raise ValueError("mi_kbest shall either be a float in ]0.,1.[ or an integer greater or equal to 1")
            selector = SelectKBest(score_func=mutual_info_classif, k=k)
            selector.fit(self._data.iloc[train_idx], self._target.iloc[train_idx])
            kept_features = self._data.columns[selector.get_support(indices=True)]
            if len(removed := sorted([f for f in self._features.keys() if f not in kept_features])) > 0:
                if has_fnames:
                    self.logger.warning("> redundant features:\n- %s" % "\n- ".join(removed))
                else:
                    self.logger.debug("> features removed (mutual-information):\n- %s" % "\n- ".join(removed))
                    self._data = self._data[kept_features]
                    self._features = {k: v for k, v in self._features.items() if k in self._data.columns}
                    self._metadata['dataset'].setdefault('dropped-features', {})
                    self._metadata['dataset']['dropped-features']['mutual-information'] = removed
        if len(self._features) == 0:
            l.warning("No feature left after selection")
            return False
        # finally set the train and test subsets (with the features kept after selection)
        class Dummy: pass
        self._train, self._test = Dummy(), Dummy()
        ds.logger.debug("> split data and target vectors to train and test subsets")
        if no_split:
            self._train.data, self._train.target = self._data, self._target
            self._test.data, self._test.target = pd.DataFrame(), pd.DataFrame()
        else:
            self._train.data, self._train.target = self._data.iloc[train_idx], self._target.iloc[train_idx]
            self._test.data, self._test.target = self._data.iloc[test_idx], self._target.iloc[test_idx]
        #FIXME: from there, self._train.data has columns of types float64 and bool ;
        #        for MBKMeans, it gives "TypeError: No matching signature found"
        #pd.to_numeric(s)
        return True
    
    def test(self, executable, ignore_labels=False, **kw):
        """ Test a single executable or a set of executables and evaluate metrics. """
        l, ds = self.logger, executable
        if len(self.pipeline.steps) == 0:
            l.warning("Model shall be trained before testing")
            return
        kw['data_only'], kw['dataset'] = True, ds
        cls = self._algorithm = Algorithm.get(self._metadata['algorithm']['name'])
        if not self._prepare(**kw):
            return
        l.debug(f"Testing {self.name} on {ds}...")
        prediction, dt = benchmark(self.pipeline.predict)(self._data)
        try:
            proba, dt2 = benchmark(self.pipeline.predict_proba)(self._data)
            dt += dt2
            proba = proba[:, 1]
        except AttributeError:
            proba = None
        metrics = cls.metrics if isinstance(cls.metrics, (list, tuple)) else [cls.metrics]
        render(Section("Test results for: " + ds))
        for metric in metrics:
            try:
                m, h = self._metrics(self._data, prediction, self._target, proba, metric, dt, ignore_labels)
            except TypeError as e:
                # when None is returned because of a bad metrics category OR ignore_labels is True and labels were
                #  required for the metrics category
                l.debug(e)
                continue
            for header in [[], ["Model"]][self.__class__ is DumpedModel] + ["Dataset"] + h:
                if header not in self._performance.columns:
                    self._performance[header] = np.nan
            render(Table([m], column_headers=h, title=f"{metric.capitalize()} metrics" if len(metrics) > 0 else None))
            if len(self._data) > 0:
                row = {'Model': self.name} if self.__class__ is DumpedModel else {}
                row['Dataset'] = str(ds) + ["", "(unlabelled)"][ignore_labels]
                for k, v in zip(h, m):
                    row[k] = v
                self._performance = pd.concat([self._performance, pd.DataFrame.from_records([row])], ignore_index=True)
        if len(self._data) > 0:
            self._save()
    
    @staticmethod
    def _accepts_feature_names(cls):
        """ Check if the algorithm's classifier selects its own input columns based on a 'feature_names' parameter. """
        from .algorithm.custom import SelfSelectingFeaturesMixin
        return isinstance(cls.base, type) and issubclass(cls.base, SelfSelectingFeaturesMixin)
    
    @staticmethod
    def _candidate_features(cls, params, grid):
        """ Get the features required by all the candidate classifiers of a grid search, for an algorithm whose
             features depend on its parameters (e.g. blocksize for BintropyClassifier). """
        from sklearn.model_selection import ParameterGrid
        ref = list(cls.base(**params)._feature_names)
        # only combine the values of the parameters that change the feature names (e.g. not 'confidence')
        keys = [k for k, values in grid.items() if any(list(cls.base(**{**params, k: v})._feature_names) != ref \
                                                       for v in values)]
        features = []
        for combination in (ParameterGrid({k: grid[k] for k in keys}) if len(keys) > 0 else []):
            features += [f for f in cls.base(**{**params, **combination})._feature_names if f not in features]
        return features
    
    @property
    def classifier(self):
        if self.pipeline is not None:
            return self.pipeline.steps[-1][1]
    
    @property
    def name(self):
        if not hasattr(self, "_name"):
            self._name = None
        return self._name
    
    @name.setter
    def name(self, value):
        self._name = config.check(value)
        self.path = Path(config['models'].joinpath(self._name)).absolute()
        self._load()


class Model(BaseModel):
    """ Folder structure:
    
    [name]
      +-- dump.joblib                           # dump of the model in joblib format
      +-- features.json                         # dictionary of feature name/description pairs
      +-- metadata.json                         # useful information about the model
      +-- performance.csv                       # performance testing data
    """
    STRUCTURE = ["dump.joblib", "features.json", "metadata.json", "performance.csv"]
    
    def _load(self):
        """ Load model's associated files if relevant or create instance's attributes. """
        self.__read_only = False
        if not Model.check(self.path):  # NB: self.path is a property computed based on self.name
            return
        self.logger.debug(f"loading model {self.path}...")
        for n in ["dump", "features", "metadata", "performance"]:
            p = self.path.joinpath(n + (".joblib" if n == "dump" else ".csv" if n == "performance" else ".json"))
            self.logger.debug(f"> loading {p.basename}...")
            if n == "dump":
                self.pipeline.pipeline = joblib.load(str(p))
                self.__read_only = True
            elif n == "performance":
                try:
                    self._performance = pd.read_csv(str(p), sep=";")
                except pd.errors.EmptyDataError:
                    pass  # self._performance was already created in __init__
            else:
                with p.open() as f:
                    setattr(self, "_" + n, json.load(f))
    
    def _save(self):
        """ Save model's state to the related files. """
        l = self.logger
        if not self.__read_only and self.path.exists():
            l.warning("This model already exists !")
            return
        self.path.mkdir(exist_ok=True)
        l.debug(f"{['Saving','Updating'][self.__read_only]} model {self.path}...")
        if not self.__read_only:
            for n in ["dump", "features", "metadata"]:
                p = self.path.joinpath(n + (".joblib" if n == "dump" else ".json"))
                l.debug(f"> saving {p}...")
                if n == "dump":
                    joblib.dump(self.pipeline.pipeline, str(p))
                else:
                    with p.open('w+') as f:
                        json.dump(getattr(self, "_" + n), f, indent=2)
                p.chmod(0o444)
            self.__read_only = True
        p = self.path.joinpath("performance.csv")
        l.debug(f"> saving {p}...")
        self._performance.to_csv(str(p), sep=";", index=False, header=True, float_format=FLOAT_FORMAT)
    
    def browse(self, executable=None, query=None, **kw):
        """ Browse the data from a dataset, including its predictions. """
        l, ds = self.logger, executable or self._metadata['dataset']['name']
        if len(self.pipeline.steps) == 0:
            l.warning("Model shall be trained before browsing a dataset")
            return
        kw['data_only'], kw['dataset'] = True, ds
        if not self._prepare(ds_type="Target", **kw):
            return
        l.debug(f"Applying predictions with {self.name} on {ds}...")
        pred = self.pipeline.predict(self._data)
        try:
            data = Dataset.load(ds)._data
        except ValueError:
            data = self._data
        for f in self._metadata['dataset']['dropped-features']:
            try:
                del data[f]
            except KeyError:
                continue
            l.debug(f"> dropped feature: {f}")
        # if the prediction relates to a cluster, name it accordingly
        k = 'cluster' if 'n_clusters' in self.algorithm.parameters or \
                      any('n_clusters' in d for d in self.algorithm.parameters.values()) else 'prediction'
        data[k] = pred
        with data_to_temp_file(filter_data(data, query, logger=self.logger), prefix="model-data-") as tmp:
            edit_file(tmp, logger=self.logger)
    
    def compare(self, dataset=None, model=None, include=False, **kw):
        """ Compare the last performance of this model on the given dataset with other ones. """
        l, data, models = self.logger, [], [self]
        l.debug("Comparing models...")
        if isinstance(dataset, list):
            dataset = [d.path.stem for d in dataset if not isinstance(d, str)]
        if isinstance(model, (list, tuple)):
            models.extend(model)
        elif model is not None:
            models.append(model)
        if include:
            class Dummy:
                def __str__(self): return ""
            m = Dummy()
            m.name, csv = "", config['models'].joinpath(".performances.csv")
            m._performance = pd.read_csv(csv, sep=";")
            models.append(m)
        # compute performance data
        perf = pd.DataFrame()
        for m in models:
            data = []
            for h in m._performance.columns:
                if h not in perf.columns:
                    perf.columns[h] = np.nan
            for _, row in m._performance.iterrows():
                row = row.to_dict()
                d = row['Dataset']
                if "Model" not in row:
                    tmp, row = row, {'Model': m.name}
                    row.update(tmp)
                if dataset is None or d == dataset or isinstance(dataset, (list, tuple)) and d in dataset:
                    data.append(row)
            perf = pd.concat([perf, pd.DataFrame.from_records(data)])
        if len(perf) == 0:
            l.warning("No model selected" if dataset is None else \
                      f"{[dataset[0],'Datasets'][len(dataset) > 1]} not found for the given model")
            return
        # display performance data
        render(Table(highlight_best(sorted(perf.values.tolist()), h := list(perf.columns), [0, 1, -1]),
                     column_headers=h))
    
    def edit(self, **kw):
        """ Edit the performance log file. """
        self.logger.debug("editing %sperformances.csv..." % ["model's ", "workspace's ."][self.path is None])
        edit_file(self.path or config['models'].joinpath(".performances.csv"), logger=self.logger)
    
    def explain(self, executable=None, plots=None, sample_idx=0, max_display=10, export=True, max_samples=None, **kw):
        """ Explain the model and its features via SHAP values. """
        l, ds = self.logger, executable or self._metadata['dataset']['name']
        if len(self.pipeline.steps) == 0:
            l.warning("Model must be trained before explaining")
            return
        # prepare data for explanation without training the model
        kw['data_only'], kw['dataset'] = True, ds
        if not self._prepare(ds_type="Explanation", **kw):
            return
        l.debug(f"Target distribution: {self._target.value_counts().to_dict()}")
        l.info(f"Computing SHAP explanations for {self.name}...")
        self._explanation = explain_model(
            self,
            self._data,
            feature_names=sorted(self._features.keys()),
            max_samples=max_samples,
            logger=l
        )
        self._explanation['y_test'] = self._target.values
        importance = np.abs(self._explanation['shap_values']).mean(axis=0)
        if importance.ndim > 1:
            importance = importance.mean(axis=1)
        ranked = sorted(zip(sorted(self._features.keys()), importance), key=lambda x: -x[1])
        importances = np.array([imp for _, imp in ranked])
        threshold = importances.mean() + importances.std()
        significant = [(name, imp) for name, imp in ranked if imp >= threshold]
        n_significant = len(significant)
        l.info(f"Feature importance (SHAP) [threshold={threshold:.4f}, "
               f"{len(significant)}/{len(ranked)} features above]:")
        for name, imp in significant:
            l.info(f"  {name}: {imp:.4f}")
        Features._load()
        registry = Features.registry.get('PE32', Features.registry.get('PE', {}))
        category_map = {}
        for feature_name, feature in registry.items():
            category_map[feature_name] = feature.get('category', 'unknown')
        category_shap = defaultdict(float)
        for name, imp in significant:
            category_shap[category_map.get(name, 'unknown')] += imp
        total = sum(category_shap.values()) or 1.0
        category_profile = {category: value / total for category, value in sorted(category_shap.items(), key=lambda x: -x[1])}
        l.info(f"Category profile (normalized):")
        for category, percentage in category_profile.items():
            l.info(f"  {category}: {percentage:.1%}")
        self._explanation['category_profile'] = category_profile
        if not export and plots is None:
            return self._explanation
        from .explain import _EXPLANATIONS
        display = max_display if max_display != 10 else n_significant
        for p in (["summary", "taxonomy"] if plots is None else list(_EXPLANATIONS.keys()) if "all" in plots else plots):
            # when a sample index is provided, generate a single plot instead of the packed/not-packed pair
            if sample_idx is not None and p in ("force", "waterfall"):
                plot_func = _EXPLANATIONS.get(f"{p}_packed") 
                if plot_func is None:
                    self.logger.warning(f"Unknown model explanation plot type: {p}")
                    continue
                plot_func(self, sample_idx=sample_idx, max_display=display)
                continue      
            for plot_type in (["force_packed", "force_not_packed"] if p == "force" else \
                              ["waterfall_packed", "waterfall_not_packed"] if p == "waterfall" else [p]):
                if (plot_func := _EXPLANATIONS.get(plot_type)) is None:
                    self.logger.warning(f"Unknown model explanation plot type: {plot_type}")
                    continue
                if plot_type == "dependence":
                    top_feature = ranked[0][0]
                    feature_idx = sorted(self._features.keys()).index(top_feature)
                    plot_func(self, feature_idx=feature_idx)
                else:
                    plot_func(self, max_display=display)
        if self._explanation.get('category_profile'):
            try:
                profile_path = config['experiment'].joinpath("taxonomy", f"{self.name}_taxonomy-profile.json")
                profile_path.dirname.mkdir(exist_ok=True, parents=True)
            except KeyError:
                profile_path = Path(f"{self.name}_taxonomy-profile.json")
            with open(str(profile_path), 'w') as f:
                json.dump({
                    'model': self.name,
                    'surrogate': self._metadata.get('surrogate'),
                    'profile': self._explanation['category_profile']
                }, f, indent=2)
            l.info(f"Saved taxonomy profile to {profile_path}")
        return self._explanation
    
    RESET  = "\033[0m"
    GREY   = "\033[90m"
    ORANGE = "\033[38;5;208m"
    RED    = "\033[91m"

    @staticmethod
    def _colorize_impact(value_str, abs_val):
        if abs_val == 0:
            return f"{Model.GREY}{value_str}{Model.RESET}"
        elif abs_val >= 0.1:
            return f"{Model.RED}{value_str}{Model.RESET}"
        elif abs_val >= 0.05:
            return f"{Model.ORANGE}{value_str}{Model.RESET}"
        return value_str

    @staticmethod
    def _print_fuzz_table(details, top_n, title=None):
        def fmt(val):
            plain = f"{val:+.4f}"
            return plain, Model._colorize_impact(plain, abs(val))

        headers = ["Feature", "Packed +δ", "Packed -δ", "Not-packed +δ", "Not-packed -δ"]
        rows_plain, rows_colored = [], []
        for e in details[:top_n]:
            p, np = e['packed'], e['not_packed']
            cells = [fmt(p['mean_up']), fmt(p['mean_down']), fmt(np['mean_up']), fmt(np['mean_down'])]
            rows_plain.append([e['name']] + [c[0] for c in cells])
            rows_colored.append([e['name']] + [c[1] for c in cells])

        n_cols = len(headers)
        col_widths = [max(len(h), *(len(r[i]) for r in rows_plain)) + 2 for i, h in enumerate(headers)]

        if title: print(f"\n  {title}")
        print("".join(f"  {h:<{col_widths[0]}}" if i == 0 else f"{h:>{col_widths[i]}}" for i, h in enumerate(headers)))
        print(f" {'─' * (sum(col_widths) + 2)}")
        for rp, rc in zip(rows_plain, rows_colored):
            print("".join(
                f"  {rp[i]:<{col_widths[i]}}" if i == 0 else " " * (col_widths[i] - len(rp[i])) + rc[i]
                for i in range(n_cols)
            ))
        print()

    @staticmethod
    def _print_stability_table(stability_result, top_n):
        stability = stability_result['stability'].head(top_n)
        headers = ["Feature", "Mean Rank", "Rank Std", "Range"]
        rows = []
        for feat, row in stability.iterrows():
            range_str = f"{int(row['min_rank'])}-{int(row['max_rank'])}"
            rows.append([feat, f"{row['mean_rank']:.1f}", f"{row['rank_std']:.1f}", range_str])

        n_cols = len(headers)
        col_widths = [max(len(h), *(len(r[i]) for r in rows)) + 2 for i, h in enumerate(headers)]

        print(f"\n  Rank Stability Across Delta Values")
        print("".join(f"  {h:<{col_widths[0]}}" if i == 0 else f"{h:>{col_widths[i]}}" for i, h in enumerate(headers)))
        print(f" {'─' * (sum(col_widths) + 2)}")
        for r in rows:
            print("".join(f"  {r[i]:<{col_widths[i]}}" if i == 0 else f"{r[i]:>{col_widths[i]}}" for i in range(n_cols)))
        print()

    @staticmethod
    def _print_bootstrap_table(ci_result, top_n):
        df = ci_result['ci_df'].head(top_n)
        headers = ["Feature", "Mean Impact", "95% CI"]
        rows = []
        for _, row in df.iterrows():
            ci = f"[{row['ci_lower']:.4f}, {row['ci_upper']:.4f}]"
            rows.append([row['feature'], f"{row['mean_impact']:.4f}", ci])

        n_cols = len(headers)
        col_widths = [max(len(h), *(len(r[i]) for r in rows)) + 2 for i, h in enumerate(headers)]

        print(f"\n  Bootstrap Confidence Intervals")
        print("".join(f"  {h:<{col_widths[0]}}" if i == 0 else f"{h:>{col_widths[i]}}" for i, h in enumerate(headers)))
        print(f" {'─' * (sum(col_widths) + 2)}")
        for r in rows:
            print("".join(f"  {r[i]:<{col_widths[i]}}" if i == 0 else f"{r[i]:>{col_widths[i]}}" for i in range(n_cols)))
        print()

    def export(self, output=None, tool_name=None, samples=None, max_samples=30, force=False, **kw):
        """ Export the model as a standalone tool: a repository with the strictly necessary code for computing the
             features the model uses and for running the model, in pure Python (see pbox.core.model.export). """
        from .export import export_tool, UnsupportedModelError
        l = self.logger
        if len(self.pipeline.steps) == 0:
            l.warning("Model shall be trained before exporting")
            return
        try:
            out, report = export_tool(self.path, output, tool_name, samples, max_samples, force=force, logger=l)
        except (UnsupportedModelError, FileExistsError) as e:
            l.error(str(e))
            return
        m, f = report['model'], report['files']
        l.info(f"Model checked on {m['rows']} rows of the dataset ({m['mismatches']} mismatch) ; feature extraction "
               f"checked on {f['checked']} executables ({f['mismatches']} mismatch)")
        for p in report['problems']:
            l.warning(p)
        l.info(f"Tool exported to {out}")
        return out

    def fuzz(self, executable=None, delta=0.1, export=True, output_dir=None, stddev=False, n_sigma=1.0,
             multi_delta=False, bootstrap=False, interactions=False, **kw):
        """ Fuzz the features of the model and analyze their impact on predictions. """
        top_n, deltas = config['fuzz-top-n'], config['fuzz-deltas']
        n_bootstrap, top_k_interactions = config['fuzz-n-bootstrap'], config['fuzz-top-k-interactions']
        if self.name is None and self.path is not None:
            self._name = self.path.stem
        l, ds = self.logger, executable or self._metadata['dataset']['name']
        if len(self.pipeline.steps) == 0:
            l.warning("Model must be trained before fuzzing")
            return
        if not hasattr(self.pipeline, "predict_proba"):
            l.error("Fuzzing requires predict_proba function. This model does not provide probability outputs.")
            return
        kw['data_only'], kw['dataset'] = True, ds
        if not self._prepare(ds_type="Fuzzing", **kw):
            return
        l.info(f"Starting fuzzing on {self.name}...")
        data = self._data
        output_dir = Path("fuzz_plots") / self.name if output_dir is None else Path(output_dir)
        feature_names = sorted(self._features.keys())
        data = data[feature_names]
        self._fuzz_results = fuzz_features(
            model=self, data=data, feature_names=feature_names,
            delta_pct=delta, top_n=top_n, export=export,
            output_dir=str(output_dir),
            use_stddev=stddev, n_sigma=n_sigma, logger=l,
        )
        if export:
            plot_fuzz_summary(self, self._fuzz_results)
            l.info(f"Fuzzing plots saved to: {output_dir}")
        details = self._fuzz_results['details']
        no_impact = sum(1 for e in details if _max_abs_impact(e) < 0.01)
        l.info(f"{no_impact} features ({no_impact/len(details):.1%}) had <1% impact on predictions.")
        self._print_fuzz_table(details, top_n, title=f"Fuzzing Analysis: {self.name}")
        enhanced_dir = output_dir / "enhanced"
        if multi_delta or bootstrap or interactions:
            enhanced_dir.mkdir(parents=True, exist_ok=True)
        if multi_delta:
            l.info("Running multi-delta analysis...")
            stability = multi_delta_stability(
                model=self, data=data, feature_names=feature_names,
                deltas=tuple(deltas), logger=l,
            )
            self._fuzz_results['stability'] = stability
            if export:
                plot_bump_chart(self, stability)
            self._print_stability_table(stability, top_n=top_n)
        if bootstrap:
            l.info(f"Running bootstrap CI analysis ({n_bootstrap} iterations)...")
            ci = bootstrap_fuzz_ci(
                model=self, data=data, feature_names=feature_names,
                n_bootstrap=n_bootstrap, delta_pct=delta, logger=l,
            )
            self._fuzz_results['bootstrap'] = ci
            if export:
                plot_bootstrap_ci(self, ci)
            self._print_bootstrap_table(ci, top_n=top_n)
        if interactions:
            l.info(f"Running pairwise interaction analysis (top {top_k_interactions})...")
            inter = run_interaction_analysis(
                model=self, data=data, feature_names=feature_names,
                fuzz_results=self._fuzz_results,
                top_k=top_k_interactions, delta_pct=delta,
                logger=l,
            )
            self._fuzz_results['interactions'] = inter
        return self._fuzz_results
    
    def preprocess(self, executable=None, query=None, **kw):
        """ Preprocess an input dataset given selected features and display it with visidata for review. """
        kw['data_only'], kw['dataset'] = True, executable or self._metadata['dataset']['name']
        if not self._prepare(**kw):
            return
        ds = Dataset.load(kw['dataset'])
        result = pd.DataFrame()
        for col in ["hash"] + EXE_METADATA:
            result[col] = ds._data[col]
        df = pd.DataFrame(self.pipeline.preprocess(self._data), columns=self._data.columns)
        for col in self._data.columns:
            result[col] = df[col]
            col2 = "*" + col
            result[col2] = ds._data[col]
        result['label'] = ds._data['label']
        with data_to_temp_file(filter_data(result, query, logger=self.logger), prefix="model-preproc-") as tmp:
            edit_file(tmp, logger=self.logger)
    
    def show(self, **kw):
        """ Show an overview of the model. """
        from tinyscript import re
        a, ds, ps = self._metadata['algorithm'], self._metadata['dataset'], self.pipeline.steps
        last_step = ps[-1][1] if isinstance(ps[-1], tuple) else ps[-1]
        fi, fi_str = getattr(last_step, "feature_importances_", None), []
        if fi is not None:
            # compute the ranked list of features with non-null importances (including the importance value)
            best_feat = [(i, n) for i, n in \
                         sorted(zip(fi, sorted(self._features.keys())), key=lambda x: -x[0]) if i > 0.]
            if len(best_feat) > 0:
                l, nf = max(map(len, [x[1] for x in best_feat])), len(str(len(best_feat)))
                best_feat = [("{: <%s}: {} (%.3f)" % (l + nf - 1, p[0])) \
                             .format(p[1], self._features[p[1]]) for i, p in enumerate(best_feat)]
                fi_str = [f"**Features**:      {len(self._features)} ({len(best_feat)} with non-null importance)"
                          f"\n\n\t- {'\n\n\t- '.join(best_feat)}\n\n"]
        else:
            from tinyscript import string
            feat, cnt = [], None
            for f in string.sorted_natural(self._features.keys()):
                try:
                    prefix, i, suffix = re.split(r"(\d+)", f, 1)
                    j = int(i)
                    if cnt is None:
                        cnt, prev_prefix, prev_suffix = (j, None), prefix, suffix
                        continue
                    elif prev_prefix == prefix and prev_suffix == suffix and \
                         (cnt[1] is None and j == cnt[0] + 1 or j == cnt[1] + 1):
                        cnt = (cnt[0], j)
                        continue
                except ValueError:
                    pass
                if cnt is not None:
                    if isinstance(cnt[0], int) and cnt[1] is None:
                        feat.append(f"{prev_prefix}{cnt[0]}{prev_suffix}")
                    else:
                        feat.append(f"{prev_prefix}[{cnt[0]}-{cnt[1]}]{prev_suffix}")
                    cnt = None
                feat.append(f)
            fi_str = [f"**Features**:      {len(self._features)}\n\n\t- {'\n\n\t- '.join(feat)}\n\n"]
        params = a['parameters'].keys()
        l = max(map(len, params))
        params = [("{: <%s} = {}" % l).format(*p) for p in sorted(a['parameters'].items())]
        l = [f"**Path**:          {self.path}",
             f"**Size**:          {human_readable_size(self.path.joinpath('dump.joblib').size)}",
             f"**Algorithm**:     {a['description']} ({a['name']})",
             f"**Multiclass**:    {'NY'[a['multiclass']]}"] + fi_str
        if len(a['preprocessors']) > 0:
            l.append("**Preprocessors**: \n\n\t- %s\n\n" % "\n\t- ".join(a['preprocessors']))
        if len(params) > 0:
            l.append("**Parameters**: \n\n\t- %s\n\n" % "\n\t- ".join(params))
        hyperparams = {k: v for k, v in self.classifier.__dict__.items() if re.search(r"[a-zA-Z0-9]_$", k) and \
                       k not in ["classes_", "estimator_", "estimators_", "labels_", "n_classes_", "n_features_in_",
                                 "n_outputs_"]}
        if len(hyperparams) > 0:
            l.append("**Hyper-parameters**: \n\n\t- %s\n\n" % "\n\t- " \
                     .join(f"{k.rstrip('_')} = {v}" for k, v in hyperparams.items()))
        render(Section("Model characteristics"), List(l))
        ds_path = config['datasets'].joinpath(ds['name'])
        c = List([f"**Path**:         {ds_path}",
                  f"**Size**:         {human_readable_size(ds_path.size)}",
                  f"**#Executables**: {ds['executables']}",
                  f"**Formats**:      {', '.join(ds['formats'])}",
                  f"**Packers**:      {', '.join(get_counts(ds).keys())}"])
        render(Section("Reference dataset"), c)
    
    def train(self, algorithm=None, cv=5, n_jobs=None, param=None, reset=False, ignore_labels=False,
              wrapper_select=False, select_param=None, **kw):
        """ Training method handling cross-validation. """
        l, ds, multiclass = self.logger, kw['dataset'], kw.get('multiclass', False)
        try:
            cls = self._algorithm = Algorithm.get(algorithm)
        except KeyError:
            l.error(f"{algorithm} not available")
            return
        kw['preprocessor'] = kw.get('preprocessor') or getattr(cls, "preprocessors", [])
        algo = cls.__class__.__name__
        self._metadata.setdefault('algorithm', {})
        self._metadata['algorithm']['name'] = algo
        self._metadata['algorithm']['description'] = cls.description
        self._metadata['algorithm']['multiclass'] = multiclass
        self._metadata['algorithm']['preprocessors'] = kw['preprocessor']
        # check that, if the algorithm is supervised, it has full labels
        if cls.labelling == "full" and ds.labelling < 1.:
            l.error(f"'{algo}' won't work with a dataset that is not fully labelled")
            return
        # check that, if the algorithm is semi-supervised, it is not labelled at all ; if so, stop here (should be
        #  unsupervised, that is, cls.labelling == "none")
        if cls.labelling == "partial" and ds.labelling == 0.:
            l.error(f"'{algo}' won't work with a dataset that is not labelled")
            return
        l.info(f"Selected algorithm: {cls.description}")
        # compute the parameters grid first, as it may require more features (i.e. when searching parameters that
        #  define the features, like blocksize for BintropyClassifier) ; user-defined parameters are fixed, hence
        #  removed from the grid
        param = param or {}
        param_grid = {k: list(v) if isinstance(v, range) else v for k, v in cls.parameters['cv'].items()
                      if k not in param}
        if cls.labelling == "none" and len(param_grid) > 0:
            l.error(f"'{algo}' does not support grid search (while CV parameters are specified)")
            return
        # prepare the dataset first, as we need to know the number of features for setting model's name
        if not self._prepare(param=param, grid=param_grid, **kw):
            return
        if self.name is None:
            c = sorted(collapse_formats(*ds._metadata['formats']))
            base = f"{ds.path.stem}_{'-'.join(map(lambda x: x.lower(), c)).replace('.','')}_" \
                   f"{ds._metadata['executables']}_{algo.lower().replace('.','')}_f{len(self._features)}"
            surrogate = kw.get('surrogate')
            surr_name = Path(surrogate).stem if surrogate and Path(surrogate).is_file() else surrogate
            self.name = f"{base}_surr-{surr_name}" if surrogate else base
        if reset:
            self.path.remove(error=False)
        self._load()
        if self.__read_only:
            l.warning("Cannot retrain a model")
            l.warning(f"You can remove it first with the following command: model purge {self.name}")
            return
        if not getattr(cls, "multiclass", True) and multiclass:
            l.error(f"'{algo}' does not support multiclass")
            return
        # get classifer and parameters
        params = dict(cls.parameters['static'])  # copy, not to alter the algorithm's definition
        if cls.is_weka():
            params['feature_names'] = sorted(self._features.keys())
        # the LLM classifier needs the names of the features in the order of the input columns to build its prompts
        elif cls.category == "llm" and params.get('feature_names') is None:
            params['feature_names'] = list(self._train.data.columns)
        # apply user-defined parameters (already removed from the grid)
        for n, v in param.items():
            params[n] = v
        # set particular parameters ;
        # - n_clusters
        if params.get('n_clusters') == "auto":
            params['n_clusters'] = n = 2 if ds.labelling == .0 or not multiclass or ignore_labels else \
                                   len(set(l for l in self._metadata['dataset']['counts'].keys() if l != NOT_LABELLED))
            l.debug(f"> parameter n_clusters=\"auto\" set to {n}{[' based on labels',''][ignore_labels]}")
        # use recursive feature elimination with cross-validation to select optimal features
        n_jobs = n_jobs or config['number_jobs']
        if wrapper_select:
            l.info("Finding optimal feature set...")
            # apply user-defined parameters
            select_params = {'cv': cv, 'n_jobs': n_jobs}
            if select_param:
                for sp in select_param[0]:
                    n, v = sp.split('=')
                    select_params[str(n)] = int(v) if v.isdigit() else v
            from sklearn.feature_selection import RFECV
            feature_selector = RFECV(estimator=cls.base(**params), **select_params)
            # NB: fit on the training subset only, so that the test subset is not used for selecting features
            feature_selector.fit(self._train.data, self._train.target.values.ravel())
            self._data = self._data[self._data.columns[feature_selector.get_support(indices=True)]]
            removed = [f for f in self._features.keys() if f not in self._data]
            if len(removed) > 0:
                self._metadata['dataset']['dropped-features'] = removed
                best_feat = [(i, n) for i, n in sorted(zip(feature_selector.ranking_, self._features.keys())) if i == 1]
                ll, nf = max(map(len, [x[1] for x in best_feat])), len(str(len(best_feat)))
                best_feat = [("{: <%s}: {}" % (ll + nf - len(str(i+1)))) \
                .format(p[1], self._features[p[1]]) for i, p in enumerate(best_feat)]
                fi_str = ["**Optimal features**:      %d (selected from %d features)\n\n\t1. %s\n\n" % \
                (len(best_feat), len(self._features), "\n\n\t1. ".join(best_feat))]
                render(List(fi_str))
                self._features = {k: v for k, v in self._features.items() if k in self._data.columns}
                self._train.data = self._train.data[self._data.columns]
                self._test.data = self._test.data[self._data.columns]
        l.info("Training model...")
        # classifiers whose features depend on their parameters (e.g. BintropyClassifier) select their own columns by
        #  name, as the grid search may give them the columns of all the candidates
        if self._accepts_feature_names(cls) and params.get('feature_names') is None:
            params['feature_names'] = list(self._train.data.columns)
        if len(self.pipeline.steps) and self.pipeline.steps[-1][0] == cls.description:
            self.pipeline.pop()
        self.pipeline.append((cls.description, cls.base(**params)))
        # if a param_grid is input, perform cross-validation and select the best classifier
        _convert = lambda d: {k.split("__", 1)[1]: v for k, v in d.items()}
        if len(param_grid) > 0:
            from sklearn.model_selection import GridSearchCV
            l.debug(f"> applying Grid Search (CV={cv})...")
            Pipeline.silent = True
            # as we use a pipeline, we need to rename all parameters to [estimator name]__[parameter]
            param_grid = {f"{self.pipeline.steps[-1][0]}__{k}": v for k, v in param_grid.items()}
            grid = GridSearchCV(self.pipeline.pipeline, param_grid=param_grid, cv=cv, scoring="accuracy", n_jobs=n_jobs)
            # NB: search on the training subset only, so that the test subset is not used for selecting parameters
            grid.fit(self._train.data, self._train.target.values.ravel())
            results = '\n'.join(f"  {m:0.3f} (+/-{s*2:0.03f}) for {_convert(p)}" \
                                for m, s, p in zip(grid.cv_results_['mean_test_score'],
                                                   grid.cv_results_['std_test_score'],
                                                   grid.cv_results_['params']))
            # as we use a pipeline, we need to reconvert parameters back to their normal name
            best_params = _convert(grid.best_params_)
            l.debug("> grid scores:\n{}".format(results))
            l.debug("> best parameters found:\n  {}".format(best_params))
            params.update(best_params)
            #if cls.is_weka():
            #    params['model'] = self
            # if the selected classifier requires fewer features than the candidates altogether, keep only its own
            if hasattr(clf := cls.base(**params), "_feature_names") and \
               list(self._data.columns) != (fnames := list(clf._feature_names)):
                l.debug(f"> features of the selected parameters:\n- {'\n- '.join(fnames)}")
                self._data, self._train.data = self._data[fnames], self._train.data[fnames]
                if len(self._test.data) > 0:
                    self._test.data = self._test.data[fnames]
                self._features = {k: v for k, v in self._features.items() if k in fnames}
                if self._accepts_feature_names(cls):
                    params['feature_names'] = fnames
            self.pipeline.pop()
            self.pipeline.append((cls.description, cls.base(**params)))
            Pipeline.silent = False
        # now fit the (best) classifier and predict labels
        l.debug("> fitting the classifier...")
        self.pipeline.fit(self._train.data, self._train.target.values.ravel())
        hp = []
        for attr in dir(classifier := self.pipeline.steps[-1][1]):
            if any(attr.endswith(x) for x in ["threshold_", "_y0_", "_y1_"]):
                hp.append((attr, getattr(classifier, attr)))
        if len(hp) > 0:
            l.debug("> hyper-parameters set:\n- " + "\n- ".join(f"{n}: {v}" for n, v in hp))
        Pipeline.silent = True
        l.debug("> making predictions...")
        predict = self.pipeline.predict if hasattr(self.pipeline.steps[-1][1], "predict") else self.pipeline.fit_predict
        self._train.predict = predict(self._train.data)
        try:
            self._train.predict_proba = self.pipeline.predict_proba(self._train.data)[:, 1]
        except (AttributeError, KeyError):  # some algorithms do not support .predict_proba(...)
            self._train.predict_proba = None
        if len(self._test.data) > 0:
            self._test.predict = predict(self._test.data)
            try:
                self._test.predict_proba = self.pipeline.predict_proba(self._test.data)[:, 1]
            except (AttributeError, KeyError):  # some algorithms do not support .predict_proba(...)
                self._test.predict_proba = None
        metrics = cls.metrics if isinstance(cls.metrics, (list, tuple)) else [cls.metrics]
        render(Section(f"Name: {self.name}"))
        print("\n")
        for metric in metrics:
            d, h = [], []
            for dset in ["train", "test"]:
                s = getattr(self, "_" + dset)
                if len(s.data) > 0:
                    try:
                        m, h = self._metrics(s.data, s.predict, s.target, s.predict_proba, metric,
                                             ignore_labels=ignore_labels)
                    except TypeError:  # when None is returned because of a bad metrics category OR ignore_labels is
                        continue       #  True and labels were required for the metrics category
                    d.append([dset.capitalize()] + m)
                    h = ["."] + h
            if len(h) > 0:
                t = f"{metric.capitalize()} metrics" if len(metrics) > 0 else None
                render(Table(d, column_headers=h, title=t))
        l.info("Parameters:\n- %s" % "\n- ".join(f"{p} = {v}" for p, v in params.items()))
        self._metadata['algorithm']['parameters'] = params
        self._save()
    
    def visualize(self, export=False, output_dir=".", **kw):
        """ Plot the model for visualization. """
        if len(self.pipeline.steps) == 0:
            self.logger.warning("Model shall be trained before visualizing")
            return
        from .visualization import _VISUALIZATIONS
        a = self._metadata['algorithm']
        viz_dict = _VISUALIZATIONS.get(a['name'], {})
        viz_func = viz_dict.get(["text", "image"][export])
        if viz_func is None:
            self.logger.warning(f"Visualization not available for this algorithm{[' in text mode',''][export]}")
            return
        params = {'algo_name' : a['name'], 'algo_params': a['parameters'],
                  'feature_names': sorted(self._features.keys()), 'logger': self.logger}
        params.update(kw.pop('viz_params', {}))
        # if visualization requires the original data (e.g. kNN), use self._prepare to create self._data/self._target
        if viz_dict.get("data", False):
            kw['data_only'] = True
            if not self._prepare(**kw):
                return
            params['data'], params['format'] = self._data, self._dataset._data['format']
            params['labels'] =self._dataset._data['label']
            params['dataset_name'] = self._dataset.name
            params['extension'] = self._dataset._data['realpath'].apply(lambda p: Path(p).extension)
            if viz_dict.get("target", True):
                params['target'] = self._target
        c = self.classifier
        c.model = self
        if export:
            viz_func(c, **params)
        else:
            print(viz_func(c, **params))
    
    @property
    def algorithm(self):
        return getattr(self, "_algorithm", None) or Algorithm.get(self._metadata['algorithm']['name'])
    
    @property
    def dataset(self):
        return getattr(self, "_dataset", None) or Dataset.load(self._metadata['dataset']['path'])
    
    @classmethod
    def list(cls, algorithms=False, **kw):
        """ List all the models from the given path or all available algorithms. """
        if algorithms:
            d = [(a.name, a.description) for a in Algorithm.registry]
            r = [Section(f"Algorithms ({len(d)})"), Table(d, column_headers=["Name", "Description"])]
        else:
            d = []
            for model in cls.iteritems(False):
                with model.joinpath("metadata.json").open() as meta:
                    metadata = json.load(meta)
                alg, ds = metadata['algorithm'], metadata['dataset']
                d.append([
                    model.stem,
                    alg['name'].upper(),
                    alg['description'],
                    ds['name'],
                    str(ds['executables']),
                    ",".join(sorted(ds['formats'])),
                    shorten_str(",".join(f"{n}{{{c}}}" for n, c in sorted(get_counts(ds).items(),
                                                                          key=lambda x: (-x[1], x[0])))),
                ])
            if len(d) == 0:
                cls.logger.warning(f"No model found in the workspace ({config['models']})")
                return
            r = [Section(f"Models ({len(d)})"),
                 Table(d, column_headers=["Name", "Algorithm", "Description", "Dataset", "Size", "Formats", "Packers"])]
        render(*r)


class DumpedModel(BaseModel):
    STRUCTURE = "*.joblib"
    _base = Model
    
    def _load(self):
        from sklearn.preprocessing import MinMaxScaler
        obj = joblib.load(str(self.path))
        cls = obj.__class__.__name__
        if "Pipeline" not in cls:
            self.pipeline.append(("MinMaxScaler", MinMaxScaler()))
            self.pipeline.append((cls, obj))
        else:
            for s in obj.steps:
                self.pipeline.append(s)
        self.__p = config['models'].joinpath(".performances.csv")
        try:
            self._performance = pd.read_csv(str(self.__p), sep=";")
        except FileNotFoundError:
            pass
    
    def _save(self):
        self.logger.debug(f"> saving metrics to {self.__p}...")
        p = self._performance
        k = p.columns
        p = p.loc[p.round(3).drop_duplicates(subset=k[:-1]).index]
        p.to_csv(str(self.__p), sep=";", columns=k, index=False, header=True, float_format=FLOAT_FORMAT)

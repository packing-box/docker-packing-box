# -*- coding: UTF-8 -*-
"""
Assess the overall quality of the dataset by computing a normalized score based on multiple individual metrics.
"""
from ...helpers import *


__all__ = ["Scores"]

_FILE_BALANCE_FIELDS = ("format", "signature", "size")
_WEIGHTS = {
    'completeness':  .4,
    'uniqueness':    .5,
    'similarity':    .65,
    'label_balance': .2,
    'portability':   .2,
    'file_balance':  .9,
    'consistency':   .5,
    'outliers':      .9,
}


def balance(dataset, field, margin=None):
    try:
        data = pd.Series([getattr(exe, field) for exe in dataset]) if dataset._files else dataset._data.get(field)
        data = (data[data != -1] if data.isin([-1, 0, 1]).all() else data[data != NOT_LABELLED]) if field == "label" \
               else data.dropna()
    except AttributeError:
        warn_once(dataset.logger, f"field {field} does not exist")
        return
    return 1. - abs(max(0, (counts := data.value_counts(normalize=True)).max() - counts.min() - 2 * (margin or .0)))


def dbscan_outliers(dataset, eps=None, min_samples=None, pca_components=.99):
    """ Detect outliers with DBSCAN on the standardized and PCA-reduced feature values of the dataset (see:
         https://github.com/packing-box/experiments-quality-datasets/blob/main/Final/dbscan_pca.py).
    
    :param eps:         maximum distance between neighbors ; when None, it is set to a robust upper bound of the
                         distances to the 'min_samples'-th nearest neighbor, that is, median + 4 * MAD of their
                         logarithm (scale-free, and not driven by the outliers themselves)
    :param min_samples: minimum number of neighbors (including the sample itself) for a core sample ; when None, it is
                         set to 2% of the samples (at least 5 and at most 10% of the samples), so that groups of
                         samples smaller than 2% of the dataset cannot form a cluster and are considered as outliers
    :param pca_components: number of components (int) or ratio of the variance (float in ]0.,1.[) to be kept by the
                            PCA
    :return:            pandas.Series of the outliers (noise samples) with their distance to the nearest core sample
                         (the higher, the more isolated), indexed by hash and sorted in decreasing order, or None if no
                         usable feature value is available
    """
    from sklearn.cluster import DBSCAN
    from sklearn.decomposition import PCA
    from sklearn.neighbors import NearestNeighbors
    from sklearn.preprocessing import StandardScaler
    df = dataset._data
    if len(df) < 3 or len(fnames := [c for c in df.columns if c not in ["hash", "label", "Index"] + EXE_METADATA]) == 0:
        return
    X = df[fnames].apply(pd.to_numeric, errors="coerce")
    X = X.loc[:, X.notna().any() & (X.nunique() > 1)]  # discard non-numeric and constant features
    if X.shape[1] == 0:
        return
    X = StandardScaler().fit_transform(X.fillna(X.median()).astype(float))
    if X.shape[1] > 2:
        n = min(pca_components, *X.shape) if isinstance(pca_components, int) else pca_components
        X = PCA(n_components=n, svd_solver="full").fit_transform(X)
    # NB: min_samples is not derived from the number of dimensions as, when a few directions carry most of the variance
    #      (e.g. well-separated clusters), the PCA keeps few components and a small group of outliers could then form
    #      its own cluster
    k = min(min_samples or min(max(5, int(np.ceil(.02 * len(X)))), max(2, len(X) // 10)), len(X))
    if eps is None:
        d = NearestNeighbors(n_neighbors=k).fit(X).kneighbors(X)[0][:, -1]
        if (d > 0.).any():
            l = np.log(d[d > 0.])  # zero distances come from duplicates
            eps = np.exp((m := np.median(l)) + 4 * 1.4826 * np.median(np.abs(l - m)))
        else:
            eps = 1.
    db = DBSCAN(eps=eps, min_samples=k).fit(X)
    if not (noise := db.labels_ == -1).any():
        return pd.Series(dtype=float)
    core = X[db.core_sample_indices_]
    dist = NearestNeighbors(n_neighbors=1).fit(core).kneighbors(X[noise])[0][:, 0] if len(core) > 0 else \
           np.full(noise.sum(), np.inf)
    return pd.Series(dist, index=df['hash'].values[noise]).sort_values(ascending=False)


class Scores:
    def __init__(self, dataset, file_balance_fields=_FILE_BALANCE_FIELDS, similarity_threshold=1., dbscan_params=None,
                 **kw):
        self._ds = dataset
        self._log = dataset.logger
        self.__fbf = file_balance_fields
        self.__st = similarity_threshold
        self.__w = _WEIGHTS
        # parameters of the outliers detection (see :func:`dbscan_outliers`), i.e. 'eps', 'min_samples' and
        #  'pca_components' ; they are to be set together as 'eps' is a distance in the PCA-reduced space
        self.__dbscan = dict(dbscan_params or {})
    
    @save_figure
    def plot(self, **kw):
        """ Plot a radar chart with the conigured metrics. """
        from matplotlib.colors import LinearSegmentedColormap
        from matplotlib.lines import Line2D
        # custom color depending on the [0., 1.] scale of the overall score with a colormap from red to green
        color = LinearSegmentedColormap.from_list("score", ["red", "yellow", "green"])(self.overall)
        # format data according to individual scores and weighted scores (as they contribute to the overall score)
        data = [{m: getattr(self, m) for m in self.__w.keys() if getattr(self, m) is not None},
                {m: getattr(self, m) * w for m, w in self.__w.items() if getattr(self, m) is not None}]
        # create the radar chart, starting from the north and clockwise
        fig, ax = plt.subplots(figsize=(4, 4), subplot_kw={'polar': True})
        ax.set_theta_zero_location('N')
        ax.set_theta_direction(-1)
        # plot the title (aka suptitle in the figure object)
        t = fig.suptitle(kw.get('title') or f"Quality of dataset {self._ds.basename}", **kw['title-font'])
        # then plot the subtitle with Text objects, computing positions accordingly
        st_prefix, st_score = "Overall score: ", f"{self.overall:.3f}"
        h_pixels = fig.get_figheight() * fig.dpi
        st_y = t.get_position()[1] - 2.5 * kw['title-font']['fontsize'] / h_pixels
        st = fig.text(.5, st_y, st_prefix + st_score, ha="center", **kw['suptitle-font'])
        fig.canvas.draw()
        bbox = st.get_window_extent(renderer=fig.canvas.get_renderer())
        left, right = bbox.x0 / fig.bbox.width, bbox.x1 / fig.bbox.width
        st.remove()
        fig.text(left, st_y, st_prefix, ha="left", **kw['suptitle-font'])
        fig.text(right, st_y, st_score, c=color, ha="right", **kw['suptitle-font'])
        labels = [k.replace("_", " ").title().replace(" ", "\n") for k in data[0].keys()]
        angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
        angles += angles[:1]
        for d, c1, c2 in zip(data, ["silver", color], ["silver", color]):
            scores = list(d.values())
            scores += scores[:1]
            ax.fill(angles, scores, color=c1, alpha=.6), ax.plot(angles, scores, color=c2, linewidth=2)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(labels, **kw['xlabel-font'])
        ax.set_yticklabels([])
        plt.legend([Line2D([0], [0], c="silver", lw=3), Line2D([0], [0], c=color, lw=3)],
                   ["Non-weighted scores", "Contribution to overall score"],
                   loc="lower center", bbox_to_anchor=(0.5, -0.3), ncol=2, **kw['legend-font'])
        plt.tight_layout(rect=[0, 0, 1, 1. - kw['suptitle-font']['fontsize'] / h_pixels])
        return f"{self._ds.basename}/quality"
    
    @property
    def overall(self):
        # NB: pairs, not a dictionary keyed by scores, so that metrics with the same score keep their own weights
        pairs = [(getattr(self, m), w) for m, w in self.__w.items() \
                 if self._log.debug(f"computing {m}...") or getattr(self, m) is not None]
        return np.average([s for s, _ in pairs], weights=[w for _, w in pairs])
    
    @property
    def scores(self):
        return {m: v for m in self.__w.keys() if (v := getattr(self, m)) is not None}
    
    @property
    def weights(self):
        return {m: w for m, w in self.__w.items() if getattr(self, m) is not None}
    
    @weights.setter
    def weights(self, weights):
        if not isinstance(weights, dict):
            self._log.error("weights shall be a dictionary with metric names as keys and weights as values")
            return
        for m in _WEIGHTS.keys():
            if m not in weights:
                self._log.warning(f"weight '{m}' not found in the input dictionary")
        self.__w = weights
    
    # ----------------------------------------------- INDIVIDUAL METRICS -----------------------------------------------
    @cached_property
    def completeness(self):
        """ (Generic) Score based on the completeness of metadata (absence of missing values). """
        return 1. - (self._ds._data.isnull().mean().mean())
    
    @cached_property
    def consistency(self):
        """ (Generic) Score based on consistency: missing files from data.csv, corrupted files, missing labels. """
        scores, l = [], len(self._ds)
        if self._ds._files:
            scores.append(1. - len([h for h in self._ds._data.hash if not self._ds.files.joinpath(h).is_file()]) / l)
        scores.append(sum(1 if exe.format else 0 for exe in self._ds) / l)  # valid executables
        scores.append(1. - self._ds._data.label.isnull().sum() / l)  # no label
        return np.average(scores)
    
    @cached_property
    def file_balance(self):
        """ (Specific) Score based on architecture, file type, and file size distribution."""
        try:
            return sum(balance(self._ds, f, config['file_balance_margin']) for f in self.__fbf) / len(self.__fbf)
        except TypeError:
            pass
    
    @cached_property
    def label_balance(self):
        """ (Generic) Score based on balance between different labels. """
        return balance(self._ds, "label", config['label_balance_margin'])
    
    @cached_property
    def outliers(self):
        """ (Specific) Score based on outliers in the feature space (DBSCAN) and, if files are available, on files with
             suspicious size or modified dates. """
        l, scores = len(self._ds), []
        if self._ds._files:
            susp_size  = 1. - (((s := self._ds._data.get("size")) < 1024).sum() + (s > 100 * 1024 * 1024).sum()) / l
            susp_mtime = 1. - (pd.to_datetime(self._ds._data.mtime, errors="coerce").dt.year < 2000).sum() / l
            scores.extend([susp_size, susp_mtime])
        if (o := self.dbscan_outliers) is not None:
            scores.append(1. - len(o) / l)
        else:
            warn_once(self._log, "cannot detect outliers with DBSCAN as no feature value is available")
        return np.average(scores) if len(scores) > 0 else 1.
    
    @cached_property
    def dbscan_outliers(self):
        """ Outliers in the feature space (see :func:`dbscan_outliers`). """
        return dbscan_outliers(self._ds, **self.__dbscan)
    
    @cached_property
    def outlier_samples(self):
        """ Hashes of the outlier samples, from the most to the least suspicious ; files with suspicious size or
             modified date (if files are available) come first, then outliers in the feature space by decreasing
             distance to the nearest core sample. """
        hashes = []
        if self._ds._files:
            df = self._ds._data
            susp = (df['size'] < 1024) | (df['size'] > 100 * 1024 * 1024) | \
                   (pd.to_datetime(df['mtime'], errors="coerce").dt.year < 2000)
            hashes.extend(df.loc[susp, 'hash'])
        if (o := self.dbscan_outliers) is not None:
            hashes.extend(h for h in o.index if h not in hashes)
        return hashes
    
    @cached_property
    def portability(self):
        """ (Specific) Score based on the format-specific portability score computation. """
        portabilities = []
        if self._ds._files:
            for exe in self._ds:
                portabilities.append(exe.parsed.portability)
            return sum(portabilities) / len(portabilities) if portabilities else 0.
        else:
            warn_once(self._log, "cannot compute portability as it requires files")
    
    @cached_property
    def similarity(self):
        """ (Specific) Score based on file similarity using fuzzy hashing. """
        # local iterator for (path, fuzzy_hash), depending on wether fuzzy_hash is part of data.csv
        def _iter():
            try:
                for p, s in zip(self._ds._data.realpath, self._ds._data.fuzzy_hash):
                    yield p, s
            except AttributeError:
                if self._ds._files:
                    for exe in self._ds:
                        yield exe.realpath, exe.fuzzy_hash
                else:
                    warn_once(self._log, "cannot compute similarity as it requires files")
                    return
        # start computing similarity
        hashes, similar_files = {}, 0
        for p, s in _iter():
            for s2, p2 in hashes.items():
                try:
                    score = compare_fuzzy_hashes(s, s2)
                except RuntimeError:
                    score = compare_files(p, p2, config['fuzzy_hash_algorithm'])
                if score >= self.__st:
                    similar_files += 1
                    self._log.debug(f"{s2} ({p2}) similar to {s} ({p})")
            if s not in hashes:
                hashes[s] = p
        if len(hashes) > 0:
            return 1. - similar_files / len(self._ds)
    
    @cached_property
    def uniqueness(self):
        """ (Specific) Score based on how many duplicate files exist (based on Executable.hash). """
        hashes, duplicates = set(), 0
        if self._ds._files:
            for exe in self._ds:
                if exe.hash in hashes:
                    duplicates += 1
                else:
                    hashes.add(exe.hash)
            return 1 - duplicates / len(self._ds)
        else:
            seen_metadata, duplicate_metadata = set(), 0
            indexes = [i for i, col in enumerate(self._ds._data.columns) if col not in EXE_METADATA + ["hash"]]
            for h in (hashes := list(self._ds._data.hash)):
                row = self._ds[h]
                metadata_row = tuple(row[i] for i in indexes)
            if metadata_row in seen_metadata:
                duplicate_metadata += 1
            else:
                seen_metadata.add(metadata_row)
        return 1 - duplicate_metadata / len(hashes) if hashes else 0


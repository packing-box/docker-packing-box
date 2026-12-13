# -*- coding: UTF-8 -*-
""" $title: $description.

Exported from the Packing Box (https://github.com/packing-box/docker-packing-box) on $date, from the model '$model'.
 It embeds the computation of the $n_features features the model uses and the model itself, with no dependency outside
 the Python standard library.
"""
import math

from . import features as _F
from . import model as _M
from .portable.expressions import compute, namespace, ExtractionError
from .portable.formats import detect


__all__ = ["extract", "predict", "vector", "ExtractionError", "UnsupportedFormat", "__version__"]
__version__ = "$version"

FEATURES, FORMATS = _F.FEATURES, sorted(_F.DEFINITIONS)
_HELPERS = namespace(_F.HELPERS)
_DEFINITIONS = {fmt: {name: dict(d, expr=compile(d['expr'], f"<{name}>", "eval")) for name, d in defs.items()}
                for fmt, defs in _F.DEFINITIONS.items()}


class UnsupportedFormat(ValueError):
    """ The executable is not of a format the model was trained for. """


def extract(data):
    """ Compute the features of an executable given its bytes. Returns (format, {feature: value}). """
    fmt = detect(data)
    if fmt not in _DEFINITIONS:
        raise UnsupportedFormat(f"unsupported format ({fmt or 'not an executable'}) ; supported: {', '.join(FORMATS)}")
    raw = {}
    if _F.PEFEATS.get(fmt):
        from .portable.extractors.pefeats import pefeats_values, PefeatsError
        try:
            raw['pefeats'] = [None if x == -1. else x for x in pefeats_values(data)]
        except PefeatsError as e:
            raise ExtractionError(f"pefeats: {e}") from None
    def _lazy():
        d = dict(_F.CONSTANTS.get(fmt, {}))
        if _F.PARSER.get(fmt):
            from .portable.parsers.pe import PE, PEError
            try:
                binary = PE(data, *_F.SECTION_NAMES[fmt])
            except PEError as e:
                raise ExtractionError(f"parsing: {e}") from None
            d['binary'] = d[_F.GROUPS[fmt]] = binary
        return d
    return fmt, compute(_DEFINITIONS[fmt], raw, _lazy, _HELPERS, FEATURES)


def vector(values):
    """ Model input from feature values, as the Packing Box builds it: features in alphabetical order, missing values
         (None, NaN) set to -1, booleans as 0/1. """
    x = []
    for name in FEATURES:
        v = values.get(name)
        if v is None or isinstance(v, float) and math.isnan(v):
            v = -1.
        if not isinstance(v, (bool, int, float)):
            raise ExtractionError(f"{name}: non-numeric value {v!r}")
        x.append(float(v))
    return x


def predict(data, with_features=False):
    """ Predict the class of an executable given its bytes (or its path).

    Returns {'format': ..., 'class': ..., 'label': ..., 'probability': ... (or None), 'features': ... (if asked)}. """
    if not isinstance(data, (bytes, bytearray)):
        with open(data, "rb") as f:
            data = f.read()
    from .portable.runtime import predict as _predict
    fmt, values = extract(bytes(data))
    cls, proba = _predict(_M.MODEL, vector(values))
    r = {'format': fmt, 'class': cls, 'label': _M.LABELS.get(str(cls), str(cls)),
         'probability': None if proba is None else proba[cls]}
    if with_features:
        r['features'] = values
    return r

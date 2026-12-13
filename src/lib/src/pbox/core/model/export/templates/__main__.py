# -*- coding: UTF-8 -*-
""" Command line of $title. """
import argparse
import json
import sys
from pathlib import Path

from . import __version__, predict, ExtractionError, UnsupportedFormat


def _files(paths, recursive):
    for p in map(Path, paths):
        if p.is_dir():
            yield from sorted(f for f in (p.rglob("*") if recursive else p.iterdir()) if f.is_file())
        else:
            yield p


def main(argv=None):
    parser = argparse.ArgumentParser("$tool", description="$description")
    parser.add_argument("path", nargs="+", help="executable or folder of executables")
    parser.add_argument("-f", "--features", action="store_true", help="include the feature values (with --json)")
    parser.add_argument("-j", "--json", action="store_true", help="output one JSON object per executable")
    parser.add_argument("-r", "--recursive", action="store_true", help="look for executables in subfolders")
    parser.add_argument("-V", "--version", action="version", version=f"$tool {__version__}")
    args = parser.parse_args(argv)
    errors = 0
    for f in _files(args.path, args.recursive):
        try:
            r = predict(f, with_features=args.features)
        except (OSError, ExtractionError, UnsupportedFormat) as e:
            errors += 1
            r = {'error': str(e)}
        if args.json:
            print(json.dumps({'path': str(f), **r}, default=str))
        elif 'error' in r:
            print(f"{f}: error: {r['error']}")
        else:
            p = "" if r['probability'] is None else f" ({r['probability']:.3f})"
            print(f"{f}: {r['label']}{p}")
    return 1 if errors else 0


def run():
    """ Entry point of the .pyz file (zipapp ignores the return value of the function it calls). """
    sys.exit(main())


if __name__ == "__main__":
    run()

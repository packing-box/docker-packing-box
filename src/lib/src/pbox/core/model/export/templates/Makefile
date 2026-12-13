TOOL := $tool

.PHONY: test pyz native clean

test:
	python -m pytest -q

pyz:
	mkdir -p dist
	python -m zipapp src -m "$package.__main__:run" -p "/usr/bin/env python3" -o dist/$$(TOOL).pyz

native:
	python -m pip install nuitka
	PYTHONPATH=src python -m nuitka --onefile --assume-yes-for-downloads --include-package=$package \
	  --output-dir=dist --output-filename=$$(TOOL) run.py

clean:
	rm -rf dist build *.build *.dist *.onefile-build

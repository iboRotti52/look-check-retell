# make          numbers, figures and main.pdf
# make numbers  only refresh generated/ and figures/ from the result files (ARGS="--split validation" etc.)
# make pages    build/page-N.png, for a visual check (needs ghostscript)
PY  ?= ../../.venv/bin/python
TEX  = pdflatex -interaction=nonstopmode -halt-on-error
export TEXINPUTS := .:..:
export BSTINPUTS := .:..:
export LCR_DEVICE := cpu

all: numbers pdf

numbers:
	$(PY) ../../scripts/62_report_numbers.py $(ARGS)
	PYTHONPATH=../../scripts $(PY) ../../scripts/63_report_examples.py
	$(PY) ../../scripts/67_report_demo_figure.py

pdf:
	$(TEX) main && bibtex main && $(TEX) main && $(TEX) main
	@grep -E "Output written|Overfull|undefined" main.log || true

pages: pdf
	mkdir -p build && gs -q -sDEVICE=png16m -r110 -o build/page-%d.png main.pdf

clean:
	rm -rf build main.aux main.bbl main.blg main.log main.out

.PHONY: all numbers pdf pages clean

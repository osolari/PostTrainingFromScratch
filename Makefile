-include .local.mk
PYTHON ?= python3

.PHONY: all chapter check book map survey-figure sources overleaf companion verify
all: book

chapter:
	$(PYTHON) book/saim/tools/run_chapter.py 1 --check
	$(PYTHON) book/saim/tools/run_chapter.py 2 --check
	$(PYTHON) book/saim/tools/run_chapter.py 3 --check
	$(PYTHON) book/saim/tools/run_chapter.py 4 --check
	$(PYTHON) book/saim/tools/run_chapter.py 5 --check
	$(PYTHON) book/saim/tools/run_chapter.py 6 --check
	$(PYTHON) book/saim/tools/run_chapter.py 7 --check
	$(PYTHON) book/saim/tools/run_chapter.py 8 --check
	$(PYTHON) book/saim/tools/run_chapter.py 9 --check
	$(PYTHON) book/saim/tools/run_chapter.py 10 --check
	$(PYTHON) book/saim/tools/run_chapter.py 11 --check
	$(PYTHON) book/saim/tools/run_chapter.py 12 --check

check: chapter
	$(PYTHON) book/saim/tools/sync_listings.py
	$(PYTHON) -m unittest discover -s tests -v

book:
	$(PYTHON) book/saim/tools/sync_listings.py
	$(PYTHON) scripts/build_book.py

map:
	$(PYTHON) scripts/build_book.py --map

survey-figure:
	$(PYTHON) -m scripts.survey_figure

sources:
	$(PYTHON) scripts/sources.py --extract

overleaf: check
	$(PYTHON) scripts/build_book.py --overleaf

companion: check
	$(PYTHON) scripts/pack_companion.py

verify: check book companion map survey-figure
	$(PYTHON) scripts/build_book.py --overleaf

-include .local.mk
PYTHON ?= python3

.PHONY: all chapter check book sources overleaf companion verify
all: book

chapter:
	$(PYTHON) book/saim/tools/run_chapter.py 1 --check

check: chapter
	$(PYTHON) book/saim/tools/sync_listings.py
	$(PYTHON) -m unittest discover -s tests -v

book:
	$(PYTHON) book/saim/tools/sync_listings.py
	$(PYTHON) scripts/build_book.py

sources:
	$(PYTHON) scripts/sources.py --extract

overleaf: check
	$(PYTHON) scripts/build_book.py --overleaf

companion: check
	$(PYTHON) scripts/pack_companion.py

verify: check book companion
	$(PYTHON) scripts/build_book.py --overleaf

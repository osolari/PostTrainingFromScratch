-include .local.mk
PYTHON ?= python3
LAB_ROOT ?= book/saim
BROWSER_OUT ?= build/browser

.PHONY: all chapter replay check check-labs check-browser book map survey-figure sources overleaf companion verify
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

replay:
	$(PYTHON) reports/C022/replay.py

check: chapter
	$(PYTHON) book/saim/tools/sync_listings.py
	$(PYTHON) -m unittest discover -s tests -v

check-labs:
	@set -e; for test in tests/test_*.js; do node "$$test"; done

# Optional live rendering on macOS. The offline labs themselves need no compiler.
check-browser:
	@for chapter in ch01 ch02 ch03 ch04 ch05 ch06 ch07 ch08 ch09 ch10 ch11 ch12; do \
		set -- "$(LAB_ROOT)/$$chapter"/*.html; \
		if [ "$$#" -ne 1 ] || [ ! -f "$$1" ]; then echo "Expected one lab for $$chapter" >&2; exit 1; fi; \
	done
	mkdir -p "$(BROWSER_OUT)"
	clang -Wno-deprecated-declarations -fobjc-arc -framework WebKit -framework AppKit -framework Foundation tests/browser/webkit.m -o "$(BROWSER_OUT)/webkit"
	"$(BROWSER_OUT)/webkit" "$(BROWSER_OUT)" tests/browser/labs.js "$(LAB_ROOT)"/ch[0-9][0-9]/*.html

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

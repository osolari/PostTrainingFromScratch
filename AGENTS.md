# Working on Post-Training from Scratch

Read [the current status](BOOK_STATUS.md), [book plan](BOOK_PLAN.md) and [source audit](docs/IMPORT.md) first. Check the working tree before editing. The active manuscript starts at `book/saim/latex_book_skeleton/main.tex`. The [chapter guide](book/saim/latex_book_skeleton/authoring/CHAPTER_PRODUCTION_BLUEPRINT.md) describes the writing pattern and evidence checks.

## Develop a chapter

1. Locate its tasks in [the register](book/saim/section_data/section_status.csv). Run `make sources` to read the supplied final survey at `build/sources/survey/`. Use [the import map](docs/import-map.csv) and [source index](docs/survey-index.csv). The earlier PTFS project supplies secondary engineering references. Keep original snapshots and generated reading copies separate from active edits.
2. Work in `book/saim/chNN/01_main-chapter-code/` and run the chapter with `python3 book/saim/tools/run_chapter.py N`, replacing N with the chapter number. Check the arithmetic independently and test the failure case. Preserve original verifier behavior when comparing it to a new evaluator.
3. Review transcripts before adopting them under `book/saim/reference/chNN/`. Refresh the publication copies with `python3 book/saim/tools/sync_listings.py --write`. Edit the original programs and use the copies for TeX listings.
4. Update chapter sources, linked solutions, section status and review notes together. Use `make check` for reader tests and `make verify` for the additional PDF and fresh archive builds. Inspect the rendered pages as well.
5. Keep constructed examples, external findings and training results distinguishable. Identify the starting policy, data, evaluator and budget for every comparison. Record measured results only from runs with traceable artifacts.

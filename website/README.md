# Reading and rebuilding Post-Training from Scratch

[Open the reader](https://solari.stat.berkeley.edu/PostTrainingFromScratch/) · [First experiment](https://solari.stat.berkeley.edu/PostTrainingFromScratch/ch01/1/) · [Exercises and solutions](https://solari.stat.berkeley.edu/PostTrainingFromScratch/practice/)

The reader takes three ideas from *MoE from Scratch* — search across the book, enlarge figures in place and read a program with its recorded output. Start on the home page and switch from **Child only** to **Both readers**. The values come from the log probabilities saved by Program 1.6. Follow the link to the lab to change the learning rate.

Press **/** to search for a phrase or a label such as *Exercise 7.2*. Each section links to its lab, program, transcript and printed pages. The gallery filters by chapter and type. The exercise directory links both ways. Reading progress and theme preferences stay in the browser.

## Build

Start at the root of the repository. Install the book's TeX dependencies described in the [project guide](../README.md) and use a Python environment with the [reader packages](requirements.txt).

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r website/requirements.txt
make PYTHON=python reader
```

This builds the book, methods map and tested companion. MkDocs then builds `output/site/`, checks the result and creates `output/sources/Post-Training-from-Scratch-Reader.zip`. For an existing set of approved downloads, use `make PYTHON=python reader-site`. To preview the offline edition, extract the archive and open `site/index.html`. Keep the rest of the folder beside it. For an HTTP preview, run `python -m http.server --directory output/site 8000` and visit `http://localhost:8000/`.

The [MkDocs hook](reader.py) groups the 438 pages by PDF bookmarks. It uses the [page register](../reports/C024/pages.csv), exercise, source, figure and code indexes. It renders each page and each numbered illustration as a lossless image, restores link positions and includes an expandable text view. Consult the typeset page or PDF for formulas. Text extraction can lose subscripts and multi-line alignment. Copies under `build/reader/` are cached by PDF digest. If the crop or raster settings change, increment the cache version in `reader.py`.

The [theme](theme/) uses the supplied SAIM mark and Computer Modern Unicode fonts with the [SIL Open Font License](theme/assets/fonts/OFL.txt). Styles, fonts, scripts and the search index are local. The site needs no external search service.

## Checks

- `python website/verify.py` checks the exact file inventory, links and anchors, figure and page images, exercise pairs, recorded code and transcripts, lab inputs and approved downloads. Supply an alternate site directory to check a staging copy.
- `make check-reader-browser` tests the home page, a section, a solution set, gallery, labs directory, programs and downloads in macOS WebKit. It checks search, zoom, table filtering, navigation, theme switching, widths and the initial experiment where applicable. Screenshots and results go to `build/browser/reader/`.
- `make check-browser` exercises the 12 labs separately. Both checks use widths of 320, 360, 390, 768, 1024 and 1280 pixels. They run in offscreen WebKit on macOS.
- `python reports/C024/check.py` checks the reviewed PDF inventory after a book build. When repaginating a later edition, regenerate the page and figure registers and update the page totals and boundary checks before publishing.

## GitHub Pages

[PostTrainingFromScratch](https://github.com/osolari/PostTrainingFromScratch) holds both the source and the published site. Work on `main`. GitHub Pages serves the root of the [gh-pages branch](https://github.com/osolari/PostTrainingFromScratch/tree/gh-pages). The public site includes the book PDF, the one-page methods map and the tested lab companion.

For a release, build and review the reader. Use a clean worktree of `gh-pages` from the same repository. Update that worktree with the contents of `output/site/`, including `.nojekyll`. Preserve its Git metadata. Inspect the changes and export the staged tree to an empty directory. Run `python website/verify.py DIRECTORY` from `main` against that export before pushing the reviewed commit to `origin gh-pages`.

After GitHub Pages publishes the commit, run `make check-reader-live` on macOS. It verifies the sitemap, opens all 119 routes and exercises the 12 labs from the HTTPS site. Results and screenshots go to a timestamped directory in `build/browser/live/`. The [review report](../reports/C025/README.md) documents the coverage and fixes.

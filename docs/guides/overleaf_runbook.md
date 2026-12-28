# Sync the book with Overleaf

The [Overleaf project](https://www.overleaf.com/project/6a04db2a4beb0b0205ffa29d) compiles the root `main.tex` with pdfLaTeX and BibTeX. The [registry](../../book/overleaf-projects.tsv) maps the project named `saim` to `book/saim/latex_book_skeleton/`. The sync kit keeps Overleaf history in a local, ignored mirror at `.overleaf/saim/`. GitHub's `main` branch remains the working source.

The initial sync preserved all 70 files of the earlier survey under `original-survey/` in Overleaf. The [exclusions](../../book/saim/latex_book_skeleton/.overleafignore) protect it during sync and keep the local authoring guide, standalone map entry point and build directory out of the book project.

## Set up a new checkout

Use Bash 4.3 or later, Git, rsync, awk and GNU timeout. On macOS, use a current Bash and make sure `timeout` is on the path. Use an existing Git credential helper for git.overleaf.com. Keep tokens out of the project, command line and logs.

```sh
scripts/overleaf_sync.sh doctor
scripts/overleaf_sync.sh init saim
make overleaf-status
```

The installer from the supplied sync kit has already been applied. The script defaults to the `book` directory and uses the registered subpath. Initialization clones the project when no mirror exists.

## Send reviewed changes

1. Check `git status`, then run `make overleaf-preview`. It fetches the Overleaf branch, compares files and shows the proposed transfer without publishing.
2. If the mirror is behind, review the remote edits first. If a file exists only on Overleaf, a push could delete it. Reconcile it or protect it explicitly. If both lists are unusually large, verify the subpath before proceeding.
3. Run `make overleaf-sync` for a reviewed update. It builds and tests the source ZIP, compares the trees, pushes through the mirror and checks status again. A successful sync has zero differences in all three groups and zero commits ahead or behind.

`make overleaf` builds a local ZIP. `make verify` also stays local. Neither publishes or moves edits between the projects. Website changes go through the [reader release process](../../website/README.md).

## Bring edits back from Overleaf

Start with a clean manuscript directory. Run `scripts/overleaf_sync.sh pull saim --dry-run` to review incoming changes and `scripts/overleaf_sync.sh pull saim` to copy them. Inspect `git diff -- book/saim/latex_book_skeleton` and new files before committing. Review deletions separately. Pull preserves local files absent on Overleaf. Run the book checks and inspect the proof before republishing.

See [troubleshooting](overleaf_troubleshooting.md) for interrupted uploads and conflicts.

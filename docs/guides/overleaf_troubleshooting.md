# Overleaf troubleshooting

| Symptom | Check |
| --- | --- |
| Authentication fails | Run `scripts/overleaf_sync.sh doctor`. Verify project access and the credential helper for git.overleaf.com. Keep secrets out of the registry. |
| Hundreds of additions and deletions | Confirm that the registry maps `saim` to `latex_book_skeleton` under `book/saim/`. Both roots should contain the book's `main.tex`, `chapters/` and `shared/`. |
| Remote changes block a push | Inspect `git -C .overleaf/saim log --oneline HEAD..origin/main` and `git -C .overleaf/saim diff HEAD origin/main`. Resolve any local changes, then preview the pull. |
| Upload stops or times out | Run `make overleaf-status` once the server is idle. Large uploads can finish on the server after a client timeout. The sync script recognizes identical complete Git trees even when the server records a different commit. |
| The server reports another operation in progress | Let the previous transfer finish before fetching again. For large updates, set `OVERLEAF_NET_TIMEOUT` in seconds. The default is 900. |
| Clean comparison but the mirror is ahead | Compare the mirror with its remote tracking branch. After confirming the pending commit belongs to the reviewed update, rerun the preview and push. |
| A push would delete files | Review every remote-only file. The mirror uses rsync with deletion on push. The earlier survey is protected by the root exclusion in `.overleafignore`. |
| Overleaf shows the survey | Select the book's root `main.tex`. The archival copy lives at `original-survey/main.tex`. |

To investigate divergent changes, first save a copy of the mirror and its uncommitted files. The pull command refuses to discard unpublished commits. Do not force a push to resolve a disagreement between manuscripts.

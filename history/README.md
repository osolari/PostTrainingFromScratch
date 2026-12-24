# Source inventory

The [supplied survey](PostTraining_Survey_Report_CLAUDE_BASED_FINAL_source.zip) is the scientific source for *Post-Training from Scratch*. The original ZIP contains two editions. Use the directory whose name ends in `CLAUDE_BASED_FINAL_source`. Its introduction and Appendix E differ from the sibling `CLAUDE_NEWEST_FINAL_source` edition, which contains the only compiled survey PDF in the ZIP. The shared bibliography and chart images are identical across these editions.

Run `make sources` from the repository root to verify all three checksums and extract reading copies of the selected survey into `build/sources/survey/` and the earlier engineering project into `build/sources/ptfs/`. Extraction leaves existing files alone and stops on edited files. The [active book](../book/saim/latex_book_skeleton/main.tex) is separate. See the [migration decisions](../docs/IMPORT.md) and [survey index](../docs/survey-index.csv).

| Source | Scope | SHA-256 |
| --- | --- | --- |
| [Survey](PostTraining_Survey_Report_CLAUDE_BASED_FINAL_source.zip) | Original archive supplied by the author, with both editions intact. The selected directory contains 46 files. | `6ceba4b6c7d38b5f26a04058f20b54f5e3fd680dfc81be4fa2b9bea096b0d4d3` |
| [PTFS](ptfs-da41a4f.zip) | All 282 tracked files at Git revision `da41a4f1ccb0976b6fc8ed3ae616a1c68b8fa954`, exported with `git archive --format=zip --prefix=ptfs/`. No repository settings, untracked files or model caches. | `6abdd173516612e6f2ad86da30b72590addb813b9587aedda77bd8ca9550a0b5` |
| [Supplied SAIM book](SAIM_book_template_v1.2_1.zip) | Original v1.2 template with its sample content. The book retains the SAIM layout, typography, branding and shared components. | `7941f36b94cd7db36bff0cdb7daa45abb9c425ac22b71fcca0d82629131f8078` |

The original PTFS checkout has two earlier inputs under its ignored `archive/` directory. They remain recovery sources in that project.

| Earlier input | SHA-256 |
| --- | --- |
| `Post_Training_Unified_Framework_Hands_On_Source.zip` | `121f302e5a37bb8841499e00c0d5647d0964d4d9a885e03b11ff92b3f5fb4a92` |
| `MiniPostTrain_Book_Companion_Code.zip` | `5994d87e40656be5bd49b309288d58668e27b663351f07ccbacc2cd7dc251864` |

The local **MoE Models from Scratch** C032 review at Git base `4e8b491` informed the folder layout, reader sequence, review checkpoints and release separation. No MoE model, dataset, transcript or measurement is an input here.

PTFS source code carries its original [license](../src/ptfs/LICENSE) and [notice](../src/ptfs/NOTICE.md). Treat rights to the manuscript, design assets and any future datasets and weights separately. The local Overleaf bundle contains only manuscript inputs and listing copies.

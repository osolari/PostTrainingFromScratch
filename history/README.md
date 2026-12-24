# Source inventory

These two archives preserve the inputs to checkpoint C001. Run `make sources` at the repository root to verify them and expand the old manuscript and code into `build/sources/ptfs/`. That copy is for reading. The active manuscript lives in [book/saim/latex_book_skeleton](../book/saim/latex_book_skeleton).

| Source | Scope | SHA-256 |
| --- | --- | --- |
| [PTFS](ptfs-da41a4f.zip) | All 282 tracked files at Git revision `da41a4f1ccb0976b6fc8ed3ae616a1c68b8fa954`, exported with `git archive --format=zip --prefix=ptfs/`. No repository settings, untracked files or model caches. | `6abdd173516612e6f2ad86da30b72590addb813b9587aedda77bd8ca9550a0b5` |
| [Supplied SAIM book](SAIM_book_template_v1.2_1.zip) | The original v1.2 ZIP including sample content. The active book uses its renderer, identity registry, people, branding and component files. | `7941f36b94cd7db36bff0cdb7daa45abb9c425ac22b71fcca0d82629131f8078` |

The original PTFS checkout has two earlier inputs under its ignored `archive/` directory. Keep those as recovery sources in the original project. Read the later tracked manuscript first.

| Earlier input | SHA-256 |
| --- | --- |
| `Post_Training_Unified_Framework_Hands_On_Source.zip` | `121f302e5a37bb8841499e00c0d5647d0964d4d9a885e03b11ff92b3f5fb4a92` |
| `MiniPostTrain_Book_Companion_Code.zip` | `5994d87e40656be5bd49b309288d58668e27b663351f07ccbacc2cd7dc251864` |

The earlier project conversation *Proofreading and Review Request* describes a May survey revision, `PostTraining_Survey_Report_CLAUDE_BASED_FINAL_source.zip`. Its attachment was unavailable in this workspace. Use that discussion as an editorial reference. If the ZIP resurfaces, compare its diagrams, proofs and method descriptions with the July PTFS survey before importing any unique material. Do not infer identity from similar titles.

The local **MoE Models from Scratch** C032 review at Git base `4e8b491` informed the folder layout, reader sequence, review checkpoints and release separation. No MoE model, dataset, transcript or measurement is an input here.

PTFS source code carries its original [license](../src/ptfs/LICENSE) and [notice](../src/ptfs/NOTICE.md). Treat rights to the manuscript, design assets and any future datasets and weights separately. The local Overleaf bundle contains only manuscript inputs and listing copies.

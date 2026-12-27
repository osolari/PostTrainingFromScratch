# Book status

**C003 · Reviewed introduction and Chapter 1 · Local draft**

The reading edition uses the supplied final survey and the original SAIM Technical Book v1.2 design. The preface, introduction and Chapter 1 assume fluency in probability, statistical inference and linear algebra. The original archives remain intact.

| Area | Ready | Remaining |
| --- | --- | --- |
| Manuscript | Preface, technical introduction, Chapter 1, 11 figures, 3 tables, 15 linked solutions and 23 references | Chapters 2–12 and remaining appendices |
| Companion | Six standard-library programs, reference transcripts, an offline interactive exercise and an optional PyTorch cross-check | 66 section tasks |
| Scientific source | 46 files mapped, 936 source locations indexed in the selected survey edition | Adapt each item alongside its chapter and check figure provenance |
| Evidence | Three-line corpus, two update directions, four step sizes, block restoration, exact slopes and curvature checks | Held-out generalization, supervised parent checkpoint and downstream experiments |
| Review | PDF, Overleaf source, tiny lab, standalone method map and separate survey source with revised Figure 1 | Author review and subsequent editions |

The next chapter follows the survey's Section 4 and Appendix E.2. Carry forward the tested sequence likelihood and first reproduce the six targets in a masked batch. Extend the example to role markers, unequal lengths, padding and truncation. Compare token and sequence weighting. Establish adapter identity and checkpoint replay before comparing full and low-rank training.

See the [book plan](BOOK_PLAN.md), [section register](book/saim/section_data/section_status.csv), [migration notes](docs/IMPORT.md) and [C003 review](reports/C003/README.md).

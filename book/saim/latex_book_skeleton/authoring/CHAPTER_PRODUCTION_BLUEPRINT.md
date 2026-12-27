# Writing a chapter

Start from the [book plan](../../../../BOOK_PLAN.md), [section register](../../section_data/section_status.csv) and [source map](../../../../docs/import-map.csv). Use the earlier MoE project's production pattern of a chapter promise, six working steps, numerical checks and an independent review. [Chapter 1](../chapters/ch01/chapter.tex) shows the intended scale of an introductory example. Later chapters can take more space for derivations and experiments.

## Keeping the experiment small

Chapter 1 uses only three five-word sentences. Its required path needs Python alone. Keep one question, one intervention and a visible control at the heart of later examples. Use a CPU for the main calculation. Introduce tensors by matching the small calculation before scaling up. Separate any optional model or teacher downloads from the required path, and keep measured results for a particular scale attached to that scale.

The technical introduction and Chapter 1 follow the supplied final survey. Read the source in compiled order with the [survey index](../../../../docs/survey-index.csv). Use the older PTFS snapshot for engineering comparisons only. Keep the survey's numbering. Distinguish the four learning routes from the sources of demonstrations and labels. Trace selection, credit assignment, parameterization and optimization separately. Keep essential proofs and numerical examples in the body. Each chapter has fifteen linked exercises with worked answers.

## Mathematical and visual review

Assume a reader comfortable with probability, statistical inference and linear algebra. State what is fixed, which variables are sampled, and under which distribution each expectation is taken. State support conditions before taking ratios. Distinguish an optimum over distributions from one reachable by the model. For a local derivative, supply a bound or a separate measurement before making a claim about a finite step. Identify invariances and directions the observations cannot determine.

Use figures to answer a question. Show where a gradient flows, what cancels, or which condition an apparent success violates. Distinguish data from parameter transfers and selection from training. Label scales, controls, budgets and tie rules in the graphic or caption. Trace a measured point to a transcript, a constructed point to a calculation and an external result to its source version. Check the labels and paths at reading size.

## The six steps

Give each step a question and a runnable program. Open the chapter by recalling the last working program, naming the single change and predicting a failure a reader could see. Define the data record before the equation. Name every axis, unit, policy and denominator. Derive the essential result with numbers small enough to inspect, then connect it to a code excerpt, output and diagnostic.

Use \(x\) for the prompt and \(y\) for a response. Distinguish an individual token from a whole reply. Identify the policy that collected a sample, the frozen reference and the current trainable policy separately. Specify whether a loss averages tokens, sequences or groups. Explain every omitted term, boundary case and gradient stop.

Close by naming what the next chapter can reuse. Include exercises in calculation, diagnosis and implementation. Follow each chapter’s exercises with its own unboxed worked answers in the same order. End each exercise with `\solutionlink{key}`. Use `\workedanswer{key}` to reuse the title and page of `ex:key` and keep links in both directions. Keep editorial decisions and future work in review notes.

## Keep the source consistent

- Start with `chapters/chNN/chapter.tex`. Each section has its own file in `sections/`. Put reusable TikZ figures and tables under `shared/`. Keep captions short in the visual index.
- Run `book/saim/chNN/01_main-chapter-code/step_*.py` through the runner at the repository root. Use full precision for comparisons and round at display time. Compare at least one worked result to an independent calculation.
- Save reviewed stdout in `book/saim/reference/chNN/`. Use `python3 book/saim/tools/sync_listings.py --write` to refresh the standalone LaTeX copies. Reference the appropriate line range directly. Review changes to line numbers.
- Use `project.tex` and `people.tex` for identity. Preserve the SAIM style, palette, typography, logos and shared components. Add each developed chapter to `main.tex` in reading order. Build the reading edition without editorial placeholders.
- Keep the scope in [BOOK_PARAMETERS.json](BOOK_PARAMETERS.json) consistent with chapter inputs, the register and tests. Store run logs under ignored directories. Promote reviewed records deliberately.

## How much evidence supports the claim?

Use the template's illustrative tag for constructed examples and synthetic tag for generated data. Mark measurements only when a real run and raw records exist. Identify a reproduced result by original source and independent run. For external claims, cite the original paper beside the claim and identify any setup difference. A planned figure belongs in the import notes until data exist.

Before review, run `make verify`. Read the actual PDF for heading placement, figure labels, code breaks, exercise links, references and unused space. Reproduce the chapter in a clean checkout. Record the scope, evidence and remaining problems in a new local checkpoint report.

# Trace a result back to its inputs

To check the Chapter 12 comparison using the saved checkpoints, run this from the repository root or the extracted companion archive.

```sh
python3 book/saim/tools/run_chapter.py 12 --check --record build/ch12
```

The runner still writes six fresh transcripts under `book/saim/runs/` and compares their bytes with the reviewed copies. The optional `--record` adds two files under `build/ch12/`. It leaves the program output unchanged.

- `manifest.json` lists the policy, seed design, budget and evaluator for the chapter comparison. Each step identifies the program, its direct data inputs and its outputs by path and SHA-256. Paths use `book/saim/` as the root. A transcript's name identifies its reviewed counterpart. Its digest comes from the new run.
- `environment.json` records the local Python implementation and version, operating system, start and end times in UTC, and digest of the finished manifest. This keeps the manifest independent of the machine and clock.

A `chapter_check` compares transcripts. A `chapter_run` omits that check. Both use saved parent files. Only a complete `verified_book_replay` qualifies as evidence for the reader release.

## Rebuild the chain

Use the full repository for this check. The replay starts in a fresh directory with the 72 programs and one external data file, the two [recorded Chapter 10 ballots](../book/saim/reference/ch10/judges.json). It makes no judge calls. It regenerates 20 data files, compares them and all 72 transcripts byte for byte, and checks that restarting PPO and student training reproduces the uninterrupted runs.

```sh
python3 reports/C022/replay.py --record build/replay
```

The equivalent Make target is `make replay-record`. Running with no `--record` option retains the original replay checks. To inspect the verified inputs and outputs for the direct preference fit, run the following from the repository root.

```sh
python3 - <<'PY'
from book.saim.tools.run_record import validate_replay

run = validate_replay("build/replay")
steps = {step["id"]: step for step in run["steps"]}
for key in ("2.6", "5.5", "6.4", "6.6", "8.6"):
    step = steps[key]
    print(key, step["program"])
    for role in ("parents", "outputs"):
        for name, digest in step[role].items():
            print(" ", role, digest, name)
PY
```

Look for the digest of `reference/ch02/sft_parent.json`. Step 2.6 writes it. Steps 5.5, 6.4 and 8.6 start from it, then use different feedback.

| Step | How to read the inputs |
| --- | --- |
| 5.5 | PPO reads the learned reward and the exact control values. |
| 6.4 | The DPO fit uses the fixed preference pairs defined in the programs. Its only data file is the SFT parent. |
| 6.6 | The comparison adds the PPO checkpoint, study runs, reward and control values. Those inputs support evaluation. |
| 8.6 | The reward swap reads the Chapter 7 group study to check the learned arm. Strict verification is implemented in code. |

The `parents` field covers files read from `reference/`, including reads at import time. Constructed votes and deterministic rules defined in code are covered by program hashes. Each `evaluator_version` hashes the ordered map of program names and digests through that chapter, since later evaluators import earlier functions. The chapter protocol describes the main comparison. The linked source gives exact settings for smaller examples.

## Interpret a failed check

The [validator](../book/saim/tools/run_record.py) compares the complete record against the [program and transcript inventory](../reports/C022/programs.csv), the [chapter register](../book/saim/section_data/section_status.csv), and the reviewed data digests in `APPROVED`. A newer checkpoint has no priority. A changed parent, reordered step, missing source, different evidence class, or absent or mismatched environment file raises `ValueError`. These checks establish agreement with the reviewed files. They do not authenticate who ran the experiment or turn constructed comparisons into independent observations.

Use one writer per record directory. A new attempt marks the current record `running` before any training starts. A caught error leaves it `failed`, and Ctrl-C leaves it `interrupted`. A hard stop may leave it `running`. None of these states can pass validation. Rerunning the command saves an unfinished or failed attempt under `history/` first. A successful rerun of unchanged sources and results produces the same manifest bytes.

If a check fails, inspect the reported step and compare the identified bytes against the reviewed inputs. Keep experimental changes separate. Update the approved digests only after reviewing an intentional change and rebuilding the affected results.

## Platform checks

The reviewed full-precision checkpoints were generated on Apple silicon with macOS. The tested interpreter for the reader release is CPython 3.12. A run can reproduce every printed digit while differing in the last bits of serialized floating-point values. If the replay stops on `ch05/ppo.json`, run `python3 reports/C027/check_ppo.py`. The diagnostic compares the logit and value vectors separately, checks metadata, and requires an identical restart on the current platform. It reports numerical differences without changing the checkpoint or creating a release record. The exact replay and approval conditions remain in force.

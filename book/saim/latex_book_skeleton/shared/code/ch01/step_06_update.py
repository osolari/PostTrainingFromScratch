"""One demonstration, one step. Inspect both tags and a third text."""
from step_01_model import ICE, PLAIN, TECH, greedy, pretrain
from step_02_score import score
from step_03_records import DEMO, REVERSE
from step_04_gradient import gradient, apply
from step_05_audience import margins, report


def train(base, examples, rate=1.0):
    examples = tuple(examples)
    if not examples:
        raise ValueError("Empty demonstration batch")
    grads = [gradient(base, *record) for record in examples]
    mean = {r: {w: sum(g[r][w] for g in grads) / len(grads)
                for w in row} for r, row in base.items()}
    return apply(base, mean, rate)


if __name__ == "__main__":
    base = pretrain()
    one = train(base, [DEMO])
    both = train(base, [DEMO, REVERSE[:2]])
    print("                child  student      gap")
    for name, model in [("base", base), ("one demo", one),
                        ("two demos", both)]:
        report(name, model)
    print("batch   tag          plain     tech      ice  first")
    for i, model in enumerate((base, one, both)):
        for a in ("child", "student"):
            values = [score(model, a, t) for t in (PLAIN, TECH, ICE)]
            first = greedy(model, a).split()[0]
            line = " ".join(f"{v:8.4f}" for v in values)
            print(f"{i:5}   {a:8}  {line}  {first}")

    # Restore one block at a time to its pretrained value.
    shared = {**one, "child": base["child"]}
    tag = {**base, "child": one["child"]}
    print("                child  student      gap")
    report("shared only", shared)
    report("tag only", tag)
    report("half step", train(base, [DEMO], rate=0.5))

    # Each point is one fresh update, never a sequence of steps.
    print("rate       c(1)      s(1)      c(2)      s(2)")
    for rate in (0.25, 0.50, 0.75, 1.00):
        single = train(base, [DEMO], rate)
        paired = train(base, [DEMO, REVERSE[:2]], rate)
        values = margins(single) + margins(paired)
        print(f"{rate:.2f} " + " ".join(f"{v:9.6f}" for v in values))

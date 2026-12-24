// Optional cross-check. Run with node tests/test_sky.js from the repository root.
const assert = require("node:assert/strict");
const {execFileSync} = require("node:child_process");
const {readFileSync} = require("node:fs");
const {join} = require("node:path");
const vm = require("node:vm");

const dir = join(__dirname, "../book/saim/ch01");
const html = readFileSync(join(dir, "sky.html"), "utf8");
const model = html.match(/<script id="model">([\s\S]*?)<\/script>/)[1];
const lab = vm.runInNewContext(model + "\n({tags, sentences, train, greedy, score})");
const reference = JSON.parse(execFileSync(process.env.PYTHON || "python3", ["-B", "-c", `
import json
from step_06_update import DEMO, REVERSE, pretrain, train, greedy, score, PLAIN, TECH, ICE

training = {"none": [], "child": [DEMO], "student": [REVERSE[:2]],
            "both": [DEMO, REVERSE[:2]]}
rows = []
for name, demos in training.items():
    for step in range(41):
        rate = step / 20
        base = pretrain()
        model = train(base, demos, rate) if demos else base
        for tag in ("child", "student"):
            rows.append([name, rate, tag, greedy(model, tag),
                         [score(model, tag, s) for s in (PLAIN, TECH, ICE)]])
print(json.dumps(rows))
`], {cwd: join(dir, "01_main-chapter-code"), encoding: "utf8"}));

for (const [batch, rate, tag, text, scores] of reference) {
  const weights = lab.train(batch, rate);
  const label = [batch, rate, tag].join(" ");
  assert.equal(lab.greedy(weights, tag), text, label);
  lab.sentences.forEach((sentence, i) => {
    const logp = lab.score(weights, tag, sentence);
    assert.ok(Math.abs(logp - scores[i]) < 1e-12, label + " " + sentence);
    assert.ok(Math.exp(logp) <= 0.40, "Probability exceeds chart range");
  });
}
console.log("Checked 4 training choices × 41 step sizes × 2 tags against the Python chapter.");

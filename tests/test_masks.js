// Optional cross-check. Run with node tests/test_masks.js from the repository root.
const assert = require("node:assert/strict");
const {execFileSync} = require("node:child_process");
const {readFileSync} = require("node:fs");
const {join} = require("node:path");
const vm = require("node:vm");

const dir = join(__dirname, "../book/saim/ch02");
const html = readFileSync(join(dir, "masks.html"), "utf8");
const model = html.match(/<script id="model">([\s\S]*?)<\/script>/)[1];
const lab = vm.runInNewContext(model + "\n({experiment, names, probability})");
const expected = JSON.parse(execFileSync(process.env.PYTHON || "python3", ["-B", "-c", `
import json
from step_01_dialogues import CHILD, SHORT
from step_02_masks import batch, shift, serialize, IGNORE
from step_03_loss import count, objective, distribution, pretrain, VOCAB

base = pretrain()
rows = batch(CHILD, SHORT)
data = dict(words=VOCAB[:-1], rows=[[(s.input_id, s.label) for s in row] for row in rows],
            counts=[count(row) for row in rows],
            totals=[count(row)*objective(base, [row])[0] for row in rows])
for s in rows[0]:
    if s.label != IGNORE:
        data[str(s.input_id)] = list(distribution(base, s.audience, s.prev).values())
for method in ("token", "record"):
    loss, gradient = objective(base, rows, method)
    data[method] = [loss, gradient["light"]["around"]]
for name, limit in [("cut",9), ("prompt",5)]:
    try:
        shift(CHILD, limit)
    except ValueError as error:
        data[name] = [str(error), serialize(CHILD)[0][:limit]]
print(json.dumps(data))
`], {cwd: join(dir, "01_main-chapter-code"), encoding:"utf8"}));

const plain = x => JSON.parse(JSON.stringify(x));
const near = (a, b) => assert.ok(Math.abs(a - b) < 1e-12, a + " vs " + b);
assert.deepEqual(plain(lab.names.slice(0, 15)), expected.words);
for (const [input, target] of expected.rows[0]) {
  if (target >= 0) expected[input].forEach((p, j) => near(lab.probability(input, j), p));
}
for (const method of ["token", "record"]) {
  const result = lab.experiment("short", method);
  assert.deepEqual(plain(result.rows.map(r => r.map(s => [s.input, s.target]))), expected.rows);
  assert.deepEqual(plain(result.counts), expected.counts);
  result.totals.forEach((v,i) => near(v, expected.totals[i]));
  assert.deepEqual(plain(result.denominators), method === "token" ? [11,11] : [12,10]);
  near(result.loss, expected[method][0]);
  near(result.gradient, expected[method][1]);
  for (const failure of ["cut", "prompt"]) {
    const rejected = lab.experiment(failure, method);
    assert.equal(rejected.error, expected[failure][0]);
    assert.deepEqual(plain(rejected.rows[1].map(s => s.input)), expected[failure][1]);
    assert.equal(rejected.rows[1].at(-1).target, null);
    assert.equal(rejected.loss, undefined);
    assert.equal(rejected.gradient, undefined);
  }
}
console.log("Checked shifted labels, probabilities, both loss reductions and both truncation failures against Python.");

// Exercise the small set of DOM updates without a browser dependency.
const choices = {example:"short", reduction:"token"};
const results = {classList:{toggle(name, value) { this[name] = value; }}};
const nodes = {weighting:{}, strips:{}, results};
const document = {
  getElementById(id) { return nodes[id]; },
  querySelector(selector) { return {value:choices[selector.includes("example") ? "example" : "reduction"]}; },
  querySelectorAll() { return []; }
};
const ui = html.match(/<script>\s*([\s\S]*?)<\/script>/)[1];
const render = vm.runInNewContext(model + "\n" + ui + "\nrender", {document});
for (const reduction of ["token", "record"]) {
  for (const example of ["short", "cut", "prompt", "short"]) {
    Object.assign(choices, {example, reduction});
    render();
    assert.equal(nodes.weighting.disabled, example !== "short");
    assert.equal(results.classList.alert, example !== "short");
    if (example === "short") {
      assert.ok(nodes.strips.innerHTML.includes("6 targets"));
      assert.ok(nodes.strips.innerHTML.includes("5 targets"));
      assert.ok(nodes.strips.innerHTML.includes("Input pad, ID 21. Target ignored."));
      assert.ok(nodes.strips.innerHTML.includes("Input light, ID 3. Target stop, ID 15."));
      const [loss, derivative] = expected[reduction];
      assert.ok(results.innerHTML.includes(loss.toFixed(6)));
      assert.ok(results.innerHTML.includes(derivative.toFixed(8)));
    } else {
      assert.ok(results.innerHTML.includes(expected[example][0]));
      assert.ok(!results.innerHTML.includes("Mean loss"));
    }
  }
}
console.log("Checked accepted, rejected and restored displays for both weightings.");

// Run with node tests/test_selection.js from the repository root.
const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const {execFileSync} = require("node:child_process");
const {join} = require("node:path");
const vm = require("node:vm");

const dir = join(__dirname, "../book/saim/ch03");
const html = readFileSync(join(dir,"selection.html"),"utf8");
const model = html.match(/<script id="model">([\s\S]*?)<\/script>/)[1];
const ui = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const lab = vm.runInNewContext(model+"\n({replies, scores, select, policy, mass, proposal})");
const expected = JSON.parse(execFileSync(process.env.PYTHON || "python3", ["-B", "-c", `
import json
from math import exp
from step_01_votes import menu, parent, score, TAGS
from step_03_head import reward
from step_04_reverse import frozen
from step_05_audit import guarded
from step_06_select import proposal, selected
sft, w = parent(), frozen()
def curve(tag, rule):
    scores = [rule(w, tag, y) for y in menu(tag)]
    q = proposal(sft, tag)
    return [selected(q, scores, n) for n in range(1, 65)]
print(json.dumps({tag: dict(text=menu(tag), p=[exp(score(sft, tag, y)) for y in menu(tag)],
                           r=[reward(w, tag, y) for y in menu(tag)],
                           count=curve(tag, reward), guard=curve(tag, guarded)) for tag in TAGS}))
`], {cwd:join(dir,"01_main-chapter-code"), encoding:"utf8"}));

const near = (a,b) => assert.ok(Math.abs(a-b)<1e-12,a+" vs "+b);
const sum = x => x.reduce((a,b)=>a+b,0);
// Independent recursion. Keep the previous winner if the next draw ties it.
function extend(winners, draws, scores) {
  const out = [0,0,0,0];
  winners.forEach((p,i) => draws.forEach((q,j) => {
    out[scores[j] > scores[i] ? j : i] += p*q;
  }));
  return out;
}
for (const [tag,{text,p,r}] of Object.entries(expected)) {
  assert.deepEqual([...lab.replies(tag)],text);
  near(lab.mass,sum(p));
  const q = p.map(x=>x/sum(p));
  for (let j=0;j<4;j++) {
    near(lab.policy[j],p[j]);
    near(lab.proposal[j],q[j]);
  }
  for (const name of ["count","guard"]) {
    const scores = lab.scores(text,name==="guard");
    const reference = name==="count" ? r : [r[0],r[1],r[2],0];
    reference.forEach((x,j)=>near(scores[j],x));
    let winners = q;
    for (let n=1;n<=64;n++) {
      const actual = lab.select(n)[name];
      near(sum(actual),1);
      actual.forEach((x,j)=>{
        near(x,winners[j]);
        near(x,expected[tag][name][n-1][j]);
      });
      winners = extend(winners,q,reference);
    }
  }
}
console.log("Checked both readers, Chapter 2 path probabilities, fitted scores and 64 budgets per scorer.");

// Check the actual control callbacks, text, graph and bar values offline.
const ids = [...html.matchAll(/ id="([^"]+)"/g)].map(m=>m[1]);
const listener = {addEventListener(event,fn) { this[event] = fn; }};
const nodes = Object.fromEntries(ids.map(id=>[id,{...listener}]));
nodes.budget.value = html.match(/value="(\d+)" id="budget"/)[1];
const tag = {value:"child",...listener};
const buttons = [...html.matchAll(/<button type="button">(\d+)<\/button>/g)].map(m=>({
  textContent:m[1], ...listener, setAttribute(k,v) { this[k]=v; }
}));
const document = {
  getElementById(id) { return nodes[id]; },
  querySelector() { return tag; },
  querySelectorAll(selector) { return selector==="button" ? buttons : [nodes.budget,tag]; }
};
vm.runInNewContext(model+"\n"+ui,{document});
assert.deepEqual(buttons.map(b=>Number(b.textContent)),[1,2,4,5,8,16,32,64]);
assert.equal(nodes.budget.value,"5");
assert.equal(nodes.success.innerHTML,"89.84%");
assert.equal(nodes.guarded.innerHTML,"97.82%");
assert.equal(buttons.find(btn=>btn.textContent==="5")["aria-pressed"],"true");
for (const btn of buttons) {
  btn.click();
  assert.equal(btn["aria-pressed"],"true");
  assert.equal(nodes.budget.value,btn.textContent);
  assert.equal(nodes.n.textContent,"N = "+btn.textContent);
}
assert.equal(nodes.success.innerHTML,"32.71%");
assert.equal(nodes.guarded.innerHTML,"&gt;99.99%");
assert.ok(nodes.table.innerHTML.includes("<strong>Air</strong> Air spreads"));
tag.value = "student";
tag.input();
assert.ok(nodes.table.innerHTML.includes("<strong>Rayleigh</strong> Rayleigh scattering"));
assert.equal(nodes.success.innerHTML,"32.71%");
nodes.budget.value = "5";
nodes.budget.input();
assert.equal(nodes.success.innerHTML,"89.84%");
assert.equal(nodes.guarded.innerHTML,"97.82%");
assert.deepEqual(buttons.filter(btn=>btn["aria-pressed"]==="true").map(b=>b.textContent),["5"]);
nodes.budget.value = "6";
nodes.budget.input();
assert.ok(buttons.every(btn=>btn["aria-pressed"]==="false"));
assert.equal(nodes.chart.innerHTML.match(/<polyline/g).length,2);
assert.equal(nodes.table.innerHTML.match(/class="track"/g).length,8);
assert.ok(!/NaN|undefined|Infinity/.test(nodes.table.innerHTML+nodes.chart.innerHTML));
console.log("Checked preset buttons, slider, reader switch and output displays.");

// Run with node tests/test_control.js. No dependencies or browser required.
const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const {join} = require("node:path");
const vm = require("node:vm");

const read = file => readFileSync(join(__dirname, "../book/saim",file),"utf8");
const html = read("ch04/control.html");
const model = html.match(/<script id="model">([\s\S]*?)<\/script>/)[1];
const ui = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const lab = vm.runInNewContext(model+"\n({raw,mass,q,replies,branches,solve})");
const sft = JSON.parse(read("reference/ch02/sft_parent.json"));
const head = JSON.parse(read("reference/ch03/reward.json"));
const sum = xs => xs.reduce((a,b)=>a+b,0);
const close = (a,b) => assert.ok(Math.abs(a-b)<1e-12,a+" vs "+b);
assert.equal(sft.step,4);
assert.deepEqual(head.features,["matched_count","other_count"]);

// Compute paths directly from the two stored tables, including the stop.
function path(tag,text) {
  const row = token => sft.weights[sft.rows.indexOf(token)];
  let previous = "<start>", result = 1;
  for (const word of [...text.split(" "),"<end>"]) {
    const weights = row(previous).map((w,j)=>Math.exp(w+row(tag)[j]));
    result *= weights[sft.tokens.indexOf(word)]/sum(weights);
    previous = word;
  }
  return result;
}
function checkTree(p) {
  const [first,other,ice,next,echo] = lab.branches(p);
  close(first+other+ice,1);
  close(next+echo,1);
  [first*next,other,ice,first*echo].forEach((x,j)=>close(x,p[j]));
}
for (const tag of ["child","student"]) {
  const rows = head.rows.filter(row=>row.tag===tag);
  const m = rows[0].left, o = rows[0].right, i = rows[1].right;
  const texts = [m,o,i,m.split(" ")[0]+" "+m];
  assert.deepEqual([...lab.replies(tag)],texts);
  const raw = texts.map(text=>path(tag,text));
  close(sum(raw),lab.mass);
  raw.forEach((v,j)=>close(v,lab.raw[j]));
  const q = raw.map(v=>v/sum(raw));
  q.forEach((v,j)=>close(v,lab.q[j]));
  checkTree(q);
  for (const rule of ["count","exact"]) {
    const scores = texts.map(text=>rule==="count" ?
      sum([m,o].map((t,j)=>head.weights[j]*text.split(" ").filter(w=>w===t.split(" ")[0]).length)) :
      Number(text===m));
    let priorKL = Infinity;
    for (let n=10;n<=800;n++) {
      const beta = n/100;
      const {p,r,reward,kl,objective} = lab.solve(beta,rule);
      r.forEach((x,j)=>close(x,scores[j]));
      assert.ok(p.every(x=>x>0));
      close(sum(p),1);
      checkTree(p);
      // First-order conditions imply a common constant across all leaves.
      p.forEach((x,j)=>close(scores[j]-beta*Math.log(x/q[j]),objective));
      close(reward,sum(p.map((x,j)=>x*scores[j])));
      close(kl,sum(p.map((x,j)=>x*Math.log(x/q[j]))));
      close(objective,reward-beta*kl);
      assert.ok(kl>=0 && kl<=priorKL);
      priorKL = kl;
    }
  }
}
for (const beta of [0,-1,NaN,Infinity]) assert.throws(()=>lab.solve(beta,"count"),/positive/);
const crossover = head.weights[0]/Math.log(lab.q[0]/lab.q[3]);
const tie = lab.solve(crossover,"count").p;
close(tie[0],tie[3]);
console.log("Checked both checkpoints, branch products and optimality at 791 penalty values for both readers and rewards.");

// Exercise the event handlers of the self-contained page.
const ids = [...html.matchAll(/ id="([^"]+)"/g)].map(m=>m[1]);
assert.equal(ids.length,new Set(ids).size);
const nodes = Object.fromEntries(ids.map(id=>[id,{addEventListener(event,fn){ this[event]=fn; }}]));
const document = {getElementById(id){ return nodes[id]; }};
nodes.beta.value = "1";
nodes.reader.value = "child";
nodes.rule.value = "count";
vm.runInNewContext(model+"\n"+ui,{document});
const initial = nodes.tree.innerHTML;
assert.equal(nodes.mass.textContent,"4.96%");
assert.equal(nodes.match.textContent,"70.15%");
assert.equal(nodes.kl.textContent,"0.3138");
assert.match(nodes.finding.textContent,/Air.+83.77%.+16.26%/);
assert.match(nodes.feasibility.textContent,/bigram could also/);
assert.match(nodes.objective.innerHTML,/1\.5205/);
assert.equal(initial.match(/class="branch"/g).length,5);
assert.equal(initial.match(/class="leaf /g).length,4);
assert.equal(initial.match(/class="track"/g).length,8);
assert.match(initial,/<mark>Air<\/mark> Air spreads/);
nodes.beta.value = "0.50";
nodes.beta.input();
assert.equal(nodes.match.textContent,"44.76%");
assert.match(nodes.finding.textContent,/96.91%.+53.81%/);
assert.match(nodes.feasibility.textContent,/bigram cannot/);
assert.match(nodes.objective.innerHTML,/1\.8808/);
nodes.reader.value = "student";
nodes.reader.input();
assert.match(nodes.tree.innerHTML,/<mark>Rayleigh<\/mark> Rayleigh scattering/);
assert.match(nodes.product.innerHTML,/Rayleigh.+scattering/);
nodes.rule.value = "exact";
nodes.rule.input();
assert.match(nodes.ruleText.textContent,/demonstration/);
assert.match(nodes.feasibility.textContent,/bigram could also/);
assert.equal(nodes.match.textContent,"89.47%");
assert.equal(nodes.match.textContent,(100*lab.solve(.5,"exact").p[0]).toFixed(2)+"%");
for (const beta of ["0.10","8"]) {
  nodes.beta.value=beta;
  nodes.beta.input();
  assert.ok(!/NaN|Infinity|undefined/.test(JSON.stringify(nodes)));
}
nodes.reset.click();
assert.equal(nodes.reader.value,"child");
assert.equal(nodes.rule.value,"count");
assert.equal(nodes.setting.textContent,"1.00");
assert.equal(nodes.tree.innerHTML,initial);
console.log("Checked slider, audience, reward rule, displayed probabilities and reset.");

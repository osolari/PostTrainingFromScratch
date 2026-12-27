// Run node tests/test_coverage.js. This checks the offline Chapter 6 lab.
const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const {join} = require("node:path");
const vm = require("node:vm");
const read = file => readFileSync(join(__dirname,"../book/saim",file),"utf8");
const reward = JSON.parse(read("reference/ch03/reward.json"));
const control = JSON.parse(read("reference/ch04/control.json"));
const saved = JSON.parse(read("reference/ch05/ppo.json"));
const html = read("ch06/coverage.html");
const model = html.match(/<script id="model">([\s\S]*?)<\/script>/)[1];
const ui = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const lab = vm.runInNewContext(model+"\n({q,edges,optimum,ppo,answers,fit,metrics})");
const close = (a,b)=>assert.ok(Math.abs(a-b)<1e-12,a+" vs "+b);
function compare(a,b) {
  assert.equal(a.length,b.length);
  a.forEach((v,i)=>close(v,b[i]));
}

const {k,z}=saved.state;
assert.equal(saved.tag,"child");
assert.equal(saved.rule,"count");
assert.equal(saved.config.seed,0);
assert.equal(k*saved.config.size,512);
assert.equal(k*saved.config.epochs*saved.config.size/saved.config.mini,256);
const normalize = v=>v.map(x=>x/v.reduce((a,b)=>a+b));
const [h,o,i] = normalize(z.slice(0,3).map(Math.exp));
const [m,d] = normalize(z.slice(3).map(Math.exp));
compare(lab.ppo,[h*m,o,i,h*d]);
compare(lab.q,saved.q);
compare(lab.optimum,control.tags.child.optimum);
compare(lab.optimum,lab.fit(lab.optimum[3],1).p);
close(lab.metrics(lab.ppo,1).loss,0.5021961007195433);

for (const [tag,record] of Object.entries(control.tags)) {
  compare(lab.q,record.reference);
  const answers=record.paths.map(r=>r.tokens.slice(0,-1).join(" "));
  assert.deepEqual(Array.from(lab.answers(tag)),answers);
  const rows = reward.rows.filter(r=>r.tag===tag);
  assert.equal(rows.length,3);
  let n=0, best=0;
  const rates=rows.map((r,k)=>{
    const row=[answers.indexOf(r.left),answers.indexOf(r.right),r.wins,r.losses];
    assert.deepEqual(Array.from(lab.edges[k]),row);
    assert.ok(row[0]>=0 && row[1]<3 && row[0]<row[1]);
    const rate=r.wins/(r.wins+r.losses);
    best-=r.wins*Math.log(rate)+r.losses*Math.log(1-rate);
    n+=r.wins+r.losses;
    return rate;
  });
  assert.equal(n,14);
  assert.equal(rows.reduce((a,r)=>a+r.ties,0),1);
  for (const beta of [.5,1,2]) {
    const q=record.reference;
    const ratios=rates.slice(1).map(p=>p/(1-p));
    // Obtain M/I and O/I directly from two observed fractions.
    const r=[q[0]/q[2]*ratios[0]**(1/beta),q[1]/q[2]*ratios[1]**(1/beta),1];
    const base=lab.metrics(q,beta);
    close(base.loss,Math.log(2));
    close(base.kl,0);
    let previous=1;
    for (let j=1;j<=99;j++) {
      const t=j/100, s=lab.fit(t,beta);
      const p=[...normalize(r).map(x=>(1-t)*x),t];
      compare(s.p,p);
      const c=normalize(r)[0];
      close(s.limit,c/(1+c));
      assert.equal(t<s.limit,p[3]<p[0]);
      close(s.p.reduce((a,b)=>a+b),1);
      compare(s.votes,rates);
      close(s.loss,best/n);
      close(s.kl,p.reduce((a,b,k)=>a+b*(Math.log(b)-Math.log(q[k])),0));
      assert.ok(s.p[0]<previous && s.kl>0);
      previous=s.p[0];
    }
  }
}
console.log("Checked both readers, 3 DPO scales, all 99 echo settings, decisive votes, SFT, count optimum and PPO seed zero.");

const ids = Array.from(html.matchAll(/ id="([^"]+)"/g),m=>m[1]);
assert.equal(ids.length,new Set(ids).size);
const nodes = Object.fromEntries(ids.map(id=>[id,{
  style:{},
  setAttribute(name,value){ this[name]=value; },
  addEventListener(event,fn){ this[event]=fn; }
}]));
const document = {getElementById(id){return nodes[id];}};
nodes.reader.value="child";
nodes.beta.value="1";
nodes.mass.value="2";
vm.runInNewContext(model+"\n"+ui,{document});
const first=nodes.results.innerHTML;
assert.match(first,/70.15%/);
assert.match(first,/70.14%/);
assert.match(first,/PPO · seed 0/);
const study=read("reference/ch05/study.csv").trim().split("\n").map(line=>line.split(","));
const hit=study[0].indexOf("hit");
const final=study.filter(([arm,,round])=>arm==="four" && Number(round)===k);
assert.equal(new Set(final.map(r=>r[1])).size,16);
assert.equal(final.length,16);
const meanHit=final.reduce((sum,r)=>sum+Number(r[hit]),0)/final.length;
assert.ok(nodes.scope.textContent.includes((100*meanHit).toFixed(2)+"% mean hit rate across 16 seeds"));
assert.equal(nodes.low["aria-pressed"],"true");
assert.equal(nodes.hit.textContent,"79.59%");
nodes.mid.click();
assert.equal(nodes.mass.value,"60");
assert.equal(nodes.hit.textContent,"32.49%");
assert.match(nodes.finding.textContent,/below/);
assert.match(nodes.finding.textContent,/bigram cannot/);
assert.match(nodes.possible.textContent,/44\.82%/);
nodes.high.click();
assert.equal(nodes.pD.textContent,"95.00%");
nodes.low.click();
assert.equal(nodes.results.innerHTML,first);
for (const tag of ["child","student"]) {
  nodes.reader.value=tag;
  nodes.reader.input();
  assert.equal(nodes.textM.textContent,lab.answers(tag)[0]);
  for (const beta of [.5,1,2]) {
    nodes.beta.value=String(beta);
    nodes.beta.input();
    assert.equal(nodes.results.innerHTML.includes("PPO · seed 0"),beta===1 && tag==="child");
    for (const n of [1,2,37,60,95,99]) {
      nodes.mass.value=String(n);
      nodes.mass.input();
      assert.equal(nodes.loss.textContent,"0.502121");
      assert.equal(nodes.vote.textContent,"75.00%");
      assert.doesNotMatch(nodes.results.innerHTML,/NaN|Infinity|undefined/);
      const s=lab.fit(n/100,beta);
      assert.equal(nodes.mass["aria-valuetext"],n+"% echo probability");
      assert.ok(nodes.finding.textContent.includes(nodes.hit.textContent));
      close(parseFloat(nodes.limit.style.left),100*s.limit);
      assert.equal(nodes.finding.textContent.includes("bigram cannot"),s.p[3]>=s.p[0]);
      Array.from("MOID").forEach((letter,i)=>{
        close(parseFloat(nodes["bar"+letter].style.width),100*s.p[i]);
        close(parseFloat(nodes["ref"+letter].style.left),100*lab.q[i]);
        assert.equal(nodes["p"+letter].textContent,(100*s.p[i]).toFixed(2)+"%");
      });
    }
  }
}
nodes.reset.click();
assert.equal(nodes.results.innerHTML,first);
assert.equal(nodes.textM.textContent,lab.answers("child")[0]);
assert.equal(nodes.amount.textContent,"2%");
console.log("Checked probability bars, reference markers, policy comparison, presets and reset.");

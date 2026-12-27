// Run node tests/test_pipeline_lab.js to check the offline Chapter 11 lab.
const assert=require("node:assert/strict");
const {readFileSync}=require("node:fs");
const {join}=require("node:path");
const vm=require("node:vm");
const read=name=>readFileSync(join(__dirname,"../book/saim",name),"utf8");
const html=read("ch11/pipeline.html");
const model=html.match(/<script id="model">([\s\S]*?)<\/script>/)[1];
const ui=html.match(/<script>([\s\S]*?)<\/script>/)[1];
const lab=vm.runInNewContext(model+"\n({words,ids,s,u,T,e,distill,curves})");
const near=(x,y,tol=1e-12)=>assert.ok(Math.abs(x-y)<tol,x+" vs "+y);
const total=p=>p.reduce((a,b)=>a+b,0);
function compare(p,q,tol) {
  assert.equal(p.length,q.length);
  for(const [j,x] of p.entries())near(x,q[j],tol);
}
function distribution(p) {
  near(total(p),1);
  assert.equal(p.length,4);
  assert.ok(p.every(x=>x>=0&&x<=1));
}

// Recover the parent and teacher independently from Chapter 10's printed rows.
const archive=read("reference/ch10/rounds.csv").trim().split("\n").map(line=>line.split(","));
assert.equal(archive[0].slice(2,6).join(""),lab.ids.join(""));
const saved=(policy,t)=>archive.find(r=>r[0]===policy&&+r[1]===t).slice(2,6).map(Number);
const s=saved("revised",0), T=saved("BT+KL",1);
compare(lab.s,s);
compare(lab.T,T);
compare(lab.T,saved("DPO",1));
const printed=read("reference/ch10/step_04_fit.txt").match(/^BT (.+)$/m)[1].split(" ").map(Number);
compare(lab.u,printed,5.1e-7);
near(total(lab.u),0);
const {spec}=JSON.parse(read("reference/ch11/checkpoint.json")).state;
assert.equal(spec.menu,lab.ids.join(""));
compare(lab.s,spec.reference);
compare(lab.u,spec.reward);
compare(lab.T,spec.teacher);
const e=s[3]/(s[0]+s[3]);
near(lab.e,e);
const paths=JSON.parse(read("reference/ch04/control.json")).tags.child.paths;
assert.equal(lab.ids.join(""),"MOID");
paths.forEach((path,i)=>assert.equal(lab.words[i],path.tokens.slice(0,-1).join(" ")));

// The archived probabilities have 12 decimals. Temperature scaling and
// conditioning can amplify rounding, so use a separate tolerance here.
for(let step=5;step<=20;step++) {
  const tau=step/10;
  const w=T.map(x=>x**(1/tau));
  const scaled=w.map(x=>x/total(w));
  assert.ok(scaled[0]>scaled[1]&&scaled[1]>scaled[2]&&scaled[2]>scaled[3]);
  for(let k=1;k<=4;k++) {
    const mass=total(scaled.slice(0,k));
    const t=scaled.map((x,i)=>i<k?x/mass:0);
    const a=t[0]+t[3], d=t[3]/a;
    const kl=a*((1-d)*Math.log((1-d)/(1-e))+(d?d*Math.log(d/e):0));
    for(const unlock of [true,false]) {
      const z=lab.distill(tau,k,unlock);
      [z.scaled,z.target,z.student].forEach(distribution);
      compare(z.scaled,scaled,1e-11);
      near(z.retained,mass,1e-11);
      compare(z.target,t,1e-11);
      compare(z.student,unlock?t:[a*(1-e),t[1],t[2],a*e],1e-11);
      near(z.kl,unlock?0:kl,1e-11);
      if(!unlock&&k<4) {
        assert.equal(z.target[3],0);
        assert.ok(z.student[3]>0);
      }
    }
  }
}
const top=lab.distill(1,1,false);
near(top.student[0],1-lab.e);
near(top.kl,-Math.log(1-lab.e));

// Keep the current winner on a tie. Propagate its law one draw at a time
// without using the CDF powers in the offline lab.
let best=s.slice();
assert.equal(lab.curves.length,16);
for(const [teacher,winner,student] of lab.curves) {
  [teacher,winner,student].forEach(distribution);
  compare(teacher,T);
  compare(winner,best,1e-11);
  const a=best[0]+best[3];
  compare(student,[a*(1-e),best[1],best[2],a*e],1e-11);
  const next=[0,0,0,0];
  best.forEach((x,i)=>s.forEach((y,j)=>{next[printed[j]>printed[i]?j:i]+=x*y;}));
  best=next;
}
compare(lab.curves[0][2],s);
assert.equal(lab.curves.findIndex(row=>row[1][0]>1-e)+1,5);
assert.ok(lab.curves.every(row=>row[2][0]<=1-e));

// Check all controls, including whether the two panels stay independent.
const nodes={}, window={addEventListener(event,fn){this[event]=fn;}};
for(const [,id] of html.split("<script")[0].matchAll(/ id="(\w+)"/g)) {
  assert.ok(!nodes[id]);
  nodes[id]={clientWidth:515,addEventListener(event,fn){this[event]=fn;}};
}
const document={getElementById:id=>nodes[id]};
for(const id of ["tau","n"])nodes[id].value=html.match(new RegExp('id="'+id+'"[^>]*value="([^"]+)"'))[1];
for(const id of ["keep","metric"])nodes[id].value=html.split('id="'+id+'"')[1].match(/option value="(\w+)"/)[1];
nodes.unlock.checked=false;
vm.runInNewContext(model+"\n"+ui,{document,window});
assert.equal(nodes.loss.textContent,"0.00522");
assert.equal(nodes.ceiling.textContent,"96.95%");
assert.equal(nodes.air.textContent,"86.72%");
assert.equal(nodes.pass.textContent,"96.95%");
assert.match(nodes.split.textContent,/1\.37% repeat/);
assert.match(nodes.mass.innerHTML,/85\.53%.*84\.07%.*2\.65%/);
assert.match(nodes.results.innerHTML,/85\.53%.*Best of 4.*96\.31%.*93\.91%/);
const chart=nodes.chart.innerHTML;
nodes.keep.value="1";
nodes.keep.change();
assert.match(nodes.difference.textContent,/drops D/);
assert.equal(nodes.retained.textContent,"85.53%");
assert.equal(nodes.echo.textContent,"3.05%");
nodes.unlock.checked=true;
nodes.unlock.change();
assert.equal(nodes.ceiling.textContent,"100.00%");
assert.equal(nodes.echo.textContent,"0.00%");
assert.equal(nodes.loss.textContent,"0.00000");
nodes.unlock.checked=false;
nodes.unlock.change();
nodes.keep.value="4";
nodes.keep.change();
nodes.tau.value="2";
nodes.tau.input();
assert.match(nodes.difference.textContent,/from D to M/);
assert.equal(nodes.chart.innerHTML,chart);
const mass=nodes.mass.innerHTML;
for(const metric of ["D","M"]) {
  nodes.metric.value=metric;
  nodes.metric.change();
  for(let n=1;n<=16;n++) {
    nodes.n.value=String(n);
    nodes.n.input();
    assert.ok(nodes.results.innerHTML.includes("Best of "+n+"<"));
    assert.equal(nodes.comparison.textContent.includes("already beats"),n>=5);
    assert.match(nodes.chart.innerHTML,metric==="M"?/Pass probability/:/Echo probability/);
    assert.doesNotMatch(nodes.chart.innerHTML+nodes.results.innerHTML,/NaN|Infinity|undefined/);
    assert.equal(nodes.mass.innerHTML,mass);
  }
}
nodes.chart.clientWidth=281;
window.resize();
assert.match(nodes.chart.innerHTML,/viewBox="0 0 281 248"/);
assert.equal((nodes.chart.innerHTML.match(/<polyline/g)||[]).length,3);
assert.match(nodes.results.innerHTML,/99\.99981%.*0\.00009%/);
console.log("Checked Chapters 10 and 11 inputs, 128 ideal distillations, 16 winner laws and both panels' controls.");

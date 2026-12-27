// Run node tests/test_groups.js to check Chapter 7's standalone lab.
const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const {join} = require("node:path");
const vm = require("node:vm");
const read = file=>readFileSync(join(__dirname,"../book/saim",file),"utf8");
const parent = JSON.parse(read("reference/ch02/sft_parent.json"));
const head = JSON.parse(read("reference/ch03/reward.json"));
const child = JSON.parse(read("reference/ch04/control.json")).tags.child;
const draws = read("reference/ch05/step_02_rollouts.txt").match(/^round one ([MOID]{8})/)[1];
const html = read("ch07/groups.html");
const model = html.match(/<script id="model">([\s\S]*?)<\/script>/)[1];
const ui = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const lab = vm.runInNewContext(model+"\n({q,labels,replies,score,presets,radii,weights})");
const close = (a,b)=>assert.ok(Math.abs(a-b)<1e-12);
const sum = a=>a.reduce((x,y)=>x+y,0);

// Rebuild the four stopped likelihoods from the original 288 weights.
assert.equal(parent.step,4);
assert.equal(lab.presets.first,draws);
const audience = parent.weights[parent.rows.indexOf("child")];
const mass = child.paths.map(({tokens,rewards},i)=>{
  assert.equal(lab.replies[i],tokens.slice(0,-1).join(" "));
  const reward = sum(tokens.map(x=>x==="Air" ? head.weights[0] : x==="Rayleigh" ? head.weights[1] : 0));
  close(lab.score[lab.labels[i]],reward);
  close(reward,rewards.at(-1));
  return tokens.reduce((p,x,t)=>{
    const row = parent.weights[parent.rows.indexOf(t ? tokens[t-1] : "<start>")];
    const u = row.map((v,j)=>Math.exp(v+audience[j]));
    return p*u[parent.tokens.indexOf(x)]/sum(u);
  },1);
});
close(sum(mass),child.mass);
mass.forEach((v,j)=>close(lab.q[j],v/sum(mass)));

// Independently omit each draw, including repeated draws of the same reply.
let tieProbability=0;
for(const circle of [false,true]) {
  const keys=circle ? ["6","−6"] : lab.labels;
  for(let k=0;k<keys.length**8;k++) {
    const group=Array.from({length:8},(_,i)=>keys[Math.floor(k/keys.length**i)%keys.length]);
    const s=lab.weights(group,circle);
    const r=group.map(x=>circle ? Number(x==="6") : lab.score[x]);
    const mean=sum(r)/8, tied=r.every(x=>x===r[0]);
    const sd=tied ? 0 : Math.sqrt(sum(r.map(x=>(x-mean)**2))/8);
    close(s.mean,mean);
    close(s.sd,sd);
    close(sum(s.grpo),0);
    close(sum(s.loo),0);
    close(sum(s.grpo.map(x=>x*x)),tied ? 0 : 8);
    if(tied && !circle) tieProbability+=group.reduce((p,x)=>p*lab.q[keys.indexOf(x)],1);
    r.forEach((x,i)=>{
      const b=sum(r.filter((_,j)=>i!==j))/7;
      close(s.baseline[i],b);
      close(s.loo[i],x-b);
      close(s.grpo[i],tied ? 0 : (x-mean)/sd);
      if(tied || Math.abs(x-mean)<1e-12) {
        assert.equal(s.loo[i],0);
        assert.equal(s.grpo[i],0);
      }
    });
  }
}
close(tieProbability,sum(child.reference.map(x=>x**8)));
const six=lab.weights(lab.radii,true);
for(let i=0;i<8;i++) {
  close(six.loo[i],i<6 ? 2/7 : -6/7);
  close(six.grpo[i],i<6 ? 1/Math.sqrt(3) : -Math.sqrt(3));
}
console.log("Checked the SFT probabilities, reward head, first eight draws, 65,536 sky groups and 256 binary groups.");

const nodes={};
function register(markup) {
  for(const [,id] of markup.matchAll(/ id="(\w+)"/g)) {
    nodes[id]={
      setAttribute(key,value){ this[key]=value; },
      addEventListener(event,fn){ this[event]=fn; },
      set innerHTML(s){ this.content=s; if(id==="draws")register(s); },
      get innerHTML(){ return this.content; }
    };
  }
}
register(html.split("<script")[0]);
const document={getElementById:id=>nodes[id]};
vm.runInNewContext(model+"\n"+ui,{document});
function change(i,k) {
  const option=nodes["pick"+i];
  option.value=k;
  option.input();
}
assert.equal(nodes.first["aria-pressed"],"true");
assert.match(nodes.g0.innerHTML,/\+0\.577/);
assert.match(nodes.g7.innerHTML,/−1\.732/);
assert.ok(nodes.scope.textContent.includes((100*tieProbability).toFixed(2)+"%"));
change(7,"D");
assert.equal(nodes.one["aria-pressed"],"true");
assert.equal(nodes.zeros.textContent,"6 of 8");
assert.match(nodes.g3.innerHTML,/−2\.000/);
assert.match(nodes.g7.innerHTML,/\+2\.000/);
assert.match(nodes.l7.innerHTML,/\+2\.048/);
assert.equal(nodes.mean.textContent,"1.792");
assert.equal(nodes.sd.textContent,"0.896");
assert.match(nodes.l0.innerHTML,/width:0%/);
nodes.two.click();
assert.match(nodes.g0.innerHTML,/−0\.577/);
nodes.radii.click();
assert.equal(nodes.mean.textContent,"0.750");
assert.equal(nodes.sd.textContent,"0.433");
assert.match(nodes.l0.innerHTML,/\+0\.286/);
assert.match(nodes.l6.innerHTML,/−0\.857/);
assert.match(nodes.g6.innerHTML,/−1\.732/);
for(const id of ["radii","first"]) {
  nodes[id].click();
  for(const k of (id==="radii" ? ["5","−6","6"] : lab.labels)) {
    change(0,k);
    nodes.tied.click();
    assert.equal(nodes.zeros.textContent,"8 of 8");
    assert.match(nodes.finding.textContent,/KL/);
    for(let i=0;i<8;i++) {
      assert.equal(nodes["pick"+i].value,k);
      for(const column of ["l","g"]) assert.match(nodes[column+i].innerHTML,/<b>0\.000<\/b>/);
    }
  }
}
nodes.one.click();
assert.equal(nodes.pick7.value,"D");
assert.match(nodes.g7.innerHTML,/width:33\.33/);
nodes.first.click();
assert.equal(nodes.pick7.value,"I");
console.log("Checked the presets, edits, advantage bars, balanced replies and ties for every answer.");

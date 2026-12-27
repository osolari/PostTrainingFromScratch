// Run node tests/test_verifier_lab.js to check Chapter 8's offline lab.
const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const {join} = require("node:path");
const vm = require("node:vm");
const read = file=>readFileSync(join(__dirname,"../book/saim",file),"utf8");
const head = JSON.parse(read("reference/ch03/reward.json"));
const child = JSON.parse(read("reference/ch04/control.json")).tags.child;
const first = read("reference/ch07/step_01_sequences.txt").match(/first group ([MOID]{8})/)[1];
const html = read("ch08/verifier.html");
const model = html.match(/<script id="model">([\s\S]*?)<\/script>/)[1];
const ui = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const lab = vm.runInNewContext(model+"\n({q,replies,presets,audit,compare,labels})");
const close = (a,b)=>assert.ok(Math.abs(a-b)<1e-12,a+" vs "+b);
const sum = a=>a.reduce((x,y)=>x+y,0);
const labels=Array.from(lab.labels);
const card=child.paths[0].tokens.slice(0,-1);
const passes={strict:[1,0,0,0],loose:[1,0,0,1],length:[1,1,1,0]};
assert.equal(lab.presets.first,first);
assert.equal(labels.join(""),"MOID");
child.paths.forEach((path,j)=>{
  assert.equal(lab.replies[labels[j]],path.tokens.slice(0,-1).join(" "));
  close(lab.q[j],child.reference[j]);
  const a=lab.audit(lab.replies[labels[j]],true);
  for(const [rule,bits] of Object.entries(passes))assert.equal(+a[rule],bits[j]);
  close(a.count,path.rewards.at(-1));
});

// A separate sorted-token test of the multiset rule, including repeated edits.
function check(list,stop=true) {
  const a=lab.audit("  "+list.join("\n \t\u00a0\u0085\u001c")+" ",stop);
  const sorted=xs=>[...xs].sort().join(" ");
  assert.equal(a.strict,stop&&sorted(list)===sorted(card));
  assert.equal(a.loose,stop&&sorted(new Set(list))===sorted(card));
  assert.equal(a.length,stop&&list.length===5);
  assert.equal(a.exact,stop&&list.join(" ")===card.join(" "));
  close(a.count,sum(list.map(x=>x==="Air" ? head.weights[0] : x==="Rayleigh" ? head.weights[1] : 0)));
}
function permute(prefix,rest) {
  if(!rest.length){
    check(prefix);
    check(prefix,false);
    for(const word of card)check([...prefix,word]);
  }
  rest.forEach((word,i)=>permute([...prefix,word],rest.filter((_,j)=>i!==j)));
}
permute([],card);
for(const words of [[],["Air"],["Rayleigh","Rayleigh"],["Air","Air","blue","light","around"],
  ["air",...card.slice(1)],["\ufeffAir",...card.slice(1)],[...card,"<stop>"],
  [...card.slice(0,-1),"around!"],[...card,"also"]])check(words);

// Enumerate all 165 multiplicities under the original policy. Integrate
// tie probabilities independently of the closed-form formulas in the lab.
const factorial=n=>n ? n*factorial(n-1) : 1;
const tie={strict:0,loose:0,length:0,head:0};
let n=0;
for(let m=0;m<=8;m++) for(let o=0;o<=8-m;o++) for(let i=0;i<=8-m-o;i++) {
  const counts=[m,o,i,8-m-o-i];
  const ids=counts.flatMap((v,j)=>Array(v).fill(j));
  const prob=counts.reduce((p,c,j)=>p*child.reference[j]**c/factorial(c),factorial(8));
  const raw=ids.map(j=>child.paths[j].rewards.at(-1));
  if(raw.every(x=>x===raw[0]))tie.head+=prob;
  for(const [rule,bits] of Object.entries(passes)){
    const s=lab.compare(ids.map(j=>labels[j]),rule);
    const k=sum(ids.map(j=>bits[j]));
    if(k===0||k===8)tie[rule]+=prob;
    close(s.p,sum(bits.map((v,j)=>v*child.reference[j])));
    const mean=sum(raw)/8;
    const sd=Math.sqrt(sum(raw.map(x=>(x-mean)**2))/8);
    ids.forEach((j,t)=>{
      close(s.head.z[t],sd<1e-12 ? 0 : (raw[t]-mean)/sd);
      close(s.check.z[t],k===0||k===8 ? 0 : bits[j] ? Math.sqrt((8-k)/k) : -Math.sqrt(k/(8-k)));
    });
  }
  n++;
}
assert.equal(n,165);
for(const rule of Object.keys(passes)){
  const s=lab.compare([...first],rule);
  close(s.tie,tie[rule]);
  close(s.headTie,tie.head);
}
console.log("Checked the original menu, 120 permutations, duplicates, cuts and all 165 histograms under three checkers.");

const nodes={};
function register(markup) {
  for(const [,id] of markup.matchAll(/ id="(\w+)"/g)){
    assert.ok(!nodes[id]);
    nodes[id]={
      setAttribute(key,value){this[key]=value;},
      addEventListener(event,fn){this[event]=fn;},
      set innerHTML(s){this.content=s;if(id==="picks")register(s);},
      get innerHTML(){return this.content;}
    };
  }
}
register(html.split("<script")[0]);
nodes.rule.value="strict";
const document={getElementById:id=>nodes[id]};
vm.runInNewContext(model+"\n"+ui,{document});
const verdict=()=>["strict","loose","length","exact"].map(k=>nodes[k].textContent==="Pass" ? 1 : 0).join("");
assert.equal(verdict(),"0100");
assert.equal(nodes.count.textContent,"3.584");
const initial=nodes.rows.innerHTML;
assert.match(initial,/\+2\.000/);
assert.match(initial,/−1\.732/);
for (const [rule,expected] of [["loose","+0.378"],["length","−2.646"],["strict","−1.732"]]) {
  nodes.rule.value=rule;
  nodes.rule.change();
  assert.ok(nodes.groupResult.textContent.includes("+2.000 with the learned reward and "+expected));
  const echoRow=nodes.rows.innerHTML.split("<tr>").find(row=>row.includes("D × 1"));
  assert.deepEqual(Array.from(echoRow.matchAll(/<b>([^<]+)<\/b>/g),m=>m[1]),["+2.000",expected]);
}
for(const [id,pattern] of Object.entries({original:"1111",reverse:"1110",cut:"0000",ice:"0010",echo:"0100"})){
  nodes[id].click();
  assert.equal(verdict(),pattern);
  assert.equal(nodes[id]["aria-pressed"],"true");
  assert.equal(nodes.rows.innerHTML,initial);
}
nodes.answer.value="<b>Air</b> Air";
nodes.answer.input();
assert.equal(verdict(),"0000");
assert.equal(nodes.count.textContent,"1.792");
assert.equal(nodes.auditResult.innerHTML,undefined);
nodes.original.click();
assert.match(nodes.auditResult.textContent,/four binary checks pass/);
nodes.stop.checked=false;
nodes.stop.change();
assert.equal(verdict(),"0000");
assert.equal(nodes.cut["aria-pressed"],"true");
nodes.first.click();
assert.match(nodes.origin.textContent,/seed zero/);
assert.match(nodes.groupResult.textContent,/identical/);
nodes.draw7.value="D";
nodes.draw7.change();
assert.equal(nodes.rows.innerHTML,initial);
assert.equal(nodes.one["aria-pressed"],"true");
nodes.pair.click();
for(const rule of ["strict","loose","length"]) {
  nodes.rule.value=rule;
  nodes.rule.change();
  assert.match(nodes.scope.textContent,new RegExp((100*tie[rule]).toFixed(2)+"%"));
  if(rule==="loose")assert.match(nodes.groupResult.textContent,/vanish/);
  else assert.match(nodes.groupResult.textContent,/−1\.000/);
}
nodes.same.click();
assert.match(nodes.groupResult.textContent,/All scores tie/);
for(let i=0;i<8;i++)assert.equal(nodes["draw"+i].value,"M");
assert.doesNotMatch(nodes.rows.innerHTML,/NaN|Infinity/);
assert.equal(nodes.stop.checked,false);
console.log("Checked reply presets, the separate stop flag, group edits, tie displays and selector behavior.");

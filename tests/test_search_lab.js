// Run node tests/test_search_lab.js to check Chapter 9's offline experiment.
const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const {join} = require("node:path");
const vm = require("node:vm");
const read = name=>readFileSync(join(__dirname,"../book/saim",name),"utf8");
const child=JSON.parse(read("reference/ch04/control.json")).tags.child;
const html=read("ch09/search.html");
const model=html.match(/<script id="model">([\s\S]*?)<\/script>/)[1];
const ui=html.match(/<script>([\s\S]*?)<\/script>/)[1];
const lab=vm.runInNewContext(model+"\n({menu,names,records,law,select,words,q,poolExamples})");
const close=(x,y,tolerance=1e-12)=>assert.ok(Math.abs(x-y)<tolerance,x+" vs "+y);
const calls={vote:0,count:1,strict:1,orm:1,last:3,least:3,product:3};
const checks={M4:"111",M3:"011",D4:"101",D3:"001",I4:"000",I3:"000",O4:"000",O3:"000"};
const independent=[];
assert.equal(lab.menu.length,8);
for(const [id,bits] of Object.entries(checks)) {
  const [key,note]=id, j="MOID".indexOf(key);
  const x=lab.records[id], path=child.paths[j];
  assert.equal(lab.words[key],path.tokens.slice(0,-1).join(" "));
  close(lab.q[key],child.reference[j]);
  assert.equal(x.local.map(Number).join(""),bits);
  assert.equal(x.final,key==="M");
  assert.equal(x.sound,id==="M4");
  assert.equal(x.cost,path.tokens.length+1);
  const p=child.reference[j]*(note==="3"?.25:.75);
  close(x.p,p);
  const [a,b,c]=[note==="3" ? 1/4 : 7/8, key==="D" ? 1/5 : 4/7, "MD".includes(key) ? 6/7 : 1/5];
  [a,b,c].forEach((v,i)=>close(x.values[i],v));
  const scores={count:path.rewards.at(-1),strict:Number(key==="M"),orm:"MD".includes(key)?4/7:1/5,
                last:c,least:Math.min(a,b,c),product:a*b*c};
  for(const rule in scores)close(x.ratings[rule],scores[rule]);
  independent.push({id,key,p,cost:path.tokens.length+1,scores});
}
assert.deepEqual(Object.keys(lab.names).sort(),Object.keys(calls).sort());
const pool=Array.from(lab.poolExamples.chapter);
assert.equal(pool.join(" "),"D4 M3 O4 O3");
for(const [key,win] of Object.entries({vote:"O4",count:"D4",strict:"M3",orm:"D4",last:"D4",least:"M3",product:"D4"}))
  assert.equal(lab.select(pool.map(id=>lab.records[id]),key).winner.id,win);

// Integrate over ordered independent draws, including every position of each tie.
for(let n=1;n<=4;n++) {
  const totals=Object.fromEntries(Object.keys(calls).map(k=>[k,{hit:0,sound:0,cost:0}]));
  let coverage=0, pools=0;
  function visit(xs,mass) {
    if(xs.length<n) {
      for(const x of independent)visit(xs.concat(x),mass*x.p);
      return;
    }
    pools++;
    if(xs.some(x=>x.key==="M"))coverage+=mass;
    const costs=xs.reduce((s,x)=>s+x.cost,0);
    const freq={M:0,O:0,I:0,D:0};
    for(const x of xs)freq[x.key]++;
    for(const [key,c] of Object.entries(calls)) {
      const ratings=xs.map(x=>key==="vote"?freq[x.key]:x.scores[key]);
      const order=xs.map((_,i)=>i).sort((a,b)=>ratings[b]-ratings[a]||a-b);
      const win=xs[order[0]];
      const tested=lab.select(xs.map(x=>lab.records[x.id]),key);
      assert.equal(tested.index,order[0]);
      assert.equal(tested.winner.id,win.id);
      assert.equal(tested.cost,costs+c*n);
      const leaders=Object.values(freq).filter(x=>x===Math.max(...Object.values(freq)));
      assert.equal(tested.tied,key==="vote"?leaders.length>1:n>1&&ratings[order[1]]===ratings[order[0]]);
      totals[key].hit+=mass*(win.key==="M");
      totals[key].sound+=mass*(win.id==="M4");
      totals[key].cost+=mass*(costs+c*n);
    }
  }
  visit([],1);
  assert.equal(pools,8**n);
  for(const key in calls) {
    const trial=lab.law(key,n);
    close(trial.coverage,coverage);
    for(const metric in totals[key])close(trial[metric],totals[key][metric],2e-10);
  }
}
const [m,,,d]=child.reference;
for(let n=1;n<=16;n++) {
  const valid=1-(1-m)**n;
  const clean=1-(1-.75*m)**n;
  const expected={count:(1-d)**n-(1-d-m)**n,strict:valid,least:valid,
    orm:m/(m+d)*(1-(1-m-d)**n),product:clean+(1-.75*(m+d))**n-(1-m-.75*d)**n};
  expected.last=expected.orm;
  for(const [key,hits] of Object.entries(expected)) {
    const s=lab.law(key,n);
    close(s.hit,hits);
    close(s.sound,["least","product"].includes(key)?clean:hits*.75);
    close(s.cost,n*(7+d+calls[key]));
  }
}
console.log("Verified the SFT menu, eight traces, seven selectors on 4,680 ordered pools and score laws through N=16.");

// Simulate the controls and regenerated select elements without a browser.
const nodes={},window={addEventListener(type,fn){this[type]=fn;}};
function register(markup) {
  for(const [,id] of markup.matchAll(/ id="(\w+)"/g)) {
    nodes[id]={
      clientWidth:540,
      addEventListener(event,fn){this[event]=fn;},
      setAttribute(key,value){this[key]=value;},
      focus(){this.focused=true;},
      set innerHTML(s){this.content=s;register(s);},
      get innerHTML(){return this.content;}
    };
  }
}
register(html.split("<script")[0]);
const document={getElementById:id=>nodes[id]};
nodes.draws.value="8";
vm.runInNewContext(model+"\n"+ui,{document,window});
assert.equal(nodes.pair["aria-pressed"],"true");
assert.match(nodes.decision.textContent,/M3 \(0.250\).*D4 \(0.150\)/);
assert.match(nodes.poolCost.textContent,/15 generation/);
assert.match(nodes.results.innerHTML,/>21</);
const fixed=nodes.chart.innerHTML;
nodes.chapter.click();
assert.match(nodes.poolCost.textContent,/29 generation/);
assert.match(nodes.results.innerHTML,/Plurality.*?O4<small>draw 3/);
assert.doesNotMatch(nodes.results.innerHTML.split("</tr>")[0],/tied/);
assert.equal(nodes.swap.disabled,false);
nodes.swap.click();
assert.equal(nodes.draw0.value,"O3");
assert.match(nodes.results.innerHTML,/Plurality.*?O3<small>draw 1/);
nodes.empty.click();
assert.match(nodes.pairResult.textContent,/No draw/);
nodes.repair.click();
assert.equal(nodes.draw0.value,"M4");
nodes.draw0.value="M3"; nodes.draw0.change();
assert.equal(nodes.pair["aria-pressed"],"true");
assert.equal(nodes.draw0.focused,true);
for(let k=0;k<8;k++)nodes.add.click();
assert.equal(nodes.add.disabled,true);
assert.match(nodes.poolCost.textContent,/8 of 8/);
for(let k=0;k<8;k++)nodes.remove.click();
assert.equal(nodes.remove.disabled,true);
assert.equal(nodes.swap.disabled,true);
assert.match(nodes.poolCost.textContent,/1 of 8/);
assert.equal(nodes.chart.innerHTML,fixed);
nodes.pair.click();
for(const key in calls) {
  nodes.method.value=key; nodes.method.change();
  for(let n=1;n<=16;n++) {
    nodes.draws.value=String(n); nodes.draws.input();
    const expected=lab.law(key,n);
    const pct=x=>x>.9999?">99.99%":(100*x).toFixed(2)+"%";
    assert.equal(nodes.coverage.textContent,pct(expected.coverage));
    assert.equal(nodes.selected.textContent,pct(expected.hit));
    assert.equal(nodes.sound.textContent,pct(expected.sound));
    assert.match(nodes.expected.textContent,new RegExp(expected.cost.toFixed(2)+" units"));
    assert.ok(expected.sound<=expected.hit+1e-12&&expected.hit<=expected.coverage+1e-12);
    assert.doesNotMatch(nodes.chart.innerHTML,/NaN|Infinity|undefined/);
    assert.equal(nodes.chart.innerHTML.match(/<polyline/g).length,3);
    assert.equal(nodes.chart.innerHTML.match(/<circle/g).length,3);
    assert.equal(nodes.pair["aria-pressed"],"true");
  }
}
nodes.chart.clientWidth=280; window.resize();
assert.match(nodes.chart.innerHTML,/viewBox="0 0 335 198"/);
assert.equal(nodes.coverage.textContent,">99.99%");
console.log("Verified presets, editable pools, first-maximum ties, costs, all slider positions and narrow-chart rendering.");

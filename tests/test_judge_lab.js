// Run node tests/test_judge_lab.js to check the offline Chapter 10 lab.
const assert=require("node:assert/strict");
const {readFileSync}=require("node:fs");
const {join}=require("node:path");
const vm=require("node:vm");
const read=name=>readFileSync(join(__dirname,"../book/saim",name),"utf8");
const child=JSON.parse(read("reference/ch04/control.json")).tags.child;
const html=read("ch10/judge.html");
for(const id of ["bias","round"])assert.ok(html.includes('<label for="'+id+'">'));
const model=html.match(/<script id="model">([\s\S]*?)<\/script>/)[1];
const ui=html.match(/<script>([\s\S]*?)<\/script>/)[1];
const lab=vm.runInNewContext(model+"\n({words,pairs,q,r,compare,lines,curves})");
const close=(x,y)=>assert.ok(Math.abs(x-y)<1e-12,x+" vs "+y);
const ids="MOID",ratings={};
const reverse={};
for(const [j,key] of Array.from(ids).entries()) {
  const path=child.paths[j];
  assert.equal(lab.words[key],path.tokens.slice(0,-1).join(" "));
  reverse[lab.words[key]]=key;
  close(lab.q[j],child.reference[j]);
  ratings[key]=path.rewards.at(-1);
  close(lab.r[j],ratings[key]);
}
const rows=read("reference/ch09/pools.csv").trim().split("\n").slice(1).map(row=>row.split(","));
const {batches}=JSON.parse(read("reference/ch10/judges.json"));
const recorded={};
for(const batch of batches) {
  const pairs=batch.prompt.split("\n").slice(1);
  const votes=batch.response.split("\n")[0].split(" ");
  assert.equal(votes.length,6);
  pairs.forEach((line,j)=>{
    const [a,b]=line.slice(3).split(" | ").map(text=>reverse[text]);
    assert.ok(["A","B"].includes(votes[j]));
    recorded[a+b]=votes[j]==="A"?a:b;
  });
}
assert.equal(Object.keys(recorded).length,12);
const coverage=new Set();
for(const [seed,trial,a,b] of lab.pairs) {
  const row=rows.find(r=>r[0]==="SFT"&&+r[1]===seed&&+r[2]===trial);
  assert.ok(trial<64);
  assert.deepEqual(row.slice(4,6),[a,b]);
  const x=a[0],y=b[0];
  coverage.add([x,y].sort().join(""));
  for(let k=-30;k<=30;k++) {
    const bias=k/10;
    const s=lab.compare(x,y,bias),swapped=lab.compare(y,x,bias);
    assert.equal(recorded[x+y],s.winner);
    assert.equal(recorded[y+x],s.winner);
    const u=Math.exp(ratings[x]),v=Math.exp(ratings[y]),z=Math.exp(bias);
    close(s.a,u*z/(u*z+v));
    close(s.back,u/(u+v*z));
    close(s.mean,(s.a+s.back)/2);
    close(s.corrected,u/(u+v));
    close(s.corrected+swapped.corrected,1);
    close(s.a+swapped.back,1);
    close((s.forward+s.reverse)/2,bias);
    if(k!==0)assert.ok(Math.abs(s.mean-s.corrected)>1e-8);
  }
}
assert.equal(coverage.size,6);

// Compute all rounds directly from the starting policy, without iteration.
const q=child.reference;
const tasks=["Fixed","Self","SPIN"];
for(const [j,name] of tasks.entries()) {
  assert.equal(lab.lines[j].name,name);
  for(let t=0;t<=4;t++) {
    const weights=q.map((x,k)=>{
      const h=.25*x+.75*(k===0);
      if(name==="SPIN")return x**(2**-t)*h**(1-2**-t);
      const exponent=name==="Self"?1.5**t-1:t/2;
      return x*Math.exp(exponent*ratings[ids[k]]);
    });
    const p=weights.map(w=>w/weights.reduce((x,y)=>x+y));
    const row=lab.curves[j][t];
    p.forEach((x,k)=>close(x,row[ids[k]]));
    close(row.H,-p.reduce((h,x)=>h+x*Math.log(x),0));
  }
}
assert.deepEqual(Array.from(lab.curves,c=>c.findIndex(row=>row.D>row.M)),[4,3,-1]);
console.log("Checked six archived pairs, both batches of recorded votes, 61 position bonuses and all three exact updates.");

// Exercise the event handlers without a browser.
const nodes={},window={addEventListener(k,fn){this[k]=fn;}};
for(const [,id] of html.split("<script")[0].matchAll(/ id="(\w+)"/g)) {
  nodes[id]={clientWidth:510,addEventListener(k,fn){this[k]=fn;}};
}
const document={getElementById:id=>nodes[id]};
nodes.bias.value="0.4";
nodes.round.value="3";
nodes.metric.value="M";
vm.runInNewContext(model+"\n"+ui,{window,document});
assert.match(nodes.replies.innerHTML,/A · M3.*B · D4/);
assert.match(nodes.votes.textContent,/favor M/);
assert.match(nodes.contrast.textContent,/favors D/);
assert.match(nodes.source.textContent,/seed 1 · trial 36/);
const chart=nodes.chart.innerHTML;
const pct=x=>x>0 && x<0.00005 ? "<0.01%" : (100*x).toFixed(2)+"%";
for(const [i,[seed,trial,a,b]] of lab.pairs.entries()) {
  nodes.pair.value=String(i); nodes.pair.change();
  assert.equal(nodes.source.textContent,"SFT · seed "+seed+" · trial "+trial+" · draws 1 and 2");
  for(const [x,y] of [[a,b],[b,a]]) {
    assert.ok(nodes.replies.innerHTML.includes("A · "+x));
    assert.ok(nodes.replies.innerHTML.includes("B · "+y));
    for(const k of [-3,0,.4,3]) {
      nodes.bias.value=String(k); nodes.bias.input();
      const s=lab.compare(x[0],y[0],k);
      assert.equal(nodes.corrected.textContent,pct(s.corrected));
      assert.equal(nodes.mean.textContent,pct(s.mean));
      assert.ok(nodes.bars.innerHTML.includes("A = "+x[0]+" · "+pct(s.a)));
      assert.ok(nodes.bars.innerHTML.includes("B = "+x[0]+" · "+pct(s.back)));
      assert.ok(nodes.votes.textContent.includes("favor "+s.winner));
      assert.equal(nodes.contrast.textContent.includes("switches"),Math.abs(k)>Math.abs(s.gap));
    }
    nodes.swap.click();
  }
}
assert.equal(nodes.chart.innerHTML,chart);
const bars=nodes.bars.innerHTML;
for(const metric of "MOIDH") {
  nodes.metric.value=metric; nodes.metric.change();
  for(let t=0;t<=4;t++) {
    nodes.round.value=String(t); nodes.round.input();
    assert.equal(nodes.t.textContent,t);
    assert.equal(nodes.metricTitle.textContent,"OI".includes(metric)?"P("+metric+")":"H (nats)");
    assert.doesNotMatch(nodes.chart.innerHTML,/NaN|Infinity|undefined/);
    assert.equal(nodes.chart.innerHTML.match(/<polyline/g).length,3);
    for(const curve of lab.curves) {
      const row=curve[t];
      const value=metric==="H"?row.H.toFixed(3):pct(row[metric]);
      assert.ok(nodes.results.innerHTML.includes('<td class="focus">'+value+'</td>'));
      assert.ok(nodes.readout.textContent.includes(value));
      assert.ok(nodes.results.innerHTML.includes(pct(row.D)));
      assert.ok(nodes.results.innerHTML.includes(pct(row.M)));
      const extra="OI".includes(metric)?value:row.H.toFixed(3);
      assert.ok(nodes.results.innerHTML.includes(">"+extra+"</td></tr>"));
    }
  }
}
assert.equal(nodes.bars.innerHTML,bars);
nodes.chart.clientWidth=260;window.resize();
assert.match(nodes.chart.innerHTML,/viewBox="0 0 300 228"/);
console.log("Verified swaps, identity mapping, slider updates, all five chart metrics and narrow rendering.");

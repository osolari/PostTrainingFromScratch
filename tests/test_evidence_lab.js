// Run node tests/test_evidence_lab.js to check the Chapter 12 offline lab.
const assert=require("node:assert/strict");
const {readFileSync}=require("node:fs");
const {join}=require("node:path");
const vm=require("node:vm");
const read=file=>readFileSync(join(__dirname,"../book/saim",file),"utf8");
const html=read("ch12/evidence.html");
const model=html.match(/<script id="model">([\s\S]*?)<\/script>/)[1];
const ui=html.match(/<script>([\s\S]*?)<\/script>/)[1];
const lab=vm.runInNewContext(model+"\n({ids,words,laws,s,physics,curves,select,contrast,shifted,transfer,audit})");
const close=(a,b,tol=1e-12)=>assert.ok(Math.abs(a-b)<tol,a+" vs "+b);
const total=xs=>xs.reduce((a,b)=>a+b,0);
const mean=xs=>total(xs)/xs.length;
const normalize=xs=>xs.map(x=>x/total(xs));
const softmax=z=>normalize(z.map(Math.exp));
const verify=(p,q,tol=1e-12)=>{
  assert.equal(p.length,q.length);
  p.forEach((v,i)=>close(v,q[i],tol));
};
const distribution=p=>{
  assert.equal(p.length,4);
  assert.ok(p.every(v=>v>=0&&v<=1));
  close(total(p),1);
};
const csv=file=>read(file).trim().split("\n").slice(1).map(line=>line.split(","));
assert.equal(lab.ids,"MOID");
const parent=JSON.parse(read("reference/ch02/sft_parent.json"));
const {tokens,rows,weights}=parent;
const path=JSON.parse(read("reference/ch04/control.json")).tags.child.paths;
path.forEach((p,i)=>assert.equal(lab.words[i],p.tokens.slice(0,-1).join(" ")));
const {spec}=JSON.parse(read("reference/ch11/checkpoint.json")).state;
verify(lab.s,spec.reference);
const history=csv("reference/ch11/students.csv").filter(r=>+r[0]===4);
assert.equal(history.length,64);
const laws={parent:[spec.reference]};
for(const a of spec.arms){
  const data=history.filter(r=>r[1]===a);
  assert.equal(data.length,16);
  laws[a]=data.map((row,k)=>{
    assert.equal(+row[2],k);
    const p=row.slice(9,13).map(Number);
    const exact=lab.laws[a][a==="soft"?0:k];
    distribution(exact);
    verify(exact,p,5.1e-11);
    return exact;
  });
}

// Recompute the supervised revision on the full model independently. The
// physics tag uses the child's candidate set including the duplicated Air.
const counts=[0,0,0,0];
for(const row of csv("reference/ch09/pools.csv")){
  if(row[0]!=="SFT"||+row[2]>=64)continue;
  for(const choice of row.slice(4,6)){
    const index=lab.ids.indexOf(choice[0]);
    assert.ok(index>=0);
    counts[index===3?0:index]++;
  }
}
assert.deepEqual(counts,[1110,595,343,0]);
function next(model,tag,prev){
  return softmax(model[rows.indexOf(prev)].map((v,i)=>v+model[rows.indexOf(tag)][i]));
}
function visit(j,callback){
  let prev="<start>";
  for(const token of path[j].tokens){
    callback(prev,tokens.indexOf(token));
    prev=token;
  }
}
const revised=weights.map(row=>row.slice());
for(const [j,freq] of counts.entries()){
  visit(j,(prev,id)=>{
    const probs=next(weights,"child",prev);
    for(const name of [prev,"child"]){
      const row=revised[rows.indexOf(name)];
      probs.forEach((p,i)=>row[i]+=freq*((i===id?1:0)-p)/(6*total(counts)));
    }
  });
}
function prior(tag){
  return normalize(path.map((_,j)=>{
    let p=1;
    visit(j,(prev,k)=>p*=next(revised,tag,prev)[k]);
    return p;
  }));
}
verify(prior("child"),lab.s);
const physics=prior("student");
verify(physics,lab.physics);

// Recursively propagate the winning law by adding one candidate. This
// tests the full 1..128 grid without using the analytic powers in the UI.
const [m,o]=JSON.parse(read("reference/ch03/reward.json")).weights;
const reward=[m,o,0,2*m];
const scores={count:reward,ai:spec.reward,first:[0,0,0,0]};
const curves={};
for(const [a,ps] of Object.entries(laws)){
  curves[a]={};
  for(const [rule,ranking] of Object.entries(scores)){
    let win=ps.map(p=>p.slice());
    const any=ps.map(p=>p[0]);
    const path=[];
    for(let n=1;n<=128;n++){
      const row=lab.curves[a][rule][n-1];
      const p=reward.map((_,j)=>mean(win.map(q=>q[j])));
      path.push(win.map(q=>q[0]));
      close(row.any,mean(any));
      close(row.single,mean(ps.map(q=>q[0])));
      close(row.pass,p[0]);
      close(row.lost,mean(any)-p[0]);
      close(row.echo,p[3]);
      close(row.score,total(p.map((q,j)=>q*reward[j])));
      close(row.tokens,n*mean(ps.map(q=>6+q[3])));
      assert.equal(row.lookups,rule==="first"?0:n);
      assert.ok(row.lost>=-1e-14&&row.pass+row.echo<=1+1e-14);
      win=win.map((q,k)=>{
        distribution(q);
        verify(lab.select(ps[k],n,rule),q);
        any[k]+=(1-any[k])*ps[k][0];
        const out=[0,0,0,0];
        q.forEach((v,i)=>ps[k].forEach((u,j)=>{
          out[ranking[j]>ranking[i]?j:i]+=u*v;
        }));
        return normalize(out);
      });
    }
    curves[a][rule]=path;
  }
}
for(const rule of Object.keys(scores)){
  for(let n=1;n<=128;n++){
    const d=curves.filter[rule][n-1].map((v,i)=>v-curves.rl[rule][n-1][i]);
    const pair=lab.contrast(n,rule);
    close(pair.delta,mean(d));
    close(pair.se,Math.sqrt(total(d.map(x=>(x-mean(d))**2))/15)/4);
  }
}
assert.ok(lab.contrast(1,"count").delta>0&&lab.contrast(4,"count").delta<0);
assert.ok(lab.curves.filter.count[127].score>lab.curves.filter.count[3].score);
assert.ok(lab.curves.filter.count[127].pass<.04);
assert.ok(lab.curves.filter.ai[3].pass<1-(1-lab.curves.filter.ai[0].pass)**4);

// Modify first-word weights on the actual revised model. Independently
// rescore the four complete stopped replies and compare both tag laws.
function lifted(tag,p,lambda){
  const saved=revised[0];
  const shifts=[0,1,2].map(i=>lambda*Math.log(p[i]/lab.s[i]));
  revised[0]=saved.slice();
  shifts.forEach((v,i)=>revised[0][tokens.indexOf(path[i].tokens[0])]+=v);
  const law=prior(tag);
  revised[0]=saved;
  return law;
}
const gap=(p,q)=>Math.log(p[0]*q[1]/(q[0]*p[1]));
for(const [a,ps] of Object.entries(laws)){
  ps.forEach(p=>verify(lifted("child",p,1),p));
  for(let j=0;j<=100;j++){
    const lambda=j/100;
    const qs=ps.map(p=>lifted("student",p,lambda));
    qs.forEach((q,k)=>{
      distribution(q);
      verify(q,lab.shifted(ps[k],lambda));
    });
    for(const w of [0,.37,.5,1]){
      const stats=lab.transfer(a,lambda,w);
      close(stats.child,mean(ps.map(p=>p[0])));
      close(stats.student,mean(qs.map(q=>q[1])));
      close(stats.success,mean(ps.map((p,k)=>w*p[0]+(1-w)*qs[k][1])));
      close(stats.interaction,mean(ps.map((p,k)=>gap(p,qs[k]))));
      if(lambda===1)close(stats.interaction,gap(lab.s,lab.physics));
    }
  }
}

// Check both no-bit and fitted-bit columns against the Python summary.
// Each comparison averages four equally weighted core cases by seed.
const report=csv("reference/ch12/summary.csv");
assert.equal(report.length,20);
for(const row of report){
  const [arm,route,bit]=row;
  const vals=lab.audit(arm,Number(route==="shared"),Number(bit));
  verify(vals,[...row.slice(3,7),row[11],row[13]].map(Number),5.1e-11);
}
for(const arm of Object.keys(laws)){
  for(let step=0;step<=100;step++){
    const a=lab.audit(arm,step/100,false),b=lab.audit(arm,step/100,true);
    verify(a.slice(0,2),b.slice(0,2));
    for(const j of [2,3,4])assert.ok(a[j]<b[j]);
    assert.ok(a[5]>b[5]);
    close(b[4],mean(b.slice(0,4)));
  }
}

// Drive the no-network UI, including narrow displays and the two endpoints.
const nodes={},window={addEventListener(event,fn){this[event]=fn;}};
for(const [,id] of html.split("<script")[0].matchAll(/ id="(\w+)"/g)){
  assert.ok(!nodes[id]);
  nodes[id]={clientWidth:500,addEventListener(event,fn){this[event]=fn;},
             setAttribute(key,value){this[key]=value;}};
}
const document={getElementById:id=>nodes[id]};
for(const id of ["n","share","child"])nodes[id].value=html.match(new RegExp('id="'+id+'"[^>]*value="([^"]+)"'))[1];
for(const id of ["writer","rule","arm"])nodes[id].value=html.split('id="'+id+'"')[1].match(/option value="(\w+)"/)[1];
vm.runInNewContext(model+"\n"+ui,{document,window});
assert.equal(nodes.coverage.textContent,"99.94%");
assert.equal(nodes.pass.textContent,"89.76%");
assert.equal(nodes.lost.textContent,"10.18%");
assert.match(nodes.finding.textContent,/93.07% with 2/);
assert.match(nodes.paired.textContent,/k = 4.*−0.48/);
assert.match(nodes.liftRows.innerHTML,/56.16%.*84.37%.*53.11%.*21.70%.*54.64%.*53.03%.*1.2227.*1.2227/);
assert.match(nodes.cells.innerHTML,/29.79%.*64.02%.*1.0270.*0.3371/);
const initial=nodes.sharePlot.innerHTML;
for(const arm of Object.keys(laws)){
  nodes.writer.value=arm;
  nodes.writer.change();
  for(const rule of Object.keys(scores)){
    nodes.rule.value=rule;
    nodes.rule.change();
    for(const n of [1,4,16,128]){
      nodes.n.value=String(n);
      nodes.n.input();
      assert.equal(+nodes.budget.textContent,n);
      assert.doesNotMatch(nodes.searchPlot.innerHTML+nodes.rows.innerHTML,/NaN|undefined|Infinity/);
      if(rule==="ai"||n===1)assert.equal(nodes.lost.textContent,"0.00%");
      assert.equal(nodes.sharePlot.innerHTML,initial);
    }
  }
}
const first=nodes.searchPlot.innerHTML;
for(const arm of spec.arms){
  nodes.arm.value=arm;
  nodes.arm.change();
  for(const lambda of [0,50,100]){
    nodes.share.value=String(lambda);
    nodes.share.input();
    const fixedFour=nodes.cells.innerHTML;
    for(const child of [0,50,100]){
      nodes.child.value=String(child);
      nodes.child.input();
      assert.equal(nodes.lambda.textContent,(lambda/100).toFixed(2));
      assert.equal(nodes.mix.textContent,child+"%");
      assert.equal(nodes.share["aria-valuetext"],nodes.lambda.textContent);
      assert.equal(nodes.child["aria-valuetext"],nodes.mix.textContent);
      assert.doesNotMatch(nodes.sharePlot.innerHTML+nodes.liftRows.innerHTML,/NaN|undefined|Infinity/);
      assert.equal(nodes.searchPlot.innerHTML,first);
      assert.equal(nodes.cells.innerHTML,fixedFour);
    }
  }
}
nodes.sharePlot.clientWidth=nodes.searchPlot.clientWidth=275;
window.resize();
for(const key of ["searchPlot","sharePlot"])assert.match(nodes[key].innerHTML,/viewBox="0 0 275 251"/);
console.log("Checked the 288-parameter revision, all 64 final checkpoints, 1,920 search conditions, 101 sharing levels, all 20 audit rows and both panels’ controls.");

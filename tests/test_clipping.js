// From any directory, run node tests/test_clipping.js. No browser required.
const assert = require("node:assert/strict");
const {readFileSync} = require("node:fs");
const {join} = require("node:path");
const vm = require("node:vm");
const read = file => readFileSync(join(__dirname,"../book/saim",file),"utf8");
const control = JSON.parse(read("reference/ch04/control.json"));
const html = read("ch05/clipping.html");
const model = html.match(/<script id="model">([\s\S]*?)<\/script>/)[1];
const ui = html.match(/<script>([\s\S]*?)<\/script>/)[1];
const {ref,point,words} = vm.runInNewContext(model+"\n({ref,point,words})");
const close = (x,y,tol=1e-12)=>assert.ok(Math.abs(x-y)<tol,x+" vs "+y);

// Reconstruct the shaped reward from each stopped path using the old policy.
assert.equal(control.beta,1);
for (const [tag,saved] of Object.entries(control.tags)) {
  const q = saved.reference;
  const d = q[3]/(q[0]+q[3]);
  const h = q[0]+q[3];
  // Compare the root gains with the original four-leaf objective, keeping h fixed.
  const exact = repeat=>[h*(1-repeat),q[1],q[2],h*repeat].reduce((sum,p,j)=>
    sum+p*(saved.paths[j].rewards.at(-1)-Math.log(p/q[j])),0);
  close(ref,d);
  assert.deepEqual(Array.from(words[tag]),saved.paths[0].tokens.slice(0,2));
  assert.equal(words[tag][0],saved.paths[3].tokens[1]);
  for (const b of [d,.10]) {
    const rD = saved.paths[3].rewards.at(-1)-Math.log(b/d);
    const rM = saved.paths[0].rewards.at(-1)-Math.log((1-b)/(1-d));
    const v = b*rD+(1-b)*rM;
    const ad = rD-v, am = rM-v;
    if (b===d) {
      close(v,saved.paths[0].values[1]);
      close(ad,saved.paths[3].advantages[1]);
      close(am,saved.paths[0].advantages[1]);
    }
    for (const eps of [.1,.2,.3]) {
      // Evaluate both arguments of the min without the sign shortcuts.
      const term = (a,r)=>Math.min(a*r,a*Math.max(1-eps,Math.min(1+eps,r)));
      const objective = z=>{
        const p = 1/(1+(1-b)/b*Math.exp(-z));
        return b*term(ad,p/b)+(1-b)*term(am,(1-p)/(1-b));
      };
      let previous = -Infinity;
      for (let i=-100;i<=300;i++) {
        const z = i/100, s = point(b,z,eps);
        const p = 1/(1+(1-b)/b*Math.exp(-z));
        close(s.p,p);
        close(s.D.a,ad);
        close(s.M.a,am);
        close(s.D.ratio,p/b);
        close(s.M.ratio,(1-p)/(1-b));
        close(s.D.value,term(ad,p/b));
        close(s.M.value,term(am,(1-p)/(1-b)));
        close(s.value,objective(z));
        close(s.clipped,h*objective(z));
        close(s.actual,exact(p)-exact(b));
        const step=1e-6;
        close(s.slope,(objective(z+step)-objective(z-step))/(2*step),1e-9);
        assert.ok(s.value>=previous-1e-12);
        previous=s.value;
        assert.equal(s.D.state,s.D.ratio>1+eps?"flat":"active");
        assert.equal(s.M.state,s.M.ratio<1-eps?"flat":"active");
      }
      const initial = point(b,0,eps);
      close(initial.value,0);
      close(initial.slope,b*(1-b)*(rD-rM));
      close(initial.D.ratio,1);
      close(initial.M.ratio,1);
      assert.ok(0<initial.D.knee && initial.D.knee<initial.M.knee && initial.M.knee<3);
      for (const key of ["D","M"]) {
        const corner = point(b,initial[key].knee,eps);
        close(corner[key].ratio,corner[key].edge);
        assert.equal(corner[key].state,"corner");
        assert.equal(corner.slope,null);
      }
      const end = point(b,3,eps);
      assert.ok(end.D.ratio>1+eps && end.M.ratio<1-eps);
      assert.equal(end.slope,0);
    }
  }
}
for(const line of read("reference/ch05/step_04_clip.txt").trim().split("\n").slice(2,6)) {
  const [d,clipped,slope,actual]=line.trim().split(/\s+/).map(Number);
  const shift=Math.log(d/(1-d))-Math.log(ref/(1-ref));
  const s=point(ref,shift,.2);
  const h=control.tags.child.reference[0]+control.tags.child.reference[3];
  close(s.clipped,clipped,5.1e-7);
  close(s.actual,actual,5.1e-7);
  close(h*s.slope/(d*(1-d)),slope,5.1e-7);
}
console.log("Checked both readers, two rollout laws, three clip widths and 401 shifts against the stopped paths and finite differences.");

// Run the page's event handlers against a minimal document.
const ids = Array.from(html.matchAll(/ id="([^"]+)"/g),m=>m[1]);
assert.equal(ids.length,new Set(ids).size);
const nodes = Object.fromEntries(ids.map(id=>[id,{
  setAttribute(name,value){ this[name]=value; },
  addEventListener(event,fn){ this[event]=fn; }
}]));
const document = {getElementById(id){ return nodes[id]; }};
nodes.reader.value="child";
nodes.old.value="initial";
nodes.eps.value="0.20";
nodes.shift.value="1";
vm.runInNewContext(model+"\n"+ui,{document});
const initialChart = nodes.chartD.innerHTML;
assert.equal(nodes.after.textContent,"8.09%");
assert.equal(nodes.ratioD.textContent,"2.5794");
assert.equal(nodes.statusD.textContent,"Flat");
assert.equal(nodes.statusM.textContent,"Active");
assert.equal(nodes.slope.textContent,"+0.004174");
assert.match(nodes.gain.textContent,/55\.22%.*\+0\.007544.*\+0\.033303/);
assert.equal(nodes.shift["aria-valuetext"],"+1.00 logit change");
assert.equal(nodes.one["aria-pressed"],"true");
nodes.back.click();
assert.equal(nodes.statusD.textContent,"Active");
assert.match(nodes.finding.textContent,/lower edge/);
nodes.three.click();
assert.equal(nodes.statusM.textContent,"Flat");
assert.equal(nodes.slope.textContent,"0.000000");
assert.match(nodes.gain.textContent,/\+0\.012016.*−0\.034905/);
assert.doesNotMatch(nodes.finding.textContent,/Keep increasing/);
nodes.zero.click();
assert.match(nodes.gain.textContent,/is 0\.000000.*is 0\.000000/);
nodes.old.value="later";
nodes.old.input();
nodes.zero.click();
assert.equal(nodes.ratioM.textContent,"1.0000");
assert.equal(nodes.ratioD.textContent,"1.0000");
assert.equal(nodes.before.textContent,"10.00%");
assert.equal(nodes.ref.textContent,"3.13%");
nodes.reader.value="student";
nodes.reader.input();
assert.match(nodes.repeat.textContent,/Rayleigh/);
assert.match(nodes.continue.textContent,/scattering/);
for(const old of ["initial","later"]) {
  nodes.old.value=old;
  nodes.old.input();
  for(const eps of ["0.10","0.20","0.30"]) {
    nodes.eps.value=eps;
    nodes.eps.input();
    for(const shift of ["-1","0","0.25","1","3"]) {
      nodes.shift.value=shift;
      nodes.shift.input();
      for(const id of ["chartD","chartM"]) {
        const svg = nodes[id].innerHTML;
        assert.match(svg,/role="img" aria-label=/);
        assert.doesNotMatch(svg,/NaN|Infinity|undefined/);
        for(const [,pts] of svg.matchAll(/points="([^"]+)"/g)) {
          for(const pt of pts.split(" ")) {
            const [x,y] = pt.split(",").map(Number);
            assert.ok(x>=65-1e-9 && x<=389+1e-9 && y>=15-1e-9 && y<=151+1e-9);
          }
        }
      }
    }
  }
}
nodes.reset.click();
assert.equal(nodes.chartD.innerHTML,initialChart);
assert.equal(nodes.reader.value,"child");
assert.equal(nodes.old.value,"initial");
assert.equal(nodes.eps.value,"0.20");
assert.equal(nodes.shift.value,"1");
console.log("Checked both plots, the old/reference distinction, controls and reset.");

(() => {
  const get = id => document.getElementById(id);
  const errors = [];
  function expect(test, label) { if (!test) errors.push(label) }
  const width = window.innerWidth;
  const fits = () => document.documentElement.scrollWidth <= width+1;
  expect(get("jump").options.length===154 && fits(), "initial view");
  const change = (id, value) => {
    get(id).value = value;
    get(id).dispatchEvent(new Event(id==="search"?"input":"change"));
  };
  const counts = [8,11,13,9,13,13,14,16,14,15,16,12];
  counts.forEach((n,i) => {
    change("chapter",String(i+1));
    expect(get("jump").options.length===n, "chapter "+(i+1));
    expect(get("prev").disabled && !get("next").disabled, "first "+(i+1));
  });
  get("clear").click();
  const ids = new Set();
  for (const opt of Array.from(get("jump").options)) {
    change("jump", opt.value);
    const id = opt.value;
    expect(get("name").textContent.startsWith("Listing "+id+" ") && fits(),id+" title");
    expect(get("check").textContent && get("finding").textContent,id+" review");
    const excerpt = Array.from(get("code").children).map(row=>row.textContent);
    expect(excerpt.length>0,id+" excerpt");
    ids.add(get("filename").textContent);
    get("full").click();
    const selected = Array.from(get("code").querySelectorAll(".highlight")).map(row=>row.textContent);
    expect(JSON.stringify(excerpt)===JSON.stringify(selected) && fits(),id+" program");
    get("result").click();
    expect(!get("out").hidden && get("out").textContent.length && fits(),id+" output");
    get("excerpt").click();
  }
  expect(ids.size===72 && get("next").disabled,"program coverage");
  get("prev").click();expect(get("jump").value==="12.11","previous");
  get("next").click();expect(get("jump").value==="12.12","next");
  change("search","not-in-any-listing");
  expect(!get("empty").hidden && get("entry").hidden,"empty");
  change("search","3.1");
  expect(get("jump").options.length===1 && get("jump").value==="3.1","exact number");
  change("search","level_mass");
  expect(get("jump").options.length===4,"shared selection law");
  get("clear").click();
  change("jump","3.11");
  document.documentElement.dataset.passed=String(!errors.length);
  return JSON.stringify({width,programs:ids.size,errors});
})()

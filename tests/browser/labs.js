// Run inside a freshly loaded lab. Check what a reader sees, independently
// of the model functions covered by the chapter-specific Node tests.
(() => {
  const one = selector => document.querySelector(selector);
  const all = selector => Array.from(document.querySelectorAll(selector));
  const id = key => document.getElementById(key);
  const read = key => id(key).innerText.trim();
  const click = key => id(key).click();
  const radio = key => one('input[value="' + key + '"]').labels[0].click();
  const errors = [], observations = [];
  // Published labs share a directory. Their headers identify the chapter.
  const chapter = Number((document.baseURI.match(/ch(\d+)\//) ||
                          one('header')?.textContent.match(/Chapter (\d+)/))?.[1]);
  let checks = 0;
  window.addEventListener("error", event => errors.push(event.message));
  function check(ok, message) {
    checks++;
    if (!ok) errors.push(message);
  }
  function expect(key, ...items) {
    const actual = read(key);
    for (const item of items) {
      check(actual.includes(item), key + " expected " + item + ", saw " + actual);
    }
    observations.push([key, actual]);
  }
  function set(key, value) {
    const control = id(key);
    control.value = String(value);
    check(control.value === String(value), key + " unavailable value " + value);
    for (const type of ["input", "change"]) {
      control.dispatchEvent(new Event(type, {bubbles: true}));
    }
  }
  function inspect(state) {
    const note = reason => state + " · " + reason;
    check(document.documentElement.scrollWidth <= innerWidth, note("page overflow"));
    check(!/\b(?:NaN|Infinity|undefined)\b/.test(document.body.innerText), note("invalid result"));
    for (const el of all("body *")) {
      const box = el.getBoundingClientRect();
      if (box.width === 0 || box.height === 0) continue;
      const label = el.id || el.tagName + "." + (el.className.baseVal || el.className);
      if (el.clientWidth && !el.matches("input,textarea")) {
        check(el.scrollWidth <= el.clientWidth + 2, note("clipped contents of " + label));
      }
      if (el.matches("input,select,textarea")) {
        check(el.labels.length || el.ariaLabel || el.hasAttribute("aria-labelledby"),
          note("missing label on " + label));
      }
      if (el.matches("select")) {
        check(box.height >= 36, note("short select " + label));
        check(el.selectedIndex >= 0, note("no selection " + label));
      }
    }
    for (const svg of all("svg")) {
      const box = svg.getBoundingClientRect();
      if (!box.width) continue;
      const labels = allWithin(svg, "text");
      for (const [i, t] of labels.entries()) {
        const r = t.getBoundingClientRect();
        check(r.left >= box.left - 2 && r.right <= box.right + 2 &&
              r.top >= box.top - 2 && r.bottom <= box.bottom + 2,
              note("axis label outside chart " + t.textContent));
        for (const other of labels.slice(i + 1)) {
          const b = other.getBoundingClientRect();
          check(Math.min(r.right, b.right) - Math.max(r.left, b.left) < 1 ||
                Math.min(r.bottom, b.bottom) - Math.max(r.top, b.top) < 1,
                note("labels overlap " + t.textContent + " / " + other.textContent));
        }
      }
    }
  }
  function allWithin(root, query) {
    return Array.from(root.querySelectorAll(query));
  }
  try {
    inspect("loaded");
    for (const summary of all("summary")) {
      if (!summary.parentNode.open) summary.click();
      check(summary.parentNode.open, "disclosure failed to open");
    }
    inspect("expanded");
    switch (chapter) {
      case 1:
        expect("child", "+3.8283"); expect("student", "+2.0194"); expect("gap", "+1.8089");
        radio("none"); check(id("rate").disabled, "step size should be disabled");
        radio("student"); expect("child", "−2.0194");
        radio("both"); set("rate", 0); expect("child", "0.0000");
        set("rate", 1); expect("child", "+0.9278"); expect("student", "−0.9278"); expect("gap", "+1.8556");
        check(id("gap").offsetTop === id("child").offsetTop, "margin values misaligned");
        break;
      case 2:
        expect("results", "1.016114", "+0.00568182");
        radio("record"); expect("results", "1.042921", "+0.01406250");
        radio("cut"); expect("results", "partial dialogue");
        check(id("weighting").disabled, "incomplete record accepted");
        inspect("cut");
        radio("prompt"); expect("results", "no targets");
        radio("short"); check(!id("weighting").disabled, "weighting still disabled");
        radio("token"); expect("results", "1.016114");
        break;
      case 3:
        expect("success", "89.84%"); expect("guarded", "97.82%");
        for (const btn of all("button")) {
          btn.click(); check(btn.ariaPressed === "true", "preset " + btn.innerText);
        }
        expect("success", "32.71%"); expect("guarded", ">99.99%");
        radio("student"); expect("target", "Rayleigh"); set("budget", 5); expect("success", "89.84%");
        break;
      case 4:
        expect("match", "70.15%"); expect("kl", "0.3138");
        set("beta", 0.5); expect("match", "44.76%"); expect("kl", "1.6176");
        expect("feasibility", "bigram cannot");
        set("rule", "exact"); expect("match", "89.47%"); expect("kl", "0.3039");
        set("reader", "student"); set("beta", 0.1); inspect("student exact");
        click("reset"); expect("match", "70.15%");
        set("reader", "student"); set("beta", 0.1); expect("tree", "scattering");
        break;
      case 5:
        click("zero"); expect("ratioD", "1.0000"); expect("gain", "0.000000");
        click("one"); expect("after", "8.09%"); expect("ratioD", "2.5794");
        expect("slope", "+0.004174"); expect("statusD", "Flat"); expect("statusM", "Active");
        click("three"); expect("gain", "+0.012016", "−0.034905"); expect("slope", "0.000000");
        set("old", "later"); expect("before", "10.00%"); expect("ref", "3.13%");
        set("eps", "0.30"); set("reader", "student"); click("back"); inspect("rollout changed");
        click("reset"); set("shift", 3); expect("statusM", "Flat");
        break;
      case 6:
        expect("hit", "79.59%"); click("mid"); expect("hit", "32.49%");
        expect("possible", "44.82%"); expect("vote", "75.00%"); expect("loss", "0.502121");
        click("high"); expect("pD", "95.00%"); click("low");
        set("reader", "student"); set("beta", "0.5"); set("mass", 99);
        expect("loss", "0.502121"); inspect("other reader");
        click("reset"); expect("scope", "70.12%"); expect("results", "70.14%"); click("mid");
        break;
      case 7:
        click("one"); expect("zeros", "6 of 8"); expect("g7", "+2.000");
        click("two"); click("tied"); expect("zeros", "8 of 8");
        click("first"); set("pick7", "D"); expect("zeros", "6 of 8");
        click("radii"); expect("mean", "0.750"); expect("sd", "0.433");
        expect("l0", "+0.286"); expect("l6", "−0.857"); expect("g7", "−1.732");
        check(id("pick7").value === "−6" && id("pick7").clientWidth >= 56, "negative radius clipped");
        break;
      case 8:
        for (const [key, bits] of Object.entries({original:"1111", echo:"0100", reverse:"1110", cut:"0000"})) {
          click(key);
          const labels = ["strict","loose","length","exact"].map(k => read(k)==="Pass" ? 1 : 0);
          check(labels.join("") === bits, key + " verdict");
        }
        click("ice"); set("answer", "Air spreads blue light around"); expect("exact", "Pass");
        click("stop"); expect("strict", "Fail"); click("stop");
        click("same"); expect("groupResult", "tie"); click("pair"); click("first");
        set("draw7", "D"); expect("groupResult", "+2.000", "−1.732");
        set("rule", "loose"); expect("groupResult", "+0.378");
        set("rule", "length"); expect("groupResult", "−2.646");
        click("echo"); click("one"); set("rule", "strict");
        break;
      case 9:
        expect("decision", "M3 (0.250)", "D4 (0.150)");
        click("chapter"); expect("poolCost", "29 generation");
        check(!id("results").rows[0].innerText.includes("tied"), "unique plurality winner marked tied");
        click("swap"); click("repair"); click("empty"); expect("pairResult", "No draw");
        for (let k=0; k<8; k++) click("add");
        expect("poolCost", "8 of 8"); inspect("largest pool");
        for (let k=0; k<8; k++) click("remove");
        expect("poolCost", "1 of 8"); set("draw0", "O3"); click("pair");
        set("draws", 16); expect("coverage", ">99.99%");
        set("method", "least"); set("draws", 4);
        expect("coverage", "95.32%"); expect("selected", "95.32%"); expect("sound", "87.14%");
        break;
      case 10:
        expect("source", "seed 1 · trial 36"); set("bias", 1.8);
        expect("mean", "26.44%"); expect("corrected", "14.29%");
        click("swap"); expect("mean", "73.56%"); expect("corrected", "85.71%");
        expect("results", "30.07%", "68.59%"); set("pair", 5);
        set("round", 4); set("metric", "O"); expect("metricTitle", "P(O)");
        set("metric", "I"); expect("metricTitle", "P(I)"); expect("results", "<0.01%");
        break;
      case 11:
        expect("mass", "85.53%", "84.07%", "2.65%"); expect("air", "86.72%");
        expect("loss", "0.00522"); expect("results", "96.31%", "93.91%");
        set("keep", 1); expect("echo", "3.05%"); expect("ceiling", "96.95%");
        click("unlock"); expect("echo", "0.00%"); expect("ceiling", "100.00%");
        set("tau", 0.5); set("metric", "D"); set("n", 16);
        expect("results", "0.00009%");
        break;
      case 12:
        expect("pass", "89.76%"); expect("coverage", "99.94%"); expect("lost", "10.18%");
        expect("paired", "−0.48"); expect("cells", "29.79%", "64.02%");
        set("n", 1); expect("pass", "84.37%"); expect("paired", "4.76");
        set("n", 32); set("writer", "rl"); set("rule", "ai");
        check(read("coverage") === read("pass"), "AI missed an available M");
        set("n", 128); inspect("maximum list"); set("rule", "first"); expect("pass", "79.61%");
        set("arm", "rl"); set("child", 100); set("arm", "filter"); set("child", 50);
        set("share", 0); expect("liftRows", "84.37%", "53.11%", "68.74%", "2.9063");
        expect("cells", "39.37%", "74.16%"); expect("topic", "343");
        break;
      default: errors.push("unknown lab");
    }
    inspect("worked");
  } catch (e) {
    errors.push(String(e) + " at " + e.line);
  }
  document.documentElement.dataset.passed = String(!errors.length);
  return JSON.stringify({chapter,width:innerWidth,userAgent:navigator.userAgent,checks,errors,observations}, null, 2);
})()

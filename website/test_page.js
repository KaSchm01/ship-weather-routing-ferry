// Run the built page in jsdom and exercise every control (needs node with the jsdom package):
//     node website/test_page.js website/index.html [folder for SVG snapshots]
// Checks: the scripts run without error, every number in the text is filled, every traced voyage, forecast
// quality and trust renders without NaN / undefined / null, and the buttons work. Exit code 1 if anything is wrong.
const fs = require("fs"); const { JSDOM, VirtualConsole } = require("jsdom");
const html = fs.readFileSync(process.argv[2], "utf8"), out = process.argv[3];
const problems = [];
const vc = new VirtualConsole();
vc.on("error", (e) => problems.push("console.error: " + e));
vc.on("jsdomError", (e) => { const m = String(e.detail || e.message || e); if (!/Could not parse CSS/.test(m) && !/not implemented/i.test(m)) problems.push("jsdomError: " + m); });
const dom = new JSDOM(html, { runScripts: "dangerously", pretendToBeVisual: true, virtualConsole: vc,
  beforeParse(w) {      // what a browser has and jsdom lacks: element sizes, ResizeObserver, matchMedia
    w.ResizeObserver = class { observe() {} disconnect() {} };
    w.matchMedia = () => ({ matches: false, addEventListener() {} });
    Object.defineProperty(w.Element.prototype, "clientWidth", { get() { return this.closest && this.closest(".kfig") ? 420 : 1100; } });
    Object.defineProperty(w.Element.prototype, "clientHeight", { get() { return this.closest && this.closest(".kfig") ? 250 : 380; } });
  } });
const w = dom.window, doc = w.document, $ = (s) => doc.querySelector(s), $$ = (s) => Array.from(doc.querySelectorAll(s));
const bad = /NaN|undefined|Infinity|\bnull\b|\[object|\{\{|\/\*[A-Z]+\*\//;
const check = (what, text) => { const m = bad.exec(text); if (m) problems.push(what + ": contains '" + m[0] + "' near: " + text.slice(Math.max(0, m.index - 60), m.index + 40)); };
const fire = (node, type) => node.dispatchEvent(new w.Event(type, { bubbles: true }));
const text = doc.body.cloneNode(true); text.querySelectorAll("script").forEach((s) => s.remove());
check("text of the page", text.textContent);
for (const id of ["strip", "lines", "kcurve", "map"]) { const svg = $("#" + id + " svg"); if (!svg || svg.innerHTML.length < 200) problems.push("nothing drawn in #" + id); else check(id, svg.innerHTML); }
if (/skill rule|voyage outcomes|told σ \(/.test($("#table").textContent + $("#legend").textContent)) problems.push("a removed variant is still listed");
if ($$("#table tbody tr").length !== 10) problems.push("results table has " + $$("#table tbody tr").length + " rows");
if ($$("#tiles .tile").length !== 4) problems.push("tiles missing");
let states = 0;
for (const b of $$("#hskill button")) { fire(b, "click"); check("hero " + b.dataset.skill, $("#tiles").textContent + $("#skill-note").textContent + $("#strip svg").innerHTML);
  if ($$("#strip svg circle").length < 600) problems.push("hero " + b.dataset.skill + ": too few dots"); }
const nV = +/\/ (\d+)/.exec($("#vlabel").textContent)[1], nK = +$("#kslider").max + 1;
for (const b of $$("#tskill button")) { fire(b, "click");
  for (let v = 0; v < nV; v++) {
    for (let k = 0; k <= nK; k++) {
      if (k < nK) { $("#kslider").value = String(k); fire($("#kslider"), "input"); } else fire($("#klearn"), "click");
      for (const pos of [0, 371, 1000]) { $("#scrub").value = String(pos); fire($("#scrub"), "input");
        const what = `sigma ${b.dataset.skill}, voyage ${v + 1}, trust ${k < nK ? k : "learned"}, time ${pos}`;
        check(what, $(".readout").textContent + $("#vsum").textContent + $("#kval").textContent + $("#vlabel").textContent);
        for (const id of ["sh-base", "sh-k"]) check(what + " " + id, doc.getElementById(id).getAttribute("transform"));
        states++; }
      for (const id of ["rt-base", "rt-k", "rt-pf"]) { const d = doc.getElementById(id).getAttribute("d"); if (!d || d.length < 20) problems.push("no route " + id); else check(id, d); }
      check("trust chart", $("#kcurve svg").innerHTML);
    }
    fire($("#nextv"), "click");
  }
}
fire($("#prevv"), "click"); fire($("#play"), "click"); fire($("#play"), "click");
// the method explainer: every button, every table row, the chart points and the labels of the strip chart
let explained = 0; const seen = new Set();
const checkPanel = (what) => { const p = $("#explain"); if (p.textContent.length < 300 || p.querySelectorAll("li").length < 2 || !/Result\./.test(p.textContent)) problems.push(what + ": explanation missing or short");
  check(what + " explanation", p.textContent); check(what + " chart", $("#lines svg").innerHTML); seen.add(p.querySelector("h3").textContent); explained++; };
checkPanel("default");
for (const b of $$("#legend .mbtn")) { fire(b, "click"); checkPanel("button " + b.dataset.m);
  if (b.getAttribute("aria-pressed") !== "true" || $$("#legend .mbtn[aria-pressed=true]").length !== 1) problems.push("button state wrong for " + b.dataset.m); }
for (const tr of $$("#table tbody tr")) { fire(tr, "click"); checkPanel("row " + tr.dataset.m); if (!tr.classList.contains("sel")) problems.push("row not marked " + tr.dataset.m); }
for (const c of $$("#lines svg circle[data-k]").slice(0, 12)) { fire(c, "click"); checkPanel("chart point " + c.dataset.k); }
for (const t of $$("#strip svg text[data-m]")) { fire(t, "click"); checkPanel("strip label " + t.dataset.m); }
if ($$("#legend .mbtn").length !== 7) problems.push("expected 7 method buttons, found " + $$("#legend .mbtn").length);
if (seen.size < 10) problems.push("only " + seen.size + " distinct explanations");
if (out) {
  fs.mkdirSync(out, { recursive: true });
  const save = (sel, name, W, H) => { const svg = $(sel); if (!svg) return; const vb = svg.getAttribute("viewBox");
    fs.writeFileSync(`${out}/${name}.svg`, svg.outerHTML.replace("<svg ", `<svg xmlns="http://www.w3.org/2000/svg" ${vb ? "" : `viewBox="0 0 ${W} ${H}"`} width="${W}" `)); };
  fire($("#hskill button"), "click"); fire($$("#tskill button")[3], "click"); fire($("#klearn"), "click"); $("#scrub").value = "450"; fire($("#scrub"), "input");
  fire($$("#table tbody tr").find((r) => r.dataset.m === "trust_0.5"), "click"); save("#lines svg", "lines_fixed05", 1100, 380);
  fire($$("#legend .mbtn").find((b) => b.dataset.m === "learned:trust_hindsight"), "click");
  fs.writeFileSync(`${out}/explain.html`, $("#explain").outerHTML + $("#legend").outerHTML);
  save("#strip svg", "strip", 1100, 380); save("#lines svg", "lines", 1100, 380); save("#kcurve svg", "kcurve", 420, 250); save("#map svg", "map", 1000, 700);
  fs.writeFileSync(`${out}/text.txt`, text.textContent.replace(/[ \t]+/g, " ").replace(/\n\s*\n+/g, "\n"));
}
console.log(problems.length ? "PROBLEMS (" + problems.length + "):\n" + problems.slice(0, 25).join("\n") : `NO PROBLEMS FOUND (${states} player states, ${explained} explanations opened, ${seen.size} distinct)`);
process.exit(problems.length ? 1 : 0);

{
const D = /*DATA*/;
const M = /*LAND*/;
const BASE = 'replan_when_blocked', LEARNED = 'learned:trust_hindsight';
const POL = [
 {k:'oracle',n:'Perfect foresight (bound)',c:'--pf',dash:true},
 {k:LEARNED,n:'Re-planning with learned trust',c:'--s1'},
 {k:'trust_0.75',n:'Re-planning, fixed trust 0.75',c:'--s4'},
 {k:'mpc_forecast',n:'Re-planning on the raw forecast',c:'--s2'},
 {k:'mpc_persistence',n:'Re-planning without forecast',c:'--s3'},
 {k:'forecast_plan',n:'Planned in port on the forecast',c:'--s5'}];
const ROWS = [
 {k:BASE,n:'Route planned in port',c:'--ink'},
 {k:'forecast_plan',n:'Planned in port on the forecast',c:'--s5'},
 {k:'mpc_persistence',n:'Re-planning without forecast (trust 0)',c:'--s3'},
 {k:'mpc_forecast',n:'Re-planning on the raw forecast (trust 1)',c:'--s2'},
 {k:'trust_0.75',n:'Re-planning, fixed trust 0.75 (chosen on validation)',c:'--s4'},
 {k:'trust_0.25',n:'Re-planning, fixed trust 0.25',c:'--s4'},
 {k:'trust_0.5',n:'Re-planning, fixed trust 0.5',c:'--s4'},
 {k:'trust_0.9',n:'Re-planning, fixed trust 0.9',c:'--s4'},
 {k:LEARNED,n:'Re-planning with learned trust',c:'--s1'},
 {k:'oracle',n:'Perfect foresight (bound)',c:'--pf'}];
const SK = D.noises, NV = D.labels.length;
const reduce = matchMedia('(prefers-reduced-motion: reduce)').matches;
const NOTE = {'all':'Averaged over the six forecast qualities, from good to useless. The boat is never told which one it has.',
 '0.25':'A good forecast: weather arrives about a quarter of the lead time early or late.',
 '0.5':'Weather arrives about half the lead time early or late.',
 '1':'A poor forecast: the timing error is as large as the lead time.',
 '2':'The timing error is twice the lead time.',
 '4':'The timing error is four times the lead time.',
 '8':'A useless forecast: it says almost nothing about when the weather arrives.'};
const S = {}; for (const r of D.summary) S[r.s+'|'+r.p] = r;
const NOFC = new Set(['oracle','mpc_persistence']);            // these do not use the forecast: one value per voyage
const vals = (sk, p) => sk !== 'all' ? D.scen[sk][p] : NOFC.has(p) ? D.scen[SK[0]][p] : SK.flatMap(s => D.scen[s][p]);
const probe = document.createElement('span'); probe.style.cssText = 'position:absolute;visibility:hidden;pointer-events:none'; document.body.appendChild(probe);
const col = v => { probe.style.color = `var(${v})`; return getComputedStyle(probe).color || '#888'; };
const esc = s => String(s).replace(/[&<>"']/g, m => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[m]));
const fmt = (v, d=1) => (v>0?'+':v<0?'−':'') + Math.abs(v).toFixed(d);
const step = span => span > 90 ? 20 : span > 30 ? 10 : span > 14 ? 5 : span > 6 ? 2 : 1;
let skill = 'all';

// ---- what each method is: shown next to the chart when its name is clicked
const BLEND = 'Rate each candidate leg (the 12 most promising open legs, plus the forecast\'s favourite) twice: the time to port if the present weather stayed, and the time to port if the forecast came true.';
const INFO = {
 [BASE]: {t:'Route planned in port', one:'What a navigator does with no forecast: plan once, then follow the plan.',
  sees:'Only the weather at the moment of departure.',
  does:['In port, run VISIR\'s route search on the weather map of the departure time, as if that weather stayed for the whole voyage.','Follow the planned route leg by leg without using newer weather.','Only when the next leg of the plan is closed (the wind no longer allows that heading), plan again from there on the weather of that moment.'],
  why:'It is the reference every other method is measured against, the zero line of all charts. It shows what is lost by not reacting to the weather.'},
 forecast_plan: {t:'Planned in port on the forecast', one:'What an operator does when a forecast is on board: trust it once, in port.',
  sees:'The forecast issued at departure.',
  does:['In port, run the same route search on the forecast, as if the forecast were the true weather.','Sail that route open loop: no re-planning while the planned legs stay open.','Only when the next leg is closed, plan again on the forecast held at that moment.'],
  why:'It separates two things the other methods combine: having a forecast and re-planning. With a good forecast it beats the route planned in port; with a poor one it is worse, because its errors are never corrected on the way.'},
 mpc_persistence: {t:'Re-planning without forecast', one:'Receding-horizon control (MPC) with the simplest weather model: the weather ahead will look like the weather now. This is trust w = 0.',
  sees:'The present weather map over the whole sea, and nothing about the future.',
  does:['At a waypoint, look at the present weather.','Compute the fastest route to the port as if this weather stayed.','Sail only the first leg of that route.','At the next waypoint the weather has changed: repeat.'],
  why:'It shows how much re-planning alone recovers, with no forecast and no learning. It is the same at every forecast quality, so it marks the level a forecast-based method must stay above when the forecast is useless.'},
 mpc_forecast: {t:'Re-planning on the raw forecast', one:'The same receding-horizon loop, taking the forecast at face value. This is trust w = 1.',
  sees:'The present weather and the latest forecast (a new one arrives every 6 hours).',
  does:['At a waypoint, take the latest forecast.','Compute the fastest route to the port as if the forecast will come true.','Sail only the first leg of that route.','Repeat at the next waypoint; switch to the new forecast when one is issued.'],
  why:'It shows what the forecast is worth when it is believed completely: the best method while the forecast is good, and worse than having no forecast once it is useless.'},
 fixed: {t:'Re-planning with a fixed trust', one:'One number, chosen before sailing, says how far to believe the forecast on every voyage.',
  sees:'The present weather and the latest forecast.',
  does:[BLEND,'Blend the two ratings: (1 − w) × rating with persisting weather + w × rating with the forecast.','Sail the leg with the best blended rating; repeat at the next waypoint.'],
  why:'It is the best a boat can do if it must fix its trust in advance. The value 0.75 was chosen on separate validation weeks as the best average over the six forecast qualities. The right value depends on the forecast quality, which the boat does not know; the slider above lets you try 0.25, 0.5 and 0.9 on the same voyages.'},
 [LEARNED]: {t:'Re-planning with learned trust', one:'The method this project proposes: a small network decides at every waypoint how far to believe the forecast.',
  sees:'The present weather, the latest forecast, and ten numbers about how the forecast has verified during the voyage so far. Never σ, and never weather later than now.',
  does:['Check the forecast: compare the weather now with what earlier forecasts said about this moment (since the previous waypoint and over about 6 hours), and note how strongly the two weather models disagree, how old the forecast is and how much of the voyage is left.','A network with 1,441 weights (10 inputs, two layers of 32) turns this evidence into a trust w between 0 and 1.',BLEND,'Blend the two ratings with w, sail the best leg, and repeat: the trust can change at every waypoint.'],
  why:'Learning replaces a number nobody knows, the quality of the forecast. The network is trained on 130 past departures: for 63,592 recorded decisions the route solver computes in hindsight what each candidate leg really cost to the port, and the network is fitted so that the blended rating matches those costs.'},
 oracle: {t:'Perfect foresight (bound)', one:'VISIR-2 as published: the route search is given the true weather of the whole voyage.',
  sees:'The true weather ahead, for every leg and every half hour. Nothing at sea has this.',
  does:['Run VISIR\'s time-dependent route search once on the true weather.','Sail that route.'],
  why:'It is the bound: the most any method could save. No method beats it on average; on a few single voyages a controller was faster by minutes, because the search is not exactly optimal where legs open later.'}};
const infoOf = k => INFO[k] || (/^trust_0/.test(k) ? INFO.fixed : null);
const rowOf = k => ROWS.find(r => r.k === k);
let sel = LEARNED;
function explain(k, scroll){
  const I = infoOf(k); if (!I) return;
  sel = k;
  const r = S['all|'+k], a = S[SK[0]+'|'+k], b = S[SK[SK.length-1]+'|'+k];
  const title = I === INFO.fixed ? `Re-planning with a fixed trust (w = ${k.replace('trust_','')})` : I.t;
  const res = k === BASE ? `The zero line: ${r.h.toFixed(1)} h per voyage on average.`
    : `${fmt(r.pct)}% of sailing time saved on average over all forecast qualities (${r.h.toFixed(1)} h per voyage)` +
      (NOFC.has(k) ? '; the same at every forecast quality, because it does not use the forecast.'
                   : `: ${fmt(a.pct)}% with the good forecast (σ ${SK[0]}) and ${fmt(b.pct)}% with the useless one (σ ${SK[SK.length-1]}).`);
  const box = document.getElementById('explain');
  box.style.setProperty('--xc', `var(${rowOf(k).c})`);
  box.innerHTML = `<h3>${esc(title)}</h3><p>${esc(I.one)}</p>` +
    `<h4>What it knows</h4><p>${esc(I.sees)}</p>` +
    `<h4>What it does</h4><ol>${I.does.map(d => `<li>${esc(d)}</li>`).join('')}</ol>` +
    `<h4>Why it is in the comparison</h4><p>${esc(I.why)}</p>` +
    `<p class="xres"><b>Result.</b> ${esc(res)}</p>`;
  document.querySelectorAll('#legend .mbtn').forEach(o => o.setAttribute('aria-pressed', String(o.dataset.m === k)));
  document.querySelectorAll('#table tbody tr').forEach(o => o.classList.toggle('sel', o.dataset.m === k));
  lines();
  if (scroll && box.scrollIntoView) box.scrollIntoView({behavior: reduce ? 'auto' : 'smooth', block: 'center'});
}

function tiles(){
  const g = k => S[skill+'|'+k];
  const items = [
    ['Re-planning with learned trust', fmt(g(LEARNED).pct)+'%', g(LEARNED).h.toFixed(1)+' h per voyage'],
    ['Re-planning on the raw forecast', fmt(g('mpc_forecast').pct)+'%', g('mpc_forecast').h.toFixed(1)+' h per voyage'],
    ['Re-planning without forecast', fmt(g('mpc_persistence').pct)+'%', g('mpc_persistence').h.toFixed(1)+' h per voyage'],
    ['Route planned in port', g(BASE).h.toFixed(1)+' h', 'sailing time per voyage, the zero line']];
  document.getElementById('tiles').innerHTML = items.map(([a,b,c]) =>
    `<div class="tile"><small>${esc(a)}</small><b>${esc(b)}</b><small>${esc(c)}</small></div>`).join('');
  document.getElementById('skill-note').textContent = NOTE[skill] + (skill === 'all' ? '' : ' Mean learned trust in the forecast: w = ' + D.tr.sig[skill].learned_w.toFixed(2) + '.');
}

function strip(){
  const box = document.getElementById('strip'), s = box.querySelector('svg'), tip = box.querySelector('.tip');
  const W = s.clientWidth, H = s.clientHeight, narrow = W < 520;
  const L = narrow ? 14 : 230, R = 16, T = narrow ? 26 : 14, B = 34;
  const rows = POL.slice().reverse();
  const band = (H - T - B) / rows.length;
  const all = SK.flatMap(k => POL.flatMap(p => D.scen[k][p.k]));
  const st = step(Math.max(...all) - Math.min(...all)) * (narrow ? 2 : 1);
  const lo = Math.floor(Math.min(...all)/st)*st, hi = Math.ceil(Math.max(...all)/st)*st;
  const x = v => L + (v - lo) / (hi - lo) * (W - L - R);
  let h = '';
  for (let t = lo; t <= hi; t += st) {
    h += `<line x1="${x(t)}" x2="${x(t)}" y1="${T}" y2="${H-B}" stroke="${col('--line')}"/>`;
    h += `<text x="${x(t)}" y="${H-B+18}" font-size="12" text-anchor="middle" fill="${col('--mute')}">${t}%</text>`;
  }
  h += `<line x1="${x(0)}" x2="${x(0)}" y1="${T-6}" y2="${H-B}" stroke="${col('--ink')}" stroke-width="1.5"/>`;
  h += `<text x="${x(0)+5}" y="${T+(narrow?-12:4)}" font-size="12" fill="${col('--ink')}">Route planned in port</text>`;
  rows.forEach((p, i) => {
    const cy = T + band * i + band / 2, v = vals(skill, p.k), r = S[skill+'|'+p.k], c = col(p.c);
    if (narrow) h += `<text x="${L}" y="${cy - band/2 + 13}" font-size="12" fill="${col('--ink')}" data-m="${p.k}" text-decoration="underline">${esc(p.n)}</text>`;
    else h += `<text x="${L-12}" y="${cy+4}" font-size="13" text-anchor="end" fill="${col('--ink')}" data-m="${p.k}" text-decoration="underline">${esc(p.n)}</text>`;
    const jy = narrow ? cy + 6 : cy;
    v.forEach((q, j) => {
      const dy = ((j * 37) % 21 - 10) / 10 * Math.min(10, band * .22);
      h += `<circle cx="${x(q).toFixed(1)}" cy="${(jy+dy).toFixed(1)}" r="${v.length > 200 ? 2.4 : 3.4}" fill="${c}" fill-opacity="${v.length > 200 ? .35 : .55}" data-i="${j}" data-p="${p.k}"/>`;
    });
    const mx = x(r.pct), lx = x(r.lo), hx = x(r.hi);
    h += `<rect x="${Math.min(lx,hx)}" y="${jy-band*.3}" width="${Math.max(2,Math.abs(hx-lx))}" height="${band*.6}" fill="${c}" fill-opacity=".18" rx="3"/>`;
    h += `<line x1="${mx}" x2="${mx}" y1="${jy-band*.32}" y2="${jy+band*.32}" stroke="${col('--ink')}" stroke-width="2.5"/>`;
  });
  s.innerHTML = h;
  s.onmousemove = e => {
    const t = e.target;
    if (t.tagName !== 'circle') { tip.style.opacity = 0; return; }
    const p = POL.find(q => q.k === t.dataset.p), i = +t.dataset.i, v = vals(skill, p.k)[i];
    const sg = NOFC.has(p.k) ? '' : ' · σ ' + (skill === 'all' ? SK[Math.floor(i / NV)] : skill);
    tip.textContent = `${p.n} · ${D.labels[i % NV]}${sg}: ${fmt(v,2)}% vs port plan`;
    const bx = box.getBoundingClientRect();
    tip.style.left = Math.max(4, Math.min(e.clientX - bx.left + 12, bx.width - tip.offsetWidth - 4)) + 'px';
    tip.style.top = (e.clientY - bx.top - 34) + 'px'; tip.style.opacity = 1;
  };
  s.onmouseleave = () => tip.style.opacity = 0;
  s.onclick = e => { const m = e.target.dataset && e.target.dataset.m; if (m) explain(m, true); };
}

function lines(){
  const box = document.getElementById('lines'), s = box.querySelector('svg'), tip = box.querySelector('.tip');
  const W = s.clientWidth, H = s.clientHeight, narrow = W < 520;
  const L = 46, R = narrow ? 18 : 30, T = 14, B = 46;
  const ys = POL.flatMap(p => SK.map(k => S[k+'|'+p.k].pct));
  const lo = Math.floor(Math.min(...ys)/2.5)*2.5 - 1, hi = Math.ceil(Math.max(...ys)/2.5)*2.5;
  const x = i => L + i / (SK.length - 1) * (W - L - R), y = v => T + (hi - v) / (hi - lo) * (H - T - B);
  let h = '';
  for (let t = Math.ceil(lo/2.5)*2.5; t <= hi; t += 2.5) {
    h += `<line x1="${L}" x2="${W-R}" y1="${y(t)}" y2="${y(t)}" stroke="${col(t===0?'--ink':'--line')}" stroke-width="${t===0?1.5:1}"/>`;
    h += `<text x="${L-8}" y="${y(t)+4}" font-size="12" text-anchor="end" fill="${col('--mute')}">${t}%</text>`;
  }
  SK.forEach((k, i) => h += `<text x="${x(i)}" y="${H-B+20}" font-size="12" text-anchor="${i===0?'start':i===SK.length-1?'end':'middle'}" fill="${col('--mute')}">σ ${k}</text>`);
  h += `<text x="${(L+W-R)/2}" y="${H-6}" font-size="12" text-anchor="middle" fill="${col('--mute')}">Forecast timing error σ: good (left) to useless (right)</text>`;
  const extra = sel !== BASE && !POL.some(p => p.k === sel) && S['all|'+sel] ? [{k:sel, n:(infoOf(sel) === INFO.fixed ? 'Fixed trust ' + sel.replace('trust_','') : infoOf(sel).t), c:rowOf(sel).c, x:true}] : [];
  POL.concat(extra).forEach(p => {
    const c = col(p.c), pts = SK.map((k, i) => [x(i), y(S[k+'|'+p.k].pct)]);
    const on = p.k === sel, dim = sel !== BASE && !on;
    h += `<g opacity="${dim ? .3 : 1}"><polyline points="${pts.map(q => q.join(',')).join(' ')}" fill="none" stroke="${c}" stroke-width="${on ? 4 : 2}" ${p.dash?'stroke-dasharray="6 5"':''}/>`;
    pts.forEach((q, i) => h += `<circle cx="${q[0]}" cy="${q[1]}" r="${on ? 6 : 5}" fill="${c}" stroke="${col('--bg')}" stroke-width="2"/>`);
    h += '</g>';
    pts.forEach((q, i) => h += `<circle cx="${q[0]}" cy="${q[1]}" r="14" fill="transparent" data-k="${p.k}" data-s="${SK[i]}" style="cursor:pointer"/>`);
  });
  if (sel === BASE) h += `<line x1="${L}" x2="${W-R}" y1="${y(0)}" y2="${y(0)}" stroke="${col('--ink')}" stroke-width="4"/>`;
  s.innerHTML = h;
  s.onclick = e => { const k = e.target.dataset && e.target.dataset.k; if (k) explain(k); };
  s.onmousemove = e => {
    const t = e.target;
    if (!t.dataset || !t.dataset.k) { tip.style.opacity = 0; return; }
    const r = S[t.dataset.s+'|'+t.dataset.k], nm = (POL.find(q => q.k === t.dataset.k) || rowOf(t.dataset.k)).n;
    tip.textContent = `${nm}, σ ${t.dataset.s}: ${fmt(r.pct)}% (${r.h.toFixed(1)} h)`;
    const bx = box.getBoundingClientRect();
    tip.style.left = Math.max(4, Math.min(e.clientX - bx.left + 12, bx.width - tip.offsetWidth - 4)) + 'px';
    tip.style.top = (e.clientY - bx.top - 34) + 'px'; tip.style.opacity = 1;
  };
  s.onmouseleave = () => tip.style.opacity = 0;
}

function table(){
  document.querySelector('#table tbody').innerHTML = ROWS.filter(p => S['all|'+p.k]).map(p =>
    `<tr data-m="${p.k}" tabindex="0"><td><span class="pill" style="background:var(${p.c})"></span>${esc(p.n)}</td>` +
    SK.concat(['all']).map(k => `<td class="n">${p.k===BASE?'0.0%':fmt(S[k+'|'+p.k].pct)+'%'}</td>`).join('') +
    `<td class="n">${(100*S['all|'+p.k].arr).toFixed(0)}%</td></tr>`).join('');
  const drawn = [{k:BASE,n:'Route planned in port (0%)',c:'--ink'}].concat(POL.slice().reverse());
  document.getElementById('legend').innerHTML = drawn.map(p =>
    `<button type="button" class="mbtn" data-m="${p.k}" aria-pressed="false"><i style="background:var(${p.c})"></i>${esc(p.n)}</button>`).join('');
  document.querySelectorAll('#legend .mbtn').forEach(b => b.addEventListener('click', () => explain(b.dataset.m)));
  document.querySelectorAll('#table tbody tr').forEach(tr => { const go = () => explain(tr.dataset.m, true); tr.addEventListener('click', go); tr.addEventListener('keydown', e => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); go(); } }); });
}

const TR = D.tr, GRID = TR.grid, KS = GRID.map(w => String(w));
let tSkill = '2', kIdx = GRID.length - 1, useLearned = false, vIdx = 0;
let MP = null, mt = 0, playing = true, last = null, T_END = 1;
const MIDLAT = 36.6 * Math.PI / 180;

function mapInit(){
  const box = document.getElementById('map'), svg = box.querySelector('svg');
  const [L0,L1,B0,B1] = M.bbox;
  const VW = 1000, VH = Math.round(VW * (B1-B0) / ((L1-L0)*Math.cos(MIDLAT)));
  svg.setAttribute('viewBox', `0 0 ${VW} ${VH}`); box.style.aspectRatio = `${VW} / ${VH}`;
  const px = (lon,lat) => [((lon-L0)/(L1-L0))*VW, ((B1-lat)/(B1-B0))*VH];
  let h = '';
  let lab = '';
  for (let lat = Math.ceil(B0); lat <= B1; lat++) { const y = px(L0,lat)[1]; h += `<line x1="0" x2="${VW}" y1="${y}" y2="${y}" stroke="${col('--ink')}" stroke-opacity=".08"/>`; if (y > 24) lab += `<text x="8" y="${y-4}" font-size="13" fill="${col('--mute')}">${lat}°N</text>`; }
  for (let lon = Math.ceil(L0); lon <= L1; lon++) { const x = px(lon,B0)[0]; h += `<line x1="${x}" x2="${x}" y1="0" y2="${VH}" stroke="${col('--ink')}" stroke-opacity=".08"/>`; lab += `<text x="${x+4}" y="${VH-8}" font-size="13" fill="${col('--mute')}">${lon}°E</text>`; }
  h += M.land.map(r => `<path d="${r.map((p,i)=>(i?'L':'M')+px(p[0],p[1]).map(v=>v.toFixed(1)).join(',')).join('')}Z" fill="${col('--land')}" stroke="${col('--mute')}" stroke-opacity=".5"/>`).join('');
  h += lab;
  h += `<path id="rt-pf" fill="none" stroke="${col('--pf')}" stroke-width="2" stroke-dasharray="3 6" stroke-linecap="round"/>`;
  h += `<path id="rt-base" fill="none" stroke="${col('--ink')}" stroke-opacity=".6" stroke-width="3" stroke-dasharray="9 7"/>`;
  h += `<path id="rt-k" fill="none" stroke="${col('--s1')}" stroke-width="5" stroke-linecap="round" stroke-linejoin="round"/>`;
  const ship = (id, c) => `<g id="${id}"><circle r="11" fill="${c}" stroke="${col('--bg')}" stroke-width="3"/></g>`;
  h += ship('sh-base', col('--ink')) + ship('sh-k', col('--s1'));
  [['Monemvasia',6,-34,'start'],['Marmaris',-14,-22,'end']].forEach(([n,dx,dy,a]) => { const [x,y] = px(...TR.ports[n]); h += `<text x="${x+dx}" y="${y+dy}" font-size="20" font-weight="600" text-anchor="${a}" fill="${col('--ink')}">${n}</text>`; });
  h += `<g transform="translate(${VW-290},${VH-106})" font-size="15" fill="${col('--ink')}"><rect x="-12" y="-8" width="290" height="92" rx="8" fill="${col('--card')}" fill-opacity=".85"/><line x1="0" x2="34" y1="10" y2="10" stroke="${col('--s1')}" stroke-width="5"/><text x="44" y="15">Re-planning with your trust</text><line x1="0" x2="34" y1="36" y2="36" stroke="${col('--ink')}" stroke-opacity=".6" stroke-width="3" stroke-dasharray="9 7"/><text x="44" y="41">Route planned in port</text><line x1="0" x2="34" y1="62" y2="62" stroke="${col('--pf')}" stroke-width="2" stroke-dasharray="3 6"/><text x="44" y="67">Perfect foresight</text></g>`;
  svg.innerHTML = h;
  return {px};
}
const voy = () => TR.voy[vIdx];
const chosen = () => useLearned ? voy().s[tSkill].learned : voy().s[tSkill].k[KS[kIdx]];
const pathD = e => e.path.map((n,i) => (i?'L':'M') + MP.px(...TR.coords[n]).map(v=>v.toFixed(1)).join(',')).join('');
function cum(e){   // nautical miles sailed at every node of a route
  if (e.d) return e.d;
  const d = [0];
  for (let i = 1; i < e.path.length; i++) {
    const a = TR.coords[e.path[i-1]], b = TR.coords[e.path[i]], r = Math.PI/180;
    const u = Math.sin((b[1]-a[1])*r/2)**2 + Math.cos(a[1]*r)*Math.cos(b[1]*r)*Math.sin((b[0]-a[0])*r/2)**2;
    d.push(d[i-1] + 2*3440.065*Math.asin(Math.sqrt(u)));
  }
  return e.d = d;
}
function posAt(e, t){
  let i = 0; while (i < e.t.length-2 && e.t[i+1] < t) i++;
  const f = Math.max(0, Math.min(1, (t - e.t[i]) / ((e.t[i+1]-e.t[i]) || 1)));
  const a = MP.px(...TR.coords[e.path[i]]), b = MP.px(...TR.coords[e.path[Math.min(i+1, e.path.length-1)]]);
  const d = cum(e), done = d[i] + ((d[i+1] ?? d[i]) - d[i]) * f;
  return {x: a[0]+(b[0]-a[0])*f, y: a[1]+(b[1]-a[1])*f, togo: d[d.length-1] - done, leg: i};
}
function setRoutes(){
  if (!MP) MP = mapInit();
  const v = voy(), e = chosen();
  document.getElementById('rt-base').setAttribute('d', pathD(v.base));
  document.getElementById('rt-k').setAttribute('d', pathD(e));
  document.getElementById('rt-pf').setAttribute('d', pathD(v.perfect));
  T_END = Math.max(v.base.hours, e.hours);
  const kTxt = useLearned ? 'learned' : KS[kIdx];
  document.getElementById('kval').textContent = useLearned ? `learned (mean ${e.mw.toFixed(2)} on this voyage)` : KS[kIdx];
  document.getElementById('vlabel').textContent = `Voyage ${vIdx+1} / ${TR.voy.length}`;
  const diff = v.base.hours - e.hours, pct = 100 * diff / v.base.hours;
  const same = e.path.join() === v.base.path.join();
  const close = Math.abs(diff) < 0.05;
  const who = useLearned ? 're-planning with the learned trust' : `re-planning with w = ${kTxt}`;
  document.getElementById('vsum').textContent = v.label + '. ' + (same
    ? `Here ${who} sails the route planned in port: both take ${e.hours.toFixed(1)} h.`
    : close ? `Here ${who} sails a different route but takes the same time as the route planned in port, ${e.hours.toFixed(1)} h.`
    : `Here ${who} takes ${e.hours.toFixed(1)} h against ${v.base.hours.toFixed(1)} h for the route planned in port: ${Math.abs(diff).toFixed(1)} h ${diff >= 0 ? 'sooner' : 'later'} (${fmt(pct)}%).`)
    + ` Perfect foresight: ${v.perfect.hours.toFixed(1)} h.`;
  kcurve(); shipFrame();
}
function shipFrame(){
  if (!MP) return;
  const v = voy(), e = chosen();
  const pb = posAt(v.base, Math.min(mt, v.base.hours)), pk = posAt(e, Math.min(mt, e.hours));
  document.getElementById('sh-base').setAttribute('transform', `translate(${pb.x.toFixed(1)},${pb.y.toFixed(1)})`);
  document.getElementById('sh-k').setAttribute('transform', `translate(${pk.x.toFixed(1)},${pk.y.toFixed(1)})`);
  document.getElementById('r-base').textContent = pb.togo.toFixed(0) + ' nm';
  document.getElementById('r-k').textContent = pk.togo.toFixed(0) + ' nm';
  document.getElementById('r-baseh').textContent = mt >= v.base.hours ? `arrived after ${v.base.hours.toFixed(1)} h` : `to go · ${mt.toFixed(1)} h sailed`;
  document.getElementById('r-kh').textContent = mt >= e.hours ? `arrived after ${e.hours.toFixed(1)} h` : `to go · ${mt.toFixed(1)} h sailed`;
  const w = useLearned ? e.w[Math.min(pk.leg, e.w.length-1)] : GRID[kIdx];
  document.getElementById('r-w').textContent = w.toFixed(2);
  document.getElementById('r-wh').textContent = useLearned ? 'set by the network at the last waypoint' : 'fixed for the whole voyage';
  document.getElementById('scrub').value = Math.round(mt / T_END * 1000);
}
function kcurve(){
  const box = document.getElementById('kcurve'), sv = box.querySelector('svg'), tip = box.querySelector('.tip');
  const W = sv.clientWidth, H = sv.clientHeight, L = 46, R = 14, T = 12, B = 40;
  const sk = TR.sig[tSkill], pts = GRID.map((w,i) => [w, sk.curve[KS[i]]]);
  const ys = pts.map(p=>p[1]).concat([sk.pf, sk.learned_pct, 0]);
  const lo = Math.floor(Math.min(...ys)/2.5)*2.5, hi = Math.ceil(Math.max(...ys)/2.5)*2.5 + 0.5;
  const x = w => L + w * (W - L - R), y = v => T + (hi - v) / (hi - lo) * (H - T - B);
  let h = '';
  for (let t = Math.ceil(lo/2.5)*2.5; t <= hi; t += 2.5) h += `<line x1="${L}" x2="${W-R}" y1="${y(t)}" y2="${y(t)}" stroke="${col(t===0?'--ink':'--line')}" stroke-width="${t===0?1.5:1}"/><text x="${L-8}" y="${y(t)+4}" font-size="12" text-anchor="end" fill="${col('--mute')}">${t}%</text>`;
  GRID.forEach(w => h += `<text x="${x(w)}" y="${H-B+18}" font-size="12" text-anchor="middle" fill="${col('--mute')}">${w}</text>`);
  h += `<text x="${(L+W-R)/2}" y="${H-4}" font-size="12" text-anchor="middle" fill="${col('--mute')}">trust w in the forecast</text>`;
  h += `<line x1="${L}" x2="${W-R}" y1="${y(sk.pf)}" y2="${y(sk.pf)}" stroke="${col('--pf')}" stroke-dasharray="6 5" stroke-width="2"/>`;
  h += `<polyline points="${pts.map(p=>x(p[0])+','+y(p[1])).join(' ')}" fill="none" stroke="${col('--s1')}" stroke-width="2"/>`;
  pts.forEach((p,i) => { const on = !useLearned && i === kIdx; h += `<circle cx="${x(p[0])}" cy="${y(p[1])}" r="${on?9:5}" fill="${on?col('--s1'):col('--card')}" stroke="${col('--s1')}" stroke-width="2.5"/><circle cx="${x(p[0])}" cy="${y(p[1])}" r="16" fill="transparent" data-i="${i}"/>`; });
  const lx = x(sk.learned_w), ly = y(sk.learned_pct);
  h += `<path d="M${lx},${ly-9} L${lx+9},${ly} L${lx},${ly+9} L${lx-9},${ly}Z" fill="${useLearned?col('--s2'):col('--card')}" stroke="${col('--s2')}" stroke-width="2.5"/><circle cx="${lx}" cy="${ly}" r="16" fill="transparent" data-l="1"/>`;
  sv.innerHTML = h;
  sv.onmousemove = e => {
    const t = e.target; let txt = '';
    if (t.dataset && t.dataset.i) { const i = +t.dataset.i; txt = `w = ${KS[i]}: ${fmt(pts[i][1])}% average`; }
    else if (t.dataset && t.dataset.l) txt = `learned trust (mean ${sk.learned_w.toFixed(2)}): ${fmt(sk.learned_pct)}% average`;
    if (!txt) { tip.style.opacity = 0; return; }
    tip.textContent = txt; const bx = box.getBoundingClientRect();
    tip.style.left = Math.max(4, Math.min(e.clientX - bx.left + 12, bx.width - tip.offsetWidth - 4)) + 'px';
    tip.style.top = (e.clientY - bx.top - 34) + 'px'; tip.style.opacity = 1;
  };
  sv.onmouseleave = () => tip.style.opacity = 0;
  sv.onclick = e => { const t = e.target; if (t.dataset && t.dataset.i) { kIdx = +t.dataset.i; useLearned = false; document.getElementById('kslider').value = kIdx; restart(); } else if (t.dataset && t.dataset.l) { useLearned = true; restart(); } };
}
function restart(){ mt = 0; last = null; setRoutes(); }
function tick(ts){
  if (playing) {
    if (last != null) { mt += (ts - last) / 12000 * T_END; if (mt >= T_END) { mt = T_END; shipFrame(); playing = false; setTimeout(() => { mt = 0; playing = !reduce && !paused; last = null; }, 1500); } }
    last = ts; shipFrame();
  } else last = null;
  requestAnimationFrame(tick);
}
let paused = reduce;
const playBtn = document.getElementById('play');
if (reduce) { playing = false; playBtn.textContent = 'Play'; }
const slider = document.getElementById('kslider'); slider.max = GRID.length - 1; slider.value = kIdx;
playBtn.addEventListener('click', () => { paused = playing; playing = !playing; if (playing && mt >= T_END) mt = 0; playBtn.textContent = playing ? 'Pause' : 'Play'; });
document.getElementById('scrub').addEventListener('input', e => { mt = e.target.value / 1000 * T_END; playing = false; paused = true; playBtn.textContent = 'Play'; shipFrame(); });
slider.addEventListener('input', e => { kIdx = +e.target.value; useLearned = false; restart(); });
document.getElementById('klearn').addEventListener('click', () => { useLearned = true; restart(); });
document.getElementById('prevv').addEventListener('click', () => { vIdx = (vIdx + TR.voy.length - 1) % TR.voy.length; restart(); });
document.getElementById('nextv').addEventListener('click', () => { vIdx = (vIdx + 1) % TR.voy.length; restart(); });
document.querySelectorAll('#tskill button').forEach(b => b.addEventListener('click', () => {
  tSkill = b.dataset.skill;
  document.querySelectorAll('#tskill button').forEach(o => o.setAttribute('aria-pressed', String(o === b)));
  restart();
}));
new ResizeObserver(() => kcurve()).observe(document.getElementById('kcurve'));
setRoutes(); requestAnimationFrame(tick);

function draw(){ tiles(); strip(); lines(); MP = null; setRoutes(); }
document.querySelectorAll('#hskill button').forEach(b => b.addEventListener('click', () => {
  skill = b.dataset.skill;
  document.querySelectorAll('#hskill button').forEach(o => o.setAttribute('aria-pressed', String(o === b)));
  tiles(); strip();
}));
document.querySelectorAll('.copy').forEach(b => b.addEventListener('click', async () => {
  try { await navigator.clipboard.writeText(document.getElementById(b.dataset.copy).textContent); b.textContent = 'Copied'; }
  catch (e) { b.textContent = 'Select and copy'; }
  setTimeout(() => b.textContent = 'Copy', 1800);
}));
table(); explain(sel);
const ro = new ResizeObserver(() => { strip(); lines(); });
ro.observe(document.getElementById('strip')); ro.observe(document.getElementById('lines'));
const mo = new MutationObserver(draw); mo.observe(document.documentElement, {attributes:true, attributeFilter:['data-theme']});
draw();
}

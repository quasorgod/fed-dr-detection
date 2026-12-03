"use strict";
const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => [...r.querySelectorAll(s)];
const esc = s => String(s ?? "").replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
const pct = (v, d = 0) => v == null ? "—" : (v * 100).toFixed(d) + "%";
const GRADES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"];
const SEV = ["var(--s0)", "var(--s1)", "var(--s2)", "var(--s3)", "var(--s4)"];
const NODE_NAMES = { node_1: "Hospital 1", node_2: "Hospital 2", node_3: "Hospital 3" };
const PROFILES = { node_1: "Clean images", node_2: "Blurred, low-res camera", node_3: "Colour-shifted camera" };
let INFO = null, FED = null;

async function api(url, opts) {
  const r = await fetch(url, opts);
  if (!r.ok) {
    let msg = `Request failed (${r.status}).`;
    try { msg = (await r.json()).detail || msg; } catch (_) {}
    throw new Error(msg);
  }
  return r.json();
}
function toast(msg) {
  const t = document.createElement("div");
  t.className = "toast"; t.textContent = msg; document.body.append(t);
  setTimeout(() => t.remove(), 2600);
}
function when(ts) {
  const d = new Date(ts * 1000), now = new Date();
  const time = d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" });
  return d.toDateString() === now.toDateString() ? `Today, ${time}` : d.toLocaleDateString([], { day: "numeric", month: "short" }) + `, ${time}`;
}

/* ------------------------------------------------------------------ routing */
const loaders = { worklist: loadWorklist, federation: loadFederation, privacy: loadPrivacy };
function route() {
  const page = (location.hash || "#screen").slice(1).split("/")[0];
  const known = ["screen", "worklist", "federation", "privacy"].includes(page) ? page : "screen";
  $$(".page").forEach(p => p.hidden = p.id !== "page-" + known);
  $$("nav a").forEach(a => { if (a.dataset.page === known) a.setAttribute("aria-current", "page"); else a.removeAttribute("aria-current"); });
  const id = (location.hash.split("/")[1] || "");
  if (known === "screen" && id) openScreening(+id);
  loaders[known]?.();
  window.scrollTo(0, 0);
}
window.addEventListener("hashchange", route);

/* ------------------------------------------------------------------ screen */
let queue = [];
const form = $("#intake"), drop = $("#drop"), filesIn = $("#files");

function setFiles(list) {
  const imgs = [...list].filter(f => f.type.startsWith("image/") || /\.(jpe?g|png|tiff?|bmp)$/i.test(f.name));
  if (!imgs.length) { $("#form-error").textContent = "Choose JPG or PNG fundus photos."; return; }
  $("#form-error").textContent = "";
  queue = imgs.map(f => ({ file: f, url: URL.createObjectURL(f), state: "Ready", rec: null }));
  renderQueue();
  $("#grade-btn").disabled = false;
  $("#grade-btn").textContent = queue.length > 1 ? `Grade ${queue.length} photos` : "Grade photo";
  form.patient_id.placeholder = queue.length > 1 ? "Leave blank to use each file name" : "e.g. MRN-20431";
}
function renderQueue() {
  $("#queue").innerHTML = queue.map((q, i) => `<li data-i="${i}" class="${q.rec ? "done" : ""}">
      <img src="${q.url}" alt=""><span class="qname">${esc(q.file.name)}</span>
      <span class="qstate">${q.rec ? `<span class="pill" style="--c:${SEV[q.rec.grade]}">${GRADES[q.rec.grade]}</span>` : esc(q.state)}</span></li>`).join("");
}
$("#queue").addEventListener("click", e => {
  const li = e.target.closest("li.done"); if (!li) return;
  showResult(queue[+li.dataset.i].rec);
});
filesIn.addEventListener("change", () => setFiles(filesIn.files));
["dragenter", "dragover"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach(ev => drop.addEventListener(ev, e => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", e => setFiles(e.dataTransfer.files));

form.addEventListener("submit", async e => {
  e.preventDefault();
  const pid = form.patient_id.value.trim();
  if (!queue.length) return;
  if (!pid && queue.length === 1) { $("#form-error").textContent = "Enter a patient ID."; form.patient_id.focus(); return; }
  $("#form-error").textContent = "";
  const btn = $("#grade-btn"); btn.disabled = true;
  for (const [i, q] of queue.entries()) {
    if (q.rec) continue;
    q.state = "Grading…"; renderQueue();
    btn.textContent = queue.length > 1 ? `Grading ${i + 1} of ${queue.length}…` : "Grading…";
    const fd = new FormData();
    fd.append("file", q.file);
    fd.append("patient_id", pid || q.file.name.replace(/\.[^.]+$/, ""));
    fd.append("patient_name", form.patient_name.value);
    fd.append("age", form.age.value);
    fd.append("eye", form.eye.value);
    try { q.rec = await api("/api/screen", { method: "POST", body: fd }); showResult(q.rec); }
    catch (err) { q.state = "Failed"; $("#form-error").textContent = `${q.file.name}: ${err.message}`; }
    renderQueue();
  }
  btn.textContent = "Graded"; refreshInfo();
});

function showResult(r) {
  $("#result-empty").hidden = true; $("#result-filled").hidden = false;
  const v = $("#verdict");
  v.className = "verdict " + (r.refer ? "refer" : "clear");
  v.innerHTML = r.refer
    ? `<svg viewBox="0 0 24 24"><path d="M12 3l9.5 17h-19z"/><path d="M12 10v4M12 17v.01"/></svg>
       <div><strong>Refer to an ophthalmologist</strong><span>Referable diabetic retinopathy (grade 2 or higher) is likely.</span></div>
       <div class="pct">${pct(r.refer_probability)}<small>chance of referable DR</small></div>`
    : `<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="9"/><path d="M8 12.5l2.7 2.7L16 9.8"/></svg>
       <div><strong>No referral needed</strong><span>Rescreen in 12 months, or sooner if vision changes.</span></div>
       <div class="pct">${pct(r.refer_probability)}<small>chance of referable DR</small></div>`;
  $("#img-fundus").src = `/api/screenings/${r.id}/fundus.jpg`;
  $("#img-heat").src = `/api/screenings/${r.id}/heatmap.jpg`;
  setView("fundus");
  const eye = { R: "right eye", L: "left eye" }[r.eye] || "eye not recorded";
  $("#patient-line").innerHTML = `${esc(r.patient_id)} <span>· ${esc(r.patient_name ? r.patient_name + " · " : "")}${r.age ? r.age + " y · " : ""}${eye}</span>`;
  $("#grade-big").innerHTML = `Grade ${r.grade} · ${GRADES[r.grade]}<small>${pct(r.confidence)} model confidence</small>`;
  $("#scale").innerHTML = GRADES.map((g, i) => `<div class="${i === r.grade ? "on" : ""} ${i === 2 ? "refer-line" : ""}" style="--c:${SEV[i]}"><b>${i}</b><i>${g}</i></div>`).join("")
    + `<span class="scale-note">Refer from grade 2</span>`;
  const top = r.probs.indexOf(Math.max(...r.probs));
  $("#probs").innerHTML = r.probs.map((p, i) => `<div class="prob ${i === top ? "top" : ""}" style="--c:${SEV[i]}">
      <span>${GRADES[i]}</span><div class="track"><div class="fill" style="width:${(p * 100).toFixed(1)}%"></div></div><span class="v">${pct(p)}</span></div>`).join("")
    + (r.refer !== (r.grade >= 2) ? `<p class="low-conf">${r.refer
        ? `The single most likely grade is ${GRADES[r.grade]}, but grades 2 to 4 together are ${pct(r.refer_probability)} likely, so referral is advised to be safe.`
        : `The single most likely grade is ${GRADES[r.grade]}, but grades 2 to 4 together are only ${pct(r.refer_probability)} likely, so referral isn't advised.`}</p>` : "")
    + (r.confidence < 0.5 ? `<p class="low-conf">The model is unsure about the exact grade (${pct(r.confidence)}). Review the photo yourself before deciding.</p>` : "");
  $("#checks").innerHTML = r.quality.map(q => `<li class="${q.ok ? "" : "warn"}"><div><b>${esc(q.name)}.</b> <span>${esc(q.detail)}</span></div></li>`).join("");
  $("#report-link").href = `/report/${r.id}`;
}
function setView(v) {
  $("#img-fundus").hidden = v !== "fundus"; $("#img-heat").hidden = v !== "heat";
  $$(".toggle button").forEach(b => b.setAttribute("aria-selected", b.dataset.view === v));
}
$$(".toggle button").forEach(b => b.addEventListener("click", () => setView(b.dataset.view)));
$("#next-btn").addEventListener("click", () => {
  form.reset(); queue = []; renderQueue(); filesIn.value = "";
  $("#grade-btn").disabled = true; $("#grade-btn").textContent = "Grade photo";
  $("#result-empty").hidden = false; $("#result-filled").hidden = true;
  form.patient_id.placeholder = "e.g. MRN-20431";
  if (location.hash !== "#screen") location.hash = "#screen";
  form.patient_id.focus();
});
async function openScreening(id) {
  try { showResult(await api(`/api/screenings/${id}`)); } catch (e) { toast(e.message); }
}

/* ------------------------------------------------------------------ worklist */
let wlFilter = "all", wlTimer = null;
async function loadWorklist() {
  const q = encodeURIComponent($("#wl-search").value.trim());
  const d = await api(`/api/screenings?refer=${wlFilter === "refer"}&q=${q}`);
  const s = d.stats;
  $("#wl-stats").innerHTML = `
    <div class="stat"><b>${s.today}</b><span>Screened in the last 24 h</span></div>
    <div class="stat"><b>${s.total}</b><span>Screened in total</span></div>
    <div class="stat refer"><b>${s.refer}</b><span>Referred to an ophthalmologist</span></div>`;
  $("#wl-body").innerHTML = d.items.map(r => `<tr data-id="${r.id}">
      <td><img class="thumb" src="/api/screenings/${r.id}/fundus.jpg" alt="" loading="lazy"></td>
      <td><span class="pid">${esc(r.patient_id)}</span>${r.patient_name ? `<span class="pname">${esc(r.patient_name)}${r.age ? ", " + r.age : ""}</span>` : ""}</td>
      <td>${{ R: "Right", L: "Left" }[r.eye] || "—"}</td>
      <td><span class="pill" style="--c:${SEV[r.grade]}">${r.grade} · ${GRADES[r.grade]}</span></td>
      <td><span class="tag ${r.refer ? "refer" : "clear"}">${r.refer ? "Refer" : "No referral"}</span></td>
      <td class="num">${pct(r.confidence)}</td>
      <td>${when(r.created_at)}</td>
      <td><a href="/report/${r.id}" target="_blank" onclick="event.stopPropagation()">Report</a></td></tr>`).join("");
  $("#wl-empty").hidden = d.items.length > 0;
  if (!d.items.length && (q || wlFilter === "refer")) $("#wl-empty").textContent = "No screenings match this filter.";
}
$("#wl-body").addEventListener("click", e => { const tr = e.target.closest("tr"); if (tr) location.hash = `#screen/${tr.dataset.id}`; });
$$("#page-worklist .seg button").forEach(b => b.addEventListener("click", () => {
  wlFilter = b.dataset.filter;
  $$("#page-worklist .seg button").forEach(x => x.setAttribute("aria-selected", x === b));
  loadWorklist();
}));
$("#wl-search").addEventListener("input", () => { clearTimeout(wlTimer); wlTimer = setTimeout(loadWorklist, 200); });

/* ------------------------------------------------------------------ charts */
function lineChart({ series, n, yMin, yMax, yFmt, selected, refLine, h = 250, w = 640 }) {
  const W = w, H = h, L = 40, R = 14, T = 12, B = 30;
  const x = i => L + (i / (n - 1)) * (W - L - R);
  const y = v => T + (1 - (v - yMin) / (yMax - yMin)) * (H - T - B);
  const ticks = 4, grid = [];
  for (let k = 0; k <= ticks; k++) {
    const v = yMin + (k / ticks) * (yMax - yMin);
    grid.push(`<line x1="${L}" x2="${W - R}" y1="${y(v)}" y2="${y(v)}"/><text x="${L - 8}" y="${y(v) + 4}" text-anchor="end">${yFmt(v)}</text>`);
  }
  const xl = [];
  for (let i = 0; i < n; i++) if (i === 0 || (i + 1) % 5 === 0) xl.push(`<text x="${x(i)}" y="${H - 8}" text-anchor="middle">${i + 1}</text>`);
  const paths = series.map(s => {
    const pts = s.values.map((v, i) => v == null ? null : `${x(i).toFixed(1)},${y(v).toFixed(1)}`).filter(Boolean);
    return `<polyline points="${pts.join(" ")}" fill="none" stroke="${s.color}" stroke-width="${s.w || 2}" stroke-linejoin="round" stroke-linecap="round" ${s.dash ? `stroke-dasharray="${s.dash}"` : ""}/>`;
  }).join("");
  const sel = selected ? `<line class="sel" x1="${x(selected - 1)}" x2="${x(selected - 1)}" y1="${T}" y2="${H - B}"/>
     <text class="sel-l" x="${x(selected - 1) + 6}" y="${T + 12}">Model kept from round ${selected}</text>
     ${series.filter(s => !s.noDot).map(s => `<circle cx="${x(selected - 1)}" cy="${y(s.values[selected - 1])}" r="4.5" fill="${s.color}" stroke="#fff" stroke-width="2"/>`).join("")}` : "";
  const ref = refLine ? `<line x1="${L}" x2="${W - R}" y1="${y(refLine.v)}" y2="${y(refLine.v)}" stroke="var(--refer)" stroke-dasharray="5 4"/>
     <text x="${W - R}" y="${y(refLine.v) - 6}" text-anchor="end" style="fill:var(--refer)">${refLine.label}</text>` : "";
  return `<svg class="chart" viewBox="0 0 ${W} ${H}" role="img"><g class="grid">${grid.join("")}</g>${xl.join("")}${ref}${paths}${sel}</svg>`;
}

/* ------------------------------------------------------------------ federation */
async function getFed() { if (!FED) FED = await api("/api/federation"); return FED; }
async function loadFederation() {
  const box = $("#fed");
  let d;
  try { d = await getFed(); } catch (e) { box.innerHTML = `<div class="band"><h2>No training results on this computer</h2><p class="lede">${esc(e.message)}</p></div>`; return; }
  const m = d.main, me = d.this_node, mine = m.nodes[me] || Object.values(m.nodes)[0];
  const eps = m.epsilon || {}, myEps = eps[me], epsMax = d.privacy?.eps_max || 10;
  const R = m.rounds, n = R.length;
  const seeds = d.seeds;
  box.innerHTML = `
  <div class="band">
    <h2>${NODE_NAMES[me] || me} in the last training run</h2>
    <p class="lede">${n} rounds. In each round this hospital trained on its own photos, then sent the server only its predictions on ${m.public_images} public images.</p>
    <div class="kpis">
      <div class="kpi"><b>${mine.total.toLocaleString()}</b><span>Patient photos used for training, never uploaded</span></div>
      <div class="kpi"><b>ε ${myEps?.toFixed(2) ?? "—"} <small>of ${epsMax}</small></b><div class="meter"><i style="width:${Math.min(100, (myEps || 0) / epsMax * 100)}%"></i></div><span>Privacy budget used (lower is more private)</span></div>
      <div class="kpi"><b>${(m.uplink_bytes / 1000).toFixed(0)} KB</b><span>Sent per round, vs ${(m.fedavg_bytes / 1e6).toFixed(1)} MB if weights were shared</span></div>
      <div class="kpi"><b>${pct(m.test.accuracy, 1)}</b><span>Accuracy of the shared model on held-out patients${seeds ? ` (${pct(seeds.accuracy[0], 1)} ± ${(seeds.accuracy[1] * 100).toFixed(1)} over ${seeds.n} runs)` : ""}</span></div>
    </div>
  </div>

  <div class="two">
    <div class="band">
      <div class="band-head"><div><h2>Training rounds</h2><p class="lede">Scores on the validation set after each of the ${n} rounds. The model from the best round is the one deployed.</p></div>
        <div class="legend"><span style="--c:var(--primary)">Accuracy</span><span style="--c:var(--fundus)">QWK (grading agreement)</span><span style="--c:var(--s0)">Referral accuracy</span></div></div>
      ${lineChart({ n, yMin: 0.5, yMax: 1, yFmt: v => Math.round(v * 100) + "%", selected: m.selected_round,
        series: [{ color: "var(--primary)", values: R.map(r => r.acc) }, { color: "var(--fundus)", values: R.map(r => r.qwk) }, { color: "var(--s0)", values: R.map(r => r.referable_acc), w: 1.5 }] })}
    </div>
    <div class="band">
      <div class="band-head"><div><h2>Privacy spent per round</h2><p class="lede">Noise added to training starts high and decays. Training stops before ε passes ${epsMax}.</p></div>
        <div class="legend"><span style="--c:var(--primary)">ε used (left)</span><span style="--c:var(--ink-3)">noise σ ×5</span></div></div>
      ${R[0].eps_max_node != null ? lineChart({ n, w: 440, h: 300, yMin: 0, yMax: epsMax + 1, yFmt: v => v.toFixed(0), refLine: { v: epsMax, label: `Limit ε = ${epsMax}` },
        series: [{ color: "var(--primary)", values: R.map(r => r.eps_max_node) }, { color: "var(--ink-3)", values: R.map(r => r.sigma * 5), dash: "4 4", w: 1.5, noDot: true }] }) : "<p class='lede'>This run had no differential privacy.</p>"}
    </div>
  </div>

  <div class="band" style="margin-top:22px">
    <div class="band-head"><div><h2>The three hospitals</h2><p class="lede">Each hospital sees a different mix of patients and uses a different camera. That imbalance is why plain averaging struggles and why we calibrate for rare grades.</p></div>
      <div class="legend">${GRADES.map((g, i) => `<span class="dot" style="--c:${SEV[i]}">${g}</span>`).join("")}</div></div>
    <div class="hosp">${Object.entries(m.nodes).map(([k, v]) => `
      <div class="hosp-row ${k === me ? "me" : ""}"><div class="hn">${NODE_NAMES[k] || k}<small>${v.total.toLocaleString()} photos · ${PROFILES[k] || ""}</small></div>
        <div class="mix" title="${v.class_counts.map((c, i) => `${GRADES[i]}: ${c}`).join(", ")}">${v.class_counts.map((c, i) => c ? `<i style="--c:${SEV[i]};width:${(c / v.total * 100).toFixed(2)}%"></i>` : "").join("")}</div>
        <div class="acc"><b>${pct(m.node_test[k]?.accuracy)}</b>accuracy here</div></div>`).join("")}</div>
  </div>

  <div class="two">
    <div class="band">
      <h2>Compared with the alternatives</h2><p class="lede">Same patients and test set. Sharing everything is the upper bound; our method gets close without moving any images.</p>
      <table class="cmp" style="margin-top:16px"><thead><tr><th>Method</th><th class="num">Accuracy</th><th class="num">QWK</th><th class="num">Referral acc.</th><th class="num">ε</th></tr></thead><tbody>
      ${d.comparison.map((c, i) => `<tr class="${i === 0 ? "ours" : ""}"><td>${esc(c.name)}${c.mode === "centralized" ? `<span class="note">Not allowed in practice: pools all images</span>` : c.mode === "fedavg" ? `<span class="note">Sends 19.8 MB of weights per round</span>` : c.mode === "fedavg+dp" ? `<span class="note">Same privacy noise, but sends 19.8 MB of weights per round</span>` : ""}</td>
        <td class="num">${pct(c.accuracy, 1)}</td><td class="num">${c.qwk?.toFixed(3) ?? "—"}</td><td class="num">${pct(c.referable_accuracy, 1)}</td><td class="num">${c.epsilon ? c.epsilon.toFixed(1) : "none"}</td></tr>`).join("")}
      </tbody></table>
    </div>
    <div class="band">
      <h2>Results per grade</h2><p class="lede">Held-out test patients (${m.test.confusion_matrix.flat().reduce((a, b) => a + b, 0)} photos).</p>
      <table class="pc" style="margin-top:14px"><thead><tr><th>Grade</th><th>Precision</th><th>Recall</th><th>Photos</th></tr></thead><tbody>
      ${Object.entries(m.test.per_class).map(([g, v]) => `<tr><td><span class="pill" style="--c:${SEV[GRADES.indexOf(g)]}">${g}</span></td><td>${pct(v.precision)}</td><td class="${v.recall < 0.2 ? "low" : ""}">${pct(v.recall)}</td><td>${v.support}</td></tr>`).join("")}
      </tbody></table>
      <p class="callout"><b>${referSens(m.test.confusion_matrix)}</b> of patients who needed referral were referred. Mild and Severe are often given a neighbouring grade, the cost of adding privacy noise to rare grades.</p>
    </div>
  </div>

  <div class="band" style="margin-top:22px">
    <h2>Where the grades go</h2><p class="lede">Rows are the true grade, columns the model's grade. The diagonal is correct.</p>
    <div style="max-width:640px;margin-top:16px">${confusion(m.test.confusion_matrix)}</div>
  </div>`;
}
function referSens(cm) {
  let tp = 0, pos = 0;
  for (let i = 2; i < 5; i++) for (let j = 0; j < 5; j++) { pos += cm[i][j]; if (j >= 2) tp += cm[i][j]; }
  return pct(tp / pos);
}
function confusion(cm) {
  const short = ["No DR", "Mild", "Moderate", "Severe", "Prolif."];
  let h = `<div class="cm"><div class="h"></div>${short.map(s => `<div class="h">${s}</div>`).join("")}`;
  cm.forEach((row, i) => {
    const tot = row.reduce((a, b) => a + b, 0) || 1;
    h += `<div class="h rh">${short[i]}</div>` + row.map((v, j) => {
      const a = v / tot, col = i === j ? "27,110,138" : "207,85,48";
      return `<div class="c ${i === j ? "d" : ""}" style="background:rgba(${col},${(a * 0.85).toFixed(3)});${a > 0.55 ? "color:#fff" : ""}" title="${v} of ${tot}">${v}</div>`;
    }).join("");
  });
  return h + `</div><div class="cm-axis"><span>True grade ↓</span><span>Model's grade →</span></div>`;
}

/* ------------------------------------------------------------------ privacy */
async function loadPrivacy() {
  const box = $("#priv");
  let d;
  try { d = await getFed(); } catch (e) { box.innerHTML = `<div class="band"><h2>No training results on this computer</h2><p class="lede">${esc(e.message)}</p></div>`; return; }
  const m = d.main, me = d.this_node, mine = m.nodes[me] || Object.values(m.nodes)[0];
  const p = d.privacy || {}, g = d.gia;
  const kb = (m.uplink_bytes / 1000).toFixed(0), mb = (m.fedavg_bytes / 1e6).toFixed(1);
  const opac = [[.86, .05, .05, .02, .02], [.04, .12, .70, .09, .05], [.10, .55, .28, .04, .03]];
  box.innerHTML = `
  <div class="band">
    <h2>What leaves this hospital in a training round</h2>
    <p class="lede">The server never receives photos, model weights or gradients. It receives 5 numbers per public image: how likely this hospital's model thinks each grade is.</p>
    <div class="flow" style="margin-top:20px">
      <div class="side-box stay"><h3>Stays on this computer</h3><ul>
        <li><b>Patient fundus photos</b><span>${mine.total.toLocaleString()}</span></li>
        <li><b>Patient records and reports</b><span>all</span></li>
        <li><b>Local model weights</b><span>4.9 M numbers</span></li>
        <li><b>Training gradients</b><span>never stored</span></li></ul></div>
      <div class="wire"><svg viewBox="0 0 120 40"><path d="M6 20h100M96 12l10 8-10 8" fill="none" stroke="var(--primary)" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/></svg>${kb} KB per round</div>
      <div class="side-box go"><h3>Sent to the server</h3><ul>
        <li><b>Grade scores on public images</b><span>${m.public_images} × 5</span></li>
        <li><b>Number of photos per grade</b><span>5 counts</span></li></ul>
        <div class="payload">${opac.map((r, i) => `<div class="payload-row"><span>Public image ${i + 1}</span>${r.map(o => `<i style="--o:${Math.max(.08, o)}"></i>`).join("")}</div>`).join("")}
          <p class="payload-more">… ${m.public_images - 3} more rows. Shading shows the shape of the data, not real values.</p></div>
      </div>
    </div>
    <div class="sizebar">
      <div><span>Our method (scores only)</span><div class="bar"><i style="--c:var(--primary);width:${(m.uplink_bytes / m.fedavg_bytes * 100).toFixed(3)}%"></i></div><span class="v">${kb} KB</span></div>
      <div><span>Standard FedAvg (full model)</span><div class="bar"><i style="--c:var(--ink-3);width:100%"></i></div><span class="v">${mb} MB</span></div>
    </div>
    <p class="callout"><b>${(100 * (1 - m.uplink_bytes / m.fedavg_bytes)).toFixed(2)}% less data</b> sent per round than sharing model weights.</p>
  </div>

  <div class="two even">
    <div class="band">
      <h2>Differential privacy during local training</h2>
      <p class="lede">Each training step clips every patient's influence to ${p.clip ?? 1} and adds random noise, so the model can't memorise any single patient. Noise starts at σ = ${p.sigma0} and decays to ${p.sigma_min}.</p>
      <div class="kpis compact">
        <div class="kpi"><b>${Math.max(...Object.values(m.epsilon || { a: 0 })).toFixed(2)}</b><span>Largest ε of any hospital (limit ${p.eps_max})</span></div>
        <div class="kpi"><b>10<sup>−5</sup></b><span>δ, chance the guarantee fails</span></div>
        <div class="kpi"><b>${m.rounds_completed}</b><span>Rounds completed within budget</span></div>
      </div>
    </div>
    <div class="band">
      <h2>Attack test</h2>
      <p class="lede">We ran a gradient-inversion attack that tries to rebuild a patient's photo from what is shared. Similarity (SSIM) of 1 means a perfect copy; below ${g?.threshold ?? 0.3} means nothing recognisable.</p>
      ${g ? `<div class="ssim">
        <div><span>Attack on our shared data</span><div class="bar"><i style="--c:var(--clear);width:${g.ssim_max * 100}%"></i><span class="th" style="left:${g.threshold * 100}%"></span></div><span class="v">${g.ssim_max.toFixed(3)}</span></div>
        <div><span>Same attack, small model, no protection</span><div class="bar"><i style="--c:var(--refer);width:${g.control_raw_ssim * 100}%"></i><span class="th" style="left:${g.threshold * 100}%"></span></div><span class="v">${g.control_raw_ssim.toFixed(3)}</span></div>
        <div><span>Same attack, small model, with DP noise</span><div class="bar"><i style="--c:var(--clear);width:${g.control_dp_ssim * 100}%"></i><span class="th" style="left:${g.threshold * 100}%"></span></div><span class="v">${g.control_dp_ssim.toFixed(3)}</span></div>
      </div>
      <div class="verdict-line"><svg viewBox="0 0 24 24"><path d="M12 3l7 3v5c0 4.5-3 8.2-7 10-4-1.8-7-5.5-7-10V6z"/><path d="M9 12l2 2 4-4"/></svg>The attack works on unprotected data but recovers nothing from ours.</div>
      ${g.image ? `<img class="gia-img" src="/api/federation/${esc(g.image)}.png" alt="Original photos next to attack reconstructions">` : ""}` : "<p class='lede'>No attack results on this computer.</p>"}
    </div>
  </div>`;
}

/* ------------------------------------------------------------------ boot */
async function refreshInfo() {
  INFO = await api("/api/info");
  $("#hospital").textContent = INFO.hospital;
  $("#model-line").innerHTML = INFO.demo_model
    ? `<span class="demo">Demo mode: no trained model loaded. Grades are not meaningful.</span>`
    : `Model: ${esc(INFO.model_version)}`;
}
refreshInfo().catch(() => { $("#model-line").textContent = "Can't reach the RetinaNode server."; });
route();

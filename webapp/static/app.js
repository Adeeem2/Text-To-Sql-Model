// Plain JavaScript, no frameworks.
const $ = (id) => document.getElementById(id);
let DATA = null;
let attnMode = "attn_last";

const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));

async function init() {
  const demo = await (await fetch("/api/demo")).json();
  $("schema").value = demo.schema;
  $("question").value = demo.questions[0];
  demo.questions.forEach((q) => {
    const b = document.createElement("button");
    b.className = "chip";
    b.textContent = q;
    b.onclick = () => { $("question").value = q; run(); };
    $("examples").appendChild(b);
  });
  $("go").onclick = run;
  $("question").addEventListener("keydown", (e) => e.key === "Enter" && run());
  document.querySelectorAll(".mini").forEach((b) => {
    b.onclick = () => {
      document.querySelectorAll(".mini").forEach((x) => x.classList.remove("on"));
      b.classList.add("on");
      attnMode = b.dataset.mode;
      if (DATA) { drawHeat(); }
    };
  });
}

async function run() {
  $("error").textContent = "";
  $("go").disabled = true;
  $("go").textContent = "Thinking...";
  try {
    const r = await fetch("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ schema: $("schema").value, question: $("question").value }),
    });
    const d = await r.json();
    if (!r.ok) { $("error").textContent = d.error || "Error"; return; }
    DATA = d;
    render();
  } catch (e) {
    $("error").textContent = "Request failed: " + e;
  } finally {
    $("go").disabled = false;
    $("go").textContent = "Generate SQL";
  }
}

function resultTable(rows) {
  if (typeof rows === "string") return `<div class="error">${esc(rows)}</div>`;
  if (!rows.length) return '<div class="muted">0 rows</div>';
  return "<table class='res'>" + rows.map((r) => "<tr>" + r.map((c) => `<td>${esc(c)}</td>`).join("") + "</tr>").join("") + "</table>";
}

function render() {
  const d = DATA;
  $("sql").textContent = d.sql;
  const chosen = d.candidates.find((c) => c.chosen) || d.candidates[0];
  $("result").innerHTML = resultTable(chosen.result);
  $("story").classList.remove("hidden");

  // Step 1: linking
  $("ratio").textContent = d.ratio;
  $("minscore").textContent = d.min_score;
  const best = d.linking[0].score;
  const thr = Math.max(d.ratio * best, d.min_score);
  $("linking").innerHTML = d.linking.map((l) => `
    <div class="bar-row"><div><b>${esc(l.table)}</b><div class="cols">${esc(d.tables[l.table].join(", "))}</div></div>
    <div class="bar-bg"><div class="bar ${l.kept ? "kept" : ""}" data-w="${Math.max(l.score, 0) * 100}"></div>
    <div class="thr" style="left:${thr * 100}%" title="threshold ${thr.toFixed(2)}"></div></div>
    <div>${l.score.toFixed(2)}</div></div>`).join("") +
    `<div class="muted">Green = kept for the prompt &middot; red line = adaptive threshold (${thr.toFixed(2)})</div>`;
  requestAnimationFrame(() => document.querySelectorAll(".bar").forEach((b) => (b.style.width = b.dataset.w + "%")));

  // Step 2: prompt with colors
  const p = d.prompt, qi = p.lastIndexOf("\nquestion:"), pre = "translate English to SQL:";
  $("prompt").innerHTML = `<span class="t-task">${esc(pre)}</span>` +
    `<span class="t-schema">${esc(p.slice(pre.length, qi))}</span><span class="t-q">${esc(p.slice(qi))}</span>`;

  // Step 3: tokens
  const ex = d.explain, pct = Math.min(100, (d.prompt_tokens / d.max_len) * 100);
  $("meterbar").style.width = pct + "%";
  $("meterlabel").textContent = `${d.prompt_tokens} / ${d.max_len} tokens` + (d.prompt_tokens > d.max_len ? " (truncated!)" : "");
  const qTok = ex.in_tokens.findIndex((t, i) => t === "question" && ex.in_tokens[i + 1] === ":");
  const tokClass = (i) => (i >= qTok && qTok >= 0 ? "t-qs" : i > 6 ? "t-sch" : "");
  $("tokens").innerHTML = ex.in_tokens.map((t, i) => `<span class="tok ${tokClass(i)}">${esc(t)}</span>`).join("");

  // Step 4: attention
  $("outtokens").innerHTML = ex.out_tokens.map((t, i) => `<span class="tok" data-i="${i}">${esc(t)}</span>`).join("");
  $("intokens").innerHTML = ex.in_tokens.map((t, i) => `<span class="tok" data-j="${i}">${esc(t)}</span>`).join("");
  document.querySelectorAll("#outtokens .tok").forEach((el) => {
    el.onmouseenter = () => highlight(+el.dataset.i);
    el.onclick = () => { highlight(+el.dataset.i); showProbs(+el.dataset.i); };
  });
  drawHeat();

  // Step 5: decoding
  $("decchips").innerHTML = ex.out_tokens.map((t, i) => `<span class="tok" data-i="${i}">${esc(t)}</span>`).join("");
  document.querySelectorAll("#decchips .tok").forEach((el) => (el.onclick = () => showProbs(+el.dataset.i)));
  showProbs(0);

  // Step 6: candidates
  $("cands").innerHTML = d.candidates.map((c, i) => `
    <div class="cand ${c.status} ${c.chosen ? "chosen" : ""}">
      <b>Beam ${i + 1}</b>
      <span class="badge b-${c.status}">${{ rows: "runs, returns rows", empty: "runs, 0 rows", error: "SQL error" }[c.status]}</span>
      ${c.chosen ? '<span class="badge b-chosen">chosen</span>' : ""}
      <div><code>${esc(c.sql)}</code></div>${resultTable(c.result)}</div>`).join("");

  $("s-link").scrollIntoView({ behavior: "smooth" });
}

function highlight(i) {
  const row = DATA.explain[attnMode][i];
  const max = Math.max(...row);
  document.querySelectorAll("#outtokens .tok").forEach((e) => e.classList.toggle("sel", +e.dataset.i === i));
  document.querySelectorAll("#intokens .tok").forEach((e, j) => {
    const a = row[j] / max;
    e.style.background = `rgba(108,92,231,${(a * 0.95).toFixed(2)})`;
    e.style.color = a > 0.55 ? "#fff" : "";
  });
}

function drawHeat() {
  const c = $("heat"), ex = DATA.explain, m = ex[attnMode];
  const W = c.clientWidth || 900, H = c.height;
  c.width = W;
  const g = c.getContext("2d");
  g.clearRect(0, 0, W, H);
  const rows = m.length, cols = m[0].length, cw = W / cols, ch = H / rows;
  let max = 0;
  m.forEach((r) => r.forEach((v) => (max = Math.max(max, v))));
  m.forEach((r, i) => r.forEach((v, j) => {
    g.fillStyle = `rgba(108,92,231,${Math.min(1, v / max).toFixed(3)})`;
    g.fillRect(j * cw, i * ch, Math.ceil(cw), Math.ceil(ch));
  }));
  c.onmousemove = (e) => {
    const b = c.getBoundingClientRect();
    highlight(Math.min(rows - 1, Math.floor(((e.clientY - b.top) / b.height) * rows)));
  };
  highlight(0);
}

function showProbs(i) {
  const steps = DATA.explain.steps[i], toks = DATA.explain.out_tokens;
  document.querySelectorAll("#decchips .tok").forEach((e) => e.classList.toggle("sel", +e.dataset.i === i));
  const ctx = toks.slice(0, i).join(" ");
  $("probs").innerHTML = `<div class="muted">Already written: <code>${esc(ctx) || "(start)"}</code> &rarr; next token?</div>` +
    steps.map((s, k) => `<div class="p-row ${k === 0 ? "top" : ""}"><div>${esc(s.token)}</div>
      <div class="p-bg"><div class="p-bar" style="width:${s.p * 100}%"></div></div><div>${(s.p * 100).toFixed(1)}%</div></div>`).join("");
}

window.addEventListener("resize", () => DATA && drawHeat());
init();

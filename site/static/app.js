"use strict";

// CELLS is injected by the template (verbatim from masevaldemo.ipynb).
const cellsEl = document.getElementById("cells");
const runAllBtn = document.getElementById("run-all");
const resetBtn = document.getElementById("reset");

let execCount = 0;
let busy = false;

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// ---- render the notebook from CELLS ----
function render() {
  cellsEl.innerHTML = "";
  CELLS.forEach((cell, i) => {
    const div = document.createElement("div");
    if (cell.type === "md") {
      div.className = "cell md-cell";
      div.innerHTML = `<div class="md-body">${cell.html}</div>`;
    } else {
      div.className = "cell code-cell";
      div.dataset.idx = String(i);
      div.innerHTML = `
        <div class="gutter">
          <div class="in-prompt">In&nbsp;[&nbsp;]:</div>
          <div class="status"></div>
        </div>
        <div class="code-area">
          <div class="input-row">
            <button class="run-btn" title="Run this cell">&#9654;</button>
            ${cell.source_html}
          </div>
          <div class="output"></div>
        </div>`;
      div.querySelector(".run-btn").addEventListener("click", () => {
        if (!busy) runCell(i);
      });
    }
    cellsEl.appendChild(div);
  });
}

function codeCellEl(i) {
  return cellsEl.querySelector(`.code-cell[data-idx="${i}"]`);
}

// ---- tqdm bar rendering ----
const BLOCKS = [" ", "▏", "▎", "▍", "▌", "▋", "▊", "▉", "█"];
const WIDTH = 22;

function barString(bar, frac) {
  const filledF = WIDTH * frac;
  const full = Math.floor(filledF);
  const rem = filledF - full;
  let s = "█".repeat(full);
  if (full < WIDTH) {
    s += BLOCKS[Math.round(rem * 8)];
    s += " ".repeat(Math.max(0, WIDTH - full - 1));
  }
  const pct = String(Math.round(frac * 100)).padStart(3);
  const n = Math.round(frac * bar.total);
  // elapsed counts up toward the label; remaining counts down to 00:00
  const total = parseLabel(bar.elapsed);
  const elapsed = fmt(total * frac);
  const remaining = fmt(total * (1 - frac));
  return `${bar.desc}: ${pct}%|${s}| ${n}/${bar.total} [${elapsed}<${remaining}, ${bar.rate}s/it]`;
}

function parseLabel(mmss) {
  const [m, s] = mmss.split(":").map(Number);
  return m * 60 + s;
}
function fmt(secs) {
  const s = Math.round(secs);
  return `${String(Math.floor(s / 60)).padStart(2, "0")}:${String(s % 60).padStart(2, "0")}`;
}

async function animateBar(lineEl, bar) {
  // a real tqdm over N items only updates at integer steps — 0, 1/N, ... N/N.
  // For N=3 that's 0% -> 33% -> 67% -> 100%; never a smooth sweep.
  const step = bar.ms / bar.total;
  for (let n = 0; n <= bar.total; n++) {
    lineEl.textContent = barString(bar, n / bar.total);
    if (n < bar.total) await sleep(step);
  }
}

// ---- run a single output ----
async function runOutput(output, outEl) {
  outEl.classList.add("show");
  if (!output || output.kind === "none") {
    await sleep(420);
    return;
  }
  if (output.kind === "text") {
    await sleep(520);
    const pre = document.createElement("pre");
    pre.textContent = output.text;
    outEl.appendChild(pre);
    return;
  }
  if (output.kind === "tqdm") {
    for (const bar of output.bars) {
      const pre = document.createElement("pre");
      pre.className = "tqdm";
      outEl.appendChild(pre);
      await animateBar(pre, bar);
      await sleep(180);
    }
  }
}

// ---- run a single cell ----
async function runCell(i) {
  const cell = CELLS[i];
  const div = codeCellEl(i);
  const prompt = div.querySelector(".in-prompt");
  const status = div.querySelector(".status");
  const out = div.querySelector(".output");

  div.querySelector(".run-btn").disabled = true;
  prompt.innerHTML = "In&nbsp;[*]:";
  status.innerHTML = '<span class="spinner"></span>';
  out.innerHTML = "";

  await runOutput(cell.output, out);

  execCount += 1;
  prompt.innerHTML = `In&nbsp;[${execCount}]:`;
  status.innerHTML = '<span class="check">&#10003;</span>';
  div.querySelector(".run-btn").disabled = false;

  if (cell.reveal && cell.reveal.length) {
    await fetch("/api/reveal", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ runs: cell.reveal }),
    });
  }
}

// ---- run all code cells top to bottom ----
async function runAll() {
  if (busy) return;
  setBusy(true);
  await resetState(); // clean slate first
  for (let i = 0; i < CELLS.length; i++) {
    if (CELLS[i].type === "code") {
      await runCell(i);
      await sleep(260);
    }
  }
  setBusy(false);
}

function setBusy(v) {
  busy = v;
  runAllBtn.disabled = v;
  resetBtn.disabled = v;
}

// ---- reset: clear outputs + hide logs again ----
async function resetState() {
  execCount = 0;
  render();
  await fetch("/api/reset", { method: "POST" });
}

runAllBtn.addEventListener("click", runAll);
resetBtn.addEventListener("click", () => {
  if (!busy) resetState();
});

// start clean every time the presenter is opened
render();
resetState();

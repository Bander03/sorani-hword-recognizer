"use strict";
const $ = (s) => document.querySelector(s);
const state = { rows: [], info: null };

// ---------------------------------------------------------------- model info
async function loadInfo() {
  try {
    const r = await fetch("/api/info");
    const d = await r.json();
    state.info = d;
    $("#status").textContent = `${d.seeds.length} model${d.seeds.length > 1 ? "s" : ""} on ${d.device.toUpperCase()}`;
    $("#status").classList.add("ok");
    const sel = $("#models");
    if (d.seeds.length < 2) sel.innerHTML = "";
    else sel.options[0].textContent = `Ensemble of ${d.seeds.length} models (best)`;
    for (const s of d.seeds) sel.add(new Option(`Single model (seed ${s}, faster)`, String(s)));
    if (!d.lexicon_words) {
      $("#lexNote").textContent = "No word list installed: choose your own word list file to use the word-list settings.";
    }
    renderAbout(d);
  } catch (e) {
    $("#status").textContent = "server not reachable";
    $("#status").classList.add("err");
  }
}

function renderAbout(d) {
  const r = d.results || {};
  let rows = "";
  for (const [k, v] of Object.entries(r)) rows += `<tr><td>${esc(k)}</td><td>${esc(v.cer)}</td><td>${esc(v.wer)}</td></tr>`;
  $("#about").innerHTML = `
    <p>${esc(d.model)} · ${d.charset.length} characters · version ${esc(d.version)}.
    The network reads a word image of height 96 px (width up to 320 px) and outputs a letter sequence (CTC decoding).
    Word list: ${d.lexicon_words ? d.lexicon_words.toLocaleString() + " words" : "not installed"}.</p>
    ${rows ? `<div class="scroll"><table><tr><th>Test set (Sorani-HWord)</th><th>CER</th><th>WER</th></tr>${rows}</table></div>` : ""}
    <p class="note">CER/WER: character/word error rate. Results with the word list include the test words in the list, so they
    are an upper bound for words outside the list.</p>`;
}

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

// ---------------------------------------------------------------- settings
$("#lexicon").addEventListener("change", () => {
  const v = $("#lexicon").value;
  $("#penWrap").classList.toggle("hidden", v !== "prefer");
  $("#lexNote").textContent = v === "off" ? "" :
    v === "prefer" ? "A word from the list is chosen when the image supports it well enough; otherwise the letters as read are kept."
                   : "Only words from the list are returned. If no list word is within 4 edits of the reading, the card says so and shows the reading.";
});
$("#penalty").addEventListener("input", () => { $("#penVal").textContent = $("#penalty").value; });

// ---------------------------------------------------------------- tabs
document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => {
  document.querySelectorAll(".tab").forEach((x) => x.classList.toggle("active", x === b));
  $("#tab-upload").classList.toggle("hidden", b.dataset.tab !== "upload");
  $("#tab-draw").classList.toggle("hidden", b.dataset.tab !== "draw");
}));

// ---------------------------------------------------------------- upload
const drop = $("#drop");
["dragenter", "dragover"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.add("over"); }));
["dragleave", "drop"].forEach((ev) => drop.addEventListener(ev, (e) => { e.preventDefault(); drop.classList.remove("over"); }));
drop.addEventListener("drop", (e) => send([...e.dataTransfer.files].filter((f) => f.type.startsWith("image/") || /\.(tif|tiff|bmp)$/i.test(f.name))));
$("#file").addEventListener("change", (e) => { send([...e.target.files]); e.target.value = ""; });

// ---------------------------------------------------------------- drawing pad
const pad = $("#pad");
const ctx = pad.getContext("2d");
function clearPad() { ctx.fillStyle = "#fff"; ctx.fillRect(0, 0, pad.width, pad.height); }
clearPad();
let drawing = false, last = null, inked = false;
function pos(e) {
  const r = pad.getBoundingClientRect();
  return [(e.clientX - r.left) * pad.width / r.width, (e.clientY - r.top) * pad.height / r.height];
}
pad.addEventListener("pointerdown", (e) => {
  drawing = true; last = pos(e);
  try { pad.setPointerCapture(e.pointerId); } catch (err) { /* some pens and synthetic events cannot be captured */ }
});
pad.addEventListener("pointermove", (e) => {
  if (!drawing) return;
  const p = pos(e);
  ctx.strokeStyle = "#1b2a6b"; ctx.lineWidth = +$("#pen").value; ctx.lineCap = "round"; ctx.lineJoin = "round";
  ctx.beginPath(); ctx.moveTo(...last); ctx.lineTo(...p); ctx.stroke();
  last = p; inked = true;
});
["pointerup", "pointercancel"].forEach((ev) => pad.addEventListener(ev, () => { drawing = false; }));
$("#clear").addEventListener("click", () => { clearPad(); inked = false; });
$("#recDraw").addEventListener("click", () => {
  if (!inked) return;
  pad.toBlob((b) => send([new File([b], `drawing-${state.rows.length + 1}.png`, { type: "image/png" })]), "image/png");
});

// ---------------------------------------------------------------- recognition
async function send(files) {
  if (!files.length) return;
  const dropped = Math.max(0, files.length - 64);
  files = files.slice(0, 64);
  const fd = new FormData();
  files.forEach((f) => fd.append("images", f, f.name));
  fd.append("models", $("#models").value);
  const wl = $("#wordlist").files[0];
  const lexMode = $("#lexicon").value;
  if (lexMode !== "off" && !wl && !(state.info && state.info.lexicon_words)) {
    $("#status").textContent = "choose a word list file first (or set Word list to Off)";
    $("#status").classList.add("err");
    return;
  }
  fd.append("lexicon", lexMode);
  fd.append("penalty", $("#penalty").value);
  fd.append("review_below", $("#review").value);
  if (wl && lexMode !== "off") fd.append("wordlist", wl, wl.name);
  const urls = files.map((f) => URL.createObjectURL(f));
  $("#status").textContent = `recognising ${files.length} image${files.length > 1 ? "s" : ""}…`;
  document.querySelector(".inputs").classList.add("busy");
  try {
    const r = await fetch("/api/recognize", { method: "POST", body: fd });
    const d = await r.json();
    if (!r.ok) throw new Error(d.error || r.statusText);
    if (d.lexicon_skipped) $("#lexNote").textContent = `Word list: ${d.lexicon_words} words used, ${d.lexicon_skipped} entries skipped (not Sorani letters or more than one word).`;
    d.results.forEach((x, i) => addCard(x, urls[i]));
    $("#status").classList.remove("err");
    $("#status").textContent = `done · ${d.results.length} image${d.results.length > 1 ? "s" : ""}` +
      ((d.truncated || dropped) ? ` · ${d.truncated || dropped} more not processed (limit 64 at a time)` : "");
  } catch (e) {
    $("#status").textContent = "error: " + e.message;
    $("#status").classList.add("err");
  } finally {
    document.querySelector(".inputs").classList.remove("busy");
    setTimeout(() => urls.forEach((u) => URL.revokeObjectURL(u)), 60000);
  }
}

function addCard(x, url) {
  const c = $("#card").content.firstElementChild.cloneNode(true);
  c.querySelector(".name").textContent = x.name;
  if (url) c.querySelector(".orig").src = url; else c.querySelector(".orig").remove();
  const pred = c.querySelector(".pred");
  if (x.error) {
    pred.textContent = x.error; pred.classList.add("empty-pred", "err"); pred.dir = "ltr";
    c.querySelector(".net").remove(); c.querySelector(".copy").remove();
  } else {
    c.querySelector(".net").src = x.net_input;
    c.querySelector(".net").title = "image as seen by the network (cropped, height 96 px)";
    if (x.text) pred.textContent = x.text;
    else { pred.textContent = x.no_list_word ? "(no word from the list)" : "(nothing read)"; pred.classList.add("empty-pred"); pred.dir = "ltr"; }
    const flag = c.querySelector(".flag");
    if (x.no_list_word) {
      flag.textContent = `No list word within 4 edits. Reading: ${x.fallback}`; flag.classList.remove("hidden"); c.classList.add("check");
    } else if (x.needs_review) {
      flag.textContent = !x.text ? "Nothing was read" : (x.agreement === 0 ? "Check this result (taken from the word list; no model read it)" : "Check this result (confidence below the chosen level)");
      flag.classList.remove("hidden"); c.classList.add("check");
    }
    const agree = x.n_models > 1 ? ` · ${x.agreement}/${x.n_models} models agree` : "";
    const conf = x.text ? ` · confidence ${(100 * x.confidence).toFixed(0)}%` : "";
    c.querySelector(".meta").textContent = `${x.ms} ms${conf}${agree}`;
    c.querySelector(".copy").addEventListener("click", () => navigator.clipboard && navigator.clipboard.writeText(x.text));
    const ol = c.querySelector(".cands");
    const mixed = (x.candidates || []).some((k) => k.in_lexicon) && (x.candidates || []).some((k) => !k.in_lexicon);
    (x.candidates || []).slice(0, 5).forEach((k) => {
      const li = document.createElement("li");
      if (k.in_lexicon && mixed) li.classList.add("lex");
      li.innerHTML = `<span>${esc(k.text)}</span><span class="p" title="share among the candidates">${(100 * k.share).toFixed(1)}%</span>`;
      ol.appendChild(li);
    });
    if (!(x.candidates || []).length) { ol.remove(); c.querySelector(".candhead").remove(); }
  }
  $("#results").prepend(c);
  state.rows.push({ file: x.name, prediction: x.text || "", confidence: x.confidence ?? "", share: x.share ?? "",
    agreement: x.n_models ? `${x.agreement}/${x.n_models}` : "", in_word_list: x.in_lexicon == null ? "" : (x.in_lexicon ? 1 : 0),
    needs_review: x.needs_review ? 1 : 0, no_list_word: x.no_list_word ? 1 : 0, fallback: x.fallback || "",
    candidates: (x.candidates || []).map((k) => `${k.text}:${k.share}`).join(" | "),
    model_readings: Object.entries(x.greedy || {}).map(([s, g]) => `${s}:${g}`).join(" | "), error: x.error || "" });
  $("#empty").classList.add("hidden");
  $("#csv").disabled = $("#reset").disabled = false;
}

$("#reset").addEventListener("click", () => {
  $("#results").innerHTML = ""; state.rows = [];
  $("#empty").classList.remove("hidden");
  $("#csv").disabled = $("#reset").disabled = true;
});
$("#csv").addEventListener("click", () => {
  const q = (s) => `"${String(s).replace(/"/g, '""')}"`;
  const cols = ["file", "prediction", "confidence", "share", "agreement", "in_word_list", "needs_review", "no_list_word", "fallback", "candidates", "model_readings", "error"];
  const lines = [cols.join(","), ...state.rows.map((r) => cols.map((k) => q(r[k] ?? "")).join(","))];
  const blob = new Blob(["﻿" + lines.join("\r\n")], { type: "text/csv;charset=utf-8" });
  const a = document.createElement("a");
  a.href = URL.createObjectURL(blob); a.download = "sorani_hwr_results.csv"; a.click();
});

// ---------------------------------------------------------------- optional examples (app.py --examples DIR)
async function fetchExample(name) {
  const b = await (await fetch("/examples/" + encodeURIComponent(name))).blob();
  return new File([b], name, { type: b.type || "image/png" });
}
async function loadExamples() {
  try {
    const d = await (await fetch("/api/examples")).json();
    if (!d.examples.length) return;
    const list = $("#exList");
    for (const n of d.examples) {
      const im = document.createElement("img");
      im.src = "/examples/" + encodeURIComponent(n); im.alt = n; im.title = n;
      im.addEventListener("click", async () => send([await fetchExample(n)]));
      list.appendChild(im);
    }
    $("#exAll").addEventListener("click", async () => send(await Promise.all(d.examples.map(fetchExample))));
    $("#exWrap").classList.remove("hidden");
  } catch (e) { /* examples are optional */ }
}

loadInfo();
loadExamples();
